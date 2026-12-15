"""Pair integrity and presentation checks. No training or GPU required."""
import csv
from pathlib import Path
import subprocess
import sys

import pytest

import purify_study as study


@pytest.mark.parametrize("window,number", [(False, 24), (True, 372)])
def test_dry_run_matches_v5_and_options(window, number):
    cmd = [sys.executable, str(study.ROOT / "purify_study.py"), "--dry-run"]
    if window:
        cmd.append("--window")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert f"36 training runs, {number} purifications" in proc.stdout
    assert "profiles: ['code']" in proc.stdout
    assert "--aggregation-rule egf" in proc.stdout
    assert "--method vcaa-niabd" in proc.stdout
    assert "--vcaa-contribution-mode opt-budget" in proc.stdout
    assert "--runtime sync" in proc.stdout


def test_same_training_conditions_except_method_and_output(tmp_path):
    p = study.PROTOCOLS["formal"]
    commands = []
    for method in study.METHODS:
        args = study._training_args(p, tmp_path, "cuda", 2, "dynamic", method,
                                     tmp_path / method, tmp_path / "attack.json", [50, 80])
        assert args[-1] == "--strict-numeric-checks"
        pairs = dict(zip(args[:-1:2], args[1:-1:2]))
        if method != study.BASE:
            assert pairs.pop("--attack-plan") == str(tmp_path / "attack.json")
        assert pairs.pop("--outdir") == str(tmp_path / method)
        assert (pairs.pop("--method"), pairs.pop("--aggregation-rule")) == study.METHODS[method]
        commands.append(pairs)
    assert all(t == commands[0] for t in commands)
    assert commands[0]["--client-architectures"].split(",") == (
        ["resnet18_v2"] * 10 + ["mobilenet_v2"] * 10)
    assert (p.start, p.end, p.rounds, p.proxy) == (21, 50, 80, 500)


def test_guard_training_and_test_population():
    record = dict(attack_type="badnets", seed="2", round="80", attack_plan_id="abc",
                  run_uid="uid", ta_numerator="3000", ta_denominator="10000", ta_valid="True",
                  ta="0.3", aa_numerator="900", aa_denominator="9000", aa_valid="True", aa="0.1")
    p = study.PROTOCOLS["formal"]
    assert study._metric_row(record, study.EGF, p)["aa_n"] == 9000
    for updates in [dict(ta="nan"), dict(aa_valid="False"), dict(aa_numerator=1),
                    dict(aa_denominator=10000)]:
        with pytest.raises(ValueError):
            study._metric_row({**record, **updates}, study.EGF, p)
    meta = dict(initial_models_sha256="A", split_sha256="B", plan_id="C")
    for field in meta:
        with pytest.raises(ValueError):
            study._check_match(meta, {**meta, field: "different"}, [], [])
    diag = dict(poisoned_samples=0, eligible_poison_samples=10, attack_active=1,
                architecture_assignment_hash="x")
    with pytest.raises(ValueError):
        study._check_match(meta, meta, [diag], [{**diag, "poisoned_samples": 2}])


def test_report_marks_failed_units_and_never_imputes_virtual_online_scores(tmp_path):
    primary = "FD-Mean+FedPurify[code]"
    opts = dict(attacks=["dynamic"], seeds=[2, 10], rounds=[50, 80])
    rows = [dict(attack="dynamic", seed=seed, round=r, method=method,
                 ta=0.5, aa=0.1 if method == study.FULL else 0.2,
                 ta_n=100, aa_n=90, plan_id=f"id{seed}",
                 inversion=("no_nonzero_solution" if seed == 2 and r == 50 else "accepted")
                           if method == primary else "not_applicable")
            for seed in opts["seeds"] for r in opts["rounds"]
            for method in (study.FULL, study.BASE, primary)]
    paths = study.summarize(rows, **opts, methods=[study.FULL, study.BASE, primary],
                            outdir=tmp_path / "matched")
    study._flag_inversions(paths["paired_summary"], rows)
    scores = study._table(paths["paired_summary"])
    cases = {r["period"]: r for r in scores if r["comparator"] == primary and r["attack"] == "MACRO"}
    assert cases["R50"]["verdict"] == "includes_inversion_failure"
    assert cases["R50"]["inversion_failures"] == "1"
    assert cases["R80"]["inversion_failures"] == "0"
    study.summarize([r for r in rows if r["method"] != primary], **opts,
                    methods=[study.FULL, study.BASE], outdir=tmp_path / "online_window")
    study.render_report(tmp_path, {**opts, "protocol": study.asdict(study.PROTOCOLS["formal"])})
    report = (tmp_path / "E8_results.md").read_text(encoding="utf-8")
    assert primary in report and "部分反演" in report
    assert primary not in report.split("## 训练期间的在线模型")[-1]


def test_pilot_subset_is_balanced_reproducible():
    from types import SimpleNamespace
    import numpy as np
    dataset = SimpleNamespace(targets=[*range(10)] * 1000)
    test = study._pilot_subset(dataset)
    assert len(set(test.indices)) == 1000
    assert test.indices == study._pilot_subset(dataset).indices
    assert np.bincount(np.array(dataset.targets)[test.indices]).tolist() == [100] * 10
