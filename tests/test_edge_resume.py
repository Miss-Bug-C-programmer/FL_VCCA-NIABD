"""Small temporary receipt fixtures. No GPU, training, or measured results."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from study import design as d, runner as r
from study import resume_priority30 as recovery

ERROR = """Traceback (most recent call last):
  File "niabd.py", line 601, in _student_anchored_candidates
IndexError: index 1 is out of bounds for dimension 0 with size 1
"""


def _artifacts(root, dataset, job):
    # Minimum files for the real launcher's 200-round structural checks.
    out = d.folder(root, job)
    o = d.options(job, root, dataset)
    c, attack, seed, method = job
    uid = "test-only-" + "-".join(map(str, job))
    plan, trace = d.inputs(job)
    cfg = dict(attack_type=attack, attack_start_round=21, attack_end_round=125, poison_interval=1)
    vcaa = {k[7:].replace("-", "_"): v for k, v in o.items() if k.startswith("--vcaa-")}
    vcaa["max_version_lag"] = int(vcaa["max_version_lag"])
    meta = dict(dataset="cifar10", method=o["--method"], seeds=[seed], rounds=200,
                client_architectures=o["--client-architectures"].split(","),
                server_architecture=o["--server-architecture"], runtime=o["--runtime"],
                aggregation_rule=o["--aggregation-rule"], num_clients_list=[20],
                vcaa_enabled="vcaa" in o["--method"], niabd_enabled="niabd" in o["--method"],
                vcaa_config=vcaa, attack_config=cfg, paired_model_init=True,
                client_batch_size=32, client_proxy_batch_size=32, server_batch_size=64,
                server_eval_batch_size=128, proxy_dataset_size=500, local_epochs=1,
                run_class="formal", training_policy=dict(server_epochs=3, client_kd_max_weight=0.1))
    save = r.lite.save_once
    save(out / "run_manifest.json", meta)
    save(out / plan, dict(seed=seed, num_clients=20, config=cfg, malicious_client_ids=list(range(8))))
    if c in d.SYNC:
        save(out / trace, dict(seed=seed, events=[None] * 4000))
    (out / "fedagg_run_summary_cifar10.csv").write_text(f"run_uid\n{uid}\n")
    (out / "fedagg_experiment_results_cifar10.csv").write_text(
        "round,run_uid,seed,strategy,vcaa_opt_status\n" +
        "".join(f"{t},{uid},{seed},{o['--method']},empty_action_set\n" for t in range(1, 201)))
    _, aux = r.artifacts(job, uid)
    for p in aux:
        (out / p).write_text("test-only\n")
    return uid


def _fixture(root, dataset):
    dataset.mkdir()
    for job in recovery.TASKS[:-1]:
        out = d.folder(root, job)
        o = d.options(job, root, dataset)
        if job[0] in d.SYNC:
            r.lite.save_once(Path(o["--runtime-profile"]), d.profile(job[2]))
        rec = r.protocol(o, r.ORIGINAL_EDGE)
        r.lite.save_once(out / "launcher.json", rec)
        if job == recovery.FAILED:
            (out / "train.log").write_text(ERROR)
            break
        uid = _artifacts(root, dataset, job)
        main, aux = r.artifacts(job, uid)
        r.lite.save_once(out / "complete.json", dict(protocol=rec, run_uid=uid,
                         files={str(p): r.lite.digest(out / p) for p in main + aux}))


def _snapshot(root):
    return {p: r.lite.digest(p) for p in root.rglob("*") if p.is_file()}


def test_recover_two_then_skip_all(tmp_path, monkeypatch):
    root, dataset = tmp_path / "results", tmp_path / "test dataset"
    _fixture(root, dataset)
    before = _snapshot(root)
    recovery.resume(root, False)
    assert _snapshot(root) == before
    calls = []

    def train(cmd, out):
        job = next(j for j in recovery.TASKS if d.folder(root, j) == out)
        calls.append(job)
        assert cmd == d.command(d.options(job, root, dataset))
        assert r.read(out / "launcher.json")["sources"] == r.PIN
        _artifacts(root, dataset, job)

    monkeypatch.setattr(r, "subprocess", SimpleNamespace(run=lambda *a, **k: None))
    monkeypatch.setattr(r.lite, "run", train)
    recovery.resume(root, True)
    assert calls == [recovery.FAILED, recovery.LAST]
    failed = d.folder(root, recovery.FAILED)
    archived, = failed.parent.glob("interrupted_*/no_nll/train.log")
    assert archived.read_text() == ERROR
    assert all(r.lite.digest(p) == dig for p, dig in before.items() if failed not in p.parents)
    receipts = r.process(root, dataset, recovery.TASKS, "audit")
    assert [rec["protocol"]["sources"] for rec in receipts.values()] == [r.ORIGINAL_EDGE] * 28 + [r.PIN] * 2
    recovery.resume(root, True)
    assert len(calls) == 2


def test_refuse_unrelated_error_or_invalid_result(tmp_path):
    root, dataset = tmp_path / "results", tmp_path / "dataset"
    _fixture(root, dataset)
    log = d.folder(root, recovery.FAILED) / "train.log"
    log.write_text("out of memory")
    with pytest.raises(SystemExit, match="末次异常"):
        recovery.resume(root, True)
    assert log.read_text() == "out of memory"
    log.write_text(ERROR)
    first = d.folder(root, recovery.TASKS[0])
    (first / "fedagg_teacher_defense_cifar10.csv").write_text("modified")
    with pytest.raises(SystemExit, match="文件改变"):
        recovery.resume(root, True)
    assert log.read_text() == ERROR


@pytest.mark.parametrize("key,value", [("sources", "other"), ("inputs", {"trace": "other"}),
                                       ("command", ["other"])])
def test_refuse_unrecognized_source_command_or_input(tmp_path, key, value):
    record = dict(sources=r.PIN, command=["example"], inputs={})
    difference = dict(record, sources=r.ORIGINAL_EDGE)
    difference[key] = value
    (tmp_path / "launcher.json").write_text(json.dumps(difference))
    with pytest.raises(SystemExit, match="启动记录不符"):
        r.validate_launcher(tmp_path, record)


def test_original_sources_cannot_start_new_training(monkeypatch, tmp_path):
    monkeypatch.setattr(r, "signature", lambda: r.ORIGINAL_EDGE)
    with pytest.raises(SystemExit, match="源码摘要"):
        r.process(tmp_path, tmp_path, [], "train")


def test_receipt_must_match_the_launcher(tmp_path):
    root, dataset = tmp_path / "results", tmp_path / "dataset"
    _fixture(root, dataset)
    marker = d.folder(root, recovery.TASKS[0]) / "complete.json"
    receipt = r.read(marker)
    receipt["protocol"]["sources"] = r.PIN
    marker.write_text(json.dumps(receipt))
    with pytest.raises(SystemExit, match="完成收据与启动记录不一致"):
        recovery.resume(root, True)
    assert (d.folder(root, recovery.FAILED) / "train.log").read_text() == ERROR


def test_recovery_holds_study_lock_and_preserves_files_on_gpu_error(tmp_path, monkeypatch):
    root = tmp_path / d.TAG / d.FORMAL_FOLDER
    _fixture(root, tmp_path / "dataset")
    monkeypatch.setattr(recovery.sys, "argv", ["resume", "--out", str(tmp_path), "--run"])
    with (root / ".study.lock").open("a") as lock:
        recovery.fcntl.flock(lock, recovery.fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match="已有任务运行"):
            recovery.main()

    def no_cuda(*args, **kwargs):
        raise RuntimeError("test GPU unavailable")

    before = _snapshot(root)
    monkeypatch.setattr(r, "subprocess", SimpleNamespace(run=no_cuda))
    with pytest.raises(RuntimeError, match="test GPU unavailable"):
        recovery.main()
    assert _snapshot(root) == before
