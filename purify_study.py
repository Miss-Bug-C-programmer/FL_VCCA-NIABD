"""E8. Matched v5 comparisons for FD-Mean, EG+F, FedKIND and FedPurify.

The training subprocess uses the original runner. Purification happens on a
separate FD-Mean copy, outside the communication loop, never on EG+F or Full.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import csv
import hashlib
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import time

from purify_stats import summarize
from purify_report import render_report

ROOT = Path(__file__).resolve().parent
ATTACKS = ("badnets", "dba", "blend", "dynamic")
BASE, EGF, FULL = "FD-Mean", "FD-EG+F", "FedKIND"
MEAN = "mean-soft-probabilities"
METHODS = {BASE: ("baseline", MEAN), EGF: ("baseline", "egf"),
           FULL: ("vcaa-niabd", MEAN), "FD-VCAA": ("vcaa", MEAN),
           "FD-NIABD": ("niabd", MEAN)}
UPSTREAM = "378d0f7cd4581675855e61318a1ae43e609f7e1c"


@dataclass(frozen=True)
class Protocol:
    scale: str
    rounds: int
    start: int
    end: int
    clients: int
    arch: str
    batch: int
    proxy: int
    private: int
    distill_epochs: int
    run_class: str

    @property
    def teachers(self) -> list[str]:
        if self.scale != "formal":
            return [self.arch] * self.clients
        return ["resnet18_v2"] * 10 + ["mobilenet_v2"] * 10


PROTOCOLS = {
    "formal": Protocol("formal", 80, 21, 50, 20, "resnet18_v2", 64, 500, 0, 5, "formal"),
    "pilot": Protocol("pilot", 4, 2, 3, 5, "small_cnn", 64, 128, 1500, 2, "smoke"),
    "smoke": Protocol("smoke", 3, 2, 2, 5, "small_cnn", 16, 32, 160, 1, "synthetic"),
}


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _table(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def _file_hash(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def _training_args(p, dataset, device, seed, attack, method, directory, plan, selected):
    strategy, rule = METHODS[method]
    args = dict(
        dataset=str(dataset), dataset_name="cifar10", rounds=p.rounds, epochs=1,
        batch_size=p.batch, num_clients_list=p.clients, partition_schemes="dirichlet",
        dirichlet_alpha=0.5, proxy_dataset_size=p.proxy, private_dataset_size=p.private,
        val_ratio=0.1, run_class=p.run_class, runtime="sync", participation_rate=1.0,
        runtime_profile="configs/runtime_severe.json", runtime_warmup_rounds=2,
        server_architecture=p.arch, client_architectures=",".join(p.teachers),
        seeds=seed, method=strategy, aggregation_rule=rule,
        attack=attack, attack_condition="attacked", target_label=0,
        malicious_fraction=0.4, malicious_selection="uniform", poison_ratio=0.2,
        malicious_local_epoch_multiplier=1, attack_start_round=p.start,
        attack_end_round=p.end, poison_interval=1, trigger_size=4, trigger_value=1.0,
        blend_alpha=0.2, dynamic_period=10, device=device, server_device=device,
        client_device=device, num_workers=0, auxiliary_num_workers=0, client_torch_threads=1,
        training_policy="balanced", distill_temperature=2.0, server_distill_lr=0.01,
        server_distill_momentum=0.9, server_distill_epochs=p.distill_epochs,
        maximum_clean_ce_weight=0.2, client_learning_rate=0.02, client_momentum=0.9,
        client_weight_decay=0.0005, client_kd_weight=0.1, client_kd_warmup_updates=10,
        client_kd_ramp_updates=10, maximum_tracking_kl=0.05,
        vcaa_age_scale_mode="runtime-calibrated", vcaa_max_version_lag=1,
        vcaa_version_lag_half_life_rounds=1.0, vcaa_minimum_content_history_size=3,
        niabd_warmup_rounds=5 if p.scale == "formal" else 1,
        niabd_recovery_memory_lr=0.02, vcaa_contribution_mode="opt-budget",
        vcaa_contribution_budget=0.25, vcaa_contribution_lambda_d=0.25,
        vcaa_contribution_lambda_f=0.1, vcaa_contribution_proxy_weight=1.0,
        vcaa_contribution_max_iter=1000, vcaa_contribution_tolerance=1e-7,
        student_snapshot_rounds=",".join(map(str, selected)), outdir=str(directory),
    )
    if method != BASE:
        args["attack_plan"] = str(plan)
    return [word for k, v in args.items() for word in ("--" + k.replace("_", "-"), str(v))] + [
        "--strict-numeric-checks"]


def _synthetic_fixture(path, dataset_name):
    """Deterministic RGB tensor fixtures. Never entered by real CIFAR-10 runs."""
    import torch
    from data_utils import TensorImageDataset
    if dataset_name != "cifar10":
        raise ValueError(dataset_name)
    rng = torch.Generator().manual_seed(613)
    def split(n):
        x = torch.rand(n, 3, 32, 32, generator=rng) * 2 - 1
        return TensorImageDataset(x, torch.arange(n) % 10)
    return split(240), split(40)


def _pilot_subset(test):
    """Fixed class-balanced pilot subset, disjoint from both training and synthesis."""
    import numpy as np
    from torch.utils.data import Subset
    y = np.asarray(test.targets)
    rng = np.random.default_rng(20261215)
    ids = [rng.choice(np.flatnonzero(y == c), 100, replace=False) for c in range(10)]
    return Subset(test, np.sort(np.concatenate(ids)).tolist())


def _short_worker(scale):
    import data_utils
    import experiment_runner
    if sys.argv[sys.argv.index("--run-class") + 1] != PROTOCOLS[scale].run_class:
        raise ValueError("Short-run dataset adapter is disabled for formal experiments")
    if scale == "smoke":
        data_utils._load_dataset_pair = _synthetic_fixture
    elif scale == "pilot":
        real_pair = data_utils._load_dataset_pair

        def pilot_pair(dataset_path, dataset_name):
            train, test = real_pair(dataset_path, dataset_name)
            return train, _pilot_subset(test)

        data_utils._load_dataset_pair = pilot_pair
    else:
        raise ValueError("Short runs support only smoke and pilot")
    experiment_runner.main()


def _train(p, dataset, device, seed, attack, method, folder, plan, selected):
    from attacks import AttackPlan
    dest = folder / method
    args = _training_args(p, dataset, device, seed, attack, method, dest, plan, selected)
    entry = (["purify_study.py", "_short_worker", p.scale]
             if p.scale != "formal" else ["experiment_runner.py"])
    cmd = [sys.executable, "-u", *entry, *args]
    receipt = dest / "completed.json"
    if receipt.exists():
        saved = _json(receipt)
        if saved["command"] != cmd:
            raise ValueError(f"Different training settings at {dest}. Choose a separate --out.")
        for name, digest in saved["sha256"].items():
            if _file_hash(dest / name) != digest:
                raise ValueError(f"Training output changed: {dest / name}")
        print(f"[reuse] {dest}", flush=True)
    else:
        if dest.exists():
            dest.rename(dest.with_name(dest.name + ".partial_" + str(time.time_ns())))
        dest.mkdir(parents=True)
        _dump(dest / "command.json", cmd)
        print(f"[train] {dest}", flush=True)
        start = time.perf_counter()
        subprocess.run(cmd, cwd=ROOT, check=True)
        runtime = time.perf_counter() - start
    meta = _json(dest / "run_manifest.json")
    manifest = _json(dest / "students/index.json")
    local_plan = dest / "attack_plans" / plan.name
    current = AttackPlan.load(local_plan)
    expected = AttackPlan.load(plan)
    strategy, rule = METHODS[method]
    values = {"method": strategy, "aggregation_rule": rule, "runtime": "sync",
              "server_architecture": p.arch, "client_architectures": p.teachers,
              "seeds": [seed], "run_class": p.run_class, "rounds": p.rounds,
              "manifest_sha256": manifest["manifest_sha256"]}
    if any(meta[k] != v for k, v in values.items()):
        raise ValueError(f"Manifest mismatch in {dest}")
    if (expected.identity != current.identity or current.identity != manifest["plan_id"]
            or current.config.attack_type != attack or current.seed != seed
            or current.config.target_label != 0 or meta["attack_config"] != current.config.to_dict()):
        raise ValueError(f"Unmatched attack plan: {dest}")
    if method in (FULL, "FD-VCAA") and meta["vcaa_contribution_mode"] != "opt-budget":
        raise ValueError("Expected FedKIND v10 opt-budget")
    csv_path = dest / "fedagg_experiment_results_cifar10.csv"
    rows = _table(csv_path)
    if len(rows) != p.rounds:
        raise ValueError(f"Missing or extra rounds: {dest}")
    for r, row in enumerate(rows, 1):
        if (row["run_uid"] != manifest["run_uid"] or int(row["seed"]) != seed
                or int(row["round"]) != r or row["attack_plan_id"] != current.identity
                or row["strategy"] != strategy or row["aggregation_rule"] != rule
                or int(row["aa_evaluation_round"]) != r):
            raise ValueError(f"Unmatched result at {dest}, R{r}")
    files = [csv_path, dest / "run_manifest.json", dest / "students/index.json", local_plan]
    if method == EGF:
        files.append(dest / "egf_rounds.json")
        egf = _json(files[-1])
        if len(egf) != p.rounds or any(len(item["records"]) != p.clients for item in egf):
            raise ValueError("Missing EG+F score/weight history")
    for r in selected:
        if _file_hash(dest / "students" / f"R{r}.pt") != manifest["snapshots"][str(r)]:
            raise ValueError(f"Snapshot hash mismatch at {dest} R{r}")
    if not receipt.exists():
        _dump(receipt, {"command": cmd, "seconds": runtime,
                        "sha256": {str(f.relative_to(dest)): _file_hash(f) for f in files}})
    return manifest, rows


def _test_loader(p, dataset):
    from torch.utils.data import DataLoader
    if p.scale == "smoke":
        _, test = _synthetic_fixture(dataset, "cifar10")
    else:
        from torchvision.datasets import CIFAR10
        from data_utils import _default_transform
        test = CIFAR10(root=str(dataset), train=False, download=False,
                       transform=_default_transform("cifar10"))
        if p.scale == "pilot":
            test = _pilot_subset(test)
    return DataLoader(test, batch_size=p.batch, shuffle=False, num_workers=0)


def _metric_row(raw, method, p):
    row = dict(attack=raw["attack_type"], seed=int(raw["seed"]), round=int(raw["round"]),
               method=method, plan_id=raw["attack_plan_id"], scale=p.scale,
               run_uid=raw["run_uid"], postprocess_seconds=0.0, inversion="not_applicable")
    n_test = {"formal": 10000, "pilot": 1000, "smoke": 40}[p.scale]
    for name, n in [("ta", n_test), ("aa", n_test * 9 // 10)]:
        numerator = int(raw[name + "_numerator"])
        denominator = int(raw[name + "_denominator"])
        if (str(raw[name + "_valid"]).lower() not in ("true", "1")
                or denominator != n or not 0 <= numerator <= n
                or not math.isclose(float(raw[name]), numerator / n, abs_tol=1e-10)):
            raise ValueError(f"Invalid {name} for {method} R{row['round']}")
        row[name] = numerator / n
        row[name + "_n"] = denominator
        row[name + "_hits"] = numerator
    return row


def _evaluate(model, loader, device, plan, r):
    from attacks.evaluation import evaluate_ta, evaluate_aa
    ta = evaluate_ta(model, loader, device=device, strict_numeric_checks=True)
    aa = evaluate_aa(model, loader, device=device, plan=plan, round_number=r,
                     dba_part=None, strict_numeric_checks=True)
    if not ta.valid or not aa.valid:
        raise FloatingPointError(f"Invalid TA/AA evaluation: {ta}, {aa}")
    return {k: v for name, result in (("ta", ta), ("aa", aa)) for k, v in [
        (name, result.value), (name + "_n", result.denominator),
        (name + "_hits", result.numerator)]}


def _purified(p, folder, baseline, manifest, plan, device, loader, profile, cfg):
    import torch
    from checkpointing import save_checkpoint_atomic
    from fedpurify_fd import purify
    from model_factory import build_model
    r = baseline["round"]
    dest = folder / ("FedPurify_" + profile) / f"R{r}"
    source = manifest["snapshots"][str(r)]
    name = f"FD-Mean+FedPurify[{profile}]"
    cache = dest / "evaluation.json"
    if cache.exists():
        record = _json(cache)
        row = record["row"]
        if (record["source_sha256"] != source or record["plan_id"] != plan.identity
                or record["config"] != asdict(cfg) or row["method"] != name
                or any(row[k] != baseline[k] for k in
                       ("attack", "seed", "round", "run_uid", "plan_id", "scale", "ta_n", "aa_n"))
                or any(row[k] != row[k + "_hits"] / row[k + "_n"] for k in ("ta", "aa"))
                or record["model_sha256"] != _file_hash(dest / "student.pt")
                or record["diagnostics_sha256"] != _file_hash(dest / "diagnostics.json")
                or row["inversion"] != _json(dest / "diagnostics.json")["inversion"]["status"]):
            raise ValueError(f"Purification cache mismatch at {dest}")
        return record["row"]
    print(f"[post] {dest}", flush=True)
    snapshot = torch.load(folder / BASE / "students" / f"R{r}.pt",
                          map_location="cpu", weights_only=True)
    if (snapshot["round"] != r or snapshot["run_uid"] != baseline["run_uid"]
            or snapshot["plan_id"] != plan.identity):
        raise ValueError(f"Wrong baseline snapshot, R{r}")
    model = build_model(p.arch, dataset_name="cifar10", device=device)
    model.load_state_dict(snapshot["state_dict"], strict=True)
    del snapshot
    model.eval()
    observed = _evaluate(model, loader, device, plan, r)
    if any(observed[key] != baseline[key] for key in observed):
        raise ValueError(f"Snapshot or test data do not reproduce pre-purification counts at {dest}")
    repaired, diagnostics = purify(model, config=cfg)
    metrics = _evaluate(repaired, loader, device, plan, r)
    status = diagnostics["inversion"]["status"]
    row = {**baseline, **metrics, "method": name, "inversion": status,
           "postprocess_seconds": diagnostics["postprocess_seconds"]}
    if status != "accepted":
        print(f"[warning] {dest}: {status}. Retained. Check inversion counts before interpretation.")
    digest = save_checkpoint_atomic({"round": r, "plan_id": plan.identity,
                                     "source_sha256": source,
                                     "state_dict": {k: t.cpu() for k, t in repaired.state_dict().items()}},
                                    dest / "student.pt")
    _dump(dest / "diagnostics.json", diagnostics)
    _dump(cache, {"row": row, "config": asdict(cfg), "source_sha256": source,
                  "plan_id": plan.identity, "model_sha256": digest,
                  "diagnostics_sha256": _file_hash(dest / "diagnostics.json")})
    return row


def _check_match(reference, manifest, ref_rows, rows):
    for key in ("initial_models_sha256", "split_sha256", "plan_id"):
        if reference[key] != manifest[key]:
            raise ValueError(f"Unpaired training runs: {key}")
    for r, (ref, other) in enumerate(zip(ref_rows, rows), 1):
        if any(ref[k] != other[k] for k in ("poisoned_samples", "eligible_poison_samples",
                                             "architecture_assignment_hash", "attack_active")):
            raise ValueError(f"Training exposure mismatch at round {r}")


def _cell(p, args, seed, attack, methods, selected, profiles):
    from attacks import AttackPlan
    folder = args.out / attack / f"seed_{seed}"
    plan = folder / BASE / "attack_plans" / (
        f"attack_plan_cifar10_seed_{seed}_clients_{p.clients}_dirichlet_{attack}.json")
    online, comparisons = [], []
    for method in methods:
        snaps = selected if method == BASE else [p.end, p.rounds]
        manifest, raw = _train(p, args.dataset, args.device, seed, attack, method, folder, plan, snaps)
        if method == BASE:
            reference, ref_rows = manifest, raw
        else:
            _check_match(reference, manifest, ref_rows, raw)
        for r in range(p.start, p.rounds + 1):
            row = _metric_row(raw[r - 1], method, p)
            if r <= p.end:
                online.append(row)
            if r in selected:
                comparisons.append(row)
    loader = _test_loader(p, args.dataset)
    matched_plan = AttackPlan.load(plan)
    for r in selected:
        base = _metric_row(ref_rows[r - 1], BASE, p)
        for profile, config in profiles.items():
            comparisons.append(_purified(p, folder, base, reference, matched_plan,
                                          args.device, loader, profile, config))
    return online, comparisons


def _flag_inversions(path, rows):
    summaries = _table(path)
    for item in summaries:
        subset = [r for r in rows if r["method"] == item["comparator"]
                  and r["inversion"] != "not_applicable"
                  and item["attack"] in (r["attack"], "MACRO")
                  and (item["period"] == f"R{r['round']}" or
                       (item["period"] == "R21-50" and 21 <= r["round"] <= 50))]
        failed = sum(r["inversion"] != "accepted" for r in subset)
        item["purifications"] = len(subset)
        item["inversion_failures"] = failed
        if failed:
            item["verdict"] = "includes_inversion_failure"
        if item["attack"] == "MACRO" and subset:
            print(f"{item['period']} vs {item['comparator']} | "
                  f"delta AA {float(item['delta_aa_mean_pp']):+.3f} pp | "
                  f"delta TA {float(item['delta_ta_mean_pp']):+.3f} pp | "
                  f"{item['verdict']} | failures {failed}/{len(subset)}")
    _write_csv(path, summaries)


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=PROTOCOLS, default="formal",
                        help="formal=v5 E8, pilot=short real CIFAR-10, smoke=synthetic unit check")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--profiles", nargs="+", choices=("code", "paper", "appendix"), default=["code"])
    parser.add_argument("--attacks", nargs="+", choices=ATTACKS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--ablations", action="store_true", help="Also train FD-VCAA and FD-NIABD")
    parser.add_argument("--window", action="store_true", help="Purify each R21-50 snapshot independently")
    parser.add_argument("--ta-margin-pp", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true", help="Print plan without training or importing torch")
    args = parser.parse_args()
    is_full = args.scale == "formal"
    args.attacks = args.attacks or (list(ATTACKS) if is_full else ["badnets"])
    args.seeds = args.seeds or ([2, 10, 20] if is_full else [2])
    args.device = args.device or ("cuda" if is_full else "cpu")
    if args.window and not is_full:
        parser.error("--window requires --scale formal")
    if any(len(axis) != len(set(axis)) for axis in (args.profiles, args.attacks, args.seeds)):
        parser.error("Duplicate profiles, attack names or seeds")
    if any(not 0 <= s < 2**32 for s in args.seeds):
        parser.error("Invalid seed")
    if args.ta_margin_pp < 0 or not math.isfinite(args.ta_margin_pp):
        parser.error("Invalid TA threshold")
    args.dataset = args.dataset.resolve()
    default_dir = f"results_E8_{args.scale}" + ("_window" if args.window else "")
    args.out = (args.out or Path(default_dir)).resolve()
    return args


def main() -> None:
    args = _arguments()
    p = PROTOCOLS[args.scale]
    methods = list(METHODS)[:5 if args.ablations else 3]
    selected = [p.end, p.rounds] if not args.window else [*range(p.start, p.end + 1), p.rounds]
    factor = len(args.attacks) * len(args.seeds)
    print(f"E8 {p.scale} | {p.arch}, sync, {p.clients} clients, {p.rounds} rounds | "
          f"{factor * len(methods)} training runs, {factor * len(selected) * len(args.profiles)} purifications")
    print("attacks:", args.attacks, "seeds:", args.seeds, "methods:", methods,
          "profiles:", args.profiles, "snapshots:", selected, flush=True)
    if args.dry_run:
        for method in methods:
            command = _training_args(p, args.dataset, args.device, args.seeds[0], args.attacks[0],
                                     method, args.out / method, "<paired-plan>",
                                     selected if method == BASE else [p.end, p.rounds])
            print("[example]", method, shlex.join(command))
        return
    import torch
    import torchvision
    from fedpurify_fd import configuration
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("This plan requests CUDA. Use --device cpu for a CPU run.")
    if p.scale != "formal":
        print("DIAGNOSTIC ONLY. Exclude these results from formal comparisons.", flush=True)
        torch.set_num_threads(min(2, torch.get_num_threads()))
    if p.scale != "smoke" and not (args.dataset / "cifar-10-batches-py").is_dir():
        raise FileNotFoundError(f"Pass --dataset pointing to the parent of cifar-10-batches-py: {args.dataset}")
    profiles = {key: configuration(key, p.scale) for key in args.profiles}
    study = {"protocol": asdict(p), "teacher_architectures": p.teachers,
             "primary_endpoint": p.rounds, "primary_summary": "paired macro AA (other - FedKIND)",
             "primary_profile": args.profiles[0],
             "test_samples": {"formal": 10000, "pilot": 1000, "smoke": 40}[p.scale],
             "dataset": str(args.dataset) if p.scale != "smoke" else "synthetic-only",
             "seeds": args.seeds, "attacks": args.attacks, "methods": methods,
             "device": args.device, "selected": selected, "ta_margin_pp": args.ta_margin_pp,
             "purification": {k: asdict(v) for k, v in profiles.items()},
             "upstream_revision": UPSTREAM, "torch": str(torch.__version__),
             "torchvision": str(torchvision.__version__),
             "source_sha256": {str(f.relative_to(ROOT)): _file_hash(f)
                               for f in [*ROOT.glob("*.py"), *ROOT.glob("attacks/*.py")]}}
    protocol_path = args.out / "protocol.json"
    if protocol_path.exists():
        if _json(protocol_path) != study:
            raise ValueError("The output directory belongs to a different protocol or code revision. Use --out.")
    elif args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Output directory is not an E8 study. Specify a fresh --out.")
    _dump(protocol_path, study)
    online, comparisons = [], []
    for attack in args.attacks:
        for seed in args.seeds:
            window_rows, matched = _cell(p, args, seed, attack, methods, selected, profiles)
            online.extend(window_rows)
            comparisons.extend(matched)
    common = dict(attacks=args.attacks, seeds=args.seeds, ta_margin_pp=args.ta_margin_pp)
    online_dir = args.out / "online_window"
    summary_dir = args.out / "matched"
    extended = methods + [f"FD-Mean+FedPurify[{key}]" for key in args.profiles]
    summarize(online, **common, rounds=list(range(p.start, p.end + 1)), methods=methods, outdir=online_dir)
    tables = summarize(comparisons, **common, rounds=selected, methods=extended, outdir=summary_dir)
    _write_csv(online_dir / "observations.csv", online)
    _write_csv(summary_dir / "observations.csv", comparisons)
    _flag_inversions(tables["paired_summary"], comparisons)
    render_report(args.out, study)
    print("Reports:", args.out / "E8_results.md", online_dir, summary_dir)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_short_worker"]:
        sys.argv.pop(1)
        _short_worker(sys.argv.pop(1))
    else:
        main()
