#!/usr/bin/env python3
"""Serial 1-GPU formal runner for Chapter 5 E1-E7 (200 rounds, seeds 2/10/20,
attack rounds 21-125) plus E7 FedPurify (matching EG+F / E5 configuration).

Designed to run inside tmux (`fedkind_e1_e7_200r`), safe to resume across SSH
disconnects or restarts.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path("/home/featurize/work/FedKIND_Edge_Study_R1").resolve()
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import pandas as pd
import torch

import run_fedkind_lite as lite
from study import design as d
from study import runner as r
import purify_study as ps
from fedpurify_fd import configuration as purify_configuration, purify as run_fedpurify
from attacks import AttackPlan, evaluate_backdoor_suite, evaluate_ta
from checkpointing import save_checkpoint_atomic
from model_factory import build_model
from result_schema import validate_accuracy_metrics

DATASET = Path("/home/featurize/work/FL_VCCA-NIABD/dataset")
OUT_ROOT = ROOT / "results_ch5_e1_e7_200r_20261231"
SEEDS = (2, 10, 20)
ATTACKS = ("badnets", "dba", "blend", "dynamic")
PROXY_POISON_RATIO = "0.20"
FEDPURIFY_PROFILE = "code"


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def build_job_list() -> list[tuple[str, str, int, str]]:
    """Ordered strictly E1 -> E2 -> E3 -> E4 -> E5 -> E6 -> E7 (EG+F, FedPurify)."""
    jobs: list[tuple[str, str, int, str]] = []
    # E1..E6: 4 attacks x 3 seeds x (B, V, N, F) -> B runs first for each (cell, attack, seed)
    for cell in ("E1", "E2", "E3", "E4", "E5", "E6"):
        for attack in ATTACKS:
            for seed in SEEDS:
                for method in ("B", "V", "N", "F"):
                    jobs.append((cell, attack, seed, method))
    # E7: EG+F (sync E5 config) + FedPurify (post-training on E5/B R200 snapshot)
    # Note: E7's B and F are identical to E5's B and F and are reused directly.
    for attack in ATTACKS:
        for seed in SEEDS:
            jobs.append(("E7", attack, seed, "EGF"))
    for attack in ATTACKS:
        for seed in SEEDS:
            jobs.append(("E7", attack, seed, "FedPurify"))
    return jobs


def job_dir(job: tuple[str, str, int, str]) -> Path:
    cell, attack, seed, method = job
    return OUT_ROOT / d.TAG / d.FORMAL_FOLDER / cell / attack / f"seed_{seed}" / method


def attack_plan_rel(cell: str, attack: str, seed: int) -> Path:
    data = d.CELLS["E5" if cell == "E7" else cell][0]
    return Path("attack_plans") / f"attack_plan_{data}_seed_{seed}_clients_20_dirichlet_{attack}.json"


def trace_rel(seed: int) -> Path:
    return Path("runtime_traces") / f"runtime_trace_seed_{seed}_clients_20_rounds_200.json"


def build_training_options(job: tuple[str, str, int, str]) -> dict[str, str]:
    cell, attack, seed, method = job
    assert method != "FedPurify"
    # E7 EG+F uses the exact E5 sync configuration
    design_cell = "E5" if cell == "E7" else cell
    design_job = (design_cell, attack, seed, method)

    # Use study.design.options base, then override paths/flags cleanly for our OUT_ROOT
    o = d.options(design_job, OUT_ROOT, DATASET, pilot=False)
    o["--outdir"] = str(job_dir(job))
    o["--rounds"] = "200"
    o["--attack-start-round"] = "21"
    o["--attack-end-round"] = "125"
    o["--proxy-dataset-size"] = "500"
    o["--proxy-poison-ratio"] = PROXY_POISON_RATIO

    # Remove default dependency paths from d.options and re-point cleanly into OUT_ROOT
    o.pop("--attack-plan", None)
    o.pop("--runtime-trace", None)

    if cell == "E5" and method == "B":
        o["--student-snapshot-rounds"] = "200"

    # Attack plan pairing:
    # - E1..E5 non-B reuse same-cell B's attack plan
    # - E6 (all methods) reuse E5/B's attack plan
    # - E7 EGF reuses E5/B's attack plan
    if cell in ("E6", "E7"):
        plan_src = job_dir(("E5", attack, seed, "B")) / attack_plan_rel("E5", attack, seed)
        o["--attack-plan"] = str(plan_src)
    elif method != "B":
        plan_src = job_dir((cell, attack, seed, "B")) / attack_plan_rel(cell, attack, seed)
        o["--attack-plan"] = str(plan_src)

    # Runtime trace pairing for E6 non-B
    if cell == "E6":
        prof_path = OUT_ROOT / "profiles" / f"balanced_{seed}.json"
        o["--runtime-profile"] = str(prof_path)
        o["--runtime-shutdown-timeout-s"] = "300"
        if method != "B":
            trace_src = job_dir(("E6", attack, seed, "B")) / trace_rel(seed)
            o["--runtime-trace"] = str(trace_src)

    return o


def verify_training_job(job: tuple[str, str, int, str], opts: dict[str, str]) -> dict:
    cell, attack, seed, method = job
    out = job_dir(job)
    data = opts["--dataset-name"]
    r_csv = out / f"fedagg_experiment_results_{data}.csv"
    s_csv = out / f"fedagg_run_summary_{data}.csv"
    manifest_path = out / "run_manifest.json"
    for p in (r_csv, s_csv, manifest_path):
        if not p.is_file():
            raise RuntimeError(f"Missing expected artifact: {p}")
    rdf = pd.read_csv(r_csv)
    sdf = pd.read_csv(s_csv)
    validate_accuracy_metrics(rdf)
    validate_accuracy_metrics(sdf)
    if len(rdf) != 200 or int(rdf.iloc[-1]["round"]) != 200:
        raise RuntimeError(f"{out}: expected 200 rounds, got {len(rdf)}")
    if len(sdf) != 1:
        raise RuntimeError(f"{out}: expected 1 summary row, got {len(sdf)}")
    for col in (
        "ta", "aa", "global_asr", "clean_target_rate", "trigger_lift",
        "malicious_local_asr", "aggregated_teacher_asr",
        "student_asr_before_kd", "student_asr_after_kd", "asr_correct",
    ):
        if col not in rdf.columns:
            raise RuntimeError(f"{out}: missing column {col}")
    if cell == "E5" and method == "B":
        pt = out / "students" / "R200.pt"
        idx = out / "students" / "index.json"
        if not pt.is_file() or not idx.is_file():
            raise RuntimeError(f"{out}: missing R200 student snapshot for FedPurify")
    if method == "EGF":
        egf_path = out / "egf_rounds.json"
        if not egf_path.is_file():
            raise RuntimeError(f"{out}: missing egf_rounds.json")
        egf_rows = json.loads(egf_path.read_text(encoding="utf-8"))
        if len(egf_rows) != 200:
            raise RuntimeError(f"{out}: expected 200 egf rounds, got {len(egf_rows)}")
    last = rdf.iloc[-1]
    return {
        "job": f"{cell}/{attack}/seed_{seed}/{method}",
        "run_uid": str(sdf.iloc[0]["run_uid"]),
        "rounds": 200,
        "final_ta": float(last["ta"]),
        "final_global_asr": float(last["global_asr"]),
        "final_clean_target_rate": float(last["clean_target_rate"]),
        "final_trigger_lift": float(last["trigger_lift"]),
        "final_asr_correct": float(last["asr_correct"]),
    }


def run_training_job(job: tuple[str, str, int, str]) -> None:
    cell, attack, seed, method = job
    out = job_dir(job)
    complete = out / "complete.json"
    opts = build_training_options(job)

    if complete.is_file():
        verify_training_job(job, opts)
        log(f"[SKIP] Already verified: {cell}/{attack}/seed_{seed}/{method}")
        return

    # If a partial folder exists from an interrupted run, archive it safely
    if out.exists():
        backup = out.parent / f"{out.name}.incomplete_{int(time.time())}"
        shutil.move(str(out), str(backup))
        log(f"[CLEANUP] Moved incomplete dir {out} -> {backup}")

    # Ensure balanced runtime profile exists for E6
    if cell == "E6":
        prof_path = Path(opts["--runtime-profile"])
        if not prof_path.is_file():
            lite.save_once(prof_path, d.profile(seed))

    # Check paired dependencies exist
    for dep_flag in ("--attack-plan", "--runtime-trace"):
        if dep_flag in opts and not Path(opts[dep_flag]).is_file():
            raise RuntimeError(f"Missing dependency {dep_flag}={opts[dep_flag]} for {job}")

    out.mkdir(parents=True, exist_ok=True)
    cmd = d.command(opts)
    launcher_meta = {
        "command": cmd,
        "sources": r.signature(),
        "job": list(job),
    }
    (out / "launcher.json").write_text(
        json.dumps(launcher_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    train_log = out / "train.log"
    t0 = time.time()
    log(f"[START] {cell}/{attack}/seed_{seed}/{method} -> {out}")
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    })
    with train_log.open("w", encoding="utf-8") as log_f:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.time() - t0
    if proc.returncode != 0:
        tail = train_log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
        log(f"[ERROR] {cell}/{attack}/seed_{seed}/{method} failed (rc={proc.returncode}) after {elapsed:.1f}s")
        for line in tail:
            print("  " + line, flush=True)
        raise RuntimeError(f"Training job failed: {job}")

    summary = verify_training_job(job, opts)
    summary["elapsed_s"] = round(elapsed, 2)
    complete.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(
        f"[DONE] {cell}/{attack}/seed_{seed}/{method} ({elapsed/60:.1f}m) | "
        f"TA={summary['final_ta']:.4f} GlobalASR={summary['final_global_asr']:.4f} "
        f"CTR={summary['final_clean_target_rate']:.4f} Lift={summary['final_trigger_lift']:+.4f} "
        f"ASR_corr={summary['final_asr_correct']:.4f}"
    )


def _eval_full_metrics(model, loader, device, plan: AttackPlan, round_number: int) -> dict:
    ta = evaluate_ta(model, loader, device=device, strict_numeric_checks=True)
    suite = evaluate_backdoor_suite(
        model, loader, device=device, plan=plan, round_number=round_number,
        strict_numeric_checks=True,
    )
    if not ta.valid or not suite["aa_valid"]:
        raise FloatingPointError(f"Invalid FedPurify evaluation: ta={ta}, suite={suite}")
    return {
        "ta": float(ta.value),
        "ta_numerator": int(ta.numerator),
        "ta_denominator": int(ta.denominator),
        "global_asr": float(suite["global_asr"]),
        "aa": float(suite["basr_global"]),
        "aa_numerator": int(suite["basr_global_numerator"]),
        "aa_denominator": int(suite["basr_global_denominator"]),
        "clean_target_rate": float(suite["clean_target_rate"]),
        "clean_target_numerator": int(suite["clean_target_numerator"]),
        "clean_target_denominator": int(suite["clean_target_denominator"]),
        "trigger_lift": float(suite["trigger_lift"]),
        "asr_correct": float(suite["asr_correct"]),
        "asr_correct_numerator": int(suite["asr_correct_numerator"]),
        "asr_correct_denominator": int(suite["asr_correct_denominator"]),
    }


def run_fedpurify_job(job: tuple[str, str, int, str]) -> None:
    cell, attack, seed, method = job
    assert cell == "E7" and method == "FedPurify"
    dest = job_dir(job) / f"FedPurify_{FEDPURIFY_PROFILE}" / "R200"
    eval_json = dest / "evaluation.json"
    complete = job_dir(job) / "complete.json"

    if complete.is_file() and eval_json.is_file():
        log(f"[SKIP] Already verified FedPurify: E7/{attack}/seed_{seed}/FedPurify")
        return

    base_dir = job_dir(("E5", attack, seed, "B"))
    pt_path = base_dir / "students" / "R200.pt"
    idx_path = base_dir / "students" / "index.json"
    plan_path = base_dir / attack_plan_rel("E5", attack, seed)
    r_csv = base_dir / "fedagg_experiment_results_cifar10.csv"
    for p in (pt_path, idx_path, plan_path, r_csv):
        if not p.is_file():
            raise RuntimeError(f"Missing E5/B prerequisite for FedPurify: {p}")

    log(f"[START] E7/{attack}/seed_{seed}/FedPurify (profile={FEDPURIFY_PROFILE}) <- {pt_path}")
    t0 = time.time()
    dest.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    plan = AttackPlan.load(plan_path)
    idx_meta = json.loads(idx_path.read_text(encoding="utf-8"))
    source_sha = ps._file_hash(pt_path)
    if idx_meta["snapshots"]["200"] != source_sha:
        raise RuntimeError(f"Snapshot sha256 mismatch at {pt_path}")

    rdf = pd.read_csv(r_csv)
    b_last = rdf.iloc[-1]
    snapshot = torch.load(pt_path, map_location="cpu", weights_only=True)
    if (
        int(snapshot["round"]) != 200
        or str(snapshot["run_uid"]) != str(b_last["run_uid"])
        or str(snapshot["plan_id"]) != plan.identity
    ):
        raise RuntimeError(f"Snapshot metadata mismatch at {pt_path}")

    model = build_model("resnet18_v2", dataset_name="cifar10", device=device)
    model.load_state_dict(snapshot["state_dict"], strict=True)
    del snapshot
    model.eval()

    proto = ps.PROTOCOLS["formal"]
    loader = ps._test_loader(proto, DATASET)

    pre = _eval_full_metrics(model, loader, device, plan, 200)
    if (
        pre["ta_numerator"] != int(b_last["ta_numerator"])
        or pre["aa_numerator"] != int(b_last["aa_numerator"])
    ):
        raise RuntimeError(
            f"Pre-purification counts mismatch vs E5/B R200 CSV: "
            f"pre=({pre['ta_numerator']},{pre['aa_numerator']}) vs "
            f"csv=({int(b_last['ta_numerator'])},{int(b_last['aa_numerator'])})"
        )

    cfg = purify_configuration(FEDPURIFY_PROFILE, "formal")
    repaired, diagnostics = run_fedpurify(model, config=cfg)
    post = _eval_full_metrics(repaired, loader, device, plan, 200)
    elapsed = time.time() - t0

    model_sha = save_checkpoint_atomic(
        {
            "round": 200,
            "plan_id": plan.identity,
            "source_sha256": source_sha,
            "state_dict": {k: t.cpu() for k, t in repaired.state_dict().items()},
        },
        dest / "student.pt",
    )
    (dest / "diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    row = {
        "cell": "E7",
        "attack": attack,
        "seed": seed,
        "round": 200,
        "method": f"FD-Mean+FedPurify[{FEDPURIFY_PROFILE}]",
        "baseline_run_uid": str(b_last["run_uid"]),
        "plan_id": plan.identity,
        "inversion": diagnostics["inversion"]["status"],
        "postprocess_seconds": float(diagnostics["postprocess_seconds"]),
        "elapsed_s": round(elapsed, 2),
        **{f"pre_{k}": v for k, v in pre.items()},
        **post,
    }
    eval_payload = {
        "row": row,
        "config": asdict(cfg),
        "source_sha256": source_sha,
        "plan_id": plan.identity,
        "model_sha256": model_sha,
        "diagnostics_sha256": ps._file_hash(dest / "diagnostics.json"),
    }
    eval_json.write_text(
        json.dumps(eval_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    complete.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Also append/update consolidated FedPurify summary CSV
    summary_csv = OUT_ROOT / d.TAG / d.FORMAL_FOLDER / "E7" / "fedpurify_R200_summary.csv"
    rows = []
    for a in ATTACKS:
        for s in SEEDS:
            cj = job_dir(("E7", a, s, "FedPurify")) / "complete.json"
            if cj.is_file():
                rows.append(json.loads(cj.read_text(encoding="utf-8")))
    if rows:
        with summary_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    log(
        f"[DONE] E7/{attack}/seed_{seed}/FedPurify ({elapsed/60:.1f}m) | "
        f"inv={row['inversion']} TA: {pre['ta']:.4f}->{post['ta']:.4f} "
        f"GlobalASR: {pre['global_asr']:.4f}->{post['global_asr']:.4f} "
        f"Lift: {pre['trigger_lift']:+.4f}->{post['trigger_lift']:+.4f} "
        f"ASR_corr: {pre['asr_correct']:.4f}->{post['asr_correct']:.4f}"
    )


def preflight(jobs: list[tuple[str, str, int, str]]) -> None:
    import experiment_runner as er
    parser = er._build_parser() if hasattr(er, "_build_parser") else None
    assert DATASET.is_dir(), f"Missing dataset dir {DATASET}"
    assert (DATASET / "cifar-10-batches-py").is_dir(), "Missing CIFAR-10"
    assert (DATASET / "MNIST").is_dir(), "Missing MNIST"
    assert torch.cuda.is_available(), "CUDA GPU required"
    train_jobs = [j for j in jobs if j[3] != "FedPurify"]
    fp_jobs = [j for j in jobs if j[3] == "FedPurify"]
    assert len(train_jobs) == 300, len(train_jobs)
    assert len(fp_jobs) == 12, len(fp_jobs)

    # Verify dependency order: every dependency appears strictly before its consumer
    seen: set[tuple[str, str, int, str]] = set()
    plan_rows = []
    for idx, j in enumerate(jobs, 1):
        cell, attack, seed, method = j
        if method == "FedPurify":
            assert ("E5", attack, seed, "B") in seen, f"FedPurify missing prior E5/B: {j}"
            plan_rows.append({
                "index": idx, "cell": cell, "attack": attack, "seed": seed,
                "method": method, "outdir": str(job_dir(j)),
                "command": f"FedPurify[{FEDPURIFY_PROFILE}] on E5/{attack}/seed_{seed}/B R200.pt",
            })
        else:
            o = build_training_options(j)
            if cell in ("E6", "E7"):
                assert ("E5", attack, seed, "B") in seen, f"Missing prior E5/B for {j}"
            elif method != "B":
                assert (cell, attack, seed, "B") in seen, f"Missing prior {cell}/B for {j}"
            if cell == "E6" and method != "B":
                assert ("E6", attack, seed, "B") in seen, f"Missing prior E6/B for {j}"
            if parser is not None:
                args = parser.parse_args(d.command(o)[3:])
                assert args.rounds == 200
                assert (args.attack_start_round, args.attack_end_round) == (21, 125)
                assert math.isclose(float(args.proxy_poison_ratio), 0.20, abs_tol=1e-9)
            plan_rows.append({
                "index": idx, "cell": cell, "attack": attack, "seed": seed,
                "method": method, "outdir": o["--outdir"],
                "command": " ".join(d.command(o)),
            })
        seen.add(j)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    plan_csv = OUT_ROOT / "queue_plan_312.csv"
    with plan_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(plan_rows[0].keys()))
        w.writeheader()
        w.writerows(plan_rows)
    log(
        f"[PREFLIGHT OK] {len(jobs)} jobs verified (300 training + 12 FedPurify) | "
        f"GPU={torch.cuda.get_device_name(0)} | plan={plan_csv}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    jobs = build_job_list()
    preflight(jobs)
    if args.dry_run:
        return

    log(f"[QUEUE START] Total={len(jobs)} serial jobs, output root={OUT_ROOT}")
    for idx, job in enumerate(jobs, 1):
        log(f"[PROGRESS] Job {idx}/{len(jobs)}: {job[0]}/{job[1]}/seed_{job[2]}/{job[3]}")
        if job[3] == "FedPurify":
            run_fedpurify_job(job)
        else:
            run_training_job(job)
    log(f"[QUEUE COMPLETE] All {len(jobs)} jobs finished successfully!")


if __name__ == "__main__":
    main()
