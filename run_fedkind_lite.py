"""Sequential 1-GPU FedKIND launcher for the E1-E7 protocol. Run with --help."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import subprocess
import sys

R, M = "resnet18_v2", "mobilenet_v2"
RL, ML = "resnet18_v2_w025", "mobilenet_v2_w050"
MIX = [RL] * 10 + [ML] * 10
CELLS = {
    "E1": ("cifar10", R, [RL] * 20), "E2": ("cifar10", M, [ML] * 20),
    "E3": ("mnist", R, [RL] * 20), "E4": ("mnist", M, [ML] * 20),
    "E5": ("cifar10", R, MIX), "E6": ("cifar10", R, MIX),
    "wide": ("cifar10", R, [R] * 10 + [M] * 10),
    "biased": ("cifar10", R, MIX),
}
METHODS = {"B": "baseline", "V": "vcaa", "N": "niabd", "F": "vcaa-niabd",
           "EGF": "baseline", "no_budget": "vcaa-niabd", "no_nll": "vcaa-niabd"}
SEEDS = [2, 10, 20]
ATTACKS = ["badnets", "dba", "blend", "dynamic"]
SOURCE = Path("configs/runtime_severe.json")


def jobs(suite):
    if suite == "pilot":
        yield "E6", "none", 2, "F"
        return
    if suite == "extras":
        # Run after core. Reuse its attack plans and, for ablations, the E6 trace.
        yield from itertools.product(["E5", "E6"], ["none"], SEEDS, "BF")
        yield from itertools.product(["wide", "biased"], ["badnets"], SEEDS, "BF")
        yield from itertools.product(["E6"], ["badnets"], SEEDS, ["no_budget", "no_nll"])
        return
    cells = ["E5", "E6", "E1", "E2", "E3", "E4"] if suite == "paper" else ["E5", "E6"]
    for cell in cells:
        names = ["B", "V", "N", "F"] + (["EGF"] if cell == "E5" else [])
        yield from itertools.product([cell], ATTACKS[:1] if suite == "first" else ATTACKS,
                                     SEEDS[:1] if suite == "first" else SEEDS, names)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_once(path, data):
    value = json.dumps(data, sort_keys=True, indent=2) + "\n"
    if path.exists():
        if path.read_text() != value:
            raise SystemExit(f"Configuration changed. Choose a separate --out directory: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as stream:
            stream.write(value)


def settings(runtime):
    # Read only the static flag block. Never source the legacy shell script.
    source = Path("run-fl.sh").read_text()
    match = re.search(r"^COMMON=\(\s*\n(.*?)^\)\s*$", source, re.M | re.S)
    if not match:
        raise SystemExit("run-fl.sh COMMON block not found. Expected commit 2bdbe11.")
    parts = shlex.split(match[1].replace("$RUNTIME", runtime), comments=True)
    if len(parts) % 2 or not all(x.startswith("--") for x in parts[::2]) or "$" in "".join(parts):
        raise SystemExit("Unexpected run-fl.sh COMMON syntax")
    opts = dict(zip(parts[::2], parts[1::2]))
    expected = {"--num-clients-list": "20", "--attack-start-round": "21",
                "--attack-end-round": "50", "--runtime": runtime, "--runtime-warmup-rounds": "2"}
    if any(opts.get(k) != v for k, v in expected.items()):
        raise SystemExit("Check run-fl.sh client count, runtime, warmup and attack window")
    return opts


def verify(out, opts, code, seed, rounds):
    data = opts["--dataset-name"]
    manifest = json.loads((out / "run_manifest.json").read_text())
    expected = dict(dataset=data, method=METHODS[code], seeds=[seed], rounds=rounds,
                    client_architectures=opts["--client-architectures"].split(","),
                    server_architecture=opts["--server-architecture"], runtime=opts["--runtime"],
                    aggregation_rule=opts["--aggregation-rule"], num_clients_list=[20],
                    vcaa_enabled=code in ("V", "F", "no_budget", "no_nll"),
                    niabd_enabled=code in ("N", "F", "no_budget", "no_nll"))
    for k, v in expected.items():
        if manifest.get(k) != v:
            raise ValueError(f"{out}: {k} mismatch")
    if not manifest.get("paired_model_init") or manifest["attack_config"]["attack_type"] != opts["--attack"]:
        raise ValueError(f"{out}: protocol mismatch")
    if expected["vcaa_enabled"]:
        cfg = manifest["vcaa_config"]
        for key in ("accuracy_weight", "entropy_weight", "divergence_weight",
                    "student_agreement_weight", "contribution_proxy_weight", "contribution_budget",
                    "contribution_lambda_d", "contribution_lambda_f"):
            if not math.isclose(float(cfg[key]), float(opts["--vcaa-" + key.replace("_", "-")])):
                raise ValueError(f"{out}: {key} mismatch")
        if cfg["contribution_mode"] != opts["--vcaa-contribution-mode"]:
            raise ValueError(f"{out}: wrong solver")

    def read_rows(tag):
        with (out / f"fedagg_{tag}_{data}.csv").open(encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))
    rows, summary = read_rows("experiment_results"), read_rows("run_summary")
    if (len(summary) != 1 or [int(r["round"]) for r in rows] != list(range(1, rounds + 1))
            or any(r["run_uid"] != summary[0]["run_uid"] or int(r["seed"]) != seed
                   or r["strategy"] != METHODS[code] for r in rows)):
        raise ValueError(f"{out}: run identity or round coverage mismatch")
    for row in rows:
        if not expected["vcaa_enabled"]:
            continue
        status = row["vcaa_opt_status"]
        if status in ("empty_action_set", "empty_candidate_set"):
            continue
        if (status != "converged" or not float(row["vcaa_opt_gap"]) <= 1.001e-7
                or not float(row["vcaa_opt_budget_violation"]) <= 1e-8):
            raise ValueError(f"{out}: solver failed in round {row['round']}")
    return summary[0]["run_uid"]


def run(command, out):
    print("[RUN]", out, flush=True)
    gpu = None
    with (out / "train.log").open("w") as log, (out / "gpu.csv").open("w") as sample:
        if shutil.which("nvidia-smi"):
            gpu = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu",
                                    "--format=csv,noheader,nounits", "-l", "1"],
                                   stdout=sample, stderr=subprocess.DEVNULL)
        try:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors="replace") as proc:
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                if proc.wait():
                    raise SystemExit(f"Training failed. See {out / 'train.log'}")
        finally:
            if gpu is not None:
                gpu.terminate()
                gpu.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["pilot", "first", "core", "paper", "extras"],
                        help="pilot: E6 clean 8 rounds. first: 9 runs. core: E5-E7 108 runs. "
                             "paper: E1-E7 300 runs. extras: 30 controls after core.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--out", type=Path, default=Path("results_fedkind_lite"))
    parser.add_argument("--rounds", type=int, help="Formal default 200 and minimum 200")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    pilot = args.suite == "pilot"
    rounds = args.rounds if args.rounds is not None else (8 if pilot else 200)
    if rounds < (3 if pilot else 200) or args.batch < 1:
        parser.error("Use >=3 pilot rounds, >=200 formal rounds and a positive batch size")
    dataset = args.dataset.resolve()
    root = args.out.resolve() / f"{'pilot' if pilot else 'formal'}_{rounds}r_b{args.batch}"
    os.chdir(Path(__file__).resolve().parent)
    sources = sorted([*Path(".").glob("*.py"), *Path("attacks").glob("*.py"), SOURCE, Path("run-fl.sh")])
    version = hashlib.sha256(json.dumps({str(p): digest(p) for p in sources}, sort_keys=True).encode()).hexdigest()
    runs = list(jobs(args.suite))
    print(f"{len(runs)} runs including completed ones, {rounds} rounds each. Output {root}", flush=True)
    if not args.dry_run:
        if not dataset.is_dir():
            raise SystemExit(f"Missing dataset root: {dataset}")
        subprocess.run([sys.executable, "-c", "import torch,torchvision; "
                        "assert torch.cuda.is_available(), 'CUDA required'; "
                        "print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory/2**30,'GiB')"],
                       check=True)
    for cell, attack, seed, code in runs:
        data, server, clients = CELLS[cell]
        semi = cell in ("E6", "biased")
        runtime = "process-semi-async" if semi else "sync"
        folder = root / cell / attack / f"seed_{seed}"
        out = folder / code
        opts = settings(runtime)
        opts.update({"--dataset": str(dataset), "--dataset-name": data, "--seeds": str(seed),
                     "--batch-size": str(args.batch), "--rounds": str(rounds),
                     "--run-class": "smoke" if pilot else "formal",
                     "--server-architecture": server, "--client-architectures": ",".join(clients),
                     "--attack": attack, "--attack-condition": "clean" if attack == "none" else "attacked",
                     "--method": METHODS[code], "--outdir": str(out),
                     "--aggregation-rule": "egf" if code == "EGF" else "mean-soft-probabilities"})
        if code in ("V", "F", "no_budget", "no_nll"):
            opts.update({"--vcaa-accuracy-weight": str(2 / 3), "--vcaa-entropy-weight": str(1 / 3),
                         "--vcaa-divergence-weight": "0", "--vcaa-student-agreement-weight": "0",
                         "--vcaa-contribution-mode": "opt" if code == "no_budget" else "opt-budget",
                         "--vcaa-contribution-budget": "0.25", "--vcaa-contribution-lambda-d": "0.25",
                         "--vcaa-contribution-lambda-f": "0.1",
                         "--vcaa-contribution-proxy-weight": "0" if code == "no_nll" else "1",
                         "--vcaa-contribution-max-iter": "1000", "--vcaa-contribution-tolerance": "1e-7"})
        if cell == "E6":
            # Keep architecture, data and malicious IDs fixed. Change only the slow mask.
            profile = json.loads(SOURCE.read_text())
            rng = random.Random(f"fedkind-device-{seed}")
            ids = sorted(rng.sample(range(10), 4) + rng.sample(range(10, 20), 4))
            profile.update(name="severe-balanced", slow_client_ids=ids)
            config = root / "profiles" / f"balanced_{seed}.json"
            opts["--runtime-profile"] = str(config)
            if not args.dry_run:
                save_once(config, profile)
        plan_file = f"attack_plan_{data}_seed_{seed}_clients_20_dirichlet_{attack}.json"
        trace_file = f"runtime_trace_seed_{seed}_clients_20_dirichlet.json"
        if not pilot:
            source_cell = "E5" if cell in ("E6", "wide", "biased") else cell
            base = root / source_cell / attack / f"seed_{seed}" / "B"
            if out != base:
                opts["--attack-plan"] = str(base / "attack_plans" / plan_file)
            if semi and code != "B":
                opts["--runtime-trace"] = str(folder / "B" / "runtime_traces" / trace_file)
        command = [sys.executable, "-u", "experiment_runner.py", "--paired-model-init",
                   *itertools.chain.from_iterable(opts.items())]
        if args.dry_run:
            print(shlex.join(command))
            continue
        inputs = {}
        for key in ("--attack-plan", "--runtime-trace", "--runtime-profile"):
            if key in opts:
                path = Path(opts[key])
                if not path.is_file():
                    raise SystemExit(f"Missing paired input {path}. Run core before extras.")
                inputs[key] = digest(path)
        record = {"command": command, "inputs": inputs, "sources": version}
        completed = out / "complete.json"
        if out.exists():
            if not completed.is_file():
                raise SystemExit(f"Preserved incomplete directory {out}. Move it before retrying.")
            saved = json.loads(completed.read_text())
            if saved["protocol"] != record or saved["run_uid"] != verify(out, opts, code, seed, rounds):
                raise SystemExit(f"Run mismatch at {out}. Select a fresh --out.")
            for name, sha in saved["files"].items():
                if digest(out / name) != sha:
                    raise SystemExit(f"Changed file in {out}: {name}")
            print("[SKIP]", out)
            continue
        out.mkdir(parents=True)
        save_once(out / "launcher.json", record)
        run(command, out)
        uid = verify(out, opts, code, seed, rounds)
        files = [Path("attack_plans") / plan_file, Path("run_manifest.json"),
                 Path(f"fedagg_experiment_results_{data}.csv"), Path(f"fedagg_run_summary_{data}.csv")]
        if semi:
            files.append(Path("runtime_traces") / trace_file)
        save_once(completed, {"run_uid": uid, "protocol": record,
                              "files": {str(f): digest(out / f) for f in files}})


if __name__ == "__main__":
    main()
