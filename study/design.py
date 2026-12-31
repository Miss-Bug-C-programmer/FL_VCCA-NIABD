"""Predeclared study design. The pinned lite architecture and launcher are used with the role-specific protocol."""
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys

import run_fedkind_lite as lite

SEEDS = (2, 10, 20)
ROUNDS, START, END, PROXY = 200, 21, 125, 500
CLIENT_BATCH, SERVER_BATCH, SERVER_EVAL_BATCH = 32, 64, 128
FORMAL_FOLDER, PILOT_FOLDER = "formal_200r_c32_s64_e128", "pilot_8r_c32_s64_e128"
WINDOWS = ((1, 20), (21, 125), (126, 200), (126, 155), (181, 200))
TAG = "edge_c32_s64_e128_server3_attack21-125_proxy500"
CELLS = {k: lite.CELLS[k] for k in ("E1", "E2", "E3", "E4", "E5", "E6", "wide")}
# R student is held fixed in the 2 x 2 x 2 BadNets block.
CELLS.update(E1A=CELLS["E1"], E3A=CELLS["E3"],
             M5=("mnist", lite.R, lite.MIX), M6=("mnist", lite.R, lite.MIX),
             alpha01=CELLS["E5"])
SYNC = {"E6": "E5", "E1A": "E1", "E3A": "E3", "M6": "M5"}
ALIASES = {"triple": "F", "lag0": "F", "fixed_ce": "F", "zero_kd": "F",
           "median": "B", "trim": "B"}
RULES = {"EGF": "egf", "median": "median-probabilities", "trim": "trimmed-mean-probabilities"}
LABEL = dict(B="baseline", V="vcaa", N="niabd", F="vcaa-niabd", EGF="egf",
             no_budget="no_budget", no_nll="no_nll", **{k: k for k in ALIASES})
# Each row denotes a seed-matched block. All levels are fixed before seeing data.
BLOCKS = {
    "main": [("E5","badnets","B V N F EGF"), ("E6","badnets","B V N F")],
    "dynamic": [("E5","dynamic","B F EGF"), ("E6","dynamic","B F")],
    "clean": [(c,"none","B F") for c in ("E5","E6")],
    "ablate": [("E6","badnets","no_budget no_nll")],
    "families": [(c,"badnets","B F") for c in ("E1","E2","E3","E4")],
    "cross": [(c,"badnets","B F") for c in ("E1A","E3A","M5","M6")],
    "attacks": [(c,a,"B F EGF" if c=="E5" else "B F")
                for a in ("dba","blend") for c in ("E5","E6")],
    "curves": [(c,"badnets","V N") for c in ("E1","E3")],
    "controls": [("E5","badnets","triple fixed_ce zero_kd median trim"), ("E6","badnets","lag0")],
    "stress": [(c,"badnets","B F") for c in ("wide","alpha01")],
}
LEVELS = {"core":60, "compact":93, "factor":108, "paper":150,
          "rigorous":168, "chapter":300, "all":372}
PILOT = ("E6", "none", 2, "F")
PILOT_SYNC = ("E5", "none", 2, "F")
PAPER = set(lite.jobs("paper"))
BLOCK = {}
for block, rows in BLOCKS.items():
    for seed in SEEDS:
        for cell, attack, labels in rows:
            for m in labels.split():
                job = (cell, attack, seed, m)
                if job in BLOCK:
                    raise ValueError(job)
                BLOCK[job] = block
for job in lite.jobs("paper"):
    BLOCK.setdefault(job, "fill")
CORE = ("main", "dynamic", "clean", "ablate")
FACTOR = CORE + ("families", "cross")
SUBSETS = {
    "core": CORE, "compact": tuple(b for b in FACTOR if b!="dynamic"), "factor": FACTOR,
    "paper": FACTOR + ("attacks", "curves"),
    "rigorous": FACTOR + ("attacks", "curves", "controls"),
}

def jobs(stage: str) -> list:
    if stage=="pilot":
        return [PILOT]
    if stage=="pilot-sync":
        return [PILOT_SYNC]
    if stage=="chapter":
        return [j for j in BLOCK if j in PAPER]
    if stage=="all":
        return list(BLOCK)
    return [j for j,b in BLOCK.items() if b in SUBSETS.get(stage,(stage,))]

def dependencies(j: tuple) -> list:
    c,a,s,m = j
    base = "E5" if c=="wide" else SYNC.get(c,c)
    deps = [(base,a,s,"B")]
    if c in SYNC:
        deps.append((c,a,s,"B"))
    return [other for other in deps if other!=j]

def folder(root: Path, j: tuple) -> Path:
    c,a,s,m = j
    return root / c / a / f"seed_{s}" / m

def inputs(j: tuple) -> tuple:
    c,a,s,m = j
    data = CELLS[c][0]
    return (Path("attack_plans") / f"attack_plan_{data}_seed_{s}_clients_20_dirichlet_{a}.json",
            Path("runtime_traces") / f"runtime_trace_seed_{s}_clients_20_dirichlet.json")

def profile(seed: int) -> dict:
    p = json.loads(lite.SOURCE.read_text())
    rng = random.Random(f"fedkind-device-{seed}")
    p.update(name="severe-balanced", slow_client_ids=sorted(
        rng.sample(range(10),4)+rng.sample(range(10,20),4)))
    return p

def signature() -> str:
    src = sorted([*Path(".").glob("*.py"), *Path("attacks").glob("*.py"), lite.SOURCE, Path("run-fl.sh")])
    return hashlib.sha256(json.dumps({str(p):lite.digest(p) for p in src},sort_keys=True).encode()).hexdigest()

def options(j: tuple, root: Path, dataset: Path, pilot: bool=False) -> dict:
    c,a,s,m = j
    data,server,clients = CELLS[c]
    code = ALIASES.get(m,m)
    o = lite.settings("process-semi-async" if c in SYNC else "sync")
    o.update({"--server-distill-epochs":"3","--proxy-dataset-size":"500","--epochs":"1",
              "--attack-start-round":"1" if pilot else "21","--attack-end-round":"8" if pilot else "125",
              "--dataset":str(dataset),"--dataset-name":data,"--seeds":str(s),
              "--batch-size":"64", "--client-batch-size":str(CLIENT_BATCH),
              "--server-batch-size":str(SERVER_BATCH), "--server-eval-batch-size":str(SERVER_EVAL_BATCH),
              "--rounds":"8" if pilot else "200",
              "--run-class":"smoke" if pilot else "formal","--server-architecture":server,
              "--client-architectures":",".join(clients),"--attack":a,
              "--attack-condition":"clean" if a=="none" else "attacked",
              "--method":lite.METHODS[code],"--outdir":str(folder(root,j)),
              "--aggregation-rule":RULES.get(m,"mean-soft-probabilities")})
    if code in ("V","F","no_budget","no_nll"):
        o.update({"--vcaa-accuracy-weight":str(2/3),"--vcaa-entropy-weight":str(1/3),
                  "--vcaa-divergence-weight":"0","--vcaa-student-agreement-weight":"0",
                  "--vcaa-contribution-mode":"opt" if m=="no_budget" else "opt-budget",
                  "--vcaa-contribution-budget":"0.25","--vcaa-contribution-lambda-d":"0.25",
                  "--vcaa-contribution-lambda-f":"0.1",
                  "--vcaa-contribution-proxy-weight":"0" if m=="no_nll" else "1",
                  "--vcaa-contribution-max-iter":"1000","--vcaa-contribution-tolerance":"1e-7"})
    if m=="triple":
        o.update({"--vcaa-accuracy-weight":"0.5","--vcaa-entropy-weight":"0.25","--vcaa-divergence-weight":"0.25"})
    elif m=="lag0":
        o["--vcaa-max-version-lag"]="0"
    elif m=="fixed_ce":
        for phase in ("normal","suspicious","recovery"):
            o["--niabd-clean-ce-weight-"+phase]="0.05"
    elif m=="zero_kd":
        o["--client-kd-weight"]="0"
    elif m=="trim":
        o["--aggregation-trim-fraction"]="0.1"
    if c=="alpha01":
        o["--dirichlet-alpha"]="0.1"
    if c in SYNC:
        o["--runtime-profile"]=str(root/"profiles"/f"balanced_{s}.json")

        launcher = folder(root, j) / "launcher.json"
        key = "--runtime-shutdown-timeout-s"

        if not launcher.exists() or key in json.loads(launcher.read_text())["command"]:
            o[key] = "300"
    if not pilot:
        plan,trace = inputs(j)
        for dep in dependencies(j):
            if dep[0] in SYNC:
                o["--runtime-trace"]=str(folder(root,dep)/trace)
            else:
                o["--attack-plan"]=str(folder(root,dep)/plan)
    return o

def command(o: dict) -> list:
    return [sys.executable, "-u", "experiment_runner.py", "--paired-model-init",
            *itertools.chain.from_iterable(o.items())]
