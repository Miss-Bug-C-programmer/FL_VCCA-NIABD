"""Run one job at a time. Validate both inherited and newly written receipts."""
import json
from pathlib import Path
import subprocess
import sys
import time

import run_fedkind_lite as lite
from .design import ALIASES, CELLS, SYNC, command, dependencies, folder, inputs, options, profile, signature

# Only R1 is executable here. The original Edge release can identify completed
# runs: the only change to the training source fixes a path that used to abort.
PIN = "af2ad3d546042204a2921a09b2a909c89379eb4b25c64994d1d90faa98983fd9"
ORIGINAL_EDGE = "12bab2ebad413b2de2a44ad3a3e20eb6c48a68871b829dba971d3b342a81bdd5"

def read(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))

def check(condition: bool, msg: str) -> None:
    if not condition:
        raise SystemExit(msg)

def protocol(o: dict, version: str) -> dict:
    refs = {}
    for key in ("--attack-plan","--runtime-trace","--runtime-profile"):
        if key in o:
            path = Path(o[key])
            check(path.is_file(),f"缺配对输入 {path}。先执行对应 B，或使用 --with-deps。")
            refs[key] = lite.digest(path)
    return dict(command=command(o),inputs=refs,sources=version)


def validate_launcher(out: Path, expected: dict) -> dict:
    """Match a stored command to one of the two released Edge builds."""
    path = out / "launcher.json"
    check(path.is_file(), f"缺少启动记录 {path}")
    stored = read(path)
    check(stored == expected or stored == dict(expected, sources=ORIGINAL_EDGE),
          f"启动记录不符 {path}。请核对 Python、绝对路径、训练版本和配对输入。")
    return stored

def artifacts(j: tuple, uid: str) -> tuple:
    c,a,s,m = j
    data = CELLS[c][0]
    plan,trace = inputs(j)
    main = [plan, Path("run_manifest.json"), Path(f"fedagg_experiment_results_{data}.csv"),
            Path(f"fedagg_run_summary_{data}.csv")]
    if c in SYNC:
        main.append(trace)
    aux = [Path(f"fedagg_{tag}_{data}.csv") for tag in
           ("teacher_admission","teacher_defense","runtime_events","backdoor_defense")]
    aux.append(Path(f"{uid}_training_diagnostics.json"))
    if m=="EGF":
        aux.append(Path("egf_rounds.json"))
    return main,aux

def verify_result(j: tuple, out: Path, o: dict) -> str:
    c,a,s,m = j
    uid = lite.verify(out,o,ALIASES.get(m,m),s,int(o["--rounds"]))
    meta = read(out/"run_manifest.json")
    expected_batches = {"client_batch_size":int(o["--client-batch-size"]),
                        "client_proxy_batch_size":int(o["--client-batch-size"]),
                        "server_batch_size":int(o["--server-batch-size"]),
                        "server_eval_batch_size":int(o["--server-eval-batch-size"]),
                        "proxy_dataset_size":int(o["--proxy-dataset-size"]),
                        "local_epochs":int(o["--epochs"])}
    check(all(meta.get(k)==v for k,v in expected_batches.items()), f"角色批次或代理/epoch配置不符 {out}")
    atk = meta["attack_config"]
    lo,hi = (1,int(o["--rounds"])) if a=="none" else (21,125)
    policy = meta["training_policy"]
    check(meta["run_class"]==o["--run-class"] and policy["server_epochs"]==3 and
          policy["client_kd_max_weight"]==float(o["--client-kd-weight"]) and
          (atk["attack_start_round"],atk["attack_end_round"],atk["poison_interval"])==(lo,hi,1),
          f"训练记录与协议不符 {out}")
    if meta["vcaa_enabled"]:
        check(meta["vcaa_config"]["max_version_lag"]==int(o["--vcaa-max-version-lag"]),f"lag mismatch {out}")
    plan,trace = inputs(j)
    actual = read(out/plan)
    check(actual["seed"]==s and actual["num_clients"]==20 and actual["config"]==atk and
          actual.get("dataset_name","cifar10")==CELLS[c][0],f"attack plan mismatch {out}")
    if a!="none":
        check(len(set(actual["malicious_client_ids"]))==8,f"恶意客户端数量不符 {out}")
    if "--attack-plan" in o:
        check(actual==read(Path(o["--attack-plan"])),f"attack replay mismatch {out}")
    if c in SYNC:
        tr = read(out/trace)
        check(tr["seed"]==s and len(tr["events"])==20*int(o["--rounds"]),f"trace mismatch {out}")
        if "--runtime-trace" in o:
            src = read(Path(o["--runtime-trace"]))
            check(tr["events"]==src["events"],f"runtime replay mismatch {out}")
    return uid

def process(root: Path, dataset: Path, selected: list, mode: str, pilot: bool=False,
            *, before_retry=None) -> dict:
    version = signature()
    check(version==PIN,"根目录源码摘要与随包版本不符。请使用解压后的完整目录，不要混入其他根目录 .py。")
    training = mode=="train"
    if training:
        check(dataset.is_dir(),f"找不到数据根目录 {dataset}")
        subprocess.run([sys.executable,"-c","import torch,torchvision; "
            "assert torch.cuda.is_available(), 'CUDA required'; "
            "print(torch.__version__,torchvision.__version__,torch.cuda.get_device_name(0),"
            "torch.cuda.get_device_properties(0).total_memory/2**30,'GiB')"],check=True)
    verified = {}
    def visit(j, launch):
        if j in verified:
            return verified[j]
        if not pilot:
            for dep in dependencies(j):
                visit(dep,False)
        c,a,s,m = j
        out = folder(root,j)
        o = options(j,root,dataset,pilot)
        if c in SYNC:
            p = Path(o["--runtime-profile"])
            if launch:
                lite.save_once(p,profile(s))
            check(p.is_file() and read(p)==profile(s),f"缺少或改变了运行配置 {p}")
        record = protocol(o,version)
        marker = out/"complete.json"
        if launch and before_retry is not None and out.exists() and not marker.exists():
            before_retry(j, out, record)
        if not out.exists() and launch:
            out.mkdir(parents=True)
            lite.save_once(out/"launcher.json",record)
            t = time.monotonic()
            lite.run(record["command"],out)
            elapsed = time.monotonic()-t
            uid = verify_result(j,out,o)
            main,aux = artifacts(j,uid)
            receipt = dict(protocol=record,run_uid=uid,elapsed_s=elapsed,
                           files={str(p):lite.digest(out/p) for p in main+aux})
            lite.save_once(marker,receipt)
        else:
            check(marker.is_file(),f"缺少完成记录 {out}。缺少依赖可加 --with-deps，未完成目录请先移出并保留。")
            receipt = read(marker)
            stored = validate_launcher(out, record)
            check(receipt["protocol"] == stored, f"完成收据与启动记录不一致 {out}")
            uid = verify_result(j,out,o)
            check(receipt["run_uid"]==uid,f"UID mismatch {out}")
            main,aux = artifacts(j,uid)
            check(all(str(p) in receipt["files"] for p in main),f"不完整的校验记录 {out}")
            for p in main+aux:
                check((out/p).is_file(),f"缺少文件 {out/p}")
                if str(p) in receipt["files"]:
                    check(lite.digest(out/p)==receipt["files"][str(p)],f"文件改变 {out/p}")
            if stored["sources"] == ORIGINAL_EDGE:
                print("[VERIFIED original Edge]",out,file=sys.stderr)
            if launch:
                print("[SKIP]",out)
        receipt["aux_hashed"] = all(str(p) in receipt["files"] for p in aux)
        verified[j] = receipt
        return receipt
    result = {j:visit(j,training) for j in selected}
    check(len(set(r["run_uid"] for r in result.values()))==len(result),"多个不同任务使用了相同 run_uid")
    return result
