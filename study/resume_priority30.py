"""Verify the original Edge priority30 runs and restart the interrupted tail."""
import argparse
from contextlib import nullcontext
import fcntl
import os
from pathlib import Path
import shlex
import sys
import tempfile

from .design import FORMAL_FOLDER, TAG, folder, options, signature
from .priority import STAGES
from .runner import (PIN, ORIGINAL_EDGE, check, process, protocol, read,
                     validate_launcher)

TASKS = STAGES["priority30"]
FAILED = ("E6", "badnets", 20, "no_nll")
LAST = ("E6", "badnets", 20, "lag0")
DEFAULT_OUT = (Path(__file__).resolve().parents[2] / "FedKIND_Edge_Study"
               / "results_fedkind_edge_30")


def original_dataset(root: Path) -> Path:
    # The path is data. Never execute a command obtained from an old receipt.
    record = folder(root, TASKS[0]) / "launcher.json"
    check(record.is_file(), f"找不到首项的启动记录 {record}。请用 --out 指向原结果根目录。")
    cmd = read(record).get("command")
    check(isinstance(cmd, list) and cmd.count("--dataset") == 1
          and cmd.index("--dataset") + 1 < len(cmd), f"无法读取数据集路径 {record}")
    check(cmd[0] == sys.executable,
          f"原 Python 路径为 {cmd[0]}，当前为 {sys.executable}。请切回原训练环境后重试。")
    dataset = Path(cmd[cmd.index("--dataset") + 1])
    check(dataset.is_absolute(), f"原数据集路径必须是绝对路径 {dataset}")
    return dataset


def check_failed_job(job: tuple, out: Path, expected: dict) -> None:
    marker = out / "complete.json"
    check(job == FAILED and out.is_dir() and not out.is_symlink()
          and not marker.exists() and not marker.is_symlink(),
          f"仅能归档本次中断的 seed_20/no_nll，已保留 {out}")
    stored = validate_launcher(out, expected)
    check(stored["sources"] == ORIGINAL_EDGE, f"中断任务不是原包的运行记录，已保留 {out}")
    log = out / "train.log"
    check(log.is_file(), f"缺少中断日志，已保留 {out}")
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 65536))
        tail = stream.read().decode("utf-8", errors="replace")
    traceback = tail.rsplit("Traceback (most recent call last):", 1)[-1]
    check("niabd.py" in traceback and "_student_anchored_candidates" in traceback
          and "IndexError: index 1 is out of bounds for dimension 0 with size 1" in traceback,
          f"末次异常与 NIABD 单教师越界不符，已保留 {out}")


def archive_failed_job(job: tuple, out: Path, expected: dict) -> None:
    # Called under the study lock, after GPU, profile and paired input checks.
    check_failed_job(job, out, expected)
    archive = Path(tempfile.mkdtemp(prefix="interrupted_", dir=out.parent)) / out.name
    out.rename(archive)
    print("[ARCHIVE]", archive, flush=True)


def resume(root: Path, run: bool) -> None:
    check(signature() == PIN, "修订版训练源码摘要不符，请在独立解压的 R1 目录运行。")
    check(TASKS[-2:] == (FAILED, LAST), "priority30 清单顺序已改变。")
    dataset = original_dataset(root)
    print("原结果目录", root)
    print("原数据集路径", dataset)
    print("后续阶段可在当前终端设置以下两个环境变量")
    print("export OUT_ROOT=" + shlex.quote(str(root.parent.parent)))
    print("export DATASET=" + shlex.quote(str(dataset)))
    done, pending = [], []
    for job in TASKS:
        out = folder(root, job)
        check(out.resolve() == out, f"任务目录含符号链接，已停止 {out}")
        if (out / "complete.json").is_file():
            done.append(job)
        else:
            check(job in (FAILED, LAST),
                  f"前 28 项中缺少完成记录 {out}，请确认原目录。没有启动训练。")
            pending.append(job)

    verified = process(root, dataset, done, "audit")
    for job in pending:
        out = folder(root, job)
        if out.exists():
            check_failed_job(job, out, protocol(options(job, root, dataset), PIN))
            print("[待归档]", out)
        print("[待运行]", "/".join(map(str, job)))
    print(f"已校验 {len(verified)}/30，待运行 {len(pending)} 项。", flush=True)
    if not pending:
        print("priority30 已全部完成。")
        return
    check(dataset.is_dir(), f"找不到原数据集目录 {dataset}，请先挂载原数据集。")
    if not run:
        print("预检通过。未归档、未训练。加 --run 执行。")
        return
    # Re-read paired baselines before use. Train only the explicitly listed tail.
    verified.update(process(root, dataset, pending, "train", before_retry=archive_failed_job))
    check(len({r["run_uid"] for r in verified.values()}) == len(TASKS), "任务 UID 重复")
    print("priority30 已通过 30 项校验。")


def main() -> None:
    p = argparse.ArgumentParser(description="核验并补跑原版 priority30 的最后两项。默认只检查。")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="原 results_fedkind_edge_30 目录")
    p.add_argument("--gpu", default=os.environ.get("GPU", "0"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="只检查，不写训练结果")
    mode.add_argument("--run", action="store_true", help="检查通过后归档指定失败目录并运行剩余任务")
    args = p.parse_args()
    check(args.gpu.isascii() and args.gpu.isdecimal(), "请指定单个非负 GPU 编号。")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    root = args.out.resolve() / TAG / FORMAL_FOLDER
    check(root.is_dir() and root.resolve() == root,
          f"找不到原实验目录或目录已重定向 {root}。用 --out 指向 results_fedkind_edge_30。")
    lock = root / ".study.lock"
    handle = lock.open("a") if args.run else (lock.open("rb") if lock.exists() else nullcontext())
    with handle as stream:
        if stream is not None:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("原结果目录已有任务运行，请勿并发补跑。")
        resume(root, args.run)


if __name__ == "__main__":
    main()
