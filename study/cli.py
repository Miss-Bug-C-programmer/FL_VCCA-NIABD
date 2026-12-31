"""Command line for the single-GPU protocol."""
import argparse
from collections import Counter, defaultdict
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import sys
from .design import (BLOCK, CELLS, LABEL, LEVELS, PAPER, SEEDS, SYNC, TAG, CLIENT_BATCH, SERVER_BATCH, SERVER_EVAL_BATCH, PROXY, FORMAL_FOLDER, PILOT_FOLDER,
                     command, dependencies, jobs, options, profile)
from .runner import process, check, PIN, signature

STAGES = list(LEVELS)+list(dict.fromkeys(BLOCK.values()))+["pilot","pilot-sync"]

def write_stdout(rows: list) -> None:
    w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

def key(job: tuple) -> str:
    return "/".join(map(str,job))

def manifest(selected: list, root: Path, dataset: Path, pilot: bool) -> list:
    report=[]
    for j in selected:
        c,a,s,m=j
        o=options(j,root,dataset,pilot)
        block=("pilot" if c in SYNC else "pilot-sync") if pilot else BLOCK[j]
        run=f"bash run_study.sh --stage {block}"
        if not pilot:
            run+=f" --cell {c} --attack {a} --seeds {s} --method {m} --with-deps"
        report.append(dict(id=key(j),block=block,chapter_grid=int(j in PAPER and not pilot),
           dataset=o["--dataset-name"],cell=c,runtime=o["--runtime"],server=o["--server-architecture"],
           clients=" + ".join(f"{v} x {k}" for k,v in Counter(CELLS[c][2]).items()),
           attack=a,seed=s,method=m,runner_method=o["--method"],aggregation=o["--aggregation-rule"],
           rounds=o["--rounds"],server_epochs=3,client_epochs=1,
           client_batch=CLIENT_BATCH,client_proxy_batch=CLIENT_BATCH,
           server_batch=SERVER_BATCH,server_eval_batch=SERVER_EVAL_BATCH,shared_proxy=PROXY,
           server_steps_if_full=3*math.ceil(PROXY/SERVER_BATCH),dirichlet_alpha=o["--dirichlet-alpha"],
           planned_attack_rounds=0 if a=="none" else 105,attack_source="" if a=="none" else "21..125",
           paired_inputs="" if pilot else " ".join(key(d) for d in dependencies(j)),command=run))
    return report

def clients(selected: list, dataset: Path) -> None:
    from data_utils import _load_dataset_pair, _extract_targets, _split_indices, _build_partition
    import numpy as np
    import torch,torchvision
    def fingerprint(ids):
        return hashlib.sha256(json.dumps([int(x) for x in ids]).encode()).hexdigest()
    selected_by_plan=defaultdict(set)
    for c,a,s,m in selected:
        data,_,arch=CELLS[c]
        selected_by_plan[data,s,tuple(arch),0.1 if c=="alpha01" else 0.5].add(c)
    report=[]
    current=None
    for (data,s,arch,alpha),cells in sorted(selected_by_plan.items()):
        if current!=data:
            train,test=_load_dataset_pair(str(dataset),data)
            labels=_extract_targets(train)
            current=data
            check(len(labels)==(50000 if data=="cifar10" else 60000) and len(test)==10000,
                  f"{data} 样本数异常")
        private,proxy,val=_split_indices(len(labels),s,0.1,0.1,500,None)
        parts=_build_partition(train,private,20,"dirichlet",s,2,0.5,alpha)
        hist=Counter(int(labels[i]) for i in proxy)
        check(len(proxy)==500 and len(arch)==20 and len(parts)==20 and
              sorted(i for p in parts for i in p)==sorted(private) and
              len(set(private+proxy+val))==len(labels),"划分检查失败")
        device_profile=profile(s) if any(c in SYNC for c in cells) else None
        for i,idx in enumerate(parts):
            n=len(idx)
            slow=i in device_profile["slow_client_ids"] if device_profile else None
            slow_tag="slow" if slow else "normal"
            check(n>0,f"空客户端 {data} {s} {alpha} {i}")
            report.append(dict(cells="+".join(sorted(cells)),dataset=data,seed=s,alpha=alpha,
               client_id=i,teacher=arch[i],private_n=n,private_classes=len({labels[x] for x in idx}),
               client_batch=CLIENT_BATCH,batches=math.ceil(n/CLIENT_BATCH),last_batch=(n-1)%CLIENT_BATCH+1,previous_batch64_steps=math.ceil(n/64),
               shared_proxy_n=PROXY,client_proxy_batches=math.ceil(PROXY/CLIENT_BATCH),
               server_batch=SERVER_BATCH,server_eval_batch=SERVER_EVAL_BATCH,
               server_proxy_batches=math.ceil(PROXY/SERVER_BATCH),server_steps_if_full=3*math.ceil(PROXY/SERVER_BATCH),
               reverse_batches_max=min(math.ceil(PROXY/CLIENT_BATCH),math.ceil(n/CLIENT_BATCH)),
               reverse_samples_max=min(PROXY,math.ceil(n/CLIENT_BATCH)*CLIENT_BATCH),
               proxy_class_counts=" ".join(str(hist[k]) for k in range(10)),
               slow_if_async=int(slow) if slow is not None else None,
               edge_tier_if_async=slow_tag if device_profile else None,
               injected_compute_factor_if_async=device_profile[f"{slow_tag}_compute_slowdown_factor"] if device_profile else None,
               injected_upload_s_if_async=device_profile[f"{slow_tag}_upload_delay_s"] if device_profile else None,
               client_indices_sha256=fingerprint(idx),proxy_indices_sha256=fingerprint(proxy),
               validation_indices_sha256=fingerprint(val),train_labels_sha256=fingerprint(labels),
               numpy=np.__version__,torch=torch.__version__,torchvision=torchvision.__version__))
    write_stdout(report)

def main() -> None:
    p=argparse.ArgumentParser(prog="bash run_study.sh",description="FedKIND 单卡正式实验，每次 200 轮、Server 3、Client 1、攻击源轮次 21–125。路径相对解压根目录。")
    p.add_argument("--stage",choices=STAGES,required=True,help="compact 93 | factor 108 | paper 150 | rigorous 168 | chapter 300 | all 372")
    p.add_argument("--dataset",type=Path,default=Path(os.environ.get("DATASET","dataset")))
    p.add_argument("--out",type=Path,default=Path(os.environ.get("OUT_ROOT","results_fedkind_edge")))
    p.add_argument("--gpu",default=os.environ.get("GPU","0"))
    p.add_argument("--cell",choices=list(CELLS))
    p.add_argument("--attack",choices=["none","badnets","dynamic","dba","blend"])
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS)
    p.add_argument("--method",choices=sorted(set(LABEL)|set(LABEL.values())))
    p.add_argument("--with-deps",action="store_true",help="单项任务自动纳入需要的 B")
    action=p.add_mutually_exclusive_group()
    action.add_argument("--list",action="store_true",help="输出任务及逐项执行命令 CSV")
    action.add_argument("--dry-run",action="store_true",help="展开真实 runner 参数，不写结果目录")
    action.add_argument("--client-plan",action="store_true",help="用本地真实数据生成客户端分配表")
    action.add_argument("--audit",action="store_true",help="仅校验已运行结果")
    action.add_argument("--summary",action="store_true",help="严格汇总完整阶段，不启动训练")
    args=p.parse_args()
    if not re.fullmatch("[0-9]+",args.gpu):
        p.error("--gpu 只支持一张卡的非负整数编号")
    os.environ["CUDA_VISIBLE_DEVICES"]=args.gpu
    pilot=args.stage in ("pilot","pilot-sync")
    if args.seeds and len(set(args.seeds))!=len(args.seeds):
        p.error("重复的 seed")
    if (pilot or args.summary) and any((args.seeds,args.attack,args.cell,args.method,args.with_deps)):
        p.error("pilot 与 --summary 不可筛选或追加依赖")
    if args.summary and args.stage not in LEVELS:
        p.error("完整汇总仅支持 "+", ".join(LEVELS))
    check(signature()==PIN,"源码摘要不匹配。请在原样解压目录运行。")
    chosen=[j for j in jobs(args.stage) if (not args.cell or j[0]==args.cell) and
            (not args.attack or j[1]==args.attack) and (not args.seeds or j[2] in args.seeds) and
            (not args.method or args.method in (j[3],LABEL[j[3]]))]
    if not chosen:
        p.error("本阶段没有匹配任务。请先用 --list 查看。")
    if args.with_deps:
        chosen=list(dict.fromkeys(x for j in chosen for x in dependencies(j)+[j]))
    dataset=args.dataset.resolve()
    root=args.out.resolve()/TAG/(PILOT_FOLDER if pilot else FORMAL_FOLDER)
    if args.list:
        return write_stdout(manifest(chosen,root,dataset,pilot))
    if args.dry_run:
        for j in chosen:
            print(shlex.join(command(options(j,root,dataset,pilot))))
        return
    if args.client_plan:
        return clients(chosen,dataset)
    mode="summary" if args.summary else "audit" if args.audit else "train"
    if mode=="train":
        root.mkdir(parents=True,exist_ok=True)
    check(root.is_dir(),f"找不到结果目录 {root}")
    print(f"{mode} | {args.stage} | {len(chosen)} jobs | {root}",flush=True)
    with (root/".study.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("同一结果目录已有任务在运行")
        receipts=process(root,dataset,chosen,mode,pilot)
        if args.summary:
            from .analysis import summarize
            summarize(root,args.stage,receipts)
        print(f"校验通过 {len(receipts)} 项，旧收据未覆盖全部诊断文件 {sum(not r['aux_hashed'] for r in receipts.values())} 项。")
if __name__=="__main__":
    main()
