"""Standard-library-only matrix tests against this snapshot's real argparse declarations."""
import argparse
import ast
import itertools
import os
from pathlib import Path
import runpy
import shlex
import subprocess
import sys
from .design import (BLOCK, LEVELS, PAPER, SEEDS, SYNC, TAG, FORMAL_FOLDER, PILOT_FOLDER, command, dependencies, jobs, options)
from .priority import STAGES
from .runner import PIN, signature

def runner_parser():
    source=ast.parse(Path("experiment_runner.py").read_text())
    body=next(n.body for n in source.body if getattr(n,"name",None)=="main")
    end=next(i for i,b in enumerate(body) if "parser.parse_args()" in ast.unparse(b))
    modes=next(ast.literal_eval(n.value) for n in ast.parse(Path("vcaa_contribution.py").read_text()).body
               if isinstance(n,ast.Assign) and getattr(n.targets[0],"id",None)=="OPT_MODES")
    scope=dict(default_main_device=lambda:"cpu",OPT_MODES=modes,argparse=argparse,os=os)
    resolve=next(n for n in source.body if getattr(n,"name",None)=="_resolve_attack_rounds")
    exec(compile(ast.Module(body=body[:end]+[resolve],type_ignores=[]),"runner-arguments","exec"),scope)
    return scope["parser"],scope["_resolve_attack_rounds"]

def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    assert PIN==signature()
    parser,resolve=runner_parser()
    attack_cfg=runpy.run_path("attacks/config.py")["AttackConfig"]
    dataset=Path("dataset").resolve()
    root=(Path("results_fedkind_edge")/TAG).resolve()
    for level,n in LEVELS.items():
        seen=set()
        for j in jobs(level):
            assert j not in seen and set(dependencies(j))<=seen,(j,level)
            seen.add(j)
        assert len(seen)==n
        print(level,n,"chapter jobs",len(seen & PAPER))
    assert set(jobs("chapter"))==PAPER and set(jobs("core"))<=set(jobs("factor"))
    for c,m,s in itertools.product(["E1","E1A","E5","E6","E3","E3A","M5","M6"],"BF",SEEDS):
        assert (c,"badnets",s,m) in jobs("compact")
    outputs=set()
    allcmd={}
    for stage in ("all","pilot","pilot-sync"):
        pilot=stage in ("pilot","pilot-sync")
        dest=root/(PILOT_FOLDER if pilot else FORMAL_FOLDER)
        for j in jobs(stage):
            o=options(j,dest,dataset,pilot)
            cmd=command(o)
            x=parser.parse_args(cmd[3:])
            assert x.outdir not in outputs
            outputs.add(x.outdir)
            assert x.paired_model_init and (x.epochs,x.server_distill_epochs,x.batch_size,x.proxy_dataset_size)==(1,3,64,500)
            assert (x.client_batch_size,x.server_batch_size,x.server_eval_batch_size)==(32,64,128)
            assert len(x.client_architectures.split(","))==20 and x.training_policy=="balanced"
            assert x.rounds==(8 if pilot else 200)
            assert (x.runtime=="process-semi-async")== (j[0] in SYNC)
            if x.aggregation_rule=="egf":
                assert x.method=="baseline" and x.runtime=="sync"
            if "vcaa" in x.method:
                assert x.vcaa_student_agreement_weight==0 and x.vcaa_contribution_mode==("opt" if j[3]=="no_budget" else "opt-budget")
                assert (x.vcaa_accuracy_weight,x.vcaa_entropy_weight,x.vcaa_divergence_weight)==(
                    (0.5,0.25,0.25) if j[3]=="triple" else (2/3,1/3,0))
            lo,hi=resolve(attack_type=x.attack,rounds=x.rounds,requested_start_round=x.attack_start_round,requested_end_round=x.attack_end_round)
            atk=attack_cfg(attack_type=x.attack,attack_start_round=lo,attack_end_round=hi,poison_interval=x.poison_interval)
            assert [r for r in range(1,x.rounds+1) if atk.active(r)]==([] if x.attack=="none" else list(range(21,126)))
            if not pilot:
                allcmd[j]=shlex.join(cmd)
    expected=subprocess.check_output([sys.executable,"run_fedkind_lite.py","paper","--dry-run"],text=True).splitlines()[1:]
    def normal(line):
        return tuple(shlex.split(line))
    fixed={normal(line.replace("--server-distill-epochs 5","--server-distill-epochs 3")
               .replace("--attack-end-round 50","--attack-end-round 125")
               .replace("/results_fedkind_lite/formal_200r_b64/",f"/results_fedkind_edge/{TAG}/{FORMAL_FOLDER}/"))
           for line in expected}
    def strip_roles(line):
        parts=shlex.split(line)
        for flag in ("--client-batch-size","--server-batch-size","--server-eval-batch-size"):
            i=parts.index(flag);del parts[i:i+2]
        return tuple(parts)
    assert {strip_roles(allcmd[j]) for j in PAPER}==fixed
    for stage,items in STAGES.items():
        seen=set()
        for j in items:
            assert j in allcmd and j not in seen and set(dependencies(j))<=seen
            seen.add(j)
        print(stage,len(seen))
    print("PASS",len(outputs),"unique outputs, role-batch parser + schedules, 300 upstream jobs aligned after explicit role overrides")
if __name__=="__main__":
    main()
