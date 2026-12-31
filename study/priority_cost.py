"""Report completed formal runs and estimate remaining time by observed peer groups."""
import argparse
from collections import Counter,defaultdict
import csv
from pathlib import Path
import json
import math
import os
from statistics import median
from . import design as d
from .priority import STAGES
from .runner import process

def peer(job):
    c,a,s,m=job
    data,student,_=d.CELLS[c]
    return ("semi" if c in d.SYNC else "sync",data,student,
            "clean" if a=="none" else "DBA" if a=="dba" else "standard")

def main():
    p=argparse.ArgumentParser(description="Estimate remaining wall time from verified completed formal jobs; unknown groups are kept separate.")
    p.add_argument("--stage",choices=STAGES,default="priority84")
    p.add_argument("--out",type=Path,default=Path(os.environ.get("OUT_ROOT","results_fedkind_edge")))
    p.add_argument("--dataset",type=Path,default=Path(os.environ.get("DATASET","dataset")))
    a=p.parse_args()
    root=a.out.resolve()/d.TAG/d.FORMAL_FOLDER
    selection=list(STAGES[a.stage])
    completed=[j for j in selection if (d.folder(root,j)/"complete.json").is_file()]
    receipts=process(root,a.dataset.resolve(),completed,"audit") if completed else {}
    times=defaultdict(list)
    group_completed=Counter()
    for j,r in receipts.items():
        group_completed[peer(j)]+=1
        value=r.get("elapsed_s")
        if isinstance(value,(int,float)) and math.isfinite(value) and value>0:
            times[peer(j)].append(value/3600)
    missing=Counter(peer(j) for j in selection if j not in receipts)
    total=Counter(map(peer,selection))
    out=csv.writer(__import__("sys").stdout)
    out.writerow(["runtime","dataset","student","evaluation_cost","planned","verified_completed",
                  "timed_completed","remaining","median_hours_per_measured_run","estimated_remaining_hours"])
    estimated=0.; unknown=0
    for k,n in total.items():
        vals=times[k]
        mid=median(vals) if vals else None
        rem=missing[k]
        estimate=rem*mid if mid is not None else (0. if rem==0 else None)
        if estimate is None:
            unknown+=rem
        else:
            estimated+=estimate
        out.writerow([*k,n,group_completed[k],len(vals),rem,
                      round(mid,3) if mid is not None else "",
                      round(estimate,3) if estimate is not None else ""])
    print(f"# verified={len(receipts)}/{len(selection)}, estimated_hours_for_observed_groups={estimated:.3f}, "
          f"remaining_without_matching_timing={unknown}. Estimates are descriptive; no substitute for hardware measurements.")

if __name__=="__main__":
    main()
