"""Publication plot drafts from a validated report. No training, no result selection."""
import argparse
from pathlib import Path
import csv
import json
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STYLE={"B":"#676767","V":"#2675b6","N":"#d68b2b","F":"#11836f","EGF":"#8056a3"}
def load(folder,name):
    p=folder/f"{name}.csv"
    if not p.exists():
        return []
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
def val(r,k):
    try:
        return float(r[k]) if r[k] else float("nan")
    except (KeyError,ValueError):
        return float("nan")
def save(fig,p):
    fig.tight_layout()
    fig.savefig(p,dpi=220,bbox_inches="tight")
    plt.close(fig)
def shade(ax):
    ax.axvspan(20.5,125.5,color="#eb8b5c",alpha=.12,lw=0)
    ax.set_xlim(1,200)
    ax.set_xlabel("Coordination round")
def main():
    p=argparse.ArgumentParser()
    p.add_argument("report",type=Path,help="reports/<stage> folder with VALIDATED.json")
    a=p.parse_args()
    assert (a.report/"VALIDATED.json").is_file(),"Run --summary and resolve quality issues first"
    dest=a.report/"figures"
    dest.mkdir(exist_ok=True)
    cur=load(a.report,"curves")
    fig,axes=plt.subplots(2,3,figsize=(12,6),sharex=True)
    for col,cell in enumerate(("E1","E3","E5")):
        for row,metric in enumerate(("ta_pct","aa_pct")):
            ax=axes[row,col]
            for m in ("B","V","N","F"):
                rr=sorted([r for r in cur if r["cell"]==cell and r["attack"]=="badnets" and r["method"]==m],
                          key=lambda r:int(r["round"]))
                if rr:
                    x=np.array([int(r["round"]) for r in rr])
                    y=np.array([val(r,metric+"_mean") for r in rr])
                    sd=np.array([val(r,metric+"_sd") for r in rr])
                    ax.plot(x,y,color=STYLE[m],label=m,lw=1.2)
                    ax.fill_between(x,y-sd,y+sd,color=STYLE[m],alpha=.10,linewidth=0)
            ax.set_title(cell)
            ax.set_ylabel("TA (%)" if row==0 else "AA (%)")
            shade(ax)
            if ax.lines: ax.legend(frameon=False,fontsize=8)
    save(fig,dest/"lifecycle.pdf")

    ad=load(a.report,"admission_points")
    d=load(a.report,"purification_points")
    rr=load(a.report,"rounds")
    mainad=[v for v in ad if v["cell"]=="E5" and v["attack"]=="badnets"
            and v["method"]=="F" and 21<=int(v["round"])<=125 and v["admitted"]=="1"]
    r=[v for v in rr if v["cell"]=="E5" and v["attack"]=="badnets" and v["method"]=="F"]
    if mainad and r:
        fig,axes=plt.subplots(2,2,figsize=(10,7))
        for seed,color in zip(("2","10","20"),("#2675b6","#d68b2b","#11836f")):
            r0=sorted([v for v in r if v["seed"]==seed],key=lambda v:int(v["round"]))
            axes[0,0].plot([int(v["round"]) for v in r0],[val(v,"A") for v in r0],label=seed,color=color)
            a0=[v for v in mainad if v["seed"]==seed]
            axes[0,1].scatter([val(v,"content_score") for v in a0],
                              [val(v,"relative_q") for v in a0],alpha=.24,s=6,color=color,label=seed)
            d0=[v for v in d if v["method"]=="F" and v["seed"]==seed and v["purification"]=="1"
                and 21<=int(v["round"])<=125]
            axes[1,0].scatter([val(v,"anomaly_fraction") for v in d0],
                              [val(v,"mean_suppression") for v in d0],alpha=.24,s=6,color=color)
            axes[1,1].plot([int(v["round"]) for v in r0],[val(v,"risk_ema") for v in r0],color=color,label=seed)
        axes[0,0].set_ylabel("Admitted teachers")
        axes[0,0].legend(title="Seed",frameon=False)
        shade(axes[0,0]);shade(axes[1,1])
        axes[0,1].set(xlabel="Two-term content score",ylabel="Relative contribution q")
        axes[0,1].axhline(1,c="gray",ls="--",lw=.7)
        axes[1,0].set(xlabel="Anomaly fraction",ylabel="Mean suppression")
        axes[1,1].set_ylabel("Risk EMA")
        save(fig,dest/"mechanism.pdf")

    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for a0 in ("badnets","dba","blend","dynamic"):
        for cell,ls in (("E5","--"),("E6","-")):
            for seed in ("2","10","20"):
                ages=sorted(val(v,"knowledge_age_s") for v in ad if v["attack"]==a0 and
                    v["cell"]==cell and v["method"]=="F" and v["seed"]==seed and 21<=int(v["round"])<=125
                    and np.isfinite(val(v,"knowledge_age_s")))
                if ages:
                    axes[0].step(ages,np.arange(1,len(ages)+1)/len(ages),ls=ls,alpha=.2,
                                 color=STYLE["F"] if cell=="E6" else STYLE["B"])
    axes[0].set(xlabel="Knowledge age (s)",ylabel="Empirical cumulative fraction",title="Per-seed, per-scenario (E5 dashed; E6 solid)")
    cc=[r for r in load(a.report,"contrasts") if r["kind"]=="runtime" and r["window"]=="21-125"
        and r["comparison"] in ("E6-E5 F","E6-E5 B")]
    for i,r in enumerate(cc):
        axes[1].errorbar(val(r,"gain_ta_pp_mean"),val(r,"gain_aa_pp_mean"),
            xerr=val(r,"gain_ta_pp_sd"),yerr=val(r,"gain_aa_pp_sd"),
            fmt="o",color=STYLE[r["comparison"][-1]],alpha=.9)
        axes[1].annotate(r["attack"]+" "+r["comparison"][-1],
                         (val(r,"gain_ta_pp_mean"),val(r,"gain_aa_pp_mean")),fontsize=7)
    axes[1].axhline(0,c="gray",lw=.7);axes[1].axvline(0,c="gray",lw=.7)
    axes[1].set(xlabel="TA semi-async − sync (pp)",ylabel="AA sync − semi-async (pp)",title="Paired mean ± SD")
    save(fig,dest/"runtime.pdf")
    print(dest)
if __name__=="__main__":
    main()
