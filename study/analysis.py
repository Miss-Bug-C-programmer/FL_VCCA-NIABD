"""Read completed jobs only. Seed is the replicate. Percent and pp are named explicitly."""
from collections import Counter, defaultdict
import csv
import hashlib
import math
from pathlib import Path
from statistics import mean
import json
import itertools

from scripts.summarize_fedkind_lite import stats, window_mean
from .design import CELLS, SEEDS, SYNC, WINDOWS, ALIASES, inputs, folder
from .runner import read, check

def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def save(path,items):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".pending")
    with tmp.open("w",encoding="utf-8-sig",newline="") as stream:
        if items:
            fields=list(dict.fromkeys(k for r in items for k in r))
            w=csv.DictWriter(stream,fieldnames=fields)
            w.writeheader()
            w.writerows(items)
    tmp.replace(path)

def num(x):
    if x is None or x=="":
        return None
    if str(x).lower() in ("true","false"):
        return float(str(x).lower()=="true")
    f=float(x)
    return f if math.isfinite(f) else None

def yes(v):
    return num(v)==1

def avg(values):
    a=[v for v in values if v is not None]
    return mean(a) if a else None

def total(rr,k):
    v=[num(r.get(k)) for r in rr]
    return sum(v) if v and None not in v else None

def fraction(x,y):
    return x/y if y else None

def by(items,key):
    out=defaultdict(list)
    for r in items:
        out[key(r)].append(r)
    return out

def group_stats(records,keys,metrics,ci=False):
    out=[]
    for k,rr in by(records,lambda r:tuple(r[t] for t in keys)).items():
        check(sorted(r["seed"] for r in rr)==list(SEEDS),f"缺失或重复种子 {k}")
        rec=dict(zip(keys,k))
        for name in metrics:
            stats(rec,name,[r[name] for r in rr])
            if ci:
                n=rec[name+"_n"]
                m=rec[name+"_mean"]
                radius=4.30265273*rec[name+"_sd"]/math.sqrt(3) if n==3 else None
                rec[name+"_lo95"]=m-radius if n==3 else None
                rec[name+"_hi95"]=m+radius if n==3 else None
                rec[name+"_positive_seeds"]=sum(r[name]>0 for r in rr if r[name] is not None) if n else None
        out.append(rec)
    return out

def spearman(pairs):
    # Per run descriptive rank correlation, average ties, no teacher-level p value.
    if len(pairs)<2:
        return None
    def rank(x):
        groups=by(range(len(x)),lambda i:x[i])
        start=0
        out=[0]*len(x)
        for t in sorted(groups):
            for i in groups[t]:
                out[i]=start+(len(groups[t])+1)/2
            start+=len(groups[t])
        return out
    x,y=[rank(a) for a in zip(*pairs)]
    mid=(len(pairs)+1)/2
    return fraction(sum((a-mid)*(b-mid) for a,b in zip(x,y)),
                    math.sqrt(sum((a-mid)**2 for a in x)*sum((b-mid)**2 for b in y)))

def method_logs(base,j,receipt,tables,problems):
    c,a,s,m=j
    uid=receipt["run_uid"]
    data=CELLS[c][0]
    code=ALIASES.get(m,m)
    vcaa=code in ("V","F","no_budget","no_nll")
    niabd=code in ("N","F","no_budget","no_nll")
    def get(tag):
        rr=rows(base/f"fedagg_{tag}_{data}.csv")
        check(all(r["run_uid"]==uid and int(r["seed"])==s for r in rr),f"{base} {tag} 身份不一致")
        return rr
    rr=get("experiment_results")
    ad=get("teacher_admission") if vcaa else []
    de=get("teacher_defense") if niabd else []
    di=read(base/f"{uid}_training_diagnostics.json")["rounds"]
    pos={int(d["round"]):d for d in di}
    admitted=by(ad,lambda r:int(r["round"]))
    defense=by(de,lambda r:int(r["round"]))
    who=dict(cell=c,attack=a,method=m,seed=s,run_uid=uid)
    plan,trace=inputs(j)
    attack=read(base/plan)
    malicious=set(attack["malicious_client_ids"])
    trace_sha=None
    if c in SYNC:
        events=read(base/trace)["events"]
        trace_sha=hashlib.sha256(json.dumps(events,sort_keys=True).encode()).hexdigest()
    plan_ids={r["attack_plan_id"] for r in rr}
    check(len(plan_ids)==1,f"攻击计划在轮间变化 {j}")
    meta=read(base/"run_manifest.json")
    params=meta.get("parameters_by_architecture",{})
    tables["runs"].append(dict(**who,dataset=data,runtime=meta["runtime"],
        student=CELLS[c][1],student_params=params.get(CELLS[c][1]),
        client_params_total=meta["client_parameters_total_by_num_clients"]["20"],
        train_time_s=receipt.get("elapsed_s"),sum_round_time_s=total(rr,"round_time_s"),
        attack_plan_id=next(iter(plan_ids)),trace_events_sha256=trace_sha,
        malicious_ids=" ".join(map(str,sorted(malicious))),malicious_sample_fraction=attack.get("malicious_sample_fraction"),
        aux_hashed=receipt["aux_hashed"],sources=receipt["protocol"]["sources"],directory=str(base)))
    if vcaa and not ad:
        problems.append((j,"no admission records"))
    if niabd and not de:
        problems.append((j,"no NIABD records"))
    lag_rows=[]
    for r in rr:
        t=int(r["round"])
        d=pos.get(t,{})
        cc=admitted[t]
        hard=[v for v in cc if yes(v["hard_valid"])]
        action=[v for v in cc if yes(v["admitted"])]
        bad=lambda v:int(v["client_id"]) in malicious
        valid=bool(yes(r["server_update_applied"]) and r["transaction_status"]=="committed")
        applicable=a!="none" and t>=21
        if applicable and yes(r["aa_valid"]):
            denom=num(r["aa_denominator"])
            if (not denom or denom!=num(r["clean_target_denominator"]) or
                num(r["aa"]) is None or num(r["clean_target_rate"]) is None or num(r["trigger_lift"]) is None or
                abs(float(r["aa"])-float(r["aa_numerator"])/denom)>1e-6 or
                abs(float(r["trigger_lift"])-(float(r["aa"])-float(r["clean_target_rate"])))>1e-6):
                problems.append((j,t,"AA denominator or lift"))
        if vcaa:
            if len(action)!=int(float(r["admitted_teachers"])) or any(not yes(x["hard_valid"]) for x in action):
                problems.append((j,t,"admission mismatch"))
            if action and abs(sum(float(v["normalized_aggregation_weight"]) for v in action)-1)>1e-5:
                problems.append((j,t,"weights do not sum to 1"))
            for v in cc:
                lag=num(v["version_lag"])
                weight=num(v["normalized_aggregation_weight"])
                q=len(action)*weight if yes(v["admitted"]) and weight is not None else None
                reported=num(v["effective_weight_ratio_to_uniform"])
                if q is not None and reported is not None and abs(q-reported)>1e-5:
                    problems.append((j,t,"q mismatch"))
                if lag is not None and lag>(0 if m=="lag0" else 1) and yes(v["hard_valid"]):
                    problems.append((j,t,"lag hard validity"))
                lag_rows.append(dict(t=t,lag="unknown" if lag is None or lag<0 else "0" if lag==0 else "1" if lag==1 else "2+",
                    hard=int(yes(v["hard_valid"])),action=int(yes(v["admitted"])),q=q,
                    score=num(v["content_score"]),age=num(v["knowledge_age_s"]),source=num(v.get("source_round"))))
        # Publication figure inputs: every seed for the main mixed-teacher cells.
        if c in ("E5","E6") and m in ("F","V"):
            for v in cc:
                tables["admission_points"].append(dict(**who,round=t,
                    client_id=v["client_id"],packet_id=v.get("packet_id"),
                    lag=num(v["version_lag"]),knowledge_age_s=num(v["knowledge_age_s"]),
                    hard_valid=int(yes(v["hard_valid"])),admitted=int(yes(v["admitted"])),
                    content_score=num(v["content_score"]),
                    relative_q=(len(action)*float(v["normalized_aggregation_weight"])
                                if yes(v["admitted"]) else None)))
        if c=="E5" and a=="badnets" and m in ("F","N"):
            for v in defense[t]:
                tables["purification_points"].append(dict(**who,round=t,
                    client_id=v["client_id"],packet_id=v.get("packet_id"),
                    phase=v.get("phase"),purification=int(yes(v["niabd_purification_applied"])),
                    anomaly_fraction=num(v["anomaly_fraction"]),mean_suppression=num(v["mean_suppression"])))
        rec=dict(**who,round=t,ta_pct=window_mean([r],"ta"),
                 aa_pct=window_mean([r],"aa") if applicable else None,
                 trigger_lift_pp=window_mean([r],"trigger_lift") if applicable else None,
                 committed=int(valid),round_s=num(r["round_time_s"]),
                 selected=num(r.get("selected_clients")),dispatched=num(r.get("dispatched_clients")),
                 consumed=num(r.get("packets_consumed")),C=len(cc) if vcaa else None,
                 hard_F=len(hard) if vcaa else None,A=len(action) if vcaa else None,
                 hard_malicious_fraction=fraction(sum(map(bad,hard)),len(hard)),
                 action_malicious_fraction=fraction(sum(map(bad,action)),len(action)),
                 action_malicious_mass=sum(float(v["normalized_aggregation_weight"]) for v in action if bad(v)) if action else None,
                 source_active_consumed=num(r.get("consumed_attack_active_packets")) if c in SYNC else None,
                 server_steps=num(d.get("optimizer_steps")),client_steps=num(d.get("client_optimizer_steps")),
                 client_kd_steps=num(d.get("client_kd_optimizer_steps")),reverse_published=num(d.get("allow_reverse")),
                 reverse_reason=d.get("reason"),effective_ce=num(d.get("effective_clean_ce_weight")),
                 kd_weight=num(d.get("kd_weight")),effective_updates=num(d.get("effective_updates")),
                 phase=r.get("niabd_phase") if niabd else None,risk_ema=num(r.get("niabd_risk_ema")) if niabd else None,
                 purification=num(r.get("niabd_purification_applied")) if niabd else None,
                 memory_updated=num(r.get("niabd_trusted_memory_updated")) if niabd else None,
                 mean_suppression=num(r.get("niabd_mean_suppression")) if niabd else None)
        for k in ("vcaa_opt_status","vcaa_opt_budget_active","vcaa_opt_budget_relaxed","vcaa_opt_gap",
                  "vcaa_opt_stale_mass","vcaa_opt_weighted_lag","vcaa_opt_proxy_nll","vcaa_opt_prior_proxy_nll"):
            rec[k]=r.get(k) if vcaa else None
        tables["rounds"].append(rec)
    local=tables["rounds"][-len(rr):]
    for lo,hi in WINDOWS:
        w=f"{lo}-{hi}"
        win=rr[lo-1:hi]
        subset=local[lo-1:hi]
        applies=a!="none" and lo>=21
        x=dict(**who,window=w,ta_pct=window_mean(win,"ta"),aa_pct=window_mean(win,"aa") if applies else None,
               trigger_lift_pp=window_mean(win,"trigger_lift") if applies else None,
               clean_target_pct=window_mean(win,"clean_target_rate") if applies else None,
               updates=total(subset,"committed"),mean_round_s=avg(v["round_s"] for v in subset),
               client_upload_bytes=total(win,"client_upload_bytes"),server_broadcast_bytes=total(win,"server_broadcast_bytes"),
               wire_bytes=total(win,"client_wire_bytes"),server_steps=total(subset,"server_steps"),
               client_steps=total(subset,"client_steps"),client_kd_steps=total(subset,"client_kd_steps"))
        tables["windows"].append(x)
        if x["ta_pct"] is None or (applies and None in (x["aa_pct"],x["trigger_lift_pp"],x["clean_target_pct"])):
            problems.append((j,w,"missing metrics"))
        used=[v for v in subset if v["committed"]]
        opt=[v for v in used if v["vcaa_opt_status"]=="converged"]
        budget=opt if m!="no_budget" else []
        fixed=[v for v in budget if num(v["vcaa_opt_budget_relaxed"])==0]
        acted=[v for v in used if yes(v["purification"])]
        lags=[v for v in lag_rows if lo<=v["t"]<=hi]
        pairs=[(v["score"],v["q"]) for v in lags if v["score"] is not None and v["q"] is not None]
        valid_def=[v for k in range(lo,hi+1) for v in defense[k] if yes(v["niabd_purification_applied"])]
        dv=[(num(v["anomaly_fraction"]),num(v["mean_suppression"])) for v in valid_def]
        dv=[v for v in dv if None not in v]
        def col(items,k):
            return avg(num(v.get(k)) for v in items)
        tables["mechanism"].append(dict(**who,window=w,committed=len(used),
            selected=col(subset,"selected"),dispatched=col(subset,"dispatched"),consumed=col(subset,"consumed"),
            candidates=col(subset,"C"),hard_valid=col(subset,"hard_F"),admitted=col(subset,"A"),
            hard_majority_at_risk=sum(v["hard_malicious_fraction"]>=0.5 for v in subset if v["hard_malicious_fraction"] is not None) if vcaa else None,
            action_malicious_mass=col(used,"action_malicious_mass"),active_source_consumed=total(subset,"source_active_consumed"),
            reverse_published=total(subset,"reverse_published"),reverse_performed_rounds=sum((v["client_kd_steps"] or 0)>0 for v in subset) if total(subset,"client_kd_steps") is not None else None,
            mean_effective_ce=col(used,"effective_ce"),optimized=len(opt),fixed_budget_n=len(fixed),
            relaxed_rate=col(budget,"vcaa_opt_budget_relaxed"),active_rate_fixed=col(fixed,"vcaa_opt_budget_active"),
            mean_stale_mass=col(opt,"vcaa_opt_stale_mass"),proxy_nll=col(opt,"vcaa_opt_proxy_nll"),
            prior_nll=col(opt,"vcaa_opt_prior_proxy_nll"),spearman_content_q=spearman(pairs),n_content_q=len(pairs),
            purified_updates=len(acted) if niabd else None,mean_suppression=col(acted,"mean_suppression"),
            memory_updated=total(used,"memory_updated"),spearman_anomaly_suppression=spearman(dv),n_anomaly_suppression=len(dv)))
        if vcaa:
            for lag in ("0","1","2+","unknown"):
                obs=[v for v in lags if v["lag"]==lag]
                C=len(obs)
                H=sum(v["hard"] for v in obs)
                A=sum(v["action"] for v in obs)
                age=sorted(v["age"] for v in obs if v["age"] is not None)
                tables["lag"].append(dict(**who,window=w,lag=lag,C=C,hard_F=H,A=A,
                    hard_rate=fraction(H,C),content_rate=fraction(A,H),utilization=fraction(A,C),
                    mean_q_admitted=col(obs,"q"),age_n=len(age),age_p50=age[math.ceil(0.5*len(age))-1] if age else None,
                    age_p95=age[math.ceil(0.95*len(age))-1] if age else None))

def contrasts(tables):
    # Coefficients operate on each seed first. Favorable orientation is positive.
    raw=tables["windows"]
    lookup={(r["cell"],r["attack"],r["method"],r["seed"],r["window"]):r for r in raw}
    def add(kind,name,attack,coefs):
        for s,(lo,hi) in itertools.product(SEEDS,WINDOWS):
            w=f"{lo}-{hi}"
            parts=[(lookup.get((c,attack,m,s,w)),weight) for c,m,weight in coefs]
            if any(r is None for r,_ in parts):
                continue
            pair=dict(kind=kind,comparison=name,attack=attack,window=w,seed=s,
                      uids=" ".join(r["run_uid"] for r,_ in parts))
            for k,orientation in [("ta_pct",1),("aa_pct",-1),("trigger_lift_pp",-1)]:
                pair["gain_"+k.split("_")[0]+"_pp"]=(
                    orientation*sum(r[k]*weight for r,weight in parts)
                    if all(r[k] is not None for r,_ in parts) else None)
            tables["contrasts_seed"].append(pair)
    groups=by(raw,lambda r:(r["cell"],r["attack"]))
    for (c,a),rr in groups.items():
        methods=sorted(set(r["method"] for r in rr))
        for m in methods:
            if m!="F":
                add("method",f"{c} F-{m}",a,[(c,"F",1),(c,m,-1)])
        for x,y in (("V","B"),("N","B"),("fixed_ce","V"),("EGF","B")):
            if x in methods and y in methods:
                add("component",f"{c} {x}-{y}",a,[(c,x,1),(c,y,-1)])
        if {"B","V","N","F"}<=set(methods):
            add("interaction",f"{c} F-V-N+B",a,[(c,"F",1),(c,"V",-1),(c,"N",-1),(c,"B",1)])
        if c in SYNC:
            for m in methods:
                add("runtime",f"{c}-{SYNC[c]} {m}",a,[(c,m,1),(SYNC[c],m,-1)])
            add("runtime_gain",f"{c}-{SYNC[c]} (F-B)",a,
                [(c,"F",1),(c,"B",-1),(SYNC[c],"F",-1),(SYNC[c],"B",1)])
    for group,x,y in (("composition","E5","E1"),("composition","E6","E1A"),
                      ("composition","M5","E3"),("composition","M6","E3A"),
                      ("width","wide","E5"),("alpha","alpha01","E5")):
        for m in ("B","F"):
            add(group,f"{x}-{y} {m}","badnets",[(x,m,1),(y,m,-1)])
        add(group+"_gain",f"{x}-{y} (F-B)","badnets",[(x,"F",1),(x,"B",-1),(y,"F",-1),(y,"B",1)])
    # Fixed R student: difference of defense gains across dataset tasks.
    for x,y in (("E3","E1"),("E3A","E1A"),("M5","E5"),("M6","E6")):
        add("dataset_gain",f"{x}-{y} (F-B)","badnets",
            [(x,"F",1),(x,"B",-1),(y,"F",-1),(y,"B",1)])
    for name,cells in (("CIFAR-10",("E5","E6","E1","E1A")),
                       ("MNIST",("M5","M6","E3","E3A"))):
        # (mixed async - mixed sync) - (single async - single sync)
        # on the defense gain within each dataset.
        cf=[(c,m,k*q) for c,k in zip(cells,(-1,1,1,-1))
            for m,q in (("F",1),("B",-1))]
        add("runtime_x_composition_gain",name,"badnets",cf)
    fields=["gain_ta_pp","gain_aa_pp","gain_trigger_pp"]
    tables["contrasts"]=group_stats(tables["contrasts_seed"],["kind","comparison","attack","window"],fields,True)
    # A balanced macro-average never mixes partial coverage with a complete matrix.
    for cohort,cells,attacks in (
        ("sync5_BadNets",["E1","E2","E3","E4","E5"],["badnets"]),
        ("mixed_CIFAR_four",["E5","E6"],["badnets","dba","blend","dynamic"]),
        ("fixed_R_2x2x2",["E1","E1A","E5","E6","E3","E3A","M5","M6"],["badnets"]),
        ("chapter_sync20",["E1","E2","E3","E4","E5"],["badnets","dba","blend","dynamic"])):
        want=set(itertools.product([c+" F-B" for c in cells],attacks))
        src=[r for r in tables["contrasts_seed"] if r["window"]=="21-125" and r["kind"]=="method"
             and (r["comparison"],r["attack"]) in want]
        if len(src)!=len(want)*len(SEEDS):
            continue
        res=dict(cohort=cohort,cells=len(want))
        for k in fields:
            vals=[[r[k] for r in src if r["seed"]==s] for s in SEEDS]
            stats(res,k,[mean(v) if None not in v else None for v in vals])
        units=[r for r in tables["contrasts"] if r["window"]=="21-125" and r["kind"]=="method"
             and (r["comparison"],r["attack"]) in want and r["gain_ta_pp_n"]==3 and r["gain_aa_pp_n"]==3]
        res.update(complete_cells=len(units),better_ta=sum(v["gain_ta_pp_mean"]>0 for v in units),
            better_aa=sum(v["gain_aa_pp_mean"]>0 for v in units),
            both=sum(v["gain_ta_pp_mean"]>0 and v["gain_aa_pp_mean"]>0 for v in units))
        tables["macro"].append(res)

def summarize(root: Path,stage: str,receipts: dict) -> None:
    dest=root/"reports"/stage
    dest.mkdir(parents=True,exist_ok=True)
    flag=dest/"VALIDATED.json"
    flag.unlink(missing_ok=True)
    tables=defaultdict(list)
    problems=[]
    for j,r in receipts.items():
        method_logs(folder(root,j),j,r,tables,problems)
    for k,group in by(tables["runs"],lambda x:(x["dataset"],x["seed"],x["attack"],x["cell"]=="alpha01")).items():
        if len({v["attack_plan_id"] for v in group})!=1:
            problems.append((k,"different attack plans"))
        if len({v["trace_events_sha256"] for v in group if v["trace_events_sha256"]})>1:
            problems.append((k,"external events differ"))
    metrics=("ta_pct","aa_pct","trigger_lift_pp","clean_target_pct","updates","mean_round_s",
             "client_upload_bytes","server_broadcast_bytes","wire_bytes","server_steps","client_steps","client_kd_steps")
    tables["summary"]=group_stats(tables["windows"],["cell","attack","method","window"],metrics)
    tables["curves"]=group_stats(tables["rounds"],["cell","attack","method","round"],["ta_pct","aa_pct","trigger_lift_pp"])
    tables["lag_summary"]=group_stats(tables["lag"],["cell","attack","method","window","lag"],
        ["C","hard_F","A","hard_rate","content_rate","utilization","mean_q_admitted","age_p50","age_p95"])
    tables["mechanism_summary"]=group_stats(tables["mechanism"],["cell","attack","method","window"],
        [k for k in tables["mechanism"][0] if k not in ("cell","attack","seed","method","run_uid","window")])
    contrasts(tables)
    uid_map=by(tables["runs"],lambda r:(r["cell"],r["attack"],r["method"]))
    for r in tables["summary"]:
        if r["window"]!="21-125" or r["attack"]=="none":
            continue
        c,a,m=r["cell"],r["attack"],r["method"]
        uids=" ".join(v["run_uid"] for v in sorted(uid_map[c,a,m],key=lambda x:x["seed"]))
        rec=dict(**r,run_uids=uids)
        if c in ("E1","E2","E3","E4","E5") and m in ("B","V","N","F"):
            tables["table2_observed"].append(rec)
        if c=="E5" and m in ("B","EGF","F") and ("E5",a,"EGF") in uid_map:
            tables["table3_egf"].append(rec)
    for name,items in tables.items():
        if items:
            save(dest/(name+".csv"),items)
    (dest/"issues.json").write_text(json.dumps(problems,ensure_ascii=False,indent=2),encoding="utf-8")
    if problems:
        raise SystemExit(f"{len(problems)} 个数据质量问题，见 {dest}/issues.json。表格仅供诊断。")
    flag.write_text(json.dumps({"stage":stage,"runs":len(receipts),"windows":WINDOWS,
        "training_sources":dict(Counter(r["protocol"]["sources"] for r in receipts.values())),
        "seeds":SEEDS,"legacy_aux_missing_hash":sum(not x["aux_hashed"] for x in receipts.values()),
        "tables":{k:len(v) for k,v in tables.items()}},indent=2)+"\n")
    print(dest)
