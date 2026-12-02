"""Strict matched-seed collection, independent of upstream result selection."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from .run_matrix import digest,file_sha,read_rounds

def load_json(p): return json.loads(Path(p).read_text())
def yes(x): return str(x).lower() in {'true','1','1.0'}
def finite(x):
    try: return float(x) if math.isfinite(float(x)) else np.nan
    except (TypeError,ValueError): return np.nan

def jsonl(p): return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
def save(out,name,rows): pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
def stats(x):
    a=pd.to_numeric(pd.Series(x,dtype='object'),errors='coerce').dropna().to_numpy(float);n=len(a);m=float(a.mean()) if n else np.nan;s=float(a.std(ddof=1)) if n>1 else np.nan
    try:
        from scipy.stats import t
        ci=float(t.ppf(.975,n-1)*s/math.sqrt(n)) if n>1 else np.nan
    except ImportError: ci=np.nan
    return dict(n=n,mean=m,sd=s,ci95_low=m-ci,ci95_high=m+ci)

def find_malicious(plan):
    if 'malicious_client_ids' not in plan: raise ValueError('No malicious_client_ids in attack plan; no identity metrics')
    return {int(x) for x in plan['malicious_client_ids']}

def phase(r,p): return 'pre' if r<p['attack_start_round'] else 'attack' if r<=p['attack_end_round'] else 'post'
def center(z): return z-z.mean(axis=-1,keepdims=True)
def snapshots(path,meta,mal,p):
    rows=[];teachers=[]
    for f in sorted((path/'paper_snapshots').glob('round_*.npz')):
        r=int(f.stem.split('_')[-1]); z=np.load(f,allow_pickle=False);ids=z['ref_ids'];x=center(z['ref_logits']); benign=np.array([int(i) not in mal for i in ids]);
        if not benign.any(): continue
        oracle=np.median(x[benign],axis=0); labels=z['labels'].reshape(-1); raw=center(z['action_raw']); purified=center(z['action_purified']); action=z['action_ids'];new_ids=z['purified_ids'];
        if len(set(map(int,new_ids)))!=len(new_ids) or set(map(int,action))!=set(map(int,new_ids)): raise ValueError(f'Identity mismatch in {f}')
        pur={int(i):v for i,v in zip(new_ids,purified)}
        rec=dict(**meta,round=r,phase=phase(r,p),ref_count=len(ids),benign_count=int(benign.sum()),strict_benign_majority=bool(benign.mean()>.5))
        for name in ['memory_before','memory_after']:
            m=z[name];rec[name+'_rmse_to_benign_median']=float(np.sqrt(np.mean((center(m)-oracle)**2))) if m.shape==oracle.shape else np.nan
        rows.append(rec)
        for i,a in zip(action,raw):
            b=pur[int(i)];teachers.append(dict(**meta,round=r,phase=phase(r,p),client_id=int(i),is_malicious=int(i) in mal,raw_rmse=float(np.sqrt(np.mean((a-oracle)**2))),purified_rmse=float(np.sqrt(np.mean((b-oracle)**2))),raw_proxy_ta=float(np.mean(a.argmax(-1)==labels)),purified_proxy_ta=float(np.mean(b.argmax(-1)==labels))))
    return rows,teachers

def collect(plan_path,allow_incomplete=False):
    plan=load_json(plan_path);root=Path(plan_path).resolve().parent;p=plan['identity']['protocol'];dataset=p['dataset_name'];out=root/'paper_reports'/plan['plan_id'];out.mkdir(parents=True,exist_ok=True)
    seedrows=[];audit=[];admission=[];defense=[];teacher=[];reference=[];oracle=[];timing=[];lag=[];majority=[];ce_rows=[]
    for j in plan['jobs']:
        path=root/j['id'];meta={k:j[k] for k in ['id','suite','attack','variant','runtime','seed','malicious_fraction','alpha','condition','fixed_ce']}
        try:
            marker=load_json(path/'paper_complete.json');job=load_json(path/'paper_job.json');
            if job['job']!=j or job['identity']!=plan['identity'] or marker['fingerprint']!=job['fingerprint']: raise ValueError('Job identity mismatch')
            cf=path/f'fedagg_experiment_results_{dataset}.csv';
            if marker['csv_sha256']!=file_sha(cf): raise ValueError('Round CSV modified')
            rounds=read_rounds(path,p);plans=list((path/'attack_plans').glob('attack_plan_*.json'))
            if len(plans)!=1: raise ValueError('Expected one attack plan')
            attackplan=load_json(plans[0]);psha=digest(attackplan)
            if marker['attack_plan_sha256']!=psha: raise ValueError('Attack plan modified')
            malicious=find_malicious(attackplan)
        except Exception as e:
            audit.append(dict(**meta,status='invalid_or_missing',detail=str(e)));continue
        ce=[finite(x.get('effective_clean_ce_weight')) for x in jsonl(path/'paper_effective_ce.jsonl')]
        if j['fixed_ce'] and (not ce or not all(math.isfinite(v) and abs(v-float(p['fixed_ce_weight']))<=1e-7 for v in ce)):
            audit.append(dict(**meta,status='invalid_or_missing',detail='Effective Clean CE mismatch'));continue
        ce_rows.append(dict(**meta,updates=len(ce),mean=float(np.mean(ce)) if ce else np.nan,min=min(ce) if ce else np.nan,max=max(ce) if ce else np.nan))
        audit.append(dict(**meta,status='complete',detail='',attack_plan_sha256=psha)); df=pd.DataFrame(rounds); df['round']=df['round'].astype(float).astype(int);df['phase']=df['round'].map(lambda r:phase(r,p));
        for ph in ['pre','attack','post','all']:
            d=df if ph=='all' else df[df.phase==ph];row=dict(**meta,phase=ph,attack_plan_sha256=psha,partition_counts_sha256=digest(attackplan.get('client_sample_counts',[])),rounds=len(d))
            for col,valid in [('ta','ta_valid'),('aa','aa_valid'),('clean_target_rate','clean_target_valid'),('trigger_lift',None)]:
                if col in d:
                    vals=pd.to_numeric(d[col],errors='coerce');
                    if valid in d: vals=vals.where(d[valid].map(yes))
                    if col=='trigger_lift' and {'aa_valid','clean_target_valid'}<=set(d): vals=vals.where(d.aa_valid.map(yes)&d.clean_target_valid.map(yes))
                    row[col+'_pct']=vals.mean()*100;row[col+'_valid_rounds']=int(vals.notna().sum())
            seedrows.append(row)
        def read_table(name):
            f=path/f'fedagg_{name}_{dataset}.csv';return pd.read_csv(f) if f.exists() and f.stat().st_size else pd.DataFrame()
        for name,target in [('teacher_admission',admission),('teacher_defense',defense)]:
            d=read_table(name)
            if not d.empty and {'round','client_id'}<=set(d.columns):
                for rec in d.to_dict('records'):
                    if name=='teacher_defense': rec['risk_state']=rec.get('phase','')
                    rec.update(meta);rec['is_malicious']=int(rec['client_id']) in malicious;rec['phase']=phase(int(rec['round']),p);target.append(rec)
                if name=='teacher_admission':
                    for r,g in d.groupby('round'):
                        hard=g[g['hard_valid'].map(yes)] if 'hard_valid' in g else g.iloc[:0];n=len(hard); bad=sum(int(i) in malicious for i in hard.client_id)
                        majority.append(dict(**meta,round=r,phase=phase(int(r),p),hard_valid_count=n,malicious_count=bad,malicious_fraction_actual=bad/n if n else np.nan,strict_benign_majority=(bad<n/2) if n else np.nan))
                    if 'version_lag' in d:
                        for (ph,l),g in d.assign(phase=d['round'].map(lambda r:phase(int(r),p))).groupby(['phase','version_lag']):
                            h=g.hard_valid.map(yes) if 'hard_valid' in g else pd.Series(False,index=g.index);v=g.admitted.map(yes) if 'admitted' in g else pd.Series(False,index=g.index)
                            q=pd.to_numeric(g.get('effective_weight_ratio_to_uniform',pd.Series(np.nan,index=g.index)),errors='coerce');lag.append(dict(**meta,phase=ph,version_lag=l,candidates=len(g),hard_valid=int(h.sum()),admitted=int(v.sum()),utilization=float(v.mean()),conditional_admission=float((v&h).sum()/h.sum()) if h.sum() else np.nan,relative_contribution_admitted=q[v].mean()))
        for t in jsonl(path/'paper_teacher_test.jsonl'):
            t.update(meta);t['phase']=phase(int(t['round']),p);t['is_malicious']=int(t['client_id']) in malicious;teacher.append(t)
        r,t=snapshots(path,meta,malicious,p);reference.extend(r);oracle.extend(t)
        if j['timing']:
            tr=dict(**meta);d=df.sort_values('round');
            for c in ['round_time_s','admission_time_s','defense_time_s','wall_clock_time_s','client_upload_bytes','server_broadcast_bytes']:
                if c in d:
                    vals=pd.to_numeric(d[c],errors='coerce');tr[c+'_mean']=vals.mean();tr[c+'_sum']=vals.sum(min_count=1)
            if 'wall_clock_time_s' in d:
                times=pd.to_numeric(d['wall_clock_time_s'],errors='coerce');ta=pd.to_numeric(d.ta,errors='coerce')*100;hits=d[ta.ge(p['time_to_ta_pct'])];tr['time_to_target_ta_s']=times.loc[hits.index[0]] if len(hits) else np.nan;tr['target_reached']=bool(len(hits));tr['target_ta_pct']=p['time_to_ta_pct'];tr['final_wall_clock_s']=times.iloc[-1]
            a=jsonl(path/'paper_aggregation_timing.jsonl');tr['aggregation_s_mean']=np.mean([x['seconds'] for x in a]) if a else np.nan
            if (path/'paper_process_peak.json').exists(): tr.update(load_json(path/'paper_process_peak.json'))
            timing.append(tr)
    save(out,'paper_audit',audit);save(out,'paper_seed_metrics',seedrows)
    for n,r in [('teacher_admission',admission),('teacher_defense',defense),('teacher_test',teacher),('reference_deviation',reference),('selective_purification',oracle),('timing',timing),('lag_stats',lag),('reference_majority',majority),('effective_ce',ce_rows)]: save(out,'paper_'+n,r)
    # Aggregate per-run means, not individual rounds. Report actual n and sample SD.
    df=pd.DataFrame(seedrows);summ=[];pairs=[]
    keys=['suite','runtime','attack','malicious_fraction','alpha','phase']
    if not df.empty:
        for key,g in df.groupby(keys+['variant'],dropna=False):
            for metric in ['ta_pct','aa_pct','clean_target_rate_pct','trigger_lift_pct']:
                if metric in g: summ.append(dict(zip(keys+['variant'],key),metric=metric,**stats(g[metric])))
        for key,g in df.groupby(keys,dropna=False):
            vs=sorted(g.variant.unique())
            for focal in vs:
                for comp in vs:
                    if focal==comp: continue
                    if not (focal.startswith('full') or focal=='vcaa-full' or focal=='vcaa-fixed'): continue
                    x=g[g.variant==focal].merge(g[g.variant==comp],on='seed',suffixes=('_f','_c'),validate='one_to_one');matched=x[x.attack_plan_sha256_f==x.attack_plan_sha256_c]
                    for metric in ['ta_pct','aa_pct','trigger_lift_pct']:
                        if metric+'_f' not in x: continue
                        diff=(matched[metric+'_f']-matched[metric+'_c'])*(1 if metric=='ta_pct' else -1)
                        pairs.append(dict(zip(keys,key),focal=focal,comparator=comp,metric=metric,matched_seeds=','.join(map(str,matched.seed)),unmatched_plan_count=len(x)-len(matched),**stats(diff)))
    save(out,'paper_group_summary',summ);save(out,'paper_paired_deltas',pairs)
    propagation=[]
    if not df.empty:
        for key,g in df[df.suite=='p0_propagation'].groupby(keys,dropna=False):
            for v in ['baseline','full']:
                x=g[g.variant==v].merge(g[g.variant=='no-poison-'+v],on='seed',suffixes=('_a','_c'),validate='one_to_one')
                x=x[x.partition_counts_sha256_a==x.partition_counts_sha256_c]
                for metric in ['ta_pct','aa_pct','trigger_lift_pct']:
                    if metric+'_a' in x: propagation.append(dict(zip(keys,key),variant=v,metric=metric,contrast='attacked minus no-poison; same seed and partition counts, deliberately different attack plan',**stats(x[metric+'_a']-x[metric+'_c'])))
    save(out,'paper_propagation_contrasts',propagation)
    for name,rows,columns in [('teacher_admission',admission,['admitted','hard_valid','normalized_aggregation_weight','effective_weight_ratio_to_uniform','proxy_accuracy']),('teacher_defense',defense,['mean_suppression','anomaly_fraction','memory_eligible']),('teacher_test',teacher,['ta','aa','trigger_lift']),('selective_purification',oracle,['raw_rmse','purified_rmse','raw_proxy_ta','purified_proxy_ta'])]:
        d=pd.DataFrame(rows);grouped=[]
        if not d.empty:
            gkeys=keys+['variant','seed','is_malicious'];
            for k,g in d.groupby(gkeys,dropna=False):
                for c in columns:
                    if c in g:
                        vals=g[c].map(lambda x:float(yes(x)) if str(x).lower() in {'true','false'} else finite(x));grouped.append(dict(zip(gkeys,k),metric=c,value=vals.mean(),observations=int(vals.notna().sum())))
        save(out,'paper_'+name+'_seed_groups',grouped)
    n=sum(x['status']=='complete' for x in audit);print(f'Complete: {n}/{len(audit)}; reports: {out}')
    if n!=len(audit) and not allow_incomplete: raise SystemExit('Incomplete/invalid plan: inspect paper_audit.csv. Do not treat partial summaries as formal results.')

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--plan',required=True);a.add_argument('--allow-incomplete',action='store_true');args=a.parse_args();collect(args.plan,args.allow_incomplete)
if __name__=='__main__':main()
