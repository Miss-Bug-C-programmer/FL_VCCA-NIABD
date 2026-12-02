"""Read old round CSVs without modifying, selecting or combining historical runs."""
import argparse,json
from pathlib import Path
import pandas as pd
from .collect import yes
from .run_matrix import file_sha

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--indir',required=True);p.add_argument('--out',required=True);p.add_argument('--attack-start',type=int);p.add_argument('--attack-end',type=int);a=p.parse_args();rows=[]
    for f in sorted(Path(a.indir).rglob('fedagg_experiment_results_*.csv')):
        if 'paper_reports' in f.parts:continue
        try:
            d=pd.read_csv(f);m=f.parent/'run_manifest.json';manifest=json.loads(m.read_text()) if m.exists() else {};cfg=manifest.get('attack_config',{});start=a.attack_start if a.attack_start is not None else cfg.get('attack_start_round');end=a.attack_end if a.attack_end is not None else cfg.get('attack_end_round');
            for uid,g in d.groupby('run_uid',dropna=False):
                rec=dict(file=str(f),run_uid=uid,sha256=file_sha(f),manifest_sha256=manifest.get('manifest_sha256'),status='inventory_only',rounds=len(g),attack_start=start,attack_end=end)
                for k in ['dataset','seed','strategy','runtime','aggregation_rule','attack_type','attack_condition','attack_plan_id','dirichlet_alpha','malicious_fraction','poison_ratio','architecture_assignment_hash','vcaa_algorithm_version','niabd_algorithm_version','run_class']:
                    if k in g: rec[k]=g[k].iloc[0] if g[k].nunique(dropna=False)==1 else 'MIXED'
                if start is not None and end is not None:
                    w=g[g['round'].between(int(start),int(end))];rec['window_rounds']=len(w);rec['expected_window_rounds']=int(end)-int(start)+1
                    for c in ['ta','aa']:
                        if c in w and c+'_valid' in w:
                            v=pd.to_numeric(w[c],errors='coerce').where(w[c+'_valid'].map(yes));rec[c+'_pct']=v.mean()*100;rec[c+'_valid_rounds']=int(v.notna().sum())
                rows.append(rec)
        except Exception as e: rows.append(dict(file=str(f),status='unreadable',detail=str(e)))
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(out,index=False);print('Historical inventory only:',out)
if __name__=='__main__':main()
