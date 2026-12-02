"""Matched P0/P1 experiment runner. Dry run by default; never overwrites results."""
from __future__ import annotations
import argparse, collections, hashlib, json, os, re, shlex, shutil, subprocess, sys
from pathlib import Path

SUITES={'p0':['p0_propagation','p0_niabd','p0_vcaa'],'p1':['p1_external','p1_robustness','p1_efficiency'],'all':['p0','p1']}
LEAVES={'p0_propagation','p0_niabd','p0_vcaa','p1_external','p1_robustness','p1_efficiency','p1_tgd'}

def digest(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def file_sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def expand(names):
    out=[]
    for n in names:
        if n in SUITES: out.extend(expand(SUITES[n]))
        elif n in LEAVES: out.append(n)
        else: raise ValueError(f'Unknown suite {n}')
    return list(dict.fromkeys(out))

def matrix(p,suites):
    jobs=[]
    def add(suite,attack,variant,method='baseline',runtime='sync',*,fixed=False,condition='attacked',vcaa='full',niabd='full',rule='mean-soft-probabilities',frac=None,alpha=None,teacher=False,capture=False,timing=False):
        for seed in p['seeds']:
            j=dict(suite=suite,attack=attack,variant=variant,method=method,runtime=runtime,fixed_ce=fixed,condition=condition,vcaa=vcaa,niabd=niabd,rule=rule,malicious_fraction=p['malicious_fraction'] if frac is None else frac,alpha=p['dirichlet_alpha'] if alpha is None else alpha,seed=seed,teacher=teacher,capture=capture,timing=timing)
            j['id']=f'{suite}/{runtime}/{attack}/m{j["malicious_fraction"]:g}_a{j["alpha"]:g}/{variant}/seed_{seed}'
            jobs.append(j)
    for s in suites:
        if s=='p0_propagation':
            for a in p['mechanism_attacks']:
                for v,m,cond in [('baseline','baseline','attacked'),('vcaa','vcaa','attacked'),('full','vcaa-niabd','attacked'),('no-poison-baseline','baseline','triggered-no-poison'),('no-poison-full','vcaa-niabd','triggered-no-poison')]:
                    add(s,a,v,m,condition=cond,teacher=True,capture=m=='vcaa-niabd')
        elif s=='p0_niabd':
            for a in p['mechanism_attacks']:
                add(s,a,'vcaa-fixed','vcaa',fixed=True)
                for v in ['full','historical-only-purification','consensus-only-purification','unprotected-memory']:
                    add(s,a,v+'-fixed','vcaa-niabd',fixed=True,niabd=v,capture=True)
        elif s=='p0_vcaa':
            for a in p['mechanism_attacks']:
                for v in ['current-only','uniform','freshness-only','content-only','full']:
                    add(s,a,'vcaa-'+v,'vcaa','process-semi-async',fixed=True,vcaa=v)
        elif s in {'p1_external','p1_tgd'}:
            for a in p['attacks']:
                for v,m,rule in [('baseline','baseline','mean-soft-probabilities'),('median','baseline','median-probabilities'),('trimmed-mean','baseline','trimmed-mean-probabilities'),('egf','baseline','egf'),('vcaa','vcaa','mean-soft-probabilities'),('full','vcaa-niabd','mean-soft-probabilities')]+([('fedtgd-inspired','baseline','fedtgd-inspired')] if s=='p1_tgd' else []):
                    add(s,a,v+'-fixed',m,fixed=True,rule=rule)
        elif s=='p1_robustness':
            settings=list(dict.fromkeys([(f,p['dirichlet_alpha']) for f in [.2,.3,p['malicious_fraction']]]+[(p['malicious_fraction'],a) for a in [.1,p['dirichlet_alpha'],1.0]]))
            for f,a in settings:
                for v,m in [('baseline','baseline'),('vcaa','vcaa'),('full','vcaa-niabd')]: add(s,'badnets',v,m,frac=f,alpha=a)
        elif s=='p1_efficiency':
            for rt in ['sync','process-semi-async']:
                for v,m,rule in [('baseline','baseline','mean-soft-probabilities'),('vcaa','vcaa','mean-soft-probabilities'),('niabd','niabd','mean-soft-probabilities'),('full','vcaa-niabd','mean-soft-probabilities'),('median','baseline','median-probabilities')]: add(s,'badnets',v,m,rt,rule=rule,timing=True)
    if len({j['id'] for j in jobs})!=len(jobs): raise ValueError('Duplicate experiment identity')
    return jobs

def shell_array(text,name):
    m=re.search(r'^'+re.escape(name)+r'=\(\s*\n(.*?)^\)',text,re.M|re.S)
    if not m: raise ValueError('Cannot read literal '+name+' from upstream run.sh')
    a=shlex.split(m.group(1),comments=True,posix=True)
    if any('$' in v or '`' in v for v in a): raise ValueError('Non-literal '+name+' in run.sh; inspect manually')
    return a

def env_for(j,p,path):
    e=dict(PAPER_RUN_DIR=str(path),PAPER_VARIANT=j['variant'],PAPER_VCAA_MODE=j['vcaa'],PAPER_NIABD_MODE=j['niabd'],PAPER_TEACHER_ROUNDS=','.join(map(str,p['teacher_rounds'])) if j['teacher'] else '',PAPER_CAPTURE_ROUNDS=','.join(map(str,p['capture_rounds'])) if j['capture'] else '',PAPER_TIMING='1' if j['timing'] else '0',PAPER_TGD_TOPK=str(p['fedtgd_inspired']['topk']),PAPER_TGD_EPS=str(p['fedtgd_inspired']['eps']),PAPER_TGD_MIN_SAMPLES=str(p['fedtgd_inspired']['min_samples']))
    return e

def shared_trace(p,j,root,create=False):
    profile=Path(p['runtime_profile']); meta=dict(runtime_profile_sha256=file_sha(profile),participation_rate=float(p['participation_rate']))
    cfg=dict(seed=j['seed'],num_clients=p['num_clients'],rounds=p['rounds'],warmup_rounds=p['runtime_warmup_rounds'])
    path=root/'_shared_runtime_traces'/digest([meta,cfg])[:16]/f'seed_{j["seed"]}.json'
    if create:
        from runtime_trace import RuntimeTrace,generate_runtime_trace,load_runtime_profile
        if path.exists():
            t=RuntimeTrace.load(str(path)); raw=json.loads(path.read_text());
            if any(getattr(t,k)!=v for k,v in cfg.items()) or any(raw.get('run_metadata',{}).get(k)!=v for k,v in meta.items()): raise RuntimeError(f'Stale trace {path}')
        else:
            path.parent.mkdir(parents=True,exist_ok=True); t=generate_runtime_trace(profile=load_runtime_profile(str(profile)),**cfg,participation_rate=meta['participation_rate']);t.save(str(path),metadata=meta)
    return path

def command(j,p,a,path,root,vcaa,niabd,create=False):
    args=[sys.executable,'-m','paper_experiments.bootstrap']
    def add(**kw):
        for k,v in kw.items(): args.extend(['--'+k.replace('_','-'),str(v)])
    add(dataset=a.dataset,dataset_name=p['dataset_name'],rounds=p['rounds'],epochs=p['epochs'],batch_size=p['batch_size'],num_clients_list=p['num_clients'],partition_schemes='dirichlet',dirichlet_alpha=j['alpha'],proxy_ratio=p['proxy_ratio'],val_ratio=p['val_ratio'],proxy_dataset_size=p['proxy_dataset_size'],private_dataset_size=p['private_dataset_size'],distill_temperature=p['distill_temperature'],server_architecture=p['server_architecture'],client_architectures=','.join(p['client_architectures']),training_policy=p['training_policy'],attack=j['attack'],method=j['method'],attack_condition=j['condition'],malicious_fraction=0.0 if j['condition']=='triggered-no-poison' else j['malicious_fraction'],malicious_selection=p['malicious_selection'],poison_ratio=0.0 if j['condition']=='triggered-no-poison' else p['poison_ratio'],target_label=p['target_label'],attack_start_round=p['attack_start_round'],attack_end_round=p['attack_end_round'],seeds=j['seed'],outdir=path,checkpoint_every_rounds=0,device=a.device,server_device=a.device,client_device=a.client_device,runtime=j['runtime'],num_workers=0,auxiliary_num_workers=a.aux_workers,client_torch_threads=1,loader_mp_context='none',amp_max_consecutive_overflows=8,run_class=a.run_class,aggregation_rule=j['rule'],aggregation_trim_fraction=p['trim_fraction'])
    for k in ['poison_interval','trigger_size','blend_alpha','dynamic_period']:
        if k in p: add(**{k:p[k]})
    if a.amp: args.append('--amp')
    if a.device.startswith('cuda'): args.append('--pin-memory')
    args.append('--strict-numeric-checks')
    args.extend(p.get('common_overrides',[]))
    if j['method'] in {'vcaa','vcaa-niabd'}: args.extend(vcaa+p.get('vcaa_overrides',[]))
    if j['method'] in {'niabd','vcaa-niabd'}: args.extend(niabd+p.get('niabd_overrides',[]))
    if j['fixed_ce']:
        w=p['fixed_ce_weight'];add(clean_ce_weight=w,maximum_clean_ce_weight=w,niabd_clean_ce_weight_normal=w,niabd_clean_ce_weight_suspicious=w,niabd_clean_ce_weight_recovery=w)
    if j['runtime']=='sync' and (j['teacher'] or j['capture']): args.append('--enable-backdoor-diagnostics')
    if j['runtime']=='process-semi-async':
        add(**{k:p[k] for k in ['runtime_profile','runtime_warmup_rounds','participation_rate','quorum_fraction','soft_deadline_factor','hard_deadline_factor','rpc_timeout_s','max_retries','retry_backoff_s']},runtime_registration_timeout_s=180,runtime_shutdown_timeout_s=180,runtime_trace=shared_trace(p,j,root,create),runtime_trace_out=path/'runtime_trace')
    return args

def read_rounds(path,p):
    import csv,math
    f=path/f'fedagg_experiment_results_{p["dataset_name"]}.csv'
    with f.open(newline='') as h: rows=list(csv.DictReader(h))
    if sorted(int(float(x['round'])) for x in rows)!=list(range(1,p['rounds']+1)): raise RuntimeError(f'Missing/duplicate rounds in {f}')
    def truth(x): return str(x).lower() in {'true','1','1.0'}
    for x in rows:
        if not truth(x.get('ta_valid')) or not 0<=float(x['ta'])<=1: raise RuntimeError(f'Invalid TA: {f} round {x["round"]}')
        if p['attack_start_round']<=int(float(x['round']))<=p['attack_end_round'] and (not truth(x.get('aa_valid')) or not 0<=float(x['aa'])<=1): raise RuntimeError(f'Invalid attack-window AA: {f} round {x["round"]}')
    return rows

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--protocol',default='paper_protocol.json');ap.add_argument('--dataset',default=os.environ.get('CIFAR10','dataset'));ap.add_argument('--outdir',default='paper_results_p0p1');ap.add_argument('--suites',nargs='+',default=['p0']);ap.add_argument('--seeds',help='comma-separated matched seed list');ap.add_argument('--execute',action='store_true');ap.add_argument('--limit',type=int,default=0);ap.add_argument('--device',default=os.getenv('SERVER_DEVICE','cuda:0'));ap.add_argument('--client-device',default=os.getenv('CLIENT_DEVICE','cuda:0'));ap.add_argument('--aux-workers',type=int,default=2);ap.add_argument('--amp',action=argparse.BooleanOptionalAction,default=True);ap.add_argument('--run-class',choices=['formal','control','smoke','synthetic'],default='formal');a=ap.parse_args()
    p=json.loads(Path(a.protocol).read_text());
    if a.seeds: p['seeds']=[int(x) for x in a.seeds.split(',')]
    if len(set(p['seeds']))!=len(p['seeds']) or not p['seeds'] or len(p['client_architectures'])!=p['num_clients'] or not 1<=p['attack_start_round']<=p['attack_end_round']<=p['rounds']: raise ValueError('Invalid protocol dimensions')
    if a.limit<0: raise ValueError('limit must be nonnegative')
    if a.device=='cpu': a.amp=False
    if a.device=='cpu' and a.client_device.startswith('cuda'): a.client_device='cpu'
    root=Path(a.outdir).resolve();a.dataset=str(Path(a.dataset).resolve()); source=Path('run.sh').read_text(); vcaa=shell_array(source,'VCAA_ARGS');niabd=shell_array(source,'NIABD_ARGS')
    jobs=matrix(p,expand(a.suites));print('Matrix:',dict(collections.Counter(j['suite'] for j in jobs)), 'total',len(jobs),flush=True)
    # Each plan is immutable; different suite selection creates a new plan, not new run identities.
    build_sha=file_sha('paper_build_manifest.json');identity=dict(protocol=p,run_sh=file_sha('run.sh'),build=build_sha,dataset=a.dataset,device=a.device,client_device=a.client_device,amp=a.amp,aux_workers=a.aux_workers,run_class=a.run_class)
    identity['source_files']={str(f):file_sha(f) for f in sorted(Path('.').glob('*.py')) if f.is_file()}
    identity['extension_files']={str(f):file_sha(f) for f in sorted(Path('paper_experiments').rglob('*.py'))}
    plan_id=digest([identity,jobs])[:16];plan={'plan_id':plan_id,'identity':identity,'jobs':jobs}
    if not a.execute:
        print('DRY RUN. No training; pass --execute to run.')
        for j in jobs[:min(len(jobs),a.limit or 3)]:
            path=root/j['id'];print(j['id']);print(shlex.join(command(j,p,a,path,root,vcaa,niabd)));print(env_for(j,p,path))
        return
    if not Path(a.dataset).is_dir(): raise FileNotFoundError(a.dataset)
    root.mkdir(parents=True,exist_ok=True);plan_path=root/f'paper_plan_{plan_id}.json';dump(plan_path,plan)
    for i,j in enumerate(jobs[:a.limit or None],1):
        path=root/j['id'];args=command(j,p,a,path,root,vcaa,niabd,create=True);e=env_for(j,p,path);finger=digest([identity,j,args,e]);marker=path/'paper_complete.json';print(f'[{i}/{len(jobs)}] {j["id"]}',flush=True)
        if marker.exists():
            if json.loads(marker.read_text()).get('fingerprint')!=finger: raise RuntimeError(f'Existing result has different protocol: {path}')
            read_rounds(path,p)
            if json.loads(marker.read_text())['csv_sha256']!=file_sha(path/f'fedagg_experiment_results_{p["dataset_name"]}.csv'): raise RuntimeError(f'Modified CSV {path}')
            print('verified complete; skip');continue
        if path.exists() and any(path.iterdir()): raise RuntimeError(f'Incomplete output: {path}. Move to a backup directory before retrying.')
        path.mkdir(parents=True,exist_ok=True)
        # Reuse attack plans across matched method variants. Condition is deliberately part of key.
        key=digest([identity['dataset'],p,j['attack'],j['condition'],j['runtime'],j['malicious_fraction'],j['alpha'],j['seed']])[:24]
        shared=root/'_shared_attack_plans'/f'{key}.json'
        if shared.exists(): args.extend(['--attack-plan',str(shared)])
        dump(path/'paper_job.json',{'job':j,'protocol':p,'identity':identity,'command':args,'env':e,'fingerprint':finger})
        with (path/'paper_stdout.log').open('w') as log:
            subprocess.run(args,env={**os.environ,**e},stdout=log,stderr=subprocess.STDOUT,check=True)
            subprocess.run([sys.executable,'scripts/validate_v3_results.py','--indir',str(path)],stdout=log,stderr=subprocess.STDOUT,check=True)
        rows=read_rounds(path,p)
        if j['condition']=='triggered-no-poison' and any(float(x.get('poisoned_samples',0) or 0)>0 for x in rows): raise RuntimeError('Unexpected poison samples in no-poison control')
        if j['fixed_ce']:
            ce_file=path/'paper_effective_ce.jsonl'
            actual=[float(json.loads(line)['effective_clean_ce_weight']) for line in ce_file.read_text().splitlines() if line.strip()]
            if not actual or any(abs(v-float(p['fixed_ce_weight']))>1e-7 for v in actual): raise RuntimeError('Effective Clean CE mismatch: '+str(path))
        plans=list((path/'attack_plans').glob('attack_plan_*.json'))
        if len(plans)!=1: raise RuntimeError(f'Expected one attack plan, found {len(plans)}: {path}')
        if shared.exists() and file_sha(shared)!=file_sha(plans[0]):
            # Canonical JSON equivalence tolerates whitespace.
            if digest(json.loads(shared.read_text()))!=digest(json.loads(plans[0].read_text())): raise RuntimeError(f'Mismatched attack plan: {path}')
        if not shared.exists(): shared.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(plans[0],shared)
        dump(marker,{'fingerprint':finger,'attack_plan_sha256':digest(json.loads(plans[0].read_text())),'csv_sha256':file_sha(path/f'fedagg_experiment_results_{p["dataset_name"]}.csv')})
    print('Plan:',plan_path,'\nCollect: python -m paper_experiments.collect --plan',plan_path,flush=True)
if __name__=='__main__':main()
