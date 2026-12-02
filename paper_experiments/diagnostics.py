from __future__ import annotations
import json, math, os, time, resource
from pathlib import Path
import numpy as np
import torch


def outdir():
    value=os.environ.get('PAPER_RUN_DIR','')
    return Path(value) if value else None

def selected_round(key, r):
    value=os.environ.get(key,'')
    return value=='all' or str(int(r)) in value.split(',')

def append_jsonl(name,row):
    root=outdir()
    if root is None: return
    with (root/name).open('a',encoding='utf-8') as f:
        f.write(json.dumps(row,allow_nan=True)+'\n')

def paper_manifest():
    keys=['PAPER_VARIANT','PAPER_VCAA_MODE','PAPER_NIABD_MODE','PAPER_TGD_TOPK','PAPER_TGD_EPS','PAPER_TGD_MIN_SAMPLES','PAPER_TEACHER_ROUNDS','PAPER_CAPTURE_ROUNDS','PAPER_TIMING']
    return {k:os.environ[k] for k in keys if k in os.environ}

def array(x): return x.detach().cpu().float().numpy().copy()

def memory_before(controller, r):
    if not selected_round('PAPER_CAPTURE_ROUNDS',r) or outdir() is None: return None
    x=getattr(controller,'_trusted_mean',None)
    return array(x) if x is not None else np.empty((0,),dtype='float32')

def capture_defense(controller, reference, admitted, result, labels, round_number, old):
    if old is None: return
    dest=outdir()/'paper_snapshots';dest.mkdir(exist_ok=True)
    new=getattr(controller,'_trusted_mean',None)
    np.savez_compressed(dest/f'round_{round_number:04d}.npz',
        ref_ids=np.array([int(x.metadata.client_id) for x in reference]),
        ref_logits=np.stack([array(x.logits) for x in reference]),
        action_ids=np.array([int(x.metadata.client_id) for x in admitted]),
        action_raw=np.stack([array(x.logits) for x in admitted]),
        purified_ids=np.array([int(x.metadata.client_id) for x in result.purified_knowledge]),
        action_purified=np.stack([array(x.logits) for x in result.purified_knowledge]),
        memory_before=old, memory_after=array(new) if new is not None else np.empty((0,),dtype='float32'),
        labels=labels.detach().cpu().numpy())

def evaluate_teachers(clients, test_loader, device, plan, round_number, amp, strict):
    if outdir() is None or not selected_round('PAPER_TEACHER_ROUNDS',round_number): return
    from attacks.evaluation import evaluate_ta,evaluate_aa,evaluate_clean_target_rate
    from checkpointing import capture_rng_state,restore_rng_state
    rng=capture_rng_state()
    # No teacher test metric is passed to either defense or to model selection.
    try:
        for client in clients:
            model=client.model
            training_modes=[(m,m.training) for m in model.modules()]
            try:
                opts=dict(device=device,amp=bool(amp),strict_numeric_checks=bool(strict))
                ta=evaluate_ta(model,test_loader,**opts)
                row=dict(round=int(round_number),client_id=int(client.client_id),ta=ta.value,ta_valid=ta.valid,ta_numerator=ta.numerator,ta_denominator=ta.denominator,point='post-round teacher')
                if plan is not None and plan.config.attack_type!='none':
                    aa=evaluate_aa(model,test_loader,plan=plan,round_number=int(round_number),**opts)
                    ctr=evaluate_clean_target_rate(model,test_loader,target_label=int(plan.config.target_label),**opts)
                    row.update(aa=aa.value,aa_valid=aa.valid,aa_numerator=aa.numerator,aa_denominator=aa.denominator,clean_target_rate=ctr.value,clean_target_valid=ctr.valid,trigger_lift=aa.value-ctr.value if aa.valid and ctr.valid and aa.denominator==ctr.denominator else None)
                append_jsonl('paper_teacher_test.jsonl',row)
            finally:
                for m,mode in training_modes: m.training=mode
    finally: restore_rng_state(rng)

def aggregate(fn,*args,**kwargs):
    if os.environ.get('PAPER_TIMING')!='1': return fn(*args,**kwargs)
    start=time.perf_counter(); result=fn(*args,**kwargs)
    append_jsonl('paper_aggregation_timing.jsonl',{'seconds':time.perf_counter()-start,'rule':kwargs.get('method'),'teachers':len(args[0])})
    return result

def record_peak():
    if outdir() is None or os.environ.get('PAPER_TIMING')!='1': return
    row={'scope':'server process only (sync includes colocated teacher allocations)', 'cpu_peak_rss_kib_linux':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'cuda_peak_allocated_bytes':None,'cuda_peak_reserved_bytes':None}
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        row.update(cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    (outdir()/'paper_process_peak.json').write_text(json.dumps(row,indent=2),encoding='utf-8')
