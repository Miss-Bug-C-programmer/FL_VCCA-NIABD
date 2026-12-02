#!/usr/bin/env python3
"""Build a FULL source ZIP from a local checkout/ZIP or the public upstream Git URL.
All edits are made to a staging copy; anchors and syntax must pass before packaging.
"""
from __future__ import annotations
import argparse, hashlib, json, shutil, subprocess, tempfile, zipfile
from pathlib import Path
from datetime import datetime, timezone

HERE=Path(__file__).resolve().parent
UPSTREAM='https://github.com/Miss-Bug-C-programmer/FL_VCCA-NIABD.git'
FILES=['vcaa.py','niabd.py','federated_server.py','federated_runtime.py','robust_aggregation.py','experiment_runner.py']

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def replace_once(text,old,new,label):
    n=text.count(old)
    if n!=1: raise RuntimeError(f'{label}: expected exactly one source anchor, found {n}; unsupported checkout; no output written')
    return text.replace(old,new,1)

def patch(root):
    t={name:(root/name).read_text(encoding='utf-8') for name in FILES}
    if 'niabd-v14-coordinate-corroborated-recovery' not in t['niabd.py'] or 'vcaa-v9-proxy-information-calibrated-content' not in t['vcaa.py']:
        raise RuntimeError('This extension is pinned to the inspected NIABD v14 / VCAA v9 interface; use that source revision.')
    if any('paper_experiments.' in x for x in t.values()): raise RuntimeError('Already patched; use original source.')
    def r(f,a,b): t[f]=replace_once(t[f],a,b,f)
    def imp(f,code): r(f,'from __future__ import annotations\n','from __future__ import annotations\n'+code+'\n')
    f='vcaa.py'; imp(f,'from paper_experiments.variants import vcaa_mode as _paper_vcaa_mode, vcaa_policy as _paper_vcaa_policy')
    a='        for index, (client_id, version) in enumerate(zip(client_ids, lineage)):'
    r(f,a,'''        _paper_mode = _paper_vcaa_mode()
        if _paper_mode in {'current-only', 'uniform', 'freshness-only'}:
            gate_active = False
'''+a)
    a='            admitted = bool(hard_valid and content_valid)'
    r(f,a,'''            if hard_valid and _paper_mode != 'full':
                content_valid, content_rejection_reason, raw_weight, _paper_weight_mode = _paper_vcaa_policy(
                    _paper_mode, version, content_valid, content_rejection_reason,
                    raw_weight, reliability, student_weight_factor, self.config,
                )
                weighting_mode = _paper_weight_mode
'''+a)
    f='niabd.py';imp(f,'from paper_experiments.variants import niabd_mode as _paper_niabd_mode, update_unprotected_memory as _paper_update_unprotected_memory')
    a='        if int(action_stacked.shape[-1]) > 1:'
    r(f,a,'''        # Ablate purification reference/evidence only. Retain state machine and information modulation.
        _paper_mode = _paper_niabd_mode()
        if _paper_mode == 'historical-only-purification':
            reference = self._trusted_mean
            purification_excess = memory_excess
            self._reference_trusted_weight = 1.0
        elif _paper_mode == 'consensus-only-purification':
            reference = current_consensus
            purification_excess = consensus_excess
            self._reference_trusted_weight = 0.0
'''+a)
    a='        if not bool(eligible.any().item()) or self._phase == self.SUSPICIOUS:\n            return False'
    r(f,a,'''        if _paper_niabd_mode() == 'unprotected-memory':
            return _paper_update_unprotected_memory(self, stacked)
'''+a)
    a='        memory_updated = self._update_memory(\n            reference_stacked,\n            update_mask,\n            student=student,\n        )'
    r(f,a,'''        if _paper_niabd_mode() == 'unprotected-memory':
            update_mask = torch.ones_like(reference_eligible, dtype=torch.bool)
'''+a)
    a='        action_eligible = action_metrics["eligible"]'
    r(f,a,'''        if _paper_niabd_mode() == 'unprotected-memory':
            reason = 'paper_unprotected_all_reference_ema'
'''+a)
    # Keep freeze indicators faithful for the joint memory-protection ablation.
    r(f,'                trusted_memory_frozen=bool(self._phase == self.SUSPICIOUS),','                trusted_memory_frozen=bool(self._phase == self.SUSPICIOUS and _paper_niabd_mode() != "unprotected-memory"),')
    # Do not change original reported method lineage; variant is in the manifest and per-job sidecar.
    f='robust_aggregation.py';imp(f,'from paper_experiments.aggregation import fedtgd_inspired_probabilities')
    a='    "median-probabilities": coordinate_median_probabilities,'
    r(f,a,a+'\n    "fedtgd-inspired": fedtgd_inspired_probabilities,')
    f='federated_server.py';imp(f,'from paper_experiments.diagnostics import memory_before as _paper_memory_before, capture_defense as _paper_capture_defense, aggregate as _paper_aggregate, append_jsonl as _paper_append_jsonl')
    a='        result = controller.purify('
    r(f,a,'''        _paper_old_memory = _paper_memory_before(controller, int(current_round))
'''+a)
    a='        returned_ids = tuple('
    r(f,a,'''        _paper_capture_defense(controller, reference, admitted, result, self._proxy_labels, int(current_round), _paper_old_memory)
'''+a)
    r(f,'        return aggregate_probabilities(\n','        return _paper_aggregate(aggregate_probabilities,\n')
    r(f,'        state = self.snapshot_training_state() if self.training_policy else None\n',
      '        _paper_append_jsonl("paper_effective_ce.jsonl", {"effective_clean_ce_weight": float(effective_clean_ce_weight)})\n        state = self.snapshot_training_state() if self.training_policy else None\n')
    f='federated_runtime.py';imp(f,'from paper_experiments.diagnostics import evaluate_teachers as _paper_evaluate_teachers')
    a='        round_time = time.perf_counter() - round_start'
    r(f,a,'''        _paper_evaluate_teachers(clients, test_loader, device_obj, attack_plan, round_number, amp, strict_numeric_checks)
'''+a)
    f='experiment_runner.py';imp(f,'from paper_experiments.diagnostics import paper_manifest as _paper_manifest, record_peak as _paper_record_peak')
    a='            "confidence-consistency-filtered-mean",\n        ],'
    r(f,a,'            "confidence-consistency-filtered-mean",\n            "fedtgd-inspired",\n        ],')
    a='    manifest_bytes = json.dumps(\n        manifest, sort_keys=True, ensure_ascii=False\n    ).encode("utf-8")'
    r(f,a,'''    if _paper_manifest():
        manifest['paper_experiment'] = _paper_manifest()
'''+a)
    a='if __name__ == "__main__":\n    main()'
    r(f,a,a+'\n    _paper_record_peak()')
    for f,code in t.items(): compile(code,f,'exec')
    for f,code in t.items(): (root/f).write_text(code,encoding='utf-8')

def find_root(p):
    if (p/'experiment_runner.py').is_file(): return p
    candidates=[x.parent for x in p.glob('*/experiment_runner.py')]
    if len(candidates)!=1: raise RuntimeError('Cannot identify a unique repository root')
    return candidates[0]

def copy_source(src,dest):
    dest.mkdir()
    # Exclude runtime artifacts and untracked local files from Git checkouts.
    skip={'dataset','datasets','data','results','checkpoints','__pycache__','.git','.venv','venv','.pytest_cache','.idea','.vscode','paper_experiments'}
    def excluded(rel):
        return any(n in skip or n.startswith(('results_','experiment_results','paper_results','p0p1_results','.env')) for n in rel.parts) or rel.suffix in {'.pt','.pth','.ckpt','.zip','.pyc','.pem','.key'}
    try:
        if not (src/'.git').exists(): raise ValueError('not a checkout')
        tracked=subprocess.check_output(['git','-C',str(src),'ls-files','-z']).decode().split('\0')
    except (OSError,subprocess.CalledProcessError,ValueError): tracked=None
    paths=[src/x for x in tracked if x] if tracked is not None else list(src.rglob('*'))
    for path in paths:
        rel=path.relative_to(src)
        if excluded(rel) or not path.is_file() or path.is_symlink(): continue
        target=dest/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)

def safe_extract(z,dest):
    root=dest.resolve()
    for m in z.infolist():
        if not (dest/m.filename).resolve().is_relative_to(root): raise ValueError('Unsafe ZIP path')
    z.extractall(dest)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',help='Original local repo directory or source ZIP; omit to git clone public repo')
    p.add_argument('--ref',default='main',help='Branch/tag/commit for cloning; prefer exact commit')
    p.add_argument('--out',default='FL_VCCA-NIABD_p0p1_full.zip')
    p.add_argument('--check-only',action='store_true',help='Stage and verify patch anchors and compile, without archive')
    a=p.parse_args(); out=Path(a.out).resolve()
    with tempfile.TemporaryDirectory(prefix='fl-vcaa-patch-') as tmp:
        tmp=Path(tmp); provenance={'upstream_url':UPSTREAM,'ref':a.ref}
        if not a.source:
            src=tmp/'checkout';subprocess.run(['git','clone','--quiet',UPSTREAM,str(src)],check=True)
            subprocess.run(['git','-C',str(src),'checkout','--quiet',a.ref],check=True)
        else:
            src=Path(a.source).resolve()
            if src.is_file():
                unpack=tmp/'unpack';unpack.mkdir()
                with zipfile.ZipFile(src) as z: safe_extract(z,unpack)
                provenance['source_archive_sha256']=sha(src);src=find_root(unpack)
            else: src=find_root(src)
        try:
            provenance['git_commit']=subprocess.check_output(['git','-C',str(src),'rev-parse','HEAD'],stderr=subprocess.DEVNULL,text=True).strip()
            provenance['git_dirty']=bool(subprocess.check_output(['git','-C',str(src),'status','--porcelain'],text=True).strip())
        except (OSError,subprocess.CalledProcessError): provenance['git_commit']=None
        dest=tmp/'FL_VCCA-NIABD';copy_source(src,dest)
        required=FILES+['run.sh','admission.py','defense.py','process_runtime.py','runtime_trace.py','scripts/validate_v3_results.py','attacks/evaluation.py']
        for f in required:
            if not (dest/f).is_file(): raise RuntimeError(f'Missing upstream file: {f}')
        provenance['original_sha256']={f:sha(dest/f) for f in required}
        patch(dest)
        shutil.copytree(HERE/'paper_experiments',dest/'paper_experiments',ignore=shutil.ignore_patterns('__pycache__'))
        for f in ['run_p0p1.sh','paper_protocol.json','README_P0P1.md']:
            shutil.copy2(HERE/f,dest/f)
        provenance.update(patched_sha256={f:sha(dest/f) for f in FILES},extension_version='p0p1-20261201-v1',built_utc=datetime.now(timezone.utc).isoformat())
        (dest/'paper_build_manifest.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
        for path in dest.rglob('*.py'):
            compile(path.read_text(encoding='utf-8-sig'),str(path),'exec')
        print('Source anchors and Python compilation: PASS')
        if a.check_only: return
        if out.exists(): raise FileExistsError(f'Refusing overwrite: {out}')
        out.parent.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for path in sorted(dest.rglob('*')):
                if path.is_file(): z.write(path,path.relative_to(tmp))
        print(f'Full source ZIP: {out}')
if __name__=='__main__':main()
