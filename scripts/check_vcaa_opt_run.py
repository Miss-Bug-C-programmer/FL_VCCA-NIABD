#!/usr/bin/env python3
"""Check a single seed/cell without rewriting historical CSVs."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vcaa_contribution import OPT_ALGORITHM_VERSION, OPT_ROUND_FIELDS


def check(a):
    path = Path(a.directory)
    m = json.loads((path / 'run_manifest.json').read_text(encoding='utf-8'))
    for k, expected in {'dataset': a.dataset, 'runtime': a.runtime, 'method': a.method,
                        'rounds': a.rounds, 'seeds': [a.seed], 'num_clients_list': [20],
                        'partition_schemes': ['dirichlet'], 'server_architecture': a.server_architecture,
                        'client_architectures': a.client_architectures.split(',')}.items():
        if m.get(k) != expected:
            raise ValueError(f'manifest {k}: {m.get(k)!r} != {expected!r}')
    if m['attack_config']['attack_type'] != a.attack:
        raise ValueError('attack type mismatch')
    if a.method != 'baseline':
        cfg = m['vcaa_config']
        if cfg.get('contribution_mode') != a.mode:
            raise ValueError('contribution mode mismatch')
        if a.mode != 'legacy' and m.get('vcaa_algorithm_version') != OPT_ALGORITHM_VERSION:
            raise ValueError('optimization lineage mismatch')
        for k, expected in {'contribution_budget': a.budget, 'contribution_lambda_d': a.lambda_d,
                            'contribution_lambda_f': a.lambda_f, 'contribution_proxy_weight': a.proxy_weight,
                            'contribution_max_iter': a.max_iter, 'contribution_tolerance': a.tol,
                            'contribution_temperature': 2.0}.items():
            if not math.isclose(float(cfg[k]), expected, rel_tol=1e-10, abs_tol=1e-14):
                raise ValueError(f'{k} mismatch')
    with (path / f'fedagg_experiment_results_{a.dataset}.csv').open(newline='', encoding='utf-8-sig') as fh:
        rows = list(csv.DictReader(fh))
    with (path / f'fedagg_run_summary_{a.dataset}.csv').open(newline='', encoding='utf-8-sig') as fh:
        summary = list(csv.DictReader(fh))
    if len(summary) != 1 or len(rows) != a.rounds or sorted(int(r['round']) for r in rows) != list(range(1, a.rounds+1)):
        raise ValueError('expected exactly one full 80-round run and one summary')
    if any(r['run_uid'] != summary[0]['run_uid'] or r['strategy'] != a.method or int(r['seed']) != a.seed for r in rows):
        raise ValueError('run identity mismatch')
    if a.method != 'baseline' and a.mode != 'legacy':
        if not set(OPT_ROUND_FIELDS).issubset(rows[0]):
            raise ValueError('optimization diagnostics absent')
        for r in rows:
            if r['vcaa_algorithm_version'] != OPT_ALGORITHM_VERSION or r['vcaa_opt_mode'] != a.mode:
                raise ValueError('round optimization lineage mismatch')
            if r['vcaa_opt_status'] == 'converged':
                if float(r['vcaa_opt_gap']) > a.tol + 1e-10 or float(r['vcaa_opt_budget_violation']) > 1e-8:
                    raise ValueError('optimization certificate/feasibility failed')
            elif r['vcaa_opt_status'] not in {'empty_action_set', 'empty_candidate_set'}:
                raise ValueError(f"invalid solver status {r['vcaa_opt_status']}")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory')
    for name in ('dataset','method','runtime','attack','server-architecture','client-architectures','mode'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--rounds', type=int, default=80)
    for name, default in [('budget',.25),('lambda-d',.25),('lambda-f',.1),('proxy-weight',1.),('tol',1e-7)]:
        p.add_argument('--'+name, type=float, default=default)
    p.add_argument('--max-iter', type=int, default=1000)
    a = p.parse_args()
    try:
        check(a)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        print(f'[NOT COMPLETE] {a.directory}: {exc}', file=sys.stderr)
        return 1
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
