#!/usr/bin/env python3
"""P1-6 summary: I-trained models tested with N text vs with I+PM text (Context-for-VLA, 2026-10-11; dev host, read-only).

Cells: scripts/w1/eval_cross_text.py CELLS_N (pi0.5 RoboMME, Hy RoboMME, GR00T RoboCasa; I d100 seeds 0-2). On the probe
episodes (RoboMME 0-19, RoboCasa 0-9; 16 tasks):
  A   = (train I, test I)     own final unit of the I run
  B   = (train I, test I+PM)  cross-IPM unit of the I run (10-06)
  B_N = (train I, test N)     cross-N unit of the I run (P1-6)
  D_N = (train N, test N)     own final unit of the N run (reference only)
Paired differences on the same (seed, task, episode), same renderer on both sides (cross_eval_summary.paired), pooled
over seeds per (task, episode), percentile bootstrap over (task, episode) (10,000 resamples):
  B-A      the 2.8 effect (fields given at test time to a model trained without them)
  B_N-A    format / length shift alone (same template and length as I+PM, no information)
  B-B_N    the field content at a fixed format
Closure-doc reading (2.8): B_N-A close to B-A -> format shift; B_N-A ~ 0 -> the content misleads.
GetToastedBread: OSMesa in the cross-N and (revised) own units, EGL in the 10-06 cross-IPM units -> its B pairs are
dropped as renderer mismatches (counted in the JSON), as the closure doc prescribes (det10 -> det9).
Usage: python3 scripts/p1/cross_n_summary.py [--json runs/xen-cross-eval/summary.json]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import concurrent.futures
import datetime
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path.insert(0, str(ROOT / 'scripts/w1'))
import cross_eval_summary as S  # noqa: E402
from eval_cross_text import CELLS_N  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--json', default=str(ROOT / 'runs/xen-cross-eval/summary.json'))
    ap.add_argument('--boot', type=int, default=10000)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    rng = np.random.default_rng(20261011)
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for fam, env, subset, step, seeds in CELLS_N:
            acc = {k: collections.defaultdict(list) for k in ('B-A', 'BN-A', 'B-BN')}
            per_seed, units = [], []
            for seed, run_i, run_n in seeds:
                A, ia = S.unit_episodes(pool, run_i, step, env, 'own')
                B, ib = S.unit_episodes(pool, run_i, step, env, 'cross-IPM')
                BN, ibn = S.unit_episodes(pool, run_i, step, env, 'cross-N')
                DN, idn = S.unit_episodes(pool, run_n, step, env, 'own')
                units += [ia, ib, ibn, idn]
                row = {'seed': seed, 'I_run': run_i, 'N_run': run_n}
                for label, eps in (('A', A), ('B', B), ('B_N', BN), ('D_N', DN)):
                    row[label] = S.rate(eps) if eps is not None else (None, 0)
                for key, x, y in (('B-A', B, A), ('BN-A', BN, A), ('B-BN', B, BN)):
                    if x is None or y is None:
                        continue
                    d, g, l = S.paired(x, y, lambda k, p, q: True)
                    row[key] = (round(sum(d.values()) / len(d), 4) if d else None, len(d), g, l)
                    for k, v in d.items():
                        acc[key][k].append(v)
                per_seed.append(row)
            out = {'family': fam, 'env': env, 'subset': subset, 'step': step, 'per_seed': per_seed, 'units': units,
                   'complete': all(u['state'] == 'complete' for u in units), 'paired': {}}
            for key, store in acc.items():
                cell = {k: sum(v) / len(v) for k, v in store.items()}
                out['paired'][key] = S.bootstrap(list(cell.values()), a.boot, rng)
            rows.append(out)
            print(json.dumps({'cell': '%s/%s/%s' % (fam, env, subset), 'complete': out['complete'],
                              **{k: v for k, v in out['paired'].items()}}), flush=True)
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps({'at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'boot': a.boot,
                                        'renderer_mismatch_excluded': dict(S.MISMATCH), 'rows': rows}, indent=1) + '\n')
    print('json:', a.json)


if __name__ == '__main__':
    main()
