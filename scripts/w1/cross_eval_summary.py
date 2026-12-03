#!/usr/bin/env python3
"""Four-cell summary of the cross evaluation (Context-for-VLA, 2026-10-06; dev host, read-only).

For every model family x environment x data subset of scripts/w1/eval_cross_text.py CELLS, on the probe episodes
(RoboMME 0-19, RoboCasa 0-9; 16 tasks each):
  A = (train I,    test I)      own final unit of the I run, restricted to the probe episodes
  B = (train I,    test I+PM)   cross-IPM unit of the I run (eval_cross_text.py)
  C = (train I+PM, test I)      drop probe of the I+PM run
  D = (train I+PM, test I+PM)   own final unit of the I+PM run, restricted to the probe episodes
Per seed: success of each cell and the paired differences B-A (same I model, same episodes) and D-C (same I+PM model).
Pooled over seeds: per (task, episode) the mean over seeds, then a percentile bootstrap over (task, episode) cells
(10,000 resamples, fixed RNG seed) for
  B-A        what the fields give at inference to a model trained without them
  D-C        what a model trained with the fields loses without them (the drop effect, sign flipped)
  (D-C)-(B-A) the part of D-C that needs training with the fields
  D-B, C-A   training text effect at a fixed test text (different models, same episodes)
Episodes count only when finished (RoboMME success|fail|timeout, RoboCasa success|failure); tasks a unit moved to
OSMesa count only from its OSMesa shards; a pair needs the same renderer on both sides. Subsets: all pairs, same-start
pairs (RoboMME first-frame hashes, RoboCasa scene ep_meta: 6 RoboCasa tasks have nondeterministic scenes) and, for
RoboCasa, the 10 deterministic-scene tasks. Cells whose units are not complete are reported as partial.

Usage (dev host, from $ROOT): python3 scripts/w1/cross_eval_summary.py [--json runs/xev-cross-eval/summary.json]
       [--families pi05,g16,hy] [--envs robomme,robocasa] [--subsets d100,d025] [--boot 10000] [--workers 16]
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
RUNS = ROOT / 'runs'
EVAL = RUNS / 'w1-eval'
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_cross_text import CELLS, KIND  # noqa: E402

DONE = {'robomme': ('outcome', ('success', 'fail', 'timeout')), 'robocasa': ('status', ('success', 'failure'))}
ROBOCASA_NONDETERMINISTIC = {'RinseSinkBasin', 'WashLettuce', 'ScrubCuttingBoard', 'SteamInMicrowave',
                             'StirVegetables', 'PanTransfer'}
PROBE_EPISODES = {'robomme': set(range(20)), 'robocasa': set(range(10))}


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def unit_file(run_id, step, env, kind):
    return EVAL / 'units' / ('%s_k%d_%s_%s.json' % (run_id, step, env, kind))


def read_episode(env, path):
    r = load(path)
    key, done = DONE[env]
    if not r or r.get(key) not in done:
        return None
    start = (json.dumps(r.get('reset_frame_sha256'), sort_keys=True) if env == 'robomme'
             else (r.get('scene') or {}).get('ep_meta'))
    return {'success': bool(r.get('success')), 'start': start}


def unit_episodes(pool, run_id, step, env, kind):
    """({(task, ep): {success, start, render}}, info) for the probe episodes of one unit, or (None, info)."""
    rec = load(unit_file(run_id, step, env, kind)) if run_id else None
    if not rec:
        return None, {'unit': '%s/k%d/%s/%s' % (run_id, step, env, kind), 'state': 'missing'}
    moved = set(rec.get('osmesa_tasks', []))
    jobs = {}
    for s in rec['shards']:
        render = s.get('render') or ('egl' if env == 'robocasa' else 'gpu')
        for t in s['tasks']:
            if render != 'osmesa' and t in moved:
                continue
            for e in s['episodes']:
                if e in PROBE_EPISODES[env]:
                    name = ('ep%03d.json' if env == 'robomme' else 'ep%04d.json') % e
                    jobs[(t, e)] = (EVAL / s['name'] / 'out' / 'episodes' / t / name, render)
    results = dict(zip(jobs, pool.map(lambda job: read_episode(env, job[0]), jobs.values())))
    out = {k: dict(v, render=jobs[k][1]) for k, v in results.items() if v is not None}
    complete = all((EVAL / s['name'] / 'completion.json').exists() for s in rec['shards'])
    return out, {'unit': rec['unit'], 'bundle': rec.get('bundle'), 'planned': len(jobs), 'done': len(out),
                 'state': 'complete' if complete and len(out) == len(jobs) else 'partial'}


def bootstrap(values, boot, rng):
    v = np.asarray(values, dtype=float)
    if not len(v):
        return None
    idx = rng.integers(0, len(v), size=(boot, len(v)))
    means = v[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {'mean': round(float(v.mean()), 4), 'ci95': [round(float(lo), 4), round(float(hi), 4)], 'cells': len(v)}


def rate(eps, keys=None):
    keys = list(eps) if keys is None else [k for k in keys if k in eps]
    return (round(sum(eps[k]['success'] for k in keys) / len(keys), 4), len(keys)) if keys else (None, 0)


MISMATCH = collections.Counter()


def paired(x, y, keep):
    """Per-key x - y over keys both have with the same renderer (keep(k, x, y) filters), with discordant counts."""
    diffs, gain, loss = {}, 0, 0
    for k in x.keys() & y.keys():
        if x[k]['render'] != y[k]['render']:
            MISMATCH[k[0]] += 1   # excluded from every pair; reported in the JSON
            continue
        if not keep(k, x[k], y[k]):
            continue
        d = int(x[k]['success']) - int(y[k]['success'])
        diffs[k] = d
        gain += d > 0
        loss += d < 0
    return diffs, gain, loss


def summarize_cell(pool, fam, env, subset, step, rows, boot, rng):
    per_seed, units = [], []
    b_by, d_by, c_by, a_by = (collections.defaultdict(list) for _ in range(4))
    subsets = {'all': lambda k, x, y: True, 'same_start': lambda k, x, y: x['start'] == y['start']}
    if env == 'robocasa':
        subsets['deterministic_tasks'] = lambda k, x, y: k[0] not in ROBOCASA_NONDETERMINISTIC
    acc = {name: {'ba': collections.defaultdict(list), 'dc': collections.defaultdict(list),
                  'gain_loss': {'ba': [0, 0], 'dc': [0, 0]}} for name in subsets}
    for seed, run_i, run_pm in rows:
        A, ia = unit_episodes(pool, run_i, step, env, 'own')
        B, ib = unit_episodes(pool, run_i, step, env, KIND)
        units += [ia, ib]
        C = D = None
        if run_pm:  # GR00T RoboCasa d025 has I runs s0-4 but I+PM runs s0-2 only
            C, ic = unit_episodes(pool, run_pm, step, env, 'drop')
            D, id_ = unit_episodes(pool, run_pm, step, env, 'own')
            units += [ic, id_]
        row = {'seed': seed, 'I_run': run_i, 'IPM_run': run_pm}
        for label, eps in (('A', A), ('B', B), ('C', C), ('D', D)):
            row[label] = rate(eps) if eps is not None else (None, 0)
        for name, keep in subsets.items():
            if A is not None and B is not None:
                d, g, l = paired(B, A, keep)
                for k, v in d.items():
                    acc[name]['ba'][k].append(v)
                acc[name]['gain_loss']['ba'][0] += g
                acc[name]['gain_loss']['ba'][1] += l
                if name == 'all':
                    row['B-A'] = (round(sum(d.values()) / len(d), 4) if d else None, len(d), g, l)
            if C is not None and D is not None:
                d, g, l = paired(D, C, keep)
                for k, v in d.items():
                    acc[name]['dc'][k].append(v)
                acc[name]['gain_loss']['dc'][0] += g
                acc[name]['gain_loss']['dc'][1] += l
                if name == 'all':
                    row['D-C'] = (round(sum(d.values()) / len(d), 4) if d else None, len(d), g, l)
        for label, eps, store in (('A', A, a_by), ('B', B, b_by), ('C', C, c_by), ('D', D, d_by)):
            for k, v in (eps or {}).items():
                store[k].append(int(v['success']))
        per_seed.append(row)
    mean = lambda store: {k: sum(v) / len(v) for k, v in store.items()}  # noqa: E731
    out = {'family': fam, 'env': env, 'subset': subset, 'step': step, 'per_seed': per_seed,
           'units': units, 'complete': all(u['state'] == 'complete' for u in units),
           'cells': {}, 'paired': {}}
    for label, store in (('A_I_I', a_by), ('B_I_IPM', b_by), ('C_IPM_I', c_by), ('D_IPM_IPM', d_by)):
        seed_rates = [r[label[0]][0] for r in per_seed if r[label[0]][0] is not None]
        out['cells'][label] = {'mean_of_seeds': round(sum(seed_rates) / len(seed_rates), 4) if seed_rates else None,
                               'seeds': len(seed_rates), 'episodes': sum(len(v) for v in store.values())}
    for name in subsets:
        ba_cell = {k: sum(v) / len(v) for k, v in acc[name]['ba'].items()}
        dc_cell = {k: sum(v) / len(v) for k, v in acc[name]['dc'].items()}
        res = {'B-A': bootstrap(list(ba_cell.values()), boot, rng), 'D-C': bootstrap(list(dc_cell.values()), boot, rng),
               'gain_loss': acc[name]['gain_loss']}
        both = ba_cell.keys() & dc_cell.keys()
        res['(D-C)-(B-A)'] = bootstrap([dc_cell[k] - ba_cell[k] for k in sorted(both)], boot, rng)
        if name == 'all':
            for lab, x, y in (('D-B', d_by, b_by), ('C-A', c_by, a_by)):
                mx, my = mean(x), mean(y)
                res[lab] = bootstrap([mx[k] - my[k] for k in sorted(mx.keys() & my.keys())], boot, rng)
        out['paired'][name] = res
    return out


def fmt_ci(r):
    if not r:
        return '—'
    return '%+.1f [%+.1f, %+.1f]' % (100 * r['mean'], 100 * r['ci95'][0], 100 * r['ci95'][1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--json', default=str(RUNS / 'xev-cross-eval' / 'summary.json'))
    ap.add_argument('--families', default='pi05,g16,hy')
    ap.add_argument('--envs', default='robomme,robocasa')
    ap.add_argument('--subsets', default='d100,d025')
    ap.add_argument('--boot', type=int, default=10000)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    rng = np.random.default_rng(20261006)
    want = (set(a.families.split(',')), set(a.envs.split(',')), set(a.subsets.split(',')))
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for fam, env, subset, step, seeds in CELLS:
            if fam in want[0] and env in want[1] and subset in want[2]:
                rows.append(summarize_cell(pool, fam, env, subset, step, seeds, a.boot, rng))
                print('read %s/%s/%s' % (fam, env, subset), file=sys.stderr, flush=True)
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps({'at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                        'boot': a.boot, 'renderer_mismatch_excluded': dict(MISMATCH),
                                        'rows': rows}, indent=1) + '\n')
    if MISMATCH:
        print('WARNING: pairs with different renderers were excluded: %s' % dict(MISMATCH))
    head = '%-5s %-8s %-4s %-6s | %6s %6s %6s %6s | %-22s %-22s %-22s | %s'
    print(head % ('model', 'env', 'data', 'seeds', 'A I/I', 'B I/PM', 'C PM/I', 'D PM/PM',
                  'B-A (pp, 95% CI)', 'D-C', '(D-C)-(B-A)', 'state'))
    for r in rows:
        c, p = r['cells'], r['paired']['all']
        pct = lambda x: '—' if x['mean_of_seeds'] is None else '%.1f' % (100 * x['mean_of_seeds'])  # noqa: E731
        print(head % (r['family'], r['env'], r['subset'], '%d/%d' % (c['A_I_I']['seeds'], c['D_IPM_IPM']['seeds']),
                      pct(c['A_I_I']), pct(c['B_I_IPM']), pct(c['C_IPM_I']), pct(c['D_IPM_IPM']),
                      fmt_ci(p['B-A']), fmt_ci(p['D-C']), fmt_ci(p['(D-C)-(B-A)']),
                      'complete' if r['complete'] else 'partial'))
        for name in ('same_start', 'deterministic_tasks'):
            if name in r['paired']:
                q = r['paired'][name]
                print('%-26s | %-22s %-22s %-22s | %s pairs B-A %s, D-C %s' % (
                    '  ' + name, fmt_ci(q['B-A']), fmt_ci(q['D-C']), fmt_ci(q['(D-C)-(B-A)']), name,
                    (q['B-A'] or {}).get('cells'), (q['D-C'] or {}).get('cells')))
    print('json: %s' % a.json)


if __name__ == '__main__':
    main()
