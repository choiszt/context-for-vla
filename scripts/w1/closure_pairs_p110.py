#!/usr/bin/env python3
"""P1-10 zero-GPU paired analyses for the stage-1 closure (2026-10-11; dev host, read-only).

(1) Hy RoboMME, history off (hyk1, K=1) next to the K=6 runs (hy): on the probe episodes (16 tasks x episodes 0-19),
    seeds 0-2, final checkpoint 30k:
      A = I model, own (instruction only)        C = I+PM model, drop probe (fields removed: served/prompted with I)
      W = I+PM model, wrong probe (fields swapped)  D = I+PM model, own
    C-A (field-removed minus the instruction-only model; different models, same episodes), W-A, D-C, per RoboMME task
    category; the K=6 rows reproduce the cross evaluation's C-A (closure doc 2.5: -2.6 [-5.4, +0.1]).
(2) RoboCasa N-trained models (GR00T 20k, Hy 30k; pi0.5 29999 for reference): own (N text) minus suffix removed (drop
    probe: served/prompted with I), same model and seed, same probe episodes (0-9); and the I+PM models' own minus drop
    for reference. Task sets: det10 = the 10 tasks whose initial scenes are deterministic, det9 = det10 without
    GetToastedBread (renderer change of 2026-10-09; drop it from any cross-source pairing).
Pairing and intervals as scripts/w1/cross_eval_summary.py: per (task, episode) cell the mean over seeds (of each arm,
or of the per-seed paired difference for same-model pairs), then a percentile bootstrap over cells (10,000 resamples,
fixed RNG). A pair needs the same renderer on both sides. Units that are not complete are flagged 'partial' (their
finished episodes still pair).

Usage (dev host, from $ROOT): python3 scripts/w1/closure_pairs_p110.py [--json OUT] [--boot 10000] [--workers 16]
"""
import argparse
import collections
import concurrent.futures
import datetime
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cross_eval_summary as xs  # noqa: E402  (unit_episodes, bootstrap, ROBOCASA_NONDETERMINISTIC)

ROBOMME_CATEGORY = {
    'BinFill': 'counting', 'PickXtimes': 'counting', 'SwingXtimes': 'counting', 'StopCube': 'counting',
    'VideoUnmask': 'permanence', 'ButtonUnmask': 'permanence', 'VideoUnmaskSwap': 'permanence',
    'ButtonUnmaskSwap': 'permanence',
    'PickHighlight': 'reference', 'VideoRepick': 'reference', 'VideoPlaceButton': 'reference',
    'VideoPlaceOrder': 'reference',
    'MoveCube': 'imitation', 'InsertPeg': 'imitation', 'PatternLock': 'imitation', 'RouteStick': 'imitation',
}
RC_TASKS = ['RinseSinkBasin', 'ScrubCuttingBoard', 'StirVegetables', 'WashLettuce', 'GetToastedBread', 'PanTransfer',
            'PackIdenticalLunches', 'PortionHotDogs', 'RecycleBottlesByType', 'SeparateFreezerRack',
            'StoreLeftoversInBowl', 'StackBowlsCabinet', 'SteamInMicrowave', 'HeatKebabSandwich', 'WaffleReheat',
            'LoadDishwasher']
DET10 = [t for t in RC_TASKS if t not in xs.ROBOCASA_NONDETERMINISTIC]
DET9 = [t for t in DET10 if t != 'GetToastedBread']

HY_MME = {  # wave: (step, I run pattern, I+PM run pattern, seeds)
    'K6 (hy)': (30000, 'hy-robomme-I-d100-s%d', 'hy-robomme-IPM-d100-s%d', (0, 1, 2)),
    'K1 (hyk1)': (30000, 'hyk1-robomme-I-d100-s%d', 'hyk1-robomme-IPM-d100-s%d', (0, 1, 2)),
}
RC_MODELS = {  # (family, subset): (step, [N runs], [I+PM runs])
    ('gr00t', 'd100'): (20000, ['g16-robocasa-N-d100-s%d' % s for s in range(5)],
                        ['g16-robocasa-IPM-d100-s%d' % s for s in range(5)]),
    ('gr00t', 'd025'): (20000, ['g16-robocasa-N-d025-s%d' % s for s in range(3)],
                        ['g16-robocasa-IPM-d025-s%d' % s for s in range(3)]),
    ('hy', 'd100'): (30000, ['hy-robocasa-N-d100-s%d' % s for s in range(3)],
                     ['hy-robocasa-IPM-d100-s%d' % s for s in range(3)]),
    ('hy', 'd025'): (30000, ['hy-robocasa-N-d025-s%d' % s for s in range(3)],
                     ['hy-robocasa-IPM-d025-s%d' % s for s in range(3)]),
    ('pi05', 'd100'): (29999, ['w1-robocasa-N-s%d' % s for s in range(3)] + ['w2s-robocasa-N-d100-s%d' % s for s in (3, 4)],
                       ['w1-robocasa-IPM-s%d' % s for s in range(3)] + ['w2s-robocasa-IPM-d100-s%d' % s for s in (3, 4)]),
    ('pi05', 'd025'): (29999, ['w2d-robocasa-N-d025-s%d' % s for s in range(3)],
                       ['w2d-robocasa-IPM-d025-s%d' % s for s in range(3)]),
}


def boot(values, n, seed=20261011):
    return xs.bootstrap(values, n, np.random.default_rng(seed))


def fmt(r):
    if not r:
        return '—'
    return '%+.1f [%+.1f, %+.1f] (%d)' % (100 * r['mean'], 100 * r['ci95'][0], 100 * r['ci95'][1], r['cells'])


def arm(pool, runs, step, env, kind):
    """[(eps dict, info)] per run (seed order)."""
    return [xs.unit_episodes(pool, run, step, env, kind) for run in runs]


def cell_values(arm_units, keep=lambda k: True):
    """(task, ep) -> (list of successes over seeds, set of renders, set of starts)."""
    out = collections.defaultdict(lambda: ([], set(), set()))
    for eps, _ in arm_units:
        for k, v in (eps or {}).items():
            if keep(k):
                vals, renders, starts = out[k]
                vals.append(int(v['success']))
                renders.add(v['render'])
                starts.add(v['start'])
    return out


def cross_model_diff(x_units, y_units, keep, n):
    """X - Y over (task, ep) cells (seed means per arm); a cell needs one renderer across both arms."""
    x, y = cell_values(x_units, keep), cell_values(y_units, keep)
    diffs, same_start, excluded = {}, 0, 0
    for k in sorted(x.keys() & y.keys()):
        if len(x[k][1] | y[k][1]) != 1:
            excluded += 1
            continue
        diffs[k] = np.mean(x[k][0]) - np.mean(y[k][0])
        same_start += len(x[k][2] | y[k][2]) == 1
    rate = lambda c, keys: round(float(np.mean([np.mean(c[k][0]) for k in keys])), 4) if keys else None  # noqa: E731
    return {'diff': boot(list(diffs.values()), n), 'x_rate': rate(x, diffs), 'y_rate': rate(y, diffs),
            'cells': len(diffs), 'cells_same_start': same_start, 'excluded_renderer': excluded}, diffs


def same_model_diff(x_units, y_units, keep, n):
    """Per seed X - Y on the same (task, ep) with the same renderer; per cell the mean over seeds; bootstrap."""
    per_cell = collections.defaultdict(list)
    xs_, ys_, starts, excluded, per_seed = collections.defaultdict(list), collections.defaultdict(list), 0, 0, []
    for (x, ix), (y, iy) in zip(x_units, y_units):
        if x is None or y is None:
            per_seed.append(None)
            continue
        d_seed = []
        for k in x.keys() & y.keys():
            if not keep(k):
                continue
            if x[k]['render'] != y[k]['render']:
                excluded += 1
                continue
            d = int(x[k]['success']) - int(y[k]['success'])
            per_cell[k].append(d)
            xs_[k].append(int(x[k]['success']))
            ys_[k].append(int(y[k]['success']))
            starts += x[k]['start'] == y[k]['start']
            d_seed.append(d)
        per_seed.append({'x_unit': ix['unit'], 'y_unit': iy['unit'], 'pairs': len(d_seed),
                         'diff': round(float(np.mean(d_seed)), 4) if d_seed else None})
    cells = {k: float(np.mean(v)) for k, v in per_cell.items()}
    npairs = sum(len(v) for v in per_cell.values())
    return {'diff': boot(list(cells.values()), n),
            'x_rate': round(float(np.mean([np.mean(v) for v in xs_.values()])), 4) if xs_ else None,
            'y_rate': round(float(np.mean([np.mean(v) for v in ys_.values()])), 4) if ys_ else None,
            'cells': len(cells), 'pairs': npairs, 'pairs_same_scene': starts, 'excluded_renderer': excluded,
            'per_seed': per_seed}


def unit_states(*arms):
    return [{'unit': i['unit'], 'state': i['state'], 'planned': i.get('planned'), 'done': i.get('done')}
            for a in arms for _, i in a]


def part1(pool, n):
    out = {}
    for label, (step, pat_i, pat_pm, seeds) in HY_MME.items():
        A = arm(pool, [pat_i % s for s in seeds], step, 'robomme', 'own')
        C = arm(pool, [pat_pm % s for s in seeds], step, 'robomme', 'drop')
        W = arm(pool, [pat_pm % s for s in seeds], step, 'robomme', 'wrong')
        D = arm(pool, [pat_pm % s for s in seeds], step, 'robomme', 'own')
        res = {'units': unit_states(A, C, W, D), 'all': {}, 'by_category': {}}
        for lab, x, y in (('C-A', C, A), ('W-A', W, A), ('D-A', D, A)):
            res['all'][lab], _ = cross_model_diff(x, y, lambda k: True, n)
        res['all']['D-C'] = same_model_diff(D, C, lambda k: True, n)
        res['all']['D-W'] = same_model_diff(D, W, lambda k: True, n)
        for cat in ('counting', 'permanence', 'reference', 'imitation'):
            keep = lambda k, cat=cat: ROBOMME_CATEGORY.get(k[0]) == cat  # noqa: E731
            res['by_category'][cat] = {lab: cross_model_diff(x, y, keep, n)[0]
                                       for lab, x, y in (('C-A', C, A), ('W-A', W, A))}
        # per seed (same seed index) C-A, W-A
        res['per_seed'] = []
        for s, (a, c, w) in zip(seeds, zip(A, C, W)):
            row = {'seed': s}
            for lab, x in (('C-A', c), ('W-A', w)):
                if x[0] is None or a[0] is None:
                    row[lab] = None
                    continue
                keys = x[0].keys() & a[0].keys()
                row[lab] = round(float(np.mean([int(x[0][k]['success']) - int(a[0][k]['success']) for k in keys])), 4) \
                    if keys else None
                row[lab + '_pairs'] = len(keys)
            res['per_seed'].append(row)
        out[label] = res
    return out


def part2(pool, n):
    sets = {'all16': lambda k: True, 'det10': lambda k: k[0] in DET10, 'det9': lambda k: k[0] in DET9}
    out = {}
    for (fam, sub), (step, n_runs, pm_runs) in RC_MODELS.items():
        own_n = arm(pool, n_runs, step, 'robocasa', 'own')
        drop_n = arm(pool, n_runs, step, 'robocasa', 'drop')
        own_pm = arm(pool, pm_runs, step, 'robocasa', 'own')
        drop_pm = arm(pool, pm_runs, step, 'robocasa', 'drop')
        res = {'step': step, 'units': unit_states(own_n, drop_n, own_pm, drop_pm)}
        for name, keep in sets.items():
            res[name] = {'N: own-drop': same_model_diff(own_n, drop_n, keep, n),
                         'I+PM: own-drop': same_model_diff(own_pm, drop_pm, keep, n)}
        out['%s %s' % (fam, sub)] = res
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--json', default='')
    ap.add_argument('--boot', type=int, default=10000)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        res = {'at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'det10': DET10, 'det9': DET9,
               'hy_robomme_k1': part1(pool, a.boot), 'robocasa_suffix': part2(pool, a.boot)}
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(res, indent=1, default=str) + '\n')
    print('== (1) Hy RoboMME, probe episodes 0-19, seeds 0-2 (pp, [95% bootstrap], cells)')
    for label, r in res['hy_robomme_k1'].items():
        al = r['all']
        print('%-10s C-A %s  W-A %s  D-C %s  | A %.3f C %.3f W %.3f D %.3f' % (
            label, fmt(al['C-A']['diff']), fmt(al['W-A']['diff']), fmt(al['D-C']['diff']),
            al['C-A']['y_rate'] or 0, al['C-A']['x_rate'] or 0, al['W-A']['x_rate'] or 0, al['D-A']['x_rate'] or 0))
        for cat, v in r['by_category'].items():
            print('           %-11s C-A %s  W-A %s  (A %.3f C %.3f)' % (cat, fmt(v['C-A']['diff']), fmt(v['W-A']['diff']),
                                                                       v['C-A']['y_rate'] or 0, v['C-A']['x_rate'] or 0))
        print('           per seed', r['per_seed'])
        print('           units', [(u['unit'], u['state'], u['done'], u['planned']) for u in r['units']
                                   if u['state'] != 'complete'] or 'all complete')
    print('== (2) RoboCasa, probe episodes 0-9: own minus drop (same model, same seed, same episode)')
    for label, r in res['robocasa_suffix'].items():
        for name in ('det9', 'det10', 'all16'):
            v = r[name]
            print('%-10s %-5s N own %s -> drop %s : %s | I+PM own %s -> drop %s : %s' % (
                label, name, v['N: own-drop']['x_rate'], v['N: own-drop']['y_rate'], fmt(v['N: own-drop']['diff']),
                v['I+PM: own-drop']['x_rate'], v['I+PM: own-drop']['y_rate'], fmt(v['I+PM: own-drop']['diff'])))
        print('           partial units', [(u['unit'], u['done'], u['planned']) for u in r['units']
                                           if u['state'] != 'complete'] or 'none')


if __name__ == '__main__':
    main()
