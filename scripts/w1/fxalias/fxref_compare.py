#!/usr/bin/env python3
"""v2 vs v2.1 (fixture-ref fix) on the same episodes, and the spliced stage-1 numbers (read-only, 2026-10-11).

For every own-fxref1 unit (scripts/w1/fxalias/eval_fxref.py) and its base own unit: each (task, episode) is a pair
of the same checkpoint, scene seed, policy-noise seeds and renderer, differing only in the context generator.
  * pair checks: same initial scene (scene.sim_state); the first chunk at which the v2 text carried a defective
    name; how long the two runs' fields stay identical after renaming the v2 fields (v2.1 naming, generator
    prepositions; RecycleBottlesByType bare "counter" -> "dining counter") -- before the first defect chunk they must be
    identical unless physics/inference diverged; whether the whole episode stayed identical;
  * paired success difference v2.1 - v2 per (family, data, condition, task) and over episodes that showed the
    defect, bootstrap over seeds' episode pairs;
  * splice: the own unit with its 7 affected tasks replaced by the v2.1 episodes (the other 9 tasks' text is the
    same under both versions); per seed 16-task success; seed-paired I+PM - I (and other conditions - I, - N) with
    t intervals, next to the v2 numbers.
Only complete units (every planned episode final) are used; incomplete ones are listed.

usage: fxref_compare.py --out OUT.json   (dev host; reads runs/w1-eval)
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import json
import math
import os
import random
import re
import statistics
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
EVAL = ROOT / 'runs/w1-eval'
UNITS = EVAL / 'units'
ALIAS = 'init robot base ref'
CANON = {'GetToastedBread': 'toaster', 'WaffleReheat': 'microwave', 'StirVegetables': 'stove', 'PanTransfer': 'stove',
         'SteamInMicrowave': 'sink', 'WashLettuce': 'sink'}
RBBT = 'RecycleBottlesByType'
BARE = re.compile(r'(?<!dining )(?<![a-z])counter(?![a-z])')
ON_WORDS = ('counter', 'stove', 'table', 'island', 'scale', 'burner')
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
COND = {'I': 'I', 'IP': 'I+P', 'IM': 'I+M', 'IPM': 'I+PM', 'N': 'N', 'D25': 'D25', 'D50': 'D50', 'D100': 'D100',
        'D0': 'D0', 'IPMKV': 'I+PM-KV', 'C': 'C', 'CPM': 'C+PM'}
FAMILY = {'w1': 'pi05', 'w2s': 'pi05', 'w2d': 'pi05', 'w2t': 'pi05', 'g16': 'gr00t', 'hy': 'hy'}
STEP = {'pi05': 29999, 'gr00t': 20000, 'hy': 30000}


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def rename(text, task):
    if task == RBBT:
        return BARE.sub('dining counter', text)
    word = CANON.get(task)
    if not word:
        return text
    prep = 'on' if any(w in word for w in ON_WORDS) else 'in'
    return re.sub(r'\bin ' + re.escape(ALIAS), prep + ' ' + word, text).replace(ALIAS, word)


def defective(text, task):
    return bool(BARE.search(text)) if task == RBBT else ALIAS in text


def effective(rec):
    moved = set(rec.get('osmesa_tasks') or [])
    moved.update(t for s in rec['shards'] if s.get('render') == 'osmesa' for t in s['tasks'])
    out = {}
    for s in rec['shards']:
        render = s.get('render') or 'egl'
        for t in s['tasks']:
            if render == 'osmesa' or t not in moved:
                for e in s['episodes']:
                    out[(t, e)] = (s['name'], render)
    return out


def record(shard, task, ep):
    return load(EVAL / shard / 'out' / 'episodes' / task / ('ep%04d.json' % ep))


def unit_records(rec):
    cells, missing = {}, 0
    for (t, e), (shard, render) in effective(rec).items():
        r = record(shard, t, e)
        if not r or r.get('status') not in ('success', 'failure'):
            missing += 1
            continue
        cells[(t, e)] = r
    return cells, missing


def fields(r):
    return [c.get('progress', '') + '\n' + c.get('memory', '') for c in r.get('fields_per_chunk') or []]


def served(r):
    pr = r.get('prompts') or {}
    strings = pr.get('strings') or []
    return [strings[i] if 0 <= i < len(strings) else '' for i in pr.get('index_per_chunk') or []]


def tci(xs):
    n = len(xs)
    if not n:
        return None
    m = sum(xs) / n
    if n < 2:
        return {'mean': m, 'lo': None, 'hi': None, 'n': n}
    h = T975.get(n - 1, 1.96) * statistics.stdev(xs) / math.sqrt(n)
    return {'mean': m, 'lo': m - h, 'hi': m + h, 'n': n}


def boot(xs, draws=4000, seed=0):
    if not xs:
        return None
    rng = random.Random(seed)
    n = len(xs)
    sims = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return {'mean': sum(xs) / n, 'lo': sims[int(0.025 * draws)], 'hi': sims[int(0.975 * draws) - 1], 'n': n}


def parse_run(run_id):
    parts = run_id.split('-')
    fam = FAMILY.get(parts[0])
    return fam, ('d025' if 'd025' in parts else 'd100'), COND.get(parts[2]), int(parts[-1].lstrip('s'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    pairs = []
    incomplete = []
    fx_units = sorted(UNITS.glob('*_robocasa_own-fxref1.json'))
    spliced = collections.defaultdict(dict)      # (fam, subset, cond) -> seed -> {'v2': rate, 'v21': rate}
    for f in fx_units:
        fx = load(f)
        base = load(UNITS / fx['fxref']['base_own_unit'])
        run_id = os.path.basename(f).split('_k')[0]
        fam, subset, cond, seed = parse_run(run_id)
        fx_cells, m1 = unit_records(fx)
        base_cells, m2 = unit_records(base)
        if m1 or m2:
            incomplete.append({'unit': run_id, 'fxref_missing': m1, 'base_missing': m2})
            continue
        for (t, e), r1 in fx_cells.items():
            r0 = base_cells.get((t, e))
            if r0 is None:
                continue
            f0, f1 = fields(r0), fields(r1)
            s0, s1 = served(r0), served(r1)
            first = next((i for i, x in enumerate(s0) if defective(x, t)), None)
            ren = [rename(x, t) for x in f0]
            agree = 0
            for x, y in zip(ren, f1):
                if x != y:
                    break
                agree += 1
            pairs.append({'run': run_id, 'family': fam, 'subset': subset, 'cond': cond, 'seed': seed, 'task': t,
                          'episode': e, 'same_scene': (r0.get('scene') or {}).get('sim_state') ==
                          (r1.get('scene') or {}).get('sim_state'),
                          'v2_success': bool(r0['success']), 'v21_success': bool(r1['success']),
                          'v2_steps': r0.get('steps'), 'v21_steps': r1.get('steps'),
                          'chunks_v2': len(f0), 'chunks_v21': len(f1), 'first_defect_chunk_v2': first,
                          'agree_chunks': agree, 'identical_episode': agree == len(f0) == len(f1) and
                          r0.get('steps') == r1.get('steps'),
                          'v21_defect': any(defective(x, t) for x in s1),
                          'v21_context_version': r1.get('context_version')})
        rate = lambda cells: 100.0 * sum(bool(r['success']) for r in cells.values()) / len(cells)  # noqa: E731
        merged = dict(base_cells)
        merged.update(fx_cells)
        spliced[(fam, subset, cond)][seed] = {'v2': rate(base_cells), 'v21': rate(merged),
                                              'episodes': len(merged)}
    # reference conditions (I, N) from their own units, unchanged
    for fam, subset in {(k[0], k[1]) for k in spliced}:
        for cslug in ('I', 'N'):
            pattern = {'pi05': ['w1-robocasa-%s-s%%d' % cslug, 'w2s-robocasa-%s-d100-s%%d' % cslug] if subset == 'd100'
                       else ['w2d-robocasa-%s-d025-s%%d' % cslug],
                       'gr00t': ['g16-robocasa-%s-%s-s%%d' % (cslug, subset)],
                       'hy': ['hy-robocasa-%s-%s-s%%d' % (cslug, subset)]}[fam]
            for seed in range(5):
                for pat in pattern:
                    rec = load(UNITS / ('%s_k%d_robocasa_own.json' % (pat % seed, STEP[fam])))
                    if not rec:
                        continue
                    cells, miss = unit_records(rec)
                    if not miss and cells:
                        v = 100.0 * sum(bool(r['success']) for r in cells.values()) / len(cells)
                        spliced[(fam, subset, COND[cslug])][seed] = {'v2': v, 'v21': v, 'episodes': len(cells)}
    out = {'pairs': len(pairs), 'incomplete_units': incomplete, 'checks': {}, 'paired': {}, 'spliced': {}}
    # checks
    c = collections.Counter()
    for p in pairs:
        c['pairs'] += 1
        c['same_scene'] += p['same_scene']
        c['v21_defect_left'] += p['v21_defect']
        c['v21_version_ok'] += p['v21_context_version'] == 'w1-robocasa-context-v2.1'
        if p['first_defect_chunk_v2'] is None:
            c['no_defect_in_v2'] += 1
            c['no_defect_identical_episode'] += p['identical_episode']
        else:
            c['defect_in_v2'] += 1
            c['prefix_identical_up_to_defect'] += p['agree_chunks'] >= p['first_defect_chunk_v2']
            c['defect_identical_episode'] += p['identical_episode']
    out['checks'] = dict(c)
    # paired success
    groups = collections.defaultdict(list)
    for p in pairs:
        if not p['same_scene']:
            continue
        d = int(p['v21_success']) - int(p['v2_success'])
        for key in ((p['family'], p['subset'], p['cond'], 'all7'), (p['family'], p['subset'], p['cond'], p['task'])):
            groups[key + ('all',)].append(d)
            if p['first_defect_chunk_v2'] is not None:
                groups[key + ('exposed',)].append(d)
    out['paired'] = {'|'.join(map(str, k)): boot([100.0 * x for x in v]) for k, v in sorted(groups.items())}
    # spliced seed-paired differences
    for (fam, subset, cond), seeds in sorted(spliced.items()):
        if cond in ('I', 'N'):
            continue
        ref_i = spliced.get((fam, subset, 'I'), {})
        ref_n = spliced.get((fam, subset, 'N'), {})
        row = {'seeds': sorted(seeds), 'mean_v2': statistics.mean(v['v2'] for v in seeds.values()),
               'mean_v21': statistics.mean(v['v21'] for v in seeds.values())}
        for name, ref in (('I', ref_i), ('N', ref_n)):
            common = sorted(set(seeds) & set(ref))
            row['%s-%s v2' % (cond, name)] = tci([seeds[s]['v2'] - ref[s]['v2'] for s in common])
            row['%s-%s v2.1' % (cond, name)] = tci([seeds[s]['v21'] - ref[s]['v2'] for s in common])
        row['v2.1-v2'] = tci([v['v21'] - v['v2'] for v in seeds.values()])
        out['spliced']['%s %s %s' % (fam, subset, cond)] = row
    out['pair_rows'] = pairs
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    fmt = lambda d: '—' if not d else ('%+.1f' % d['mean'] if d['lo'] is None else  # noqa: E731
                                       '%+.1f [%+.1f, %+.1f]' % (d['mean'], d['lo'], d['hi']))
    print('pairs', len(pairs), 'incomplete units', len(incomplete), json.dumps(out['checks']))
    for k, row in out['spliced'].items():
        cond = k.split()[-1]
        print('%-22s seeds %s | v2 %.1f -> v2.1 %.1f | %s-I v2 %s -> v2.1 %s | v2.1-v2 %s' % (
            k, row['seeds'], row['mean_v2'], row['mean_v21'], cond, fmt(row['%s-I v2' % cond]),
            fmt(row['%s-I v2.1' % cond]), fmt(row['v2.1-v2'])))
    for k, v in out['paired'].items():
        if k.endswith('|all') and '|all7|' in k or k.endswith('exposed') and 'WaffleReheat' in k:
            print('  paired %-48s %s' % (k, fmt(v)))


if __name__ == '__main__':
    main()
