#!/usr/bin/env python3
"""Summarize the LIBERO-Plus / LIBERO-PRO perturbation evaluation (Context-for-VLA, 2026-10-01).

Reads every member directory of the listed groups (runs/<group>/group.json -> runs/<member>/), takes each member's own
LIBPLUS_MODEL_ID / LIBPLUS_TEXT_LEVEL from run.json and its cells from staged-src/perturbations.json, and keeps, per
(model, pairing_key), the latest completed_* episode row (reruns supersede nothing that completed; cells are disjoint).
Outputs per-model and per-(text level, data fraction) success rates by family/category, plus completeness.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse, collections, glob, json, math, os, re, statistics

def category(cell):
    fam = cell.get('family', '')
    if fam == 'libero_plus':
        return 'Plus/' + cell.get('category', '?')
    if fam == 'libero_pro_position':
        return 'PRO/position'
    if fam == 'libero_pro_environment':
        return 'PRO/environment'
    return fam or '?'

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', default=('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
    p.add_argument('--groups', nargs='+', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    runs = os.path.join(a.root, 'runs')
    models, planned, best = {}, collections.defaultdict(dict), {}
    for g in a.groups:
        for m in json.load(open(os.path.join(runs, g, 'group.json')))['members']:
            d = os.path.join(runs, m)
            env = json.load(open(os.path.join(d, 'run.json')))['env']
            mid = env['LIBPLUS_FORK'] + ':' + env['LIBPLUS_MODEL_ID']  # the same checkpoint is evaluated on both forks
            sub = re.search(r'-(d\d{3})-s(\d+)-k', mid)
            models[mid] = {'text_level': env['LIBPLUS_TEXT_LEVEL'], 'fork': env['LIBPLUS_FORK'],
                           'subset': sub.group(1) if sub else 'official', 'seed': int(sub.group(2)) if sub else None}
            for c in json.load(open(os.path.join(d, 'staged-src', 'perturbations.json'))):
                planned[mid][c['pairing_key']] = category(c)
            for f in glob.glob(os.path.join(d, 'eval-*', 'episodes.jsonl')):
                for line in open(f):
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if not str(r.get('status', '')).startswith('completed_'):
                        continue
                    key = (mid, r['pairing_key'])
                    if key not in best or r.get('finished_at', '') > best[key].get('finished_at', ''):
                        best[key] = r
    per_model = {}
    for mid, cells in planned.items():
        cats = collections.defaultdict(lambda: [0, 0])
        for pk, cat in cells.items():
            r = best.get((mid, pk))
            if r is None:
                continue
            cats[cat][0] += bool(r.get('success')); cats[cat][1] += 1
            fam = cat.split('/')[0]
            cats[fam][0] += bool(r.get('success')); cats[fam][1] += 1
        done = sum(1 for pk in cells if (mid, pk) in best)
        per_model[mid] = dict(models[mid], planned=len(cells), done=done,
                              rates={k: {'success': v[0], 'n': v[1], 'rate': v[0] / v[1] if v[1] else None} for k, v in sorted(cats.items())})
    # aggregate over seeds per (fork, text level, subset)
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for mid, pm in per_model.items():
        for cat, v in pm['rates'].items():
            if v['rate'] is not None:
                agg[(pm['fork'], pm['text_level'], pm['subset'])][cat].append(v['rate'])
    summary = {}
    for (fork, lvl, sub), cats in sorted(agg.items()):
        summary['%s/%s/%s' % (fork, lvl, sub)] = {cat: {'mean': statistics.mean(v), 'sd': statistics.stdev(v) if len(v) > 1 else 0.0, 'seeds': len(v)}
                                                  for cat, v in sorted(cats.items())}
    out = {'groups': a.groups, 'models': per_model, 'by_condition': summary,
           'completeness': {'planned': sum(m['planned'] for m in per_model.values()), 'done': sum(m['done'] for m in per_model.values())}}
    json.dump(out, open(a.out, 'w'), indent=1)
    print('completeness', out['completeness'])
    for key, cats in summary.items():
        fam = 'PRO' if key.startswith('pro') else 'Plus'
        main_rate = cats.get(fam, {})
        print('%-28s %s %.1f%% (sd %.1f, %d seeds)' % (key, fam, 100 * main_rate.get('mean', float('nan')), 100 * main_rate.get('sd', float('nan')), main_rate.get('seeds', 0)))

if __name__ == '__main__':
    main()
