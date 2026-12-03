#!/usr/bin/env python3
"""Fast read-only aggregation of completed W1/W2 eval units from per-shard out/summary.json (2026-10-02).

Same counting rules as scripts/dashboard/extract_data.py, but reads one summary.json per shard instead of every episode
file: only units whose shards all have completion.json count; tasks moved to OSMesa count only from their osmesa
shards. Unit score = mean over tasks of per-task success rate. Prints per (wave, mode, env, step, kind, subset,
condition) the seed-level mean and the per-seed values.

Usage on the dev host: python3 scripts/w1/fast_results.py [--json out.json]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import glob
import json
import os

ROOT = ('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT)
EVAL = os.path.join(ROOT, 'runs', 'w1-eval')


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def wave_of(run):
    for prefix in ('w3d50', 'w3d10', 'w3c', 'w3o', 'w2s', 'w2d', 'w2t', 'w1'):
        if run.startswith(prefix + '-'):
            return prefix
    return '?'


def shard_counts(shard_dir, env):
    """task -> (successes, completed) from the shard's summary.json."""
    s = load(os.path.join(shard_dir, 'out', 'summary.json')) or {}
    out = {}
    if env == 'robomme':
        for task, t in (s.get('per_task') or {}).items():
            out[task] = (int(t.get('success') or 0), int(t.get('completed') or 0))
    else:
        for task, t in (s.get('tasks') or {}).items():
            out[task] = (int(t.get('successes') or 0), int(t.get('complete') or 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json')
    a = ap.parse_args()
    runs = {}
    cells = collections.defaultdict(list)
    units_done = 0
    for unit_path in sorted(glob.glob(os.path.join(EVAL, 'units', '*.json'))):
        unit = load(unit_path) or {}
        shards = unit.get('shards') or []
        if not shards or not all(os.path.exists(os.path.join(EVAL, s['name'], 'completion.json')) for s in shards):
            continue
        run, step, env, kind = unit['unit'].split('/')
        if run not in runs:
            runs[run] = load(os.path.join(ROOT, 'runs', run, 'run.json')) or {}
        meta = runs[run]
        moved = set(unit.get('osmesa_tasks') or []) | {t for s in shards if s.get('render') == 'osmesa' for t in s.get('tasks', [])}
        per_task = collections.defaultdict(lambda: [0, 0])
        for s in shards:
            is_osm = s.get('render') == 'osmesa'
            planned = set(s.get('tasks') or [])
            for task, (k, n) in shard_counts(os.path.join(EVAL, s['name']), env).items():
                if (planned and task not in planned) or (task in moved and not is_osm):
                    continue
                per_task[task][0] += k
                per_task[task][1] += n
        rates = [k / n for k, n in per_task.values() if n]
        if not rates:
            continue
        units_done += 1
        key = (wave_of(run), meta.get('mode'), env, int(step.lstrip('k')), kind, meta.get('subset'), meta.get('condition'))
        cells[key].append((meta.get('seed'), sum(rates) / len(rates), sum(n for _, n in per_task.values())))
    print('complete units:', units_done)
    rows = []
    for key in sorted(cells, key=lambda k: tuple(str(x) for x in k)):
        vals = sorted(cells[key], key=lambda v: (v[0] is None, v[0]))
        mean = sum(v[1] for v in vals) / len(vals)
        rows.append({'wave': key[0], 'mode': key[1], 'env': key[2], 'step': key[3], 'kind': key[4], 'subset': key[5],
                     'condition': key[6], 'mean': round(mean, 4), 'seeds': [[v[0], round(v[1], 4), v[2]] for v in vals]})
        print('%-4s %-9s %-9s k%-6d %-5s %-5s %-8s %5.1f%%  n=%d  %s' % (key[0], key[1], key[2], key[3], key[4], key[5],
              key[6], 100 * mean, len(vals), ' '.join('s%s:%.1f' % (v[0], 100 * v[1]) for v in vals)))
    if a.json:
        json.dump({'rows': rows, 'complete_units': units_done}, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
