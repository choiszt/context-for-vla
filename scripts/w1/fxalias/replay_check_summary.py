#!/usr/bin/env python3
"""Summary of the state-level replay check (replay_b5log_fxref_check.py results; read-only, 2026-10-11).

Per episode result: status ok (v2 replay reproduced the recorded fields on every chunk) / replay_diverged /
scene_mismatch / error; pass (and v2.1 == renamed v2 on every chunk); the chunks where v2.1 differs from the renamed
v2 text (fixture-order ties).  Prints counts per task and the listed differences.

usage: replay_check_summary.py RESULTS_DIR PLAN.json OUT.json
"""
import collections
import json
import sys
from pathlib import Path


def main():
    res_dir, plan_path, out_path = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    plan = json.load(open(plan_path))
    want = {x['file']: x for x in plan['episodes']}
    rows = []
    for f in sorted(res_dir.glob('*.result.json')):
        try:
            rows.append(json.load(open(f)))
        except ValueError:
            continue
    done = {r['file'] for r in rows}
    by = collections.defaultdict(collections.Counter)
    diffs = []
    for r in rows:
        t = r.get('task') or want.get(r['file'], {}).get('task')
        c = by[t]
        c['episodes'] += 1
        c[r.get('status')] += 1
        c['pass'] += bool(r.get('pass'))
        c['chunks'] += r.get('chunks') or 0
        c['alias_chunks'] += r.get('alias_chunks') or 0
        if r.get('status') == 'ok':
            c['fixed_vs_rename_diff_episodes'] += bool(r.get('fixed_vs_rename_mismatch'))
            c['fixed_vs_rename_diff_chunks'] += len(r.get('fixed_vs_rename_mismatch') or [])
            for chunk, ren, fixed in (r.get('fixed_vs_rename_mismatch') or [])[:3]:
                diffs.append({'file': r['file'], 'task': t, 'chunk': chunk, 'renamed_v2': ren, 'v21': fixed})
        if r.get('status') == 'replay_diverged':
            c['first_divergence_chunk_sum'] += (r.get('legacy_mismatch') or [[0]])[0][0]
    out = {'planned': len(want), 'finished': len(rows), 'missing': sorted(set(want) - done)[:50],
           'by_task': {t: dict(c) for t, c in sorted(by.items())}, 'differences': diffs[:60]}
    json.dump(out, open(out_path, 'w'), indent=1)
    print('planned %d finished %d' % (len(want), len(rows)))
    for t, c in sorted(by.items()):
        print('%-20s %s' % (t, dict(c)))
    for d in diffs[:10]:
        print('DIFF', d['task'], d['chunk'], json.dumps(d['renamed_v2'])[:160], '|', json.dumps(d['v21'])[:160])


if __name__ == '__main__':
    main()
