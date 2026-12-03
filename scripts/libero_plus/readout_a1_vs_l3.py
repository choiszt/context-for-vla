#!/usr/bin/env python3
"""Readout of the experiment record (2026-10-26): C[0,4]_F[P1] (A1) minus C[0] (L3) for pi0.5 LIBERO 100% final
checkpoints on LIBERO-PRO / LIBERO-Plus, episode by episode. Read-only; run on the dev host.

- Episodes are loaded with summarize_xmodel_perturbation.load (latest completed row per model and pairing key; smoke
  members never count). The A1 model and C[0] seed 0 are paired by pairing key: the same cell, the same settled start
  state (pairing_state_sha256 is checked) and the same noise per chunk.
- Difference per cell = success(A1) - success(C[0] s0); mean over the cells both have; 95% interval from a bootstrap
  stratified by task (cells resampled within each canonical instruction, 10,000 resamples, random.Random(0)).
- Scopes: PRO, PRO position, PRO environment, Plus, each of the 7 Plus dimensions (Language Instructions = the 78
  rewritten-instruction cells).
- C[0] seeds 1 and 2 are not paired; their success rates are printed as the seed-noise reference.
- A1 episodes ended because a goal object projected behind the camera (context_invalid) count as failures, as for L5;
  their number is reported.
  python3 scripts/libero_plus/readout_a1_vs_l3.py --out FILE.json [--a-model ...] [--b-model ...] [--groups ...]
"""
import argparse
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_xmodel_perturbation as S  # noqa: E402

A_MODEL = 'lad1014-u1-A1-d100-s0-k29999'
B_MODEL = 'lad0926-L3-d100-s0-k29999'
REFERENCE = ('lad0926-L3-d100-s1-k29999', 'lad0926-L3-d100-s2-k29999')
SCOPES = ['PRO', 'PRO/position', 'PRO/environment', 'Plus'] + ['Plus/' + c for c in (
    'Camera Viewpoints', 'Robot Initial States', 'Language Instructions', 'Light Conditions', 'Background Textures',
    'Sensor Noise', 'Objects Layout')]


def in_scope(fork, cat, scope):
    if scope == 'PRO':
        return fork == 'pro'
    if scope == 'Plus':
        return fork == 'plus'
    return cat == scope


def stratified_ci(diffs_by_task, n, seed=0):
    rng = random.Random(seed)
    strata = [v for v in diffs_by_task.values() if v]
    total = sum(len(v) for v in strata)
    boots = []
    for _ in range(n):
        s = 0.0
        for v in strata:
            s += sum(rng.choice(v) for _ in v)
        boots.append(s / total)
    boots.sort()
    return boots[int(0.025 * n)], boots[int(0.975 * n)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', default=S.ROOT)
    p.add_argument('--groups', nargs='*', help='default: the pi0.5 groups of section 5.10 + libplus-a1-*')
    p.add_argument('--a-model', default=A_MODEL)
    p.add_argument('--b-model', default=B_MODEL)
    p.add_argument('--include-running', action='store_true')
    p.add_argument('--bootstrap', type=int, default=10000)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    groups = a.groups or (list(S.PI05_GROUPS) + sorted(
        os.path.basename(os.path.dirname(x)) for x in __import__('glob').glob(os.path.join(a.root, 'runs', 'libplus-a1-*',
                                                                                           'group.json'))))
    models, planned, best, digests, members = S.load(a.root, groups, a.include_running)
    out = {'groups': groups, 'a_model': a.a_model, 'b_model': a.b_model, 'completeness': {}, 'scopes': {},
           'reference_seeds': {}, 'context_invalid': {}}
    for fork in ('pro', 'plus'):
        for mid in (a.a_model, a.b_model) + REFERENCE:
            key = ('pi05', fork, mid)
            cells = planned.get(key, {})
            done = sum(1 for pk in cells if key + (pk,) in best)
            out['completeness']['%s:%s' % (fork, mid)] = [done, len(cells)]
    rows = []
    mismatched_start = 0
    for fork in ('pro', 'plus'):
        ka, kb = ('pi05', fork, a.a_model), ('pi05', fork, a.b_model)
        for pk, cat in planned.get(ka, {}).items():
            ra, rb = best.get(ka + (pk,)), best.get(kb + (pk,))
            if ra is None or rb is None:
                continue
            if ra.get('pairing_state_sha256') != rb.get('pairing_state_sha256'):
                mismatched_start += 1
            rows.append({'fork': fork, 'cat': cat, 'task': ra.get('instruction') or rb.get('instruction'),
                         'a': bool(ra['success']), 'b': bool(rb['success']), 'invalid': bool(ra.get('context_invalid'))})
    out['paired_cells'] = len(rows)
    out['start_state_mismatches'] = mismatched_start
    for scope in SCOPES:
        sel = [r for r in rows if in_scope(r['fork'], r['cat'], scope)]
        if not sel:
            continue
        by_task = collections.defaultdict(list)
        for r in sel:
            by_task[r['task']].append(int(r['a']) - int(r['b']))
        diff = sum(int(r['a']) - int(r['b']) for r in sel) / len(sel)
        lo, hi = stratified_ci(by_task, a.bootstrap)
        out['scopes'][scope] = {'cells': len(sel), 'tasks': len(by_task), 'a_success': 100 * sum(r['a'] for r in sel) / len(sel),
                                'b_success': 100 * sum(r['b'] for r in sel) / len(sel), 'diff_pp': 100 * diff,
                                'ci95_pp': [100 * lo, 100 * hi],
                                'a_only': sum(r['a'] and not r['b'] for r in sel),
                                'b_only': sum(r['b'] and not r['a'] for r in sel),
                                'a_context_invalid': sum(r['invalid'] for r in sel)}
        ref = []
        for mid in (a.b_model,) + REFERENCE:
            vals = []
            for r in sel:
                pass
            key = ('pi05', 'pro' if scope.startswith('PRO') else 'plus', mid)
            got = [best.get(key + (pk,)) for pk, cat in planned.get(key, {}).items()
                   if in_scope(key[1], cat, scope)]
            got = [g for g in got if g is not None]
            ref.append(round(100 * sum(bool(g['success']) for g in got) / len(got), 1) if got else None)
        out['reference_seeds'][scope] = dict(zip((a.b_model,) + REFERENCE, ref))
    out['context_invalid']['a_total'] = sum(r['invalid'] for r in rows)
    with open(a.out, 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ('completeness', 'paired_cells', 'start_state_mismatches', 'context_invalid')},
                     ensure_ascii=False))
    print('| 范围 | cell | A 成功率 | B 成功率 | A−B（pp） | 95% 区间（按任务分层） | 只 A 成功 | 只 B 成功 | B 的 s0/s1/s2 |')
    print('|---|---|---|---|---|---|---|---|---|')
    for scope, v in out['scopes'].items():
        ref = '/'.join('—' if x is None else '%.1f' % x for x in out['reference_seeds'][scope].values())
        print('| %s | %d | %.1f | %.1f | %+.1f | [%+.1f, %+.1f] | %d | %d | %s |' % (
            scope, v['cells'], v['a_success'], v['b_success'], v['diff_pp'], v['ci95_pp'][0], v['ci95_pp'][1],
            v['a_only'], v['b_only'], ref))
    return 0


if __name__ == '__main__':
    sys.exit(main())
