#!/usr/bin/env python3
"""Feature information of the per-condition models, I_feat (2026-10-30; a project note
section 13). Dev host, CPU, about a minute; no model, no job.

For every cell of frames-v1/feat-plan.json it reads the readout of the model trained with condition C
(content-cpu-feat-s/<env>-<family>-<tag>) and that of the same family's 100 % C[0] model (content-cpu-extra-s/
<env>-<family>; same frames, folds, seed and B, checked), and per label
  I_feat(C) = CE(Y | B, R_C[0]) - CE(Y | B, R_C) = V_VL(C) - V_VL(C[0])
as the weighted mean of the per-frame differences, with a paired task -> episode bootstrap (probe.bootstrap).
Labels target_delta, move, events_left and their sum (sum3). Next to it: V_VL of both, the text-only I(C) of the same
condition where section 12 has it (protocol all, so other frames than I_feat), and the success rates of both runs
from the registry. Two seed-0 runs of one condition (tag suffix -<wave>) give the noise floor: the difference of
their V_VL, same bootstrap. Where the other C[0] seeds of ip_job.SEEDS have readouts (content-cpu-seeds-s), it adds
each seed's V_VL and its difference to seed 0, and per cell I_feat against the seed mean (per frame, the mean CE
of all C[0] seeds), I_feat_seedmean.

  python3 scripts/info_probe/feat_table.py      -> runs/info-probe/feat-table.json, feat-table.tsv
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path.insert(0, str(ROOT / 'scripts/info_probe'))
from probe import bootstrap  # noqa: E402
import build_contents  # noqa: E402
import ip_job  # noqa: E402

JOB = ROOT / 'runs/info-probe'
SEEDS = JOB / 'content-cpu-seeds-s'
PLAN = JOB / 'frames-v1/feat-plan.json'
REGISTRY = ROOT / 'registry/runs.jsonl'
LABELS = ('target_delta', 'move', 'events_left')


def load(prefix):
    return json.loads(Path(str(prefix) + '.json').read_text()), np.load(str(prefix) + '.npz')


def diff(za, zb, sa, sb, labels):
    """Per-frame CE(za, sa) - CE(zb, sb) summed over labels."""
    return sum(za['%s|%s' % (t, sa)].astype(np.float64) - zb['%s|%s' % (t, sb)].astype(np.float64) for t in labels)


def stat(d, z, boot):
    w = z['_weight']
    return {'value': round(float(np.average(d, weights=w)), 4), 'ci95': bootstrap(d, z['_task'], z['_episode'], w, boot)}


def same_rows(za, zb):
    return all(np.array_equal(za[k], zb[k]) for k in ('_task', '_episode', '_weight'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--out', default=str(JOB / 'feat-table'))
    a = ap.parse_args()
    plan = json.loads(PLAN.read_text())
    reg = {r['run_id']: r for r in map(json.loads, REGISTRY.open()) if r.get('row_type') == 'train'}
    key_of = {(env, s[2]): s[0] for env, sets in build_contents.SETS.items() for s in sets}
    key_of.update({(env, s[2]): s[0] for g in build_contents.GROUPS.values() for env, sets in g.items() for s in sets})
    text = {}
    for env in ('libero', 'robomme', 'robocasa'):
        for p in [JOB / 'content' / ('%s-all.json' % env)] + sorted(JOB.glob('content-cpu-variants-s/%s-all-*.json' % env)):
            j = json.loads(p.read_text())
            for k in j['sets']:
                vt = {t: j['targets'][t]['V_text'][k]['value'] for t in LABELS if k in j['targets'].get(t, {}).get('V_text', {})}
                if len(vt) == len(LABELS):
                    text.setdefault((env, k), dict(vt, sum3=round(sum(vt.values()), 4), source=p.name))
    base, rows, problems, seeds, c0_mean = {}, [], [], [], {}
    for fam, env in sorted({(c['family'], c['env']) for c in plan['cells']} | set(ip_job.SEEDS)):
        run_id = next(r for d, r, _ in ip_job.CELLS[(fam, env)] if d == 'd100')
        base[(fam, env)] = (run_id,) + load(JOB / 'content-cpu-extra-s' / ('%s-%s' % (env, fam)))
        _, j0, z0 = base[(fam, env)]
        got = []
        for tag, run, _ in ip_job.SEEDS.get((fam, env), []):
            prefix = SEEDS / ('%s-%s-%s' % (env, fam, tag))
            if not Path(str(prefix) + '.npz').is_file():
                continue
            js, zs = load(prefix)
            if not same_rows(z0, zs) or any(abs(j0['targets'][t]['ce']['B'] - js['targets'][t]['ce']['B']) > 1e-3
                                            for t in LABELS):
                problems.append({'cell': prefix.name, 'problem': 'rows or B differ from the C[0] readout'})
                continue
            got.append(zs)
            seeds.append({'env': env, 'family': fam, 'tag': tag, 'run_id': run,
                          **{t: {'V_VL': round(float(np.average(diff(zs, zs, 'B', 'B+R', labels), weights=zs['_weight'])), 4),
                                 'vs_s0': stat(diff(z0, zs, 'B+R', 'B+R', labels), zs, a.boot)}
                             for t, labels in [(t, (t,)) for t in LABELS] + [('sum3', LABELS)]}})
        if got:
            c0_mean[(fam, env)] = {t: np.mean([z['%s|B+R' % t].astype(np.float64) for z in [z0] + got], axis=0)
                                   for t in LABELS}
            c0_mean[(fam, env)]['n_seeds'] = 1 + len(got)
    for c in plan['cells']:
        fam, env = c['family'], c['env']
        c0_run, j0, z0 = base[(fam, env)]
        prefix = JOB / 'content-cpu-feat-s' / ('%s-%s-%s' % (env, fam, c['tag']))
        if not Path(str(prefix) + '.npz').is_file():
            problems.append({'cell': prefix.name, 'problem': 'no readout'})
            continue
        j1, z1 = load(prefix)
        if not same_rows(z0, z1) or any(abs(j0['targets'][t]['ce']['B'] - j1['targets'][t]['ce']['B']) > 1e-3 for t in LABELS):
            problems.append({'cell': prefix.name, 'problem': 'rows or B differ from the C[0] readout'})
            continue
        row = {k: c.get(k) for k in ('env', 'family', 'tag', 'condition', 'name', 'kind', 'batch', 'run_id', 'step')}
        r1, r0 = reg.get(c['run_id'], {}), reg.get(c0_run, {})
        row.update(c0_run=c0_run, success=r1.get('headline_success'), success_c0=r0.get('headline_success'),
                   klass=r1.get('class'), n=j1['n'])
        if row['success'] is not None and row['success_c0'] is not None:
            row['d_success'] = round(row['success'] - row['success_c0'], 2)
        for t in LABELS + ('sum3',):
            labels = LABELS if t == 'sum3' else (t,)
            row[t] = {'I_feat': stat(diff(z0, z1, 'B+R', 'B+R', labels), z1, a.boot),
                      'V_VL': round(float(np.average(diff(z1, z1, 'B', 'B+R', labels), weights=z1['_weight'])), 4),
                      'V_VL_c0': round(float(np.average(diff(z0, z0, 'B', 'B+R', labels), weights=z0['_weight'])), 4)}
            if (fam, env) in c0_mean:
                m = c0_mean[(fam, env)]
                d = sum(m[x] - z1['%s|B+R' % x].astype(np.float64) for x in labels)
                row[t]['I_feat_seedmean'] = dict(stat(d, z1, a.boot), n_seeds=m['n_seeds'])
        row['I_text'] = text.get((env, key_of.get((env, c['condition']), c['condition'])))
        rows.append(row)
    pairs = []
    for (env, fam, cond) in sorted({(r['env'], r['family'], r['condition']) for r in rows}):
        same = [r for r in rows if (r['env'], r['family'], r['condition']) == (env, fam, cond)]
        for i in range(1, len(same)):
            za = load(JOB / 'content-cpu-feat-s' / ('%s-%s-%s' % (env, fam, same[0]['tag'])))[1]
            zb = load(JOB / 'content-cpu-feat-s' / ('%s-%s-%s' % (env, fam, same[i]['tag'])))[1]
            pairs.append({'env': env, 'family': fam, 'condition': cond, 'a': same[0]['run_id'], 'b': same[i]['run_id'],
                          **{t: stat(diff(zb, za, 'B+R', 'B+R', LABELS if t == 'sum3' else (t,)), za, a.boot)
                             for t in LABELS + ('sum3',)}})
    out = {'at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'by': 'scripts/info_probe/feat_table.py',
           'definition': 'I_feat = CE(Y|B,R_C0) - CE(Y|B,R_C), nats per decision point, validation episodes; '
                         'pairs: V_VL(a) - V_VL(b) of two seed-0 runs of one condition',
           'boot': a.boot, 'registry_updated': max((r.get('updated_at') or '' for r in reg.values()), default=None),
           'baselines': {'%s/%s' % k: v[0] for k, v in base.items()},
           'cells': rows, 'pairs': pairs, 'seeds': seeds, 'problems': problems}
    Path(a.out + '.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')
    cols = ['env', 'family', 'tag', 'condition', 'name', 'batch', 'success', 'success_c0', 'd_success']
    with open(a.out + '.tsv', 'w') as fh:
        fh.write('\t'.join(cols + ['I_feat_sum3', 'lo', 'hi', 'V_VL', 'V_VL_c0'] +
                           ['I_feat_' + t for t in LABELS] + ['I_text_sum3', 'I_feat_seedmean_sum3']) + '\n')
        for r in rows:
            s = r['sum3']
            fh.write('\t'.join([str(r.get(k)) for k in cols] +
                               [str(s['I_feat']['value']), str(s['I_feat']['ci95'][0]), str(s['I_feat']['ci95'][1]),
                                str(s['V_VL']), str(s['V_VL_c0'])] +
                               [str(r[t]['I_feat']['value']) for t in LABELS] +
                               [str((r['I_text'] or {}).get('sum3')),
                                str(s.get('I_feat_seedmean', {}).get('value'))]) + '\n')
    print(json.dumps({'cells': len(rows), 'pairs': len(pairs), 'seeds': len(seeds), 'problems': problems, 'out': a.out}))


if __name__ == '__main__':
    main()
