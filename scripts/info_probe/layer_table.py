#!/usr/bin/env python3
"""Every depth on its own (CPU only; no model).

Reads the read-outs of the per-layer set (content-cpu-layers-s/<env>-<family>-<tag>-<tap>, B and B+R_tap only;
taps img0-3 / txt0-3 / head, OFT also vis) and per label (target_delta, move, events_left and their sum sum3):
  I(tap)         = CE(B) - CE(B + R_tap)                         every cell
  I_feat(tap)    = CE(B + R_C[0],tap) - CE(B + R_C,tap)          text cells, against the same family's C[0] (d100) at
                                                                 the same tap; the frozen C[0,5,6,7] against the
                                                                   frozen C[0]
  delta_img[k]   = I(img_k) - I(head)                            C[0] cells: > 0 when the image tokens at depth k carry
                                                                 what the tokens the action head reads do not
  delta_txt[k]   = I_feat(txt_k) - I_feat(head)                  text cells, the same for the text's information
as weighted means of per-frame differences. One task -> episode bootstrap per environment (probe.bootstrap's scheme;
the frames and folds are the same for every family), its draws shared by every tap and cell, so differences between
taps and cells are paired. Intervals 95 %, and 98.75 % for the deltas (Bonferroni over the 4 depths). Rows and B are
checked equal to the cell's C[0] readout.

  python3 scripts/info_probe/layer_table.py      -> runs/info-probe/layer-table.json, layer-table.txt
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import datetime
import json
from pathlib import Path

import numpy as np

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
JOB = ROOT / 'runs/info-probe'
LAYERS = JOB / 'content-cpu-layers-s'
LABELS = ('target_delta', 'move', 'events_left')
NAMES = {'d100': 'C[0]', 'd100-L4': 'C[0,10,11]', 'd100-L5': 'C[0,2,5,10,11,12]', 'd100-IPM': 'C[0,5,6,7]_F[P2]',
         'd100-IM': 'C[0,6,7]_F[P2]', 'd100-IStxy': 'C[0,10,11,12]_F[P2]', 'd100-frozen': 'C[0] +frozen',
         'd100-IPM-frozen': 'C[0,5,6,7]_F[P2] +frozen',
         # RoboCasa365 (the corrected C[0,5,6]_F[P0] retraining of each family, C[0,10,11,12], C[0,1])
         'd100-IPM-w6rf': 'C[0,5,6]_F[P0]', 'd100-IPM-g16rf': 'C[0,5,6]_F[P0]', 'd100-IPM-hyrf': 'C[0,5,6]_F[P0]',
         'd100-ISt': 'C[0,10,11,12]', 'd100-IStep': 'C[0,1]'}
BASE = {'d100-IPM-frozen': 'd100-frozen'}   # text cell -> its C[0]; default d100
TAPS = ('vis', 'img0', 'img1', 'img2', 'img3', 'txt0', 'txt1', 'txt2', 'txt3', 'head')


def load(prefix):
    return json.loads(Path(str(prefix) + '.json').read_text()), np.load(str(prefix) + '.npz')


def ce(z, label, s):
    labels = LABELS if label == 'sum3' else (label,)
    return sum(z['%s|%s' % (t, s)].astype(np.float64) for t in labels)


class Boot:
    """Task -> episode resampling as probe.bootstrap, the same draws for every per-frame array of one environment."""

    def __init__(self, z, reps, seed=0):
        task, episode, self.w = z['_task'], z['_episode'], z['_weight'].astype(np.float64)
        self.rows = (task, episode, z['_weight'])
        self.eps, self.inv = np.unique(episode, return_inverse=True)
        ep_task = np.array([task[episode == e][0] for e in self.eps])
        tasks = np.unique(ep_task)
        members = [np.where(ep_task == t)[0] for t in tasks]
        rng = np.random.default_rng(seed)
        self.draws = [np.concatenate([members[i][rng.integers(0, len(members[i]), len(members[i]))]
                                      for i in rng.integers(0, len(tasks), len(tasks))]) for _ in range(reps)]
        self.den = np.bincount(self.inv, weights=self.w, minlength=len(self.eps))

    def stat(self, d, levels=(95,)):
        num = np.bincount(self.inv, weights=d * self.w, minlength=len(self.eps))
        s = np.array([num[i].sum() / self.den[i].sum() for i in self.draws])
        out = {'value': round(float(np.sum(d * self.w) / self.w.sum()), 4)}
        for lv in levels:
            out['ci%s' % str(lv).replace('.', '')] = [round(float(v), 4) for v in
                                                       np.percentile(s, [(100 - lv) / 2, 100 - (100 - lv) / 2])]
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--out', default=str(JOB / 'layer-table'))
    a = ap.parse_args()
    cells, problems = {}, []
    for p in sorted(LAYERS.glob('*.npz')):
        parts = p.stem.split('-')
        env, fam, tap, tag = parts[0], parts[1], parts[-1], '-'.join(parts[2:-1])
        if not Path(str(p.with_suffix('')) + '.json').is_file():
            continue
        cells.setdefault((env, fam, tag), {})[tap] = load(p.with_suffix(''))
    boots, rows = {}, []
    for (env, fam, tag), taps in sorted(cells.items()):
        base_tag = None if tag in ('d100', 'd100-frozen') else BASE.get(tag, 'd100')
        base = cells.get((env, fam, base_tag)) if base_tag else None
        ref = (base or taps)[sorted(base or taps)[0]][1]
        bad = [t for t, (_, z) in taps.items()
               if not all(np.array_equal(z[k], ref[k]) for k in ('_task', '_episode', '_weight'))
               or any(not np.allclose(ce(z, x, 'B'), ce(ref, x, 'B')) for x in LABELS)]
        if bad:
            problems.append({'cell': '%s-%s-%s' % (env, fam, tag), 'taps': bad, 'problem': 'rows or B differ'})
            continue
        if env not in boots:
            boots[env] = Boot(ref, a.boot)
        bt = boots[env]
        if not all(np.array_equal(u, ref[k]) for u, k in zip(bt.rows, ('_task', '_episode', '_weight'))):
            problems.append({'cell': '%s-%s-%s' % (env, fam, tag), 'problem': "rows differ from the environment's"})
            continue
        row = {'env': env, 'family': fam, 'tag': tag, 'name': NAMES.get(tag, tag), 'base': base_tag,
               'taps': [t for t in TAPS if t in taps], 'I': {}, 'I_feat': {}, 'delta_img': {}, 'delta_txt': {}}
        for x in LABELS + ('sum3',):
            row['I'][x] = {t: bt.stat(ce(taps[t][1], x, 'B') - ce(taps[t][1], x, 'B+R')) for t in row['taps']}
            if 'head' in taps and not base_tag:
                row['delta_img'][x] = {t: bt.stat(ce(taps['head'][1], x, 'B+R') - ce(taps[t][1], x, 'B+R'),
                                                  (95, 98.75))
                                       for t in row['taps'] if t.startswith('img') or t == 'vis'}
            if base:
                shared = [t for t in row['taps'] if t in base]
                row['I_feat'][x] = {t: bt.stat(ce(base[t][1], x, 'B+R') - ce(taps[t][1], x, 'B+R')) for t in shared}
                if 'head' in shared:
                    row['delta_txt'][x] = {
                        t: bt.stat((ce(base[t][1], x, 'B+R') - ce(taps[t][1], x, 'B+R'))
                                   - (ce(base['head'][1], x, 'B+R') - ce(taps['head'][1], x, 'B+R')), (95, 98.75))
                        for t in shared if t.startswith('txt') or t.startswith('img')}
        missing = [t for t in TAPS if t not in taps and not (t == 'vis' and fam != 'oft')]
        if missing:
            row['missing_taps'] = missing
        rows.append(row)
    out = {'at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'by': 'scripts/info_probe/layer_table.py',
           'definition': 'I = CE(B) - CE(B+R_tap); I_feat = CE(B+R_C0,tap) - CE(B+R_C,tap); deltas paired per frame; '
                         'nats per decision point, validation episodes, task -> episode bootstrap',
           'boot': a.boot, 'cells': rows, 'problems': problems}
    Path(a.out + '.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')
    lines = []
    for r in rows:
        lines.append('== %s %s %s (%s)%s' % (r['env'], r['family'], r['name'], r['tag'],
                                             '  missing %s' % r['missing_taps'] if r.get('missing_taps') else ''))
        for x in LABELS + ('sum3',):
            seg = ['I %s' % x] + ['%s %.3f' % (t, r['I'][x][t]['value']) for t in r['taps']]
            lines.append('  ' + ' | '.join(seg))
            if r['I_feat'].get(x):
                lines.append('  ' + ' | '.join(['I_feat %s' % x] + ['%s %.3f [%.3f, %.3f]' % (
                    t, v['value'], v['ci95'][0], v['ci95'][1]) for t, v in r['I_feat'][x].items()]))
            for k in ('delta_img', 'delta_txt'):
                if r[k].get(x):
                    lines.append('  ' + ' | '.join(['%s %s' % (k, x)] + ['%s %.3f [%.3f, %.3f]' % (
                        t, v['value'], v['ci9875'][0], v['ci9875'][1]) for t, v in r[k][x].items()]))
    Path(a.out + '.txt').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'cells': len(rows), 'problems': problems, 'out': a.out}))


if __name__ == '__main__':
    main()
