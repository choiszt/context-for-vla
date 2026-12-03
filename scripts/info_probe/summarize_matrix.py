#!/usr/bin/env python3
"""Information per content, per VLA and per task (2026-10-29). One number per cell: the information about the three
action-level labels added up (where the gripper goes next relative to now, the next 10 steps, the grasp / release
events left); they overlap, so the sum over-counts what they share and is a summary, not a joint information.

  python3 scripts/info_probe/summarize_matrix.py [--out runs/info-probe/content-cpu/matrix.md]

I(C): every episode (runs/info-probe/content-cpu/<env>-all.npz), per task from the per-frame cross-entropies.
I(C | R): validation episodes, each family's 100 % C[0] features (content-cpu-extra-s/, else content-stacked/).
Writes markdown (per content x VLA; per content x task) and a CSV with every (env, task, content, VLA) cell.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RUNS = ROOT / 'runs/info-probe'
LABELS = ('target_delta', 'move', 'events_left')
FAMS = {'libero': ('pi05', 'groot', 'hy', 'xvla', 'oft'), 'robomme': ('pi05', 'groot', 'hy', 'xvla', 'oft'),
        'robocasa': ('pi05', 'groot', 'hy')}
FAM_NAME = {'pi05': 'π0.5', 'groot': 'GR00T', 'hy': 'Hy', 'xvla': 'X-VLA', 'oft': 'OFT'}
ENVS = [('libero', 'LIBERO'), ('robomme', 'RoboMME'), ('robocasa', 'RoboCasa365')]


def per_frame(z, sname):
    """Summed per-frame CE of the action-level labels for one input set; None if a label is missing."""
    keys = ['%s|%s' % (t, sname) for t in LABELS]
    return sum(z[k] for k in keys) if all(k in z.files for k in keys) else None


def gain(z, a, b, rows=None):
    x, y = per_frame(z, a), per_frame(z, b)
    if x is None or y is None:
        return None
    w = z['_weight']
    if rows is not None:
        x, y, w = x[rows], y[rows], w[rows]
    return float(np.average(x - y, weights=w)) if w.sum() > 0 else None


def family_run(env, fam):
    for d in ('content-cpu-extra-s', 'content-stacked'):
        p = RUNS / d / ('%s-%s' % (env, fam))
        if Path(str(p) + '.json').is_file() and Path(str(p) + '.npz').is_file():
            return json.loads(Path(str(p) + '.json').read_text()), np.load(str(p) + '.npz', allow_pickle=True), d
    return None, None, None


def fmt(v):
    return '—' if v is None else '%.2f' % v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(RUNS / 'content-cpu/matrix.md'))
    a = ap.parse_args()
    L = ['# 每种内容 × 每个 VLA × 每个任务的信息量（自动生成）', '',
         '一格一个数：去哪（到下一次抓放的位移）、接下来 10 步、还剩几次三个标签的信息量相加，单位 nats / 决策点。'
         'I(C) 用全部局，与模型无关；I(C ∣ R) 用验证局，各 VLA 自己 100% C[0] 存点的特征。', '']
    rows_csv = []
    for env, env_name in ENVS:
        j = json.loads((RUNS / 'content-cpu' / ('%s-all.json' % env)).read_text())
        z = np.load(RUNS / 'content-cpu' / ('%s-all.npz' % env), allow_pickle=True)
        sets = {k: s for k, s in j['sets'].items() if s['kind'] != 'combo' or env == 'robomme' and k == 'C01234567'}
        fam = {f: family_run(env, f) for f in FAMS[env]}
        have = [f for f in FAMS[env] if fam[f][0] is not None]
        L += ['## ' + env_name, '', '### 每种内容 × 每个 VLA', '',
              '| 文字 | I(C) | ' + ' | '.join('I(C ∣ R) %s' % FAM_NAME[f] for f in FAMS[env]) + ' |',
              '|---|---|' + '---|' * len(FAMS[env])]
        for k, s in sets.items():
            row = [s['name'], fmt(gain(z, 'B', 'B+T|' + k))]
            for f in FAMS[env]:
                fj, fz, _ = fam[f]
                row.append(fmt(gain(fz, 'B+R', 'B+R+T|' + k)) if fj is not None and k in fj['sets'] else '待出')
            L.append('| ' + ' | '.join(row) + ' |')
        vl = ['I(R) 模型特征本身', '—'] + [fmt(gain(fam[f][1], 'B', 'B+R')) if fam[f][0] is not None else '待出'
                                          for f in FAMS[env]]
        L += ['| ' + ' | '.join(vl) + ' |', '']
        tasks = sorted(set(z['_task'].tolist()))
        keys = [k for k in sets if sets[k]['kind'] in ('single', 'combo')] + [k for k in sets if sets[k]['kind'] == 'precision']
        L += ['### 每个任务的 I(C)', '', '| 任务 | ' + ' | '.join(sets[k]['name'] for k in keys) + ' |',
              '|---|' + '---|' * len(keys)]
        for t in tasks:
            rows = z['_task'] == t
            L.append('| %s | %s |' % (t, ' | '.join(fmt(gain(z, 'B', 'B+T|' + k, rows)) for k in keys)))
            for k in sets:
                rows_csv.append([env, t, sets[k]['name'], 'I(C)', gain(z, 'B', 'B+T|' + k, rows)])
                for f in have:
                    fj, fz, _ = fam[f]
                    if k in fj['sets']:
                        fr = fz['_task'] == t
                        rows_csv.append([env, t, sets[k]['name'], 'I(C|R) ' + FAM_NAME[f],
                                         gain(fz, 'B+R', 'B+R+T|' + k, fr) if fr.any() else None])
        L.append('')
    Path(a.out).write_text('\n'.join(L) + '\n')
    with open(Path(a.out).with_suffix('.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['env', 'task', 'content', 'measure', 'nats_per_decision_point'])
        for r in rows_csv:
            w.writerow(r[:4] + ['' if r[4] is None else '%.4f' % r[4]])
    print(a.out)


if __name__ == '__main__':
    main()
