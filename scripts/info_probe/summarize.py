#!/usr/bin/env python3
"""Tables of the information probes (2026-10-29): reads runs/info-probe/probe-results/*.json, writes markdown.

  python3 scripts/info_probe/summarize.py [--out runs/info-probe/summary.md]

Main table: per environment and family (100 % data, C[0] features), per target: CE of the baseline B, V_VL with its
95 % interval, the blank-image and shuffled-label controls of V_VL, and V_extra per text condition (new names). Scale
table: V_VL per data share. Values in nats per decision point; actions = summed code length of the action tokens.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RES = ROOT / 'runs/info-probe/probe-results'
ENVS = [('libero', 'LIBERO'), ('robomme', 'RoboMME'), ('robocasa', 'RoboCasa365')]
FAMS = [('pi05', 'π0.5'), ('groot', 'GR00T'), ('hy', 'Hy'), ('xvla', 'X-VLA'), ('oft', 'OFT')]
NAMES = {'libero': {'L4': 'C[0,10,11]', 'L5': 'C[0,2,5,10,11,12]', 'L5N': 'C[0,2,5,10,11,12]∅'},
         'robomme': {'I+P': 'C[0,5]', 'I+M': 'C[0,6,7]_F[P2]', 'I+PM': 'C[0,5,6,7]_F[P2]', 'N': 'C[0,5,6,7]∅'},
         'robocasa': {'I+P': 'C[0,5]', 'I+M': 'C[0,6]_F[P0]', 'I+PM': 'C[0,5,6]_F[P0]', 'N': 'C[0,5,6]∅'}}
NOT_RUN = {('robocasa', 'xvla'), ('robocasa', 'oft')}


def load(name):
    p = Path(RES) / (name + '.json')
    return json.loads(p.read_text()) if p.is_file() else None


def v(rec, key='V_VL'):
    if not rec:
        return '待出'
    x = rec[key]
    return '%.3f [%.3f, %.3f]' % (x['value'], x['ci95'][0], x['ci95'][1])


def main():
    global RES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(ROOT / 'runs/info-probe/summary.md'))
    ap.add_argument('--res', default=str(RES), help='probe results directory')
    a = ap.parse_args()
    RES = a.res
    lines = ['# 信息量探针结果（自动生成）', '',
             '单位：每个决策点的 nats；actions 是动作 token 的分解码长之和。区间是任务 → 局的自助 95% 区间。', '']
    for env, env_name in ENVS:
        lines += ['## ' + env_name, '']
        for fam, fam_name in FAMS:
            if (env, fam) in NOT_RUN:
                lines += ['### %s：不做（RoboCasa365 上不维护）' % fam_name, '']
                continue
            shard = 'ipx-%s-%s-d100' % (fam, env)
            main, blank, shuf = load(shard), load(shard + '-blank'), load(shard + '-shuffle')
            lines += ['### ' + fam_name, '']
            if not main:
                lines += ['待出', '']
                continue
            conds = list(next(iter(main['targets'].values())).get('by_condition', {}))
            head = ['目标', 'CE(B)', 'V_VL', '黑图 V_VL', '打乱 V_VL'] + ['V_extra ' + NAMES[env].get(c, c) for c in conds]
            lines += ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
            for t, rec in main['targets'].items():
                row = [t, '%.3f' % rec['ce']['B'], v(rec),
                       v((blank or {}).get('targets', {}).get(t)), v((shuf or {}).get('targets', {}).get(t))]
                row += [v(rec['by_condition'][c], 'V_extra') for c in conds]
                lines.append('| ' + ' | '.join(row) + ' |')
            lines += ['', '测试帧 %d（%d 局）；R 维数 %d。' % (main['n']['test'], main['n']['test_episodes'],
                                                         main['dims']['R']), '']
        lines += ['### 数据量（V_VL）', '', '| 族 | 目标 | 10% | 25% | 50% | 100% |', '|---|---|---|---|---|---|']
        for fam, fam_name in FAMS:
            if (env, fam) in NOT_RUN:
                continue
            recs = {d: load('ipx-%s-%s-%s' % (fam, env, d)) for d in ('d010', 'd025', 'd050', 'd100')}
            targets = sorted({t for r in recs.values() if r for t in r['targets']})
            for t in targets:
                cells = [v((recs[d] or {}).get('targets', {}).get(t)) if recs[d] else '待出 / 无存点'
                         for d in ('d010', 'd025', 'd050', 'd100')]
                lines.append('| %s | %s | %s |' % (fam_name, t, ' | '.join(cells)))
        lines.append('')
    Path(a.out).write_text('\n'.join(lines) + '\n')
    print(a.out)


if __name__ == '__main__':
    main()
