#!/usr/bin/env python3
"""Per-content information against the VLA's training data (2026-10-29): I(R) and I(C | R) with the C[0] checkpoints
trained on 10 / 25 / 50 / 100 % of the demonstrations (probe_content.py --protocol test on each shard's features).

  python3 scripts/info_probe/summarize_scale.py --scale runs/info-probe/content-cpu-scale-s \
      --full runs/info-probe/content-cpu-extra-s [--out runs/info-probe/content-cpu-scale-s/scale.md]

Per environment and decision label: I(R) and I(C | R) of every content set, the mean over the families that have the
share (in brackets the range over families); I(C) does not depend on the model and is given once. Values in nats per
decision point on the validation episodes.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
SHARES = [('d010', '10%'), ('d025', '25%'), ('d050', '50%'), ('d100', '100%')]
FAMS = {'libero': ('pi05', 'groot', 'hy', 'xvla', 'oft'), 'robomme': ('pi05', 'groot', 'hy', 'xvla', 'oft'),
        'robocasa': ('pi05', 'groot', 'hy')}
ENVS = [('libero', 'LIBERO'), ('robomme', 'RoboMME'), ('robocasa', 'RoboCasa365')]
TARGETS = {'libero': [('phase', '动作阶段'), ('target_delta', '到下一次抓放的位移'), ('holding', '是否抓着')],
           'robomme': [('target_delta', '到下一次抓放的位移'), ('move', '未来 10 步位移'), ('events_left', '剩余抓放次数')],
           'robocasa': [('subtask', '当前子任务序号'), ('events_left', '剩余抓放次数'), ('stage', '子任务阶段')]}


def load(path):
    return json.loads(path.read_text()) if path.is_file() else None


def cell(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return '—'
    m = sum(vals) / len(vals)
    return '%.2f' % m if len(vals) == 1 else '%.2f (%.2f–%.2f)' % (m, min(vals), max(vals))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scale', default=str(ROOT / 'runs/info-probe/content-cpu-scale-s'))
    ap.add_argument('--full', default=str(ROOT / 'runs/info-probe/content-cpu-extra-s'))
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    scale, full = Path(a.scale), Path(a.full)
    L = ['# 各数据量的 I(R) 与 I(C ∣ R)（自动生成）', '',
         '每格是有这一档存点的族的平均（括号里是各族的范围），单位 nats / 决策点，验证局。I(C) 与模型无关，只列一次。', '']
    for env, env_name in ENVS:
        runs = {}
        for fam in FAMS[env]:
            for share, _ in SHARES:
                p = (full / ('%s-%s.json' % (env, fam))) if share == 'd100' else (scale / ('%s-%s-%s.json' % (env, fam, share)))
                r = load(p)
                if r:
                    runs[(fam, share)] = r
        if not runs:
            continue
        L += ['## ' + env_name, '', '存点：' + '；'.join('%s %s' % (lab, '、'.join(f for f in FAMS[env] if (f, s) in runs))
                                                    for s, lab in SHARES), '']
        any_run = next(iter(runs.values()))
        sets = any_run['sets']
        for t, tname in TARGETS[env]:
            if t not in any_run['targets']:
                continue
            L += ['**%s**' % tname, '', '| | I(C) | ' + ' | '.join('I(C ∣ R) %s' % lab for _, lab in SHARES) + ' |',
                  '|---|---|' + '---|' * len(SHARES)]
            row = ['I(R) 模型特征本身', '—']
            for s, _ in SHARES:
                row.append(cell([runs[(f, s)]['targets'][t]['V_VL']['value'] for f in FAMS[env] if (f, s) in runs]))
            L.append('| ' + ' | '.join(row) + ' |')
            for k, s_meta in sets.items():
                vt = any_run['targets'][t]['V_text'][k]['value']
                row = ['%s' % s_meta['name'], '%.2f' % vt]
                for s, _ in SHARES:
                    row.append(cell([runs[(f, s)]['targets'][t]['V_extra'][k]['value'] for f in FAMS[env]
                                     if (f, s) in runs and k in runs[(f, s)]['targets'][t]['V_extra']]))
                L.append('| ' + ' | '.join(row) + ' |')
            L.append('')
    out = Path(a.out or (scale / 'scale.md'))
    out.write_text('\n'.join(L) + '\n')
    print(out)


if __name__ == '__main__':
    main()
