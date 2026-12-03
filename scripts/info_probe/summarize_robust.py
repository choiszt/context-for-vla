#!/usr/bin/env python3
"""Robustness of the per-content I(C) (2026-10-29): the all-episode runs under a shuffled-label control, two other fold
seeds, 4 / 16 bins and 7 / 31 leaves, against the main run.

  python3 scripts/info_probe/summarize_robust.py --main runs/info-probe/content-cpu --robust runs/info-probe/content-cpu-robust-s

Per environment and variant: the largest |I(C)| of any content under the shuffled control (should be about 0), and for
the other variants the Spearman correlation of I(C) over the content sets with the main run (one value per decision
label, then their median and minimum) and the largest absolute difference.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
VARIANTS = [('shuffle', '打乱标签'), ('seed1', '切分种子 1'), ('seed2', '切分种子 2'), ('bins4', '每轴 4 档'),
            ('bins16', '每轴 16 档'), ('leaves7', '树 7 叶'), ('leaves31', '树 31 叶')]


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1]) if len(x) > 2 and np.std(rx) and np.std(ry) else float('nan')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--main', default=str(ROOT / 'runs/info-probe/content-cpu'))
    ap.add_argument('--robust', default=str(ROOT / 'runs/info-probe/content-cpu-robust-s'))
    a = ap.parse_args()
    for env in ('libero', 'robomme', 'robocasa'):
        p = Path(a.main) / ('%s-all.json' % env)
        if not p.is_file():
            continue
        main = json.loads(p.read_text())
        print('## %s' % env)
        for v, name in VARIANTS:
            q = Path(a.robust) / ('%s-all-%s.json' % (env, v))
            if not q.is_file():
                print('- %s：待出' % name)
                continue
            r = json.loads(q.read_text())
            if v == 'shuffle':
                worst = max((abs(x['value']), t, k) for t, rec in r['targets'].items() for k, x in rec['V_text'].items())
                print('- %s：所有内容、所有标签里 |I(C)| 最大 %.3f（%s，%s）' % (name, worst[0], worst[1], worst[2]))
                continue
            rhos, diffs = [], []
            for t, rec in main['targets'].items():
                if t not in r['targets']:
                    continue
                keys = [k for k in rec['V_text'] if k in r['targets'][t]['V_text']]
                x = [rec['V_text'][k]['value'] for k in keys]
                y = [r['targets'][t]['V_text'][k]['value'] for k in keys]
                rhos.append(spearman(x, y))
                diffs.append(max(abs(i - j) for i, j in zip(x, y)))
            print('- %s：内容排序和主结果的秩相关 中位 %.2f、最低 %.2f；单格最大差 %.2f（%d 个标签）'
                  % (name, np.nanmedian(rhos), np.nanmin(rhos), max(diffs), len(rhos)))


if __name__ == '__main__':
    main()
