#!/usr/bin/env python3
"""RoboCasa control_mode from the base command (2026-11-07, Context-for-VLA; read-only).

  robocasa_mode_rule.py RELEASE [--rows 400000]

NEO does not output a[11] (control_mode): the server derives it from the base command it outputs. This measures, on
d100 training rows (whole random episodes), how a[11] relates to m = max |a[7:10]| (the base command in its own units):
the share of base-mode (+1) and arm-mode (-1) rows above each threshold, and the arm command in each mode, so the rule
"mode = +1 iff m >= threshold" is stated with its agreement on the demonstrations."""
import json
import sys
from pathlib import Path

import numpy as np


def main():
    release = Path(sys.argv[1])
    rows = int(sys.argv[sys.argv.index('--rows') + 1]) if '--rows' in sys.argv else 400000
    episodes = [e for e in json.loads((release / 'episodes.json').read_text())
                if e['role'] == 'train' and 'd100' in e['subsets']]
    ac = np.load(release / 'actions.npy', mmap_mode='r')
    rng = np.random.default_rng(11)
    parts, n = [], 0
    for i in rng.permutation(len(episodes)):
        e = episodes[i]
        parts.append(np.asarray(ac[e['start']:e['end']], np.float64))
        n += e['end'] - e['start']
        if n >= rows:
            break
    A = np.concatenate(parts)
    mode, m = A[:, 11], np.abs(A[:, 7:10]).max(1)
    arm = np.abs(A[:, 0:6]).max(1)
    out = {'rows': int(len(A)), 'episodes': len(parts), 'base_mode_share': round(float((mode > 0).mean()), 4)}
    for thr in (1e-6, 0.02, 0.05, 0.1, 0.2):
        pred = m >= thr
        out['threshold_%g' % thr] = {'agree': round(float((pred == (mode > 0)).mean()), 5),
                                     'base_rows_caught': round(float(pred[mode > 0].mean()), 4),
                                     'arm_rows_false': round(float(pred[mode < 0].mean()), 6)}
    out['arm_cmd_in_base_mode_max'] = round(float(arm[mode > 0].max()), 6)
    out['base_cmd_in_arm_mode_max'] = round(float(m[mode < 0].max()), 6)
    # base-mode rows with no base command: where in the episode (transitions?)
    idle = np.flatnonzero((mode > 0) & (m < 1e-6))
    nxt = np.minimum(idle + 1, len(A) - 1)
    prv = np.maximum(idle - 1, 0)
    out['base_mode_idle_rows'] = int(len(idle))
    out['idle_next_row_arm_mode_share'] = round(float((mode[nxt] < 0).mean()), 4) if len(idle) else None
    out['idle_prev_row_arm_mode_share'] = round(float((mode[prv] < 0).mean()), 4) if len(idle) else None
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
