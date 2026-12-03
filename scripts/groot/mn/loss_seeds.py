#!/usr/bin/env python3
"""Read-only: first-1000-step loss / grad-norm / lr of the 8-GPU seeds s0..s4 and the 32-GPU run, plus the
position-aware data-wait split (waits before the first step, steps 1-199, 200-1000) from each worker.log."""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import json, re, statistics, sys
from pathlib import Path
RUNS = Path(('$CVLA_ROOT/runs').replace("$CVLA_ROOT", CVLA_ROOT))
TQDM = re.compile(rb'(\d+)/(\d+) \[(?:(\d+):)?(\d+):(\d+)<')
WAIT = re.compile(rb'Rank (\d+), Worker \d+: Wait for shard \d+ in dataset \d+ in ([\d.]+) seconds')

def hist(run, steps=1000):
    for c in sorted((RUNS / run / 'checkpoints').glob('*'), key=lambda p: int(p.name) if p.name.isdigit() else -1):
        if c.name.isdigit() and int(c.name) >= steps and (c / 'trainer_state.json').is_file():
            h = json.loads((c / 'trainer_state.json').read_text())['log_history']
            return {int(x['step']): x for x in h if 'loss' in x and int(x['step']) <= steps}
    return {}

runs = ['g16rd-robocasa-I-d100-s%d' % s for s in range(5)] + ['g16mn-robocasa-I-d100-s0-v1k']
H = {r: hist(r) for r in runs}
print('step  ' + '  '.join('%-8s' % (r.split('-')[-1] if 'mn' not in r else 'mn32') for r in runs))
for s in (10, 50, 100, 150, 200, 250, 300, 350, 400, 500, 600, 800, 1000):
    print('%-5d ' % s + '  '.join('%-8s' % (('%.4f' % H[r][s]['loss']) if s in H[r] else '-') for r in runs))
def win(h, lo, hi, k='loss'):
    v = [h[s][k] for s in h if lo <= s <= hi]
    return round(statistics.mean(v), 4) if v else None
for lo, hi in ((10, 100), (100, 300), (300, 600), (600, 1000), (900, 1000)):
    print('win %d-%d ' % (lo, hi) + ' '.join('%s=%s' % (r.split('-')[-1] if 'mn' not in r else 'mn32', win(H[r], lo, hi)) for r in runs))
# step at which the loss first drops below thresholds (transition timing)
for th in (1.0, 0.5, 0.2, 0.15):
    print('first<%.2f ' % th + ' '.join('%s=%s' % (r.split('-')[-1] if 'mn' not in r else 'mn32',
          min([s for s in H[r] if H[r][s]['loss'] < th], default=None)) for r in runs))
print('lr equal to s0 at all steps:', {r: all(abs(H[r][s]['learning_rate'] - H[runs[0]][s]['learning_rate']) < 1e-15 for s in H[r] if s in H[runs[0]]) for r in runs})

def wait_split(log, upto=1000):
    data = Path(log).read_bytes()
    ev = []
    for m in TQDM.finditer(data):
        ev.append((m.start(), 'step', int(m.group(1)), int(m.group(3) or 0) * 3600 + int(m.group(4)) * 60 + int(m.group(5))))
    for m in WAIT.finditer(data):
        ev.append((m.start(), 'wait', int(m.group(1)), float(m.group(2))))
    ev.sort()
    cur, t_at = -1, {}
    buckets = {'pre': {}, '1-199': {}, '200-1000': {}}
    for pos, kind, a, b in ev:
        if kind == 'step':
            cur = a; t_at[a] = b
            continue
        if cur > upto:
            break
        k = 'pre' if cur < 1 else ('1-199' if cur < 200 else '200-1000')
        buckets[k].setdefault(a, []).append(b)
    out = {}
    for k, d in buckets.items():
        tot = [sum(v) for v in d.values()]
        out[k] = {'ranks': len(d), 'events': sum(len(v) for v in d.values()),
                  'wait_s_per_rank': round(statistics.mean(tot), 1) if tot else 0.0}
    t200 = t_at.get(200); t1000 = t_at.get(upto)
    out['t_step_1'] = t_at.get(1); out['t_step_200'] = t200; out['t_step_1000'] = t1000
    if t200 is not None and t1000 is not None and out['200-1000']['wait_s_per_rank']:
        out['200-1000']['share'] = round(out['200-1000']['wait_s_per_rank'] / max(t1000 - t200, 1), 3)
    return out

base_log = RUNS / 'g16rd-robocasa-I-d100-s0/attempts/01/worker.log'
print('WAIT base', json.dumps(wait_split(base_log)))
for i in range(4):
    print('WAIT mn replica-%d' % i, json.dumps(wait_split(RUNS / ('g16mn-robocasa-I-d100-s0-v1k/attempts/01/replica-%d/worker.log' % i))))
