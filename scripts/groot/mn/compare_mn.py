#!/usr/bin/env python3
"""Multi-node GR00T validation read-out (Context-for-VLA, 2026-11-01): the 32-GPU short run against its 8-GPU template
over the first N steps (controller's list): loss curve, learning rate step by step (warm-up), time per step and the
data-loading share, steps per second (speed-up), and staging per node (minutes, GB, MiB/s). Read-only; prints JSON.

  compare_mn.py --mn g16mn-robocasa-I-d100-s0-v1k --base g16rd-robocasa-I-d100-s0 [--steps 1000]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import csv
import glob
import json
import re
import statistics
from pathlib import Path

RUNS = Path(('$CVLA_ROOT/runs').replace("$CVLA_ROOT", CVLA_ROOT))
TQDM = re.compile(rb'(\d+)/(\d+) \[(?:(\d+):)?(\d+):(\d+)<')
WAIT = re.compile(rb'Rank (\d+), Worker \d+: Wait for shard \d+ in dataset \d+ in ([\d.]+) seconds')


def history(run, steps):
    """log_history up to `steps` from the newest published checkpoint that covers it."""
    for c in sorted((RUNS / run / 'checkpoints').glob('*'), key=lambda p: int(p.name) if p.name.isdigit() else -1):
        if c.name.isdigit() and int(c.name) >= steps and (c / 'trainer_state.json').is_file():
            h = json.loads((c / 'trainer_state.json').read_text())['log_history']
            return {int(x['step']): x for x in h if 'loss' in x and int(x['step']) <= steps}, str(c)
    return {}, None


def tqdm_times(log, total=None):
    """{step: elapsed seconds} from the trainer's progress bar (the last value printed for each step)."""
    out = {}
    data = Path(log).read_bytes()
    for m in TQDM.finditer(data):
        step, tot = int(m.group(1)), int(m.group(2))
        if total and tot != total:
            continue
        out[step] = int(m.group(3) or 0) * 3600 + int(m.group(4)) * 60 + int(m.group(5))
    return out, data


def rate(times, lo, hi):
    a = [s for s in times if lo <= s <= hi]
    if len(a) < 2:
        return None
    s0, s1 = min(a), max(a)
    return round((s1 - s0) / max(times[s1] - times[s0], 1e-9), 4), round((times[s1] - times[s0]) / (s1 - s0), 3)


def waits(data, t_train):
    per_rank = {}
    for m in WAIT.finditer(data):
        per_rank.setdefault(int(m.group(1)), []).append(float(m.group(2)))
    if not per_rank:
        return None
    tot = {r: sum(v) for r, v in per_rank.items()}
    return {'ranks': len(tot), 'events': sum(len(v) for v in per_rank.values()),
            'wait_s_mean_per_rank': round(statistics.mean(tot.values()), 1),
            'share_of_train_time': round(statistics.mean(tot.values()) / t_train, 3) if t_train else None}


def gpu_util(csv_path, t0=None):
    try:
        rows = list(csv.reader(open(csv_path)))[1:]
    except OSError:
        return None
    u = [float(r[2].strip().rstrip(' %')) for r in rows if len(r) > 2 and r[2].strip().rstrip(' %').replace('.', '').isdigit()]
    busy = [x for x in u if x > 0]
    return {'samples': len(u), 'mean_util_pct': round(statistics.mean(u), 1) if u else None,
            'mean_util_when_busy_pct': round(statistics.mean(busy), 1) if busy else None}


def staging(log):
    rec, phases = None, []
    for line in Path(log).read_text(errors='replace').splitlines():
        if line.startswith('{"phase": "staging_complete"'):
            rec = json.loads(line)
        elif line.startswith('{"phase": "unpacked"') or line.startswith('{"phase": "post_unpack"'):
            phases.append(json.loads(line))
    if not rec:
        return None
    return {'files': rec['files'], 'gb': round(rec['bytes'] / 1e9, 1), 'minutes': round(rec['elapsed_s'] / 60, 1),
            'mib_s': round(rec['bytes'] / 2 ** 20 / rec['copy_s'], 1),
            'unpack_minutes': round(sum(p.get('seconds', 0) for p in phases) / 60, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mn', required=True)
    ap.add_argument('--base', required=True)
    ap.add_argument('--steps', type=int, default=1000)
    a = ap.parse_args()
    hm, cm = history(a.mn, a.steps)
    hb, cb = history(a.base, a.steps)
    common = sorted(set(hm) & set(hb))
    lr_diff = [abs(hm[s]['learning_rate'] - hb[s]['learning_rate']) for s in common]
    loss_d = [hm[s]['loss'] - hb[s]['loss'] for s in common]

    def window(h, lo, hi, k='loss'):
        v = [h[s][k] for s in common if lo <= s <= hi]
        return round(statistics.mean(v), 4) if v else None

    out = {'mn_checkpoint': cm, 'base_checkpoint': cb, 'logged_steps_compared': len(common),
           'lr_max_abs_diff': max(lr_diff) if lr_diff else None,
           'lr_steps_differing': sum(1 for d in lr_diff if d > 1e-12),
           'lr_warmup_examples': {s: [hb[s]['learning_rate'], hm[s]['learning_rate']] for s in common if s in (10, 100, 500, 1000)},
           'loss_mean_diff_mn_minus_base': round(statistics.mean(loss_d), 4) if loss_d else None,
           'loss_windows': {w: {'base': window(hb, *r), 'mn': window(hm, *r)}
                            for w, r in (('10-100', (10, 100)), ('100-300', (100, 300)), ('300-600', (300, 600)),
                                         ('600-1000', (600, 1000)), ('900-1000', (900, 1000)))},
           'grad_norm_windows': {w: {'base': window(hb, *r, k='grad_norm'), 'mn': window(hm, *r, k='grad_norm')}
                                 for w, r in (('10-100', (10, 100)), ('900-1000', (900, 1000)))},
           'loss_at': {s: [hb[s]['loss'], hm[s]['loss']] for s in common if s in (10, 50, 100, 200, 500, 1000)}}
    # speed: the base run's own attempt log; the multi-node run's replica 0 (rank 0 prints the bar)
    base_log = sorted(glob.glob(str(RUNS / a.base / 'attempts' / '*' / 'worker.log')))[0]
    mn_log = str(RUNS / a.mn / 'attempts' / '01' / 'replica-0' / 'worker.log')
    for name, log in (('base', base_log), ('mn', mn_log)):
        times, data = tqdm_times(log)
        r = rate(times, 200, a.steps)
        t_train = (times[max(s for s in times if s <= a.steps)] - times[min(times)]) if times else None
        out['speed_' + name] = {'steps_per_s_200_to_end': r[0] if r else None, 's_per_step': r[1] if r else None,
                                'train_s_to_step_%d' % a.steps: t_train,
                                'data_wait': waits(data, t_train)}
    if out['speed_base']['steps_per_s_200_to_end'] and out['speed_mn']['steps_per_s_200_to_end']:
        out['speedup_32_over_8'] = round(out['speed_mn']['steps_per_s_200_to_end'] /
                                         out['speed_base']['steps_per_s_200_to_end'], 2)
    out['gpu_util_base'] = gpu_util(str(Path(base_log).parent / 'gpu-telemetry.csv'))
    out['staging_base'] = staging(base_log)
    out['replicas'] = {}
    for r in sorted((RUNS / a.mn / 'attempts' / '01').glob('replica-*')):
        out['replicas'][r.name] = {'staging': staging(r / 'worker.log'), 'gpu': gpu_util(r / 'gpu-telemetry.csv'),
                                   'host': (json.loads((r / 'worker-system.json').read_text()) or {}).get('hostname')
                                   if (r / 'worker-system.json').is_file() else None}
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
