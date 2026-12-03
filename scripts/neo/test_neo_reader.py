#!/usr/bin/env python3
"""Checks of scripts/neo/cvla_neo_reader.py on the real releases (2026-11-07, Context-for-VLA).

  PYTHONPATH=scripts/neo:scripts/hyvla:scripts:scripts/w1 python test_neo_reader.py [libero] [robomme] [robocasa]

Per env: the stream equals the pi0.5 loader's (row, prompt); rows() equals the release slices, padded and flagged as
VLAKit's CacheReader pads; frames_at() equals the source frame after the runner resize, as float [3, H, W] in [0, 1];
episode bounds agree with episode_starts; timing of a sample's reads (rows for t..t+30, frames at t and a history step).
Read-only."""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import json
import sys
import time

import numpy as np

ROOT = ('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT)
CASES = {
    'libero': dict(data={'release': ROOT + '/datasets/ladder-20260926-v5',
                         'episodes_root': ROOT + '/datasets/libero_context_regenerated/20260920-v1'},
                   condition='L5', subset='d100'),
    'liberomem': dict(data={'release': ROOT + '/datasets/libero-mem-release-20261101-v1',
                            'episodes_root': ROOT + '/datasets/libero-mem-corpus/20261101-v1'},
                      condition='I+PM', subset='d100'),
    'robomme': dict(data={'release': ROOT + '/datasets/w1-robomme-20260929',
                          'data_root': ROOT + '/datasets/w1-robomme-20260929'},
                    condition='I+PM', subset='d100'),
    'robocasa': dict(data={'release': ROOT + '/datasets/w1-robocasa-20260929',
                           'data_root': ROOT + '/datasets/w1-robocasa-rerender-20261011/root'},
                     condition='I', subset='d100'),
}


def check(env, samples):
    import cvla_neo_reader as nr
    import cvla_hyvla_data as hy
    case = CASES[env]
    t0 = time.time()
    reader = nr.make_reader(env, case['data'], case['condition'], case['subset'], 0)
    out = {'env': env, 'build_s': round(time.time() - t0, 2), 'describe': nr.describe(reader)}
    src = reader.source
    rng = np.random.default_rng(7)
    problems = []
    arrays = src.arrays()
    timings = []
    for i in rng.integers(0, 5_000_000, size=samples):
        pos, step, row = reader.locate(int(i))
        if row != int(src.row(int(i))):
            problems.append('stream row %d != %d' % (row, src.row(int(i))))
        first, last = reader.bounds(pos)
        b0, b1 = src.bounds(row)
        if (first, last) != (b0, b1):
            problems.append('bounds %s != %s' % ((first, last), (b0, b1)))
        if reader.episode_starts[pos + 1] - reader.episode_starts[pos] != last - first:
            problems.append('episode_starts disagree at %d' % pos)
        if reader.prompt(pos, step) != src.prompt(row):
            problems.append('prompt differs at row %d' % row)
        t1 = time.time()
        window = reader.rows(pos, step, 31)
        p = int(rng.integers(0, max(1, step - 8))) if step >= 8 else None
        steps = (step,) if p is None else (step, p)
        frames = reader.frames_at(pos, steps)
        timings.append(time.time() - t1)
        take = min(31, last - first - step)
        if not np.array_equal(window['state'][:take].numpy(), np.asarray(arrays['state'][row:row + take], np.float32)):
            problems.append('state window differs at row %d' % row)
        if not np.array_equal(window['action'][:take].numpy(), np.asarray(arrays['actions'][row:row + take], np.float32)):
            problems.append('action window differs at row %d' % row)
        if int(window['valid'].sum()) != take or (take < 31 and float(window['action'][take:].abs().sum()) != 0.0):
            problems.append('padding/valid wrong at row %d' % row)
        ref = src.frames([row])
        for key, cam in nr.VIEWS[env]:
            image = np.asarray(ref[cam][0])
            if nr.RESIZE[env]:
                image = hy.resize_with_pad(image)
            got = frames[0][key]
            want = image.astype(np.float32).transpose(2, 0, 1) / 255.0
            if tuple(got.shape) != want.shape or not np.array_equal(got.numpy(), want):
                problems.append('frame %s differs at row %d (%s vs %s)' % (key, row, tuple(got.shape), want.shape))
    out['problems'] = problems[:10]
    out['n_problems'] = len(problems)
    out['sample_read_s'] = {'median': round(float(np.median(timings)), 4), 'p90': round(float(np.quantile(timings, 0.9)), 4),
                            'max': round(float(np.max(timings)), 4)}
    out['frame_shape'] = list(frames[0][nr.VIEWS[env][0][0]].shape)
    out['tasks_seen'] = len(set(reader.tasks))
    return out


def main():
    envs = [a for a in sys.argv[1:] if a in CASES] or ['libero', 'robomme']
    samples = int(next((a.split('=')[1] for a in sys.argv[1:] if a.startswith('--samples=')), 40))
    for env in envs:
        print(json.dumps(check(env, samples), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
