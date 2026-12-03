#!/usr/bin/env python3
"""P1-9: X-VLA RoboMME action-chunk displacement profile at stuck closed-loop states (Context-for-VLA, 2026-10-11).

Closure doc 2.9: GR00T's chunks "start from rest" (first 5 steps move 0.002-0.007 rad from the current joints, step 10
0.04-0.07), so executing 5 of 16 steps keeps it in the slow start; X-VLA also stalls with 5 executed steps (timeouts
285 -> 96 at 30 steps) but had only the executed-steps evidence. This is the offline check, after the GR00T probe
(runs/g16-debug-robomme-openloop/probe.py): the evaluation's own X-VLA code (runs/w1-eval-bundle-xv-v2/code:
xvla_policy.XVLAModel, resize_with_pad, w1_policy.jpeg_roundtrip) on
  stuck  closed-loop states of the 5-executed-step final evaluation (own unit of the run, bundle xv-v1): episodes that
         ran out of time / failed late, chunk starts where the arm moved least over the previous 25 steps; images =
         the evaluation video frame of that step (front | wrist), state = trace state, prompt = the chunk's prompt;
  train  release frames (w1-robomme-20260929: JPEG frames as trained, + the server's JPEG q95 round trip) with the
         training target window actions[min(t+k, end-1)] (GT).
Per case and noise seed: the full 30-step chunk; displacement d[k] = sum over the 7 arm joints of |target_k - current|
(rad; the served arm action is the predicted delta + current joints, so d[k] = |unnormalized delta_k|_1). Summary:
d at step 1/5/10/30, d5/d30, for stuck states (model), train frames (model) and train frames (GT); executed actions
after a stuck state from the trace. Negation (closure doc): X-VLA's first 5 steps move as fast as the demonstrations.
GPU job (scripts/p1/xvla_profile_job.sh) with the X-VLA runtime; --stub runs the same data path with StubXVLA (CPU).
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
CODE = ROOT / 'runs/w1-eval-bundle-xv-v2/code'
RELEASE = ROOT / 'datasets/w1-robomme-20260929'
EVAL = ROOT / 'runs/w1-eval'


def disp(rel):
    return np.abs(np.asarray(rel, np.float64)[:, :7]).sum(1)


def pick_stuck(unit, per_task, per_episode, min_t=50):
    """[(shard, task, ep, t)] of stuck states: late, low-motion chunk starts of timed-out / failed episodes."""
    rec = json.loads((EVAL / 'units' / unit).read_text())
    by_task = {}
    for sh in rec['shards']:
        for task in sh['tasks']:
            for ep in sh['episodes']:
                f = EVAL / sh['name'] / 'out' / 'episodes' / task / ('ep%03d.json' % ep)
                if not f.is_file():
                    continue
                r = json.loads(f.read_text())
                if r.get('outcome') not in ('timeout', 'fail') or r.get('steps', 0) < 3 * min_t:
                    continue
                if not r.get('video') or not Path(r['video']).is_file():   # videos are kept for some episodes only
                    continue
                by_task.setdefault(task, []).append((0 if r['outcome'] == 'timeout' else 1, ep, sh['name'], r))
    cases = []
    for task, eps in sorted(by_task.items()):
        for _, ep, shard, r in sorted(eps)[:per_task]:
            z = np.load(EVAL / shard / 'out' / 'episodes' / task / ('ep%03d.npz' % ep))
            states, starts = z['states'], z['chunk_start']
            cand = []
            for t in starts:
                t = int(t)
                if t < min_t or t >= len(states) - 1:
                    continue
                moved = float(np.abs(states[t, :7] - states[t - 25, :7]).sum())
                cand.append((moved, t))
            chosen = []
            for moved, t in sorted(cand):
                if all(abs(t - c) >= 50 for _, c in chosen):
                    chosen.append((moved, t))
                if len(chosen) == per_episode:
                    break
            cases += [{'kind': 'stuck', 'shard': shard, 'task': task, 'ep': ep, 't': t, 'moved_prev25': round(m, 5),
                       'outcome': r['outcome'], 'steps': r['steps']} for m, t in sorted(chosen, key=lambda x: x[1])]
    return cases


def eval_inputs(case):
    import av
    out = EVAL / case['shard'] / 'out' / 'episodes' / case['task']
    rec = json.loads((out / ('ep%03d.json' % case['ep'])).read_text())
    z = np.load(out / ('ep%03d.npz' % case['ep']))
    t = case['t']
    state = z['states'][t].astype(np.float32)
    starts = z['chunk_start']
    j = int(np.searchsorted(starts, t, side='right') - 1)
    prompt = str(z['chunk_prompt'][j])
    frame_idx = rec['reset_frames'] - 1 + t
    img = None
    with av.open(rec['video']) as c:
        for i, fr in enumerate(c.decode(video=0)):
            if i == frame_idx:
                img = fr.to_ndarray(format='rgb24')
                break
    if img is None:
        raise ValueError('frame %d not in %s' % (frame_idx, rec['video']))
    executed = z['actions'][t:t + 30].astype(np.float32)
    return img[:, :256], img[:, 256:512], state, prompt, {'executed_disp': disp(executed - state[None]).tolist(),
                                                           'chunk_start': int(starts[j]), 'video_frame': frame_idx}


def train_cases(per_task, frames, condition):
    import h5py
    episodes = json.loads((RELEASE / 'episodes.json').read_text())
    table = json.loads((RELEASE / ('prompts-%s.json' % condition)).read_text())
    index = np.load(RELEASE / ('prompts-%s.npy' % condition), mmap_mode='r')
    actions = np.load(RELEASE / 'actions.npy', mmap_mode='r')
    state = np.load(RELEASE / 'state.npy', mmap_mode='r')
    by_task = {}
    for e in episodes:
        if e['role'] == 'train' and 'd100' in e.get('subsets', ['d100']):
            by_task.setdefault(e['task'], []).append(e)
    out = []
    for task, eps in sorted(by_task.items()):
        for e in eps[:per_task]:
            n = e['end'] - e['start']
            with h5py.File(RELEASE / e['h5'], 'r') as f:
                for frac in frames:
                    k = int(frac * (n - 1))
                    row = e['start'] + k
                    win = np.asarray([actions[min(row + i, e['end'] - 1)] for i in range(30)], np.float32)
                    s = np.asarray(state[row], np.float32)
                    out.append({'kind': 'train', 'task': task, 'episode_id': e['episode_id'], 'frame': k, 'frac': frac,
                                'front_jpeg': bytes(f['front_jpeg'][k]), 'wrist_jpeg': bytes(f['wrist_jpeg'][k]),
                                'state': s, 'prompt': table[int(index[row])], 'gt_disp': disp(win - s[None]).tolist()})
    return out


def decode_jpeg(data):
    from PIL import Image
    import io
    return np.asarray(Image.open(io.BytesIO(data)).convert('RGB'))


def summarize(rows, key):
    vals = np.asarray([r[key] for r in rows if r.get(key) is not None], np.float64)
    if not len(vals):
        return None
    pick = lambda k: [round(float(np.percentile(vals[:, k], q)), 4) for q in (25, 50, 75)]  # noqa: E731
    ratio = vals[:, 4] / np.maximum(vals[:, 29], 1e-9)
    return {'n': int(len(vals)), 'd1_q': pick(0), 'd5_q': pick(4), 'd10_q': pick(9), 'd30_q': pick(29),
            'd5_over_d30_median': round(float(np.median(ratio)), 4)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', default='xv-robomme-IPM-d100-s0')
    p.add_argument('--step', type=int, default=30000)
    p.add_argument('--unit', default=None, help='exec-5 own unit file (default <run>_k<step>_robomme_own.json)')
    p.add_argument('--condition', default='I+PM')
    p.add_argument('--per-task', type=int, default=2)
    p.add_argument('--per-episode', type=int, default=3)
    p.add_argument('--train-per-task', type=int, default=2)
    p.add_argument('--train-frames', default='0.2,0.5,0.8')
    p.add_argument('--seeds', default='1,2,3,4')
    p.add_argument('--stub', action='store_true', help='StubXVLA on CPU (data-path check only)')
    p.add_argument('--max-cases', type=int, default=0)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(CODE))
    import xvla_policy as xp
    import w1_policy
    step_dir = ROOT / 'runs' / a.run / 'checkpoints' / str(a.step)
    unit = a.unit or '%s_k%d_robomme_own.json' % (a.run, a.step)
    urec = json.loads((EVAL / 'units' / unit).read_text())
    if urec['bundle'] != 'w1-eval-bundle-xv-v1':
        raise SystemExit('expected the 5-executed-step own unit (xv-v1), got %s' % urec['bundle'])
    stats = json.loads((step_dir / 'cvla_action_stats.json').read_text())
    t0 = time.time()
    model = xp.StubXVLA('robomme', 'noise', horizon=30, statistics=stats) if a.stub else xp.XVLAModel(step_dir, 'robomme')
    load_s = time.time() - t0
    jpeg = lambda image: w1_policy.jpeg_roundtrip(image, xp.JPEG_QUALITY)  # noqa: E731  (the server's RoboMME round trip)
    seeds = [int(x) for x in a.seeds.split(',')]
    cases = pick_stuck(unit, a.per_task, a.per_episode)
    cases += train_cases(a.train_per_task, [float(x) for x in a.train_frames.split(',')], a.condition)
    if a.max_cases:
        cases = cases[:a.max_cases]
    results = []
    for case in cases:
        if case['kind'] == 'stuck':
            front, wrist, state, prompt, meta = eval_inputs(case)
            case.update(meta)
        else:
            front, wrist = decode_jpeg(case.pop('front_jpeg')), decode_jpeg(case.pop('wrist_jpeg'))
            state, prompt = case['state'], case['prompt']
        views = [np.array(xp.resize_with_pad(jpeg(im)), dtype=np.uint8, copy=True) for im in (front, wrist)]
        per_seed = {}
        for sd in seeds:
            noise = np.random.default_rng(sd).standard_normal(model.noise_shape).astype(np.float32)
            normalized, ms = model.sample(views, prompt, noise)
            rel = model.unnormalize(normalized)
            per_seed[sd] = {'disp': disp(rel).round(5).tolist(), 'gripper': np.asarray(rel)[[0, 4, 9, 29], 7].round(3).tolist(),
                            'ms': round(ms, 1)}
        rec = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in case.items()}
        rec.update(prompt=prompt, seeds=per_seed, model_disp_mean=np.mean([v['disp'] for v in per_seed.values()], 0).round(5).tolist())
        results.append(rec)
        print(json.dumps({k: rec.get(k) for k in ('kind', 'task', 't', 'frame', 'moved_prev25')},) +
              ' d1/d5/d10/d30 model %s' % [round(rec['model_disp_mean'][k], 4) for k in (0, 4, 9, 29)] +
              (' gt %s' % [round(rec['gt_disp'][k], 4) for k in (0, 4, 9, 29)] if rec.get('gt_disp') else '') +
              (' executed %s' % [round(rec['executed_disp'][k], 4) for k in (0, 4, 9) if k < len(rec['executed_disp'])]
               if rec.get('executed_disp') else ''), flush=True)
    stuck = [r for r in results if r['kind'] == 'stuck']
    train = [r for r in results if r['kind'] == 'train']
    summary = {'stuck_model': summarize(stuck, 'model_disp_mean'), 'train_model': summarize(train, 'model_disp_mean'),
               'train_gt': summarize(train, 'gt_disp')}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({'run': a.run, 'step': a.step, 'unit': unit, 'stub': a.stub, 'load_s': round(load_s, 1),
                                 'seeds': seeds, 'summary': summary, 'cases': results}) + '\n')
    print(json.dumps({'summary': summary, 'out': str(a.out)}, indent=1), flush=True)


if __name__ == '__main__':
    main()
