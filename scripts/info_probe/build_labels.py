#!/usr/bin/env python3
"""Decision labels and action-token targets for the information probes (CPU only, no model).
Reads the bundle <frames>/<env>.{npz,json} from build_frames.py and writes <frames>/<env>.labels.npz + <frames>/<env>.labels.json.

Action targets (every environment): the 10-step demo window at each decision point, z-scored per dimension with the
probe-training split's statistics, then an orthonormal DCT-II over time per dimension (dct: F x A x 10, float32). The
probe stage keeps the first k coefficients and bins them with probe-training quantiles (k and the number of bins
are options of probe.py: --dct-k, --bins). gripper_event: 0 the gripper command keeps its sign over the window, 1 it rises,
2 it falls.

Decision labels: integer codes per label, vocabulary in the json, -1 = undefined.
  libero    subtask (the oracle current-subtask phrase), phase (its first word: approach / grasp / open / ...),
            goal (selected goal index; -1 when every goal holds), satisfied (goal predicates holding), holding
  robomme   progress, memory (the release's records: the decision variables of the early v0 metric as recorded; C5 / C6
              state the same facts, so a read-out of their text on these labels is high by construction), completed
  robocasa  subtask (official segment index within the episode), stage, skill, text (official annotation)

Run with the policy runtime python (pandas for the RoboCasa parquet):
  /tmp/context-vla-runtime-20260918/policy/bin/python scripts/info_probe/build_labels.py --env robomme --frames runs/info-probe/frames-v1
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
GRIPPER = {'libero': 6, 'robomme': 7, 'robocasa': 6}
ROBOCASA_RELEASE = ROOT / 'datasets/w1-robocasa-20260929'
ROBOCASA_DATA = ROOT / 'datasets/robocasa365-target/v1.0/target/composite'


def dct_matrix(n):
    k = np.arange(n)[:, None]
    t = np.arange(n)[None, :]
    m = np.sqrt(2.0 / n) * np.cos(np.pi * (t + 0.5) * k / n)
    m[0] /= np.sqrt(2.0)
    return m


def encode(values):
    """Strings (None = undefined) -> int codes and the sorted vocabulary."""
    vocab = sorted({v for v in values if v is not None})
    index = {v: i for i, v in enumerate(vocab)}
    return np.asarray([index[v] if v is not None else -1 for v in values], np.int32), vocab


def libero_labels(frames):
    out = {k: [] for k in ('subtask', 'phase', 'goal', 'satisfied', 'holding')}
    for fr in frames:
        c = fr['context'] or {}
        sub = c.get('subtask')
        out['subtask'].append(sub)
        out['phase'].append(sub.split()[0].lower() if sub else None)
        g = c.get('selected_goal')
        out['goal'].append(str(g) if g is not None else 'none')
        preds = c.get('current_predicates')
        out['satisfied'].append(str(int(sum(bool(p) for p in preds))) if preds is not None else None)
        held = c.get('held')
        out['holding'].append(('yes' if held else 'no') if held is not None else None)
    return out


def robomme_labels(frames):
    out = {k: [] for k in ('progress', 'memory', 'completed')}
    for fr in frames:
        c = fr['context'] or {}
        out['progress'].append(c.get('progress'))
        out['memory'].append(c.get('memory'))
        out['completed'].append(('yes' if c['is_completed'] else 'no') if 'is_completed' in c else None)
    return out


def robocasa_labels(meta, episode, local):
    import pandas as pd
    release = {e['episode_id']: e for e in json.loads((ROBOCASA_RELEASE / 'episodes.json').read_text())}
    texts_cache, segs = {}, {}
    for i, em in enumerate(meta['episodes']):
        e = release[em['episode_id']]
        d = ROBOCASA_DATA / e['dataset']
        if d not in texts_cache:
            texts_cache[d] = {json.loads(l)['task_index']: json.loads(l)['task'] for l in open(d / 'meta' / 'tasks.jsonl')}
        texts = texts_cache[d]
        df = pd.read_parquet(d / 'data' / 'chunk-000' / ('episode_%06d.parquet' % int(e['lerobot_episode_index'])),
                             columns=['subtask_idx', 'annotation.human.subtask', 'annotation.human.subtask_stage',
                                      'annotation.human.subtask_name'])
        if len(df) != int(e['frames']):
            raise ValueError('%s: %d annotation rows for %d frames' % (e['episode_id'], len(df), e['frames']))
        idx = df['subtask_idx'].to_numpy()
        seg = np.concatenate([[0], np.cumsum(idx[1:] != idx[:-1])])
        segs[i] = (seg, df['annotation.human.subtask_stage'].to_numpy(), df['annotation.human.subtask_name'].to_numpy(),
                   df['annotation.human.subtask'].to_numpy(), texts)
    out = {k: [] for k in ('subtask', 'stage', 'skill', 'text')}
    for ep, t in zip(episode, local):
        seg, stage, skill, text, texts = segs[int(ep)]
        out['subtask'].append(str(int(seg[t])))
        out['stage'].append(texts[int(stage[t])])
        out['skill'].append(texts[int(skill[t])])
        out['text'].append(texts[int(text[t])])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--env', required=True, choices=sorted(GRIPPER))
    ap.add_argument('--frames', required=True, help='bundle directory from build_frames.py')
    a = ap.parse_args()
    prefix = Path(a.frames) / a.env
    arr = np.load(str(prefix) + '.npz')
    meta = json.loads(Path(str(prefix) + '.json').read_text())
    actions = arr['actions'].astype(np.float64)                     # F x 10 x A
    train = arr['split'] == 0
    mu = actions[train].reshape(-1, actions.shape[-1]).mean(0)
    sd = actions[train].reshape(-1, actions.shape[-1]).std(0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    z = (actions - mu) / sd
    dct = np.einsum('kt,fta->fak', dct_matrix(actions.shape[1]), z).astype(np.float32)   # F x A x 10
    g = np.sign(actions[:, :, GRIPPER[a.env]])
    first, last = g[:, 0], g[:, -1]
    event = np.where((g != first[:, None]).any(1), np.where(last > first, 1, 2), 0).astype(np.int8)
    if a.env == 'libero':
        raw = libero_labels(meta['frames'])
    elif a.env == 'robomme':
        raw = robomme_labels(meta['frames'])
    else:
        raw = robocasa_labels(meta, arr['episode'], arr['local'])
    labels, vocab = {}, {}
    for k, values in raw.items():
        labels['y_' + k], vocab[k] = encode(values)
    np.savez(str(prefix) + '.labels.npz', dct=dct, gripper_event=event, **labels)
    h = hashlib.sha256(open(str(prefix) + '.labels.npz', 'rb').read()).hexdigest()
    rec = {'version': 'info-probe-labels-v1', 'at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'env': a.env, 'frames_arrays_sha256': meta['arrays_sha256'], 'labels_sha256': h,
           'zscore': {'mean': mu.tolist(), 'std': sd.tolist()}, 'gripper_dim': GRIPPER[a.env],
           'gripper_event_counts': np.bincount(event, minlength=3).tolist(), 'vocab': vocab,
           'undefined': {k: int((labels['y_' + k] < 0).sum()) for k in raw}}
    Path(str(prefix) + '.labels.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps({k: rec[k] for k in ('env', 'gripper_event_counts', 'undefined')}
                     | {'vocab_sizes': {k: len(v) for k, v in vocab.items()}}))


if __name__ == '__main__':
    main()
