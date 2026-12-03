"""Shared helpers of the extract_<family>.py scripts (information probes). No model code here: frames in, pooled
features out. The pooled features at the action-head input are what the I_feat read-out (probe.py) is computed on.

Frame bundle (build_frames.py), prefix <dir>/<env>:
  .images.npy  F x C x 256 x 256 x 3 uint8 in CAMERAS[env] order, as the release stores them (LIBERO corpus frames are
               already flipped like evaluation; RoboMME JPEG decoded; RoboCasa lossless video)
  .npz         state (F x S raw release state), actions (F x 10 x A demo window), row, episode, local, split, weight
  .json        frames[f]['prompts'][condition] = the full training prompt of that condition at that frame
Each extractor applies its family's own evaluation-time preprocessing to these raw inputs.

Feature file (FeatureWriter), out prefix <out> -> <out>.npz + <out>.json:
  h_img  F x L x C x H  hidden states after each selected layer (select_layers, default 4 layers, last included),
                        mean over each camera's image-token positions; C = the cameras the model sees, in CAMERAS order
  h_txt  F x L x H      the same over prompt-token positions (padding excluded; state tokens counted with the prompt
                        when the family puts state in the prompt, noted in the json)
  g_img  F x 4 x H      2 x 2 spatial grid means (top-left, top-right, bottom-left, bottom-right) of the main camera's
                        image tokens at the last selected layer, when the family has a patch grid there
  head_* F x ...        the tensor the action head reads, pooled the same way, when it is not one of the above
  float16 on disk; the json records names, shapes, selected layer indices, token counts, identity and timing.
"""
import argparse
import datetime
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

CAMERAS = {'libero': ('agentview', 'wrist'), 'robomme': ('front', 'wrist'),
           'robocasa': ('agentview_left', 'eye_in_hand', 'agentview_right')}


def common_args(description):
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--frames', required=True, help='bundle prefix, e.g. $LOCAL_ROOT/frames/robomme')
    ap.add_argument('--env', required=True, choices=sorted(CAMERAS))
    ap.add_argument('--checkpoint', required=True, help='checkpoint step directory')
    ap.add_argument('--run-json', required=True, help="the run's run.json (config, condition, normalization)")
    ap.add_argument('--condition', required=True, help='prompt table to use: C[0] is L3 (LIBERO) or I')
    ap.add_argument('--out', required=True, help='output prefix; writes <out>.npz and <out>.json')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--layers', type=int, default=4, help='at most this many evenly spaced layers (last included)')
    ap.add_argument('--blank-images', action='store_true', help='control: every camera image set to zeros')
    ap.add_argument('--max-frames', type=int, default=0, help='debug: first N frames only')
    ap.add_argument('--require-gpu', action='store_true')
    return ap


class Frames:
    def __init__(self, prefix, env, condition, blank=False):
        self.prefix, self.env, self.condition, self.blank = str(prefix), env, condition, blank
        self.images = np.load(self.prefix + '.images.npy', mmap_mode='r')
        arr = np.load(self.prefix + '.npz')
        self.state = arr['state']
        self.meta = json.loads(Path(self.prefix + '.json').read_text())
        if tuple(self.meta['cameras']) != CAMERAS[env]:
            raise ValueError('bundle cameras %s, expected %s' % (self.meta['cameras'], CAMERAS[env]))
        self.prompts = [fr['prompts'][condition] for fr in self.meta['frames']]
        self.n = len(self.prompts)
        self.cameras = CAMERAS[env]

    def batch(self, start, stop):
        """dict: images {camera: B x 256 x 256 x 3 uint8}, state B x S float32, prompt list[str]."""
        imgs = np.asarray(self.images[start:stop])
        if self.blank:
            imgs = np.zeros_like(imgs)
        return {'images': {c: imgs[:, i] for i, c in enumerate(self.cameras)},
                'state': np.asarray(self.state[start:stop], np.float32), 'prompt': self.prompts[start:stop]}

    def identity(self):
        return {'frames_prefix': self.prefix, 'images_sha256': self.meta.get('images_sha256'),
                'arrays_sha256': self.meta.get('arrays_sha256'), 'env': self.env, 'condition': self.condition,
                'blank_images': self.blank, 'n_frames': self.n}


def batches(n, size, max_frames=0):
    n = min(n, max_frames) if max_frames else n
    for s in range(0, n, size):
        yield s, min(n, s + size)


def grid_means(tokens, side):
    """tokens: B x side*side x H in row-major patch order -> B x 4 x H (2 x 2 quadrant means; odd side: middle row and
    column go to the top / left quadrant)."""
    x = np.asarray(tokens, np.float32).reshape(tokens.shape[0], side, side, -1)
    h = (side + 1) // 2
    return np.stack([x[:, :h, :h].mean((1, 2)), x[:, :h, h:].mean((1, 2)),
                     x[:, h:, :h].mean((1, 2)), x[:, h:, h:].mean((1, 2))], 1)


def select_layers(n_layers, k=4):
    """At most k evenly spaced layer indices in [0, n_layers), always including the last."""
    if n_layers <= k:
        return list(range(n_layers))
    return sorted(set(np.linspace(0, n_layers - 1, k).round().astype(int).tolist()))


def masked_mean(x, mask):
    """x: B x T x H (numpy or anything np.asarray accepts), mask: B x T bool -> B x H float32 (zeros if empty)."""
    x = np.asarray(x, np.float32)
    m = np.asarray(mask, np.float32)[..., None]
    return (x * m).sum(1) / np.maximum(m.sum(1), 1.0)


class FeatureWriter:
    def __init__(self, out, n):
        self.out, self.n = str(out), n
        self.arrays, self.started = {}, time.time()

    def add(self, name, start, value):
        value = np.asarray(value, np.float32)
        if name not in self.arrays:
            self.arrays[name] = np.zeros((self.n,) + value.shape[1:], np.float16)
        self.arrays[name][start:start + len(value)] = value.astype(np.float16)

    def finish(self, identity, extra=None):
        tmp = self.out + '.partial.npz'
        np.savez(tmp, **self.arrays)
        digest = sha_file(tmp)
        rec = {'version': 'info-probe-features-v1', 'at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'identity': identity, 'features': {k: list(v.shape) for k, v in self.arrays.items()},
               'features_sha256': digest, 'wall_s': round(time.time() - self.started, 1),
               'nonfinite': {k: int((~np.isfinite(v.astype(np.float32))).sum()) for k, v in self.arrays.items()}}
        rec.update(extra or {})
        os.replace(tmp, self.out + '.npz')
        Path(self.out + '.json.partial').write_text(json.dumps(rec, indent=1) + '\n')
        os.replace(self.out + '.json.partial', self.out + '.json')
        return rec


def sha_file(path, block=16 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(block), b''):
            h.update(b)
    return h.hexdigest()
