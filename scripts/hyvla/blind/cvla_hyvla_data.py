"""Context-for-VLA training data for Hy-Embodied-0.5-VLA (2026-10-04; project notes).

Hy reads the pi0.5 sources through pi0.5's own loaders, so rows, split membership, frame/action pairing, pixels and
prompt strings are those of the pi0.5 runs:
  libero    ladder release (ladder-20260926-v3: state/actions/prompts-<L>) + lossless corpus HDF5 frames
            (libero_context_regenerated/20260920-v1), sample stream = ladder_dataset.LadderDataset.identity
            (frame-uniform per-epoch permutation of the subset's rows; depends on (subset, seed) only)
  robomme   W1 release (w1-robomme-20260929: arrays, prompts, release JPEG HDF5), stream = w1_data.W1Dataset.identity
            (task-balanced, condition-independent)
  robocasa  W1 release arrays/prompts + the official mp4 (staged by scripts/groot/stage_robocasa.py); the K-frame
            history makes pi0.5's per-row seek-and-decode too expensive (GOP 250, ~675 decoded frames per sample), so
            RoboCasa uses window sampling (RobocasaWindows): the same task-balanced distribution over (task, frame), drawn
            as GOP-aligned windows decoded once with several anchors each.
A sample at release row t (episode [start, end)):
  images   per camera K frames at rows t-(K-1)S .. t-S, t (oldest first); a slot before the episode start is a black
           image (upstream Hy: index clamped, frame zeroed). Frames go through the runners' resize_with_pad to 224x224
           (RoboMME: release JPEG decodes, as pi0.5 trained; its server adds the JPEG q95 round trip), then Hy-native
           augmentation (ColorJitter 0.3/0.4/0.5/0.05 and additive-noise corruption on ~50 % of valid images, 95 % crop
           of the third-person camera on half of those), seeded per (run seed, sample index): identical across conditions.
  actions  the H-step window actions[min(t+k, end-1)] (pi0.5's window rule; its first 10 rows are pi0.5's targets);
           RoboMME arm dims minus the current joints (pi0.5/GR00T delta); per-position z-score with this subset's
           training-row statistics (Hy-native), padded to 32.
  state    zeros (no state input, as pi0.5).
  task     the condition's prompt string of row t, verbatim.
Camera slots follow pi0.5's input order (base, left wrist, right wrist) mapped onto Hy's three keys.
Numpy-only at import; h5py, PIL, av, torch, torchvision, imgaug load lazily.

2026-11-05 +blind (scripts/hyvla/blind/; a project note; experiments group text-only-vla).
This file is scripts/hyvla/cvla_hyvla_data.py (sha256 a0551301..., the module of hy-libero-A2-d100-s0; the L3 / L5
references staged its 10-04 predecessor 8a1ead0c..., which differs only in additive RoboMME code) plus the +blind switch,
staged as code/cvla_hyvla_data.py of the hyblind runs. Without the switch every sample is that module's, byte for byte.
  switch    run.json "blind": true AND run.json recipe "blind": true (both present and equal, or both absent = sighted;
            anything else raises: blind_of). make_source() reads it from the run and marks the source; SampleBuilder.build()
            then never reads a pixel: every camera image of every history slot is ONE constant raw frame (all zeros,
            BLIND_VALUE, of the corpus frame shape BLIND_RAW_SHAPE) sent through the same resize_with_pad as a real frame
            (an all-zero frame of any size becomes the all-zero 224x224 frame). Hy's augmentation is not applied to it:
            its additive-noise corruption would turn the constant into per-sample noise, the evaluation server (which
            never augments) would then see a different input than training, and ColorJitter / crop leave an all-zero
            image unchanged anyway. The slot before the episode start was already the black frame, so blind images equal
            the sighted runs' pre-episode slots everywhere. Rows, actions, statistics, the zero state, the prompt string,
            the valid-slot bookkeeping and the sample stream are untouched (the stream and the augmentation seeds never
            depend on pixels; the augmentation runs in DataLoader workers and never touches the trainer's RNG).
  scope     LIBERO only (BLIND_ENVS): RoboMME / RoboCasa raise until verified.
  server    scripts/hyvla/blind/hyvla_policy.py blanks the runner frames the same way (raw frame -> constant -> resize,
            all K slots), switched on by the checkpoint sidecar's recipe "blind" (= this run's recipe).
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

VERSION = 'hyvla-data-v1-blind1'  # v1 samples + the +blind switch (sighted samples unchanged)
MAX_DIM = 32
IMAGE_SIZE = 224
HY_KEYS = ('observation.images.top_head', 'observation.images.hand_left', 'observation.images.hand_right')
ENV_SPEC = {
    'libero': {'action_dim': 7, 'state_dim': 8, 'cameras': ('image', 'wrist_image'), 'delta': None,
               'max_text_tokens': 128, 'budget': 200},
    'robomme': {'action_dim': 8, 'state_dim': 8, 'cameras': ('front', 'wrist'), 'delta': (0, 7),
                'max_text_tokens': 128, 'budget': 120},
    'robocasa': {'action_dim': 12, 'state_dim': 16, 'cameras': ('agentview_left', 'eye_in_hand', 'agentview_right'),
                 'delta': None, 'max_text_tokens': 192, 'budget': 152},
}
LIBERO_LEVELS = ('L0', 'L3', 'L5', 'L5N')
W1_CONDITIONS = ('I', 'I+P', 'I+M', 'I+PM', 'N')
# 2026-10-06 (supplementary Hy RoboMME runs, project notes). Additive only; the conditions
# above and every sample they produce are unchanged.
# * W2-text conditions (dose D0/D25/D50/D100, subgoal C / C+PM, key-value I+PM-KV): w1_data already knows their names
#   (w1_data.W2_TEXT_CONDITIONS); their prompt tables come from the text-extension release
#   datasets/w2-robomme-text-20260929 (the tables the pi0.5 w2t runs trained on), staged by prepare_hyvla_runs.py.
# * Memory without image coordinates (I+PM-nc / I+M-nc): tables of datasets/w4-robomme-nocoord-20261003 (built by
#   scripts/w4/w4_nocoord.py; the pi0.5 w4n runs trained on the same files). w1_data (shared pi0.5 code, never edited)
#   does not know these names: they are registered into w1_data.SLUGS -- additive and idempotent, the same two entries
#   scripts/w4/w4_data.py adds -- only when a source of one of them is built (and again when such a source is unpickled,
#   e.g. in a spawned DataLoader worker). Sources of every other condition never touch w1_data.SLUGS.
W2_TEXT_CONDITIONS = ('D0', 'D25', 'D50', 'D100', 'C', 'C+PM', 'I+PM-KV')
NOCOORD_SLUGS = {'I+PM-nc': 'IPMnc', 'I+M-nc': 'IMnc'}


def register_nocoord_conditions(wd):
    """Add I+PM-nc / I+M-nc to w1_data.SLUGS (wd) so canonical_condition() and EnvRelease.prompt_paths() resolve them."""
    for cond, slug in NOCOORD_SLUGS.items():
        if wd.SLUGS.get(cond, slug) != slug:
            raise RuntimeError('w1_data.SLUGS maps %s to %s, expected %s' % (cond, wd.SLUGS[cond], slug))
        wd.SLUGS[cond] = slug


def is_nocoord(condition):
    return condition in NOCOORD_SLUGS or condition in NOCOORD_SLUGS.values()


# 2026-11-05 +blind (see the module docstring)
BLIND_VALUE = 0
BLIND_ENVS = ('libero',)
BLIND_RAW_SHAPE = {'libero': (256, 256, 3)}  # corpus frame (the runner sends 224: both become the all-zero 224 frame)


def blind_of(run):
    """True iff the run is +blind: run.json 'blind' and recipe 'blind' both true; both absent = sighted (False); any other
    combination, a non-bool value or a blind run outside BLIND_ENVS raises."""
    top, rec = run.get('blind', None), (run.get('recipe') or {}).get('blind', None)
    if top is None and rec is None:
        return False
    if not isinstance(top, bool) or not isinstance(rec, bool) or top != rec:
        raise ValueError('run %s: run.json blind %r and recipe blind %r must both be true or both be absent'
                         % (run.get('run_id'), top, rec))
    if top and (run.get('env') or run.get('mode')) not in BLIND_ENVS:
        raise ValueError('run %s: +blind is verified for %s only, not %s' % (run.get('run_id'), BLIND_ENVS, run.get('env')))
    return top


def blind_frame(env):
    """The constant raw camera frame of a +blind run (before resize_with_pad, as a real frame)."""
    return np.full(BLIND_RAW_SHAPE[env], BLIND_VALUE, np.uint8)


def hy_keys(env):
    return HY_KEYS[:len(ENV_SPEC[env]['cameras'])]


def stable_int(*parts):
    digest = hashlib.sha256('|'.join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], 'little') >> 1


def resize_with_pad(image, height=IMAGE_SIZE, width=IMAGE_SIZE):
    """openpi_client.image_tools.resize_with_pad (PIL bilinear, zero pad) = what the LIBERO/RoboCasa runners send and the
    pi0.5 RoboMME server applies; a no-op at the target size."""
    from PIL import Image
    image = np.asarray(image)
    if image.shape[:2] == (height, width):
        return image
    pil = Image.fromarray(image)
    cur_width, cur_height = pil.size
    ratio = max(cur_width / width, cur_height / height)
    rh, rw = int(cur_height / ratio), int(cur_width / ratio)
    resized = pil.resize((rw, rh), resample=Image.BILINEAR)
    zero = Image.new(resized.mode, (width, height), 0)
    zero.paste(resized, (max(0, int((width - rw) / 2)), max(0, int((height - rh) / 2))))
    return np.asarray(zero)


def decode_jpeg(value):
    from PIL import Image
    data = value.tobytes() if hasattr(value, 'tobytes') else bytes(value)
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert('RGB'))


# ------------------------------------------------------------------------------------------- statistics


def window_rows(row, end, horizon):
    return np.minimum(np.arange(row, row + horizon), end - 1)


def action_window(actions, state, row, end, horizon, delta):
    window = np.array(actions[window_rows(row, end, horizon)], dtype=np.float64)
    if delta is not None:
        a, b = delta
        window[:, a:b] -= np.asarray(state[row][a:b], dtype=np.float64)[None]
    return window


def compute_stats(actions, state, episodes, horizon, delta, chunk=1 << 16):
    """Per-position mean/std of the H-step training windows (float64 sums) over every row of `episodes`
    (list of (start, end)); RoboMME arm dims after the delta. Upstream Hy: per chunk-position z-score."""
    dim = actions.shape[1]
    s1 = np.zeros((horizon, dim))
    s2 = np.zeros((horizon, dim))
    n = 0
    offs = np.arange(horizon)
    for start, end in episodes:
        for lo in range(start, end, chunk):
            rows = np.arange(lo, min(end, lo + chunk))
            idx = np.minimum(rows[:, None] + offs[None], end - 1)
            w = np.asarray(actions[idx.reshape(-1)], dtype=np.float64).reshape(len(rows), horizon, dim)
            if delta is not None:
                a, b = delta
                w[:, :, a:b] -= np.asarray(state[rows][:, a:b], dtype=np.float64)[:, None]
            s1 += w.sum(0)
            s2 += (w * w).sum(0)
            n += len(rows)
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean * mean, 0.0))
    return {'mean': mean.tolist(), 'std': std.tolist(), 'rows': int(n), 'horizon': int(horizon), 'action_dim': int(dim),
            'delta_dims': list(delta) if delta else None, 'method': 'per-position z-score over training rows (float64)'}


def normalize(window, stats):
    return ((window - np.asarray(stats['mean'])) / (np.asarray(stats['std']) + 1e-8)).astype(np.float32)


def unnormalize(normalized, stats):
    h = normalized.shape[0]
    return (np.asarray(normalized, np.float64) * (np.asarray(stats['std'])[:h] + 1e-8)
            + np.asarray(stats['mean'])[:h]).astype(np.float32)


# ------------------------------------------------------------------------------------------- augmentation


class Augmenter:
    """Hy-native augmentation (hy_vla/data/vla_dataset.py), applied per image; the head-camera crop goes to the
    third-person camera (upstream's comment; its index-0 test hits only the oldest frame once history is on).
    Seeded per sample so every condition of a seed sees identical augmentations."""

    def __init__(self, enabled=True):
        self.enabled = enabled
        self._mods = None

    def mods(self):
        if self._mods is None:
            from torchvision import transforms
            import imgaug
            from hy_vla.utils.image_corrupt import image_corrupt  # sets np.bool for imgaug 0.4
            self._mods = (transforms, imgaug, image_corrupt)
        return self._mods

    def seed(self, value):
        if not self.enabled:
            return
        import torch
        transforms, imgaug, _ = self.mods()
        random.seed(value)
        np.random.seed(value % (1 << 32))
        torch.manual_seed(value)
        imgaug.random.seed(value % (1 << 31))

    def __call__(self, image, head):
        if not self.enabled:
            return image
        from PIL import Image
        transforms, _, image_corrupt = self.mods()
        if random.random() <= 0.5:
            return image
        pil = Image.fromarray(image)
        kind = random.choice(['corrupt_only', 'color_only', 'both'])
        if kind != 'corrupt_only':
            pil = transforms.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5, hue=0.05)(pil)
        if kind != 'color_only':
            pil = image_corrupt(pil)
        if head and random.random() > 0.5:
            w, h = pil.size
            pil = transforms.Compose([transforms.RandomCrop((int(h * 0.95), int(w * 0.95))),
                                      transforms.Resize((h, w))])(pil)
        return np.asarray(pil)


# ------------------------------------------------------------------------------------------- sources


class LiberoSource:
    """Ladder release + corpus HDF5 through ladder_dataset.LadderDataset (stream identity, episode bounds, files)."""

    def __init__(self, release, episodes_root, level, subset, seed, sample_count, start_sample=0):
        import ladder_dataset
        self.ds = ladder_dataset.LadderDataset(release, episodes_root, level, subset, seed, sample_count,
                                               start_sample=start_sample)
        self.env = 'libero'
        self.level = level
        root = Path(release)
        self.release = root
        self._arrays = None
        self._handles = None

    def __getstate__(self):
        state = dict(self.__dict__)
        state['_arrays'] = None
        state['_handles'] = None
        return state

    def arrays(self):
        if self._arrays is None:
            self._arrays = {'state': np.load(self.release / 'state.npy', mmap_mode='r'),
                            'actions': np.load(self.release / 'actions.npy', mmap_mode='r'),
                            'prompt': np.load(self.release / ('prompts-%s.npy' % self.level), mmap_mode='r')}
        return self._arrays

    def row(self, index):
        return self.ds.identity(index)

    def bounds(self, row):
        return int(self.ds.starts[row]), int(self.ds.ends[row])

    def prompt(self, row):
        return self.ds.strings[int(self.arrays()['prompt'][row])]

    def frames(self, rows):
        """{camera: [uint8 HWC 256x256 per row]} (corpus image[local] = (agentview, wrist), stored 180-degree rotated as
        the runner sends them)."""
        out = {c: [] for c in ENV_SPEC['libero']['cameras']}
        for row in rows:
            handle = self.ds._open(int(self.ds.files[row]))
            image = handle['image'][row - int(self.ds.starts[row])]
            out['image'].append(np.ascontiguousarray(image[0]))
            out['wrist_image'].append(np.ascontiguousarray(image[1]))
        return out


class W1Source:
    """W1 release (RoboMME or RoboCasa) through w1_data (stream identity, prompts, images)."""

    def __init__(self, env, release_dir, data_root, condition, subset, seed, sample_count, start_sample=0, batch_size=256):
        import w1_data as wd  # not kept on the instance: the source must pickle (DataLoader workers, spawn)
        if is_nocoord(condition):  # 2026-10-06: I+PM-nc / I+M-nc (see NOCOORD_SLUGS); no-op for every other condition
            register_nocoord_conditions(wd)
        self.env = env
        self.release = wd.EnvRelease(release_dir, env, data_root)
        self.condition = wd.canonical_condition(condition)
        self.dataset = wd.W1Dataset({env: self.release}, env, self.condition, subset, seed, sample_count, batch_size,
                                    start_sample=start_sample)

    def __setstate__(self, state):
        """Default unpickling plus, for I+PM-nc / I+M-nc only, their registration in this process's w1_data (a spawned
        worker re-imports w1_data without it; forked workers inherit it)."""
        self.__dict__.update(state)
        if is_nocoord(self.__dict__.get('condition')):
            import w1_data as wd
            register_nocoord_conditions(wd)

    def row(self, index):
        return self.dataset.identity(index)[1]

    def bounds(self, row):
        e = self.release.episodes[self.release.episode_index_of_row(row)]
        return int(e['start']), int(e['end'])

    def prompt(self, row):
        return self.release.prompt(self.condition, row)

    def arrays(self):
        return self.release.arrays()

    def frames(self, rows):
        out = {c: [] for c in ENV_SPEC[self.env]['cameras']}
        for row in rows:
            images = self.release.images(row)
            for c in out:
                out[c].append(np.ascontiguousarray(images[c]))
        return out


# ------------------------------------------------------------------------------------------- samples


class SampleBuilder:
    def __init__(self, env, stats, horizon, history, spacing, augment=True, seed=0):
        self.env, self.spec = env, ENV_SPEC[env]
        self.stats, self.horizon, self.history, self.spacing = stats, int(horizon), int(history), int(spacing)
        self.aug = Augmenter(augment)
        self.seed = int(seed)
        if self.stats is not None and (int(self.stats['horizon']) < self.horizon
                                       or int(self.stats['action_dim']) != self.spec['action_dim']):
            raise ValueError('statistics horizon/dim %s/%s do not fit H=%d, D=%d' % (
                self.stats['horizon'], self.stats['action_dim'], self.horizon, self.spec['action_dim']))

    def history_rows(self, row, start):
        rows = [row - (self.history - 1 - k) * self.spacing for k in range(self.history)]
        return rows, [r >= start for r in rows]

    def images(self, frames_by_cam, valid, sample_key):
        """frames_by_cam: {cam: [HWC uint8 per valid slot]} -> {hy_key: uint8 (K, 224, 224, 3)}."""
        self.aug.seed(stable_int('hyvla-aug', self.seed, sample_key))
        out = {}
        for ci, (cam, key) in enumerate(zip(self.spec['cameras'], hy_keys(self.env))):
            stack = np.zeros((self.history, IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
            it = iter(frames_by_cam[cam])
            for k, ok in enumerate(valid):
                if ok:
                    image = resize_with_pad(next(it))
                    stack[k] = self.aug(np.ascontiguousarray(image), head=(ci == 0))
            out[key] = stack
        return out

    def actions(self, arrays, row, end):
        window = action_window(arrays['actions'], arrays['state'], row, end, self.horizon, self.spec['delta'])
        stats = {'mean': np.asarray(self.stats['mean'])[:self.horizon], 'std': np.asarray(self.stats['std'])[:self.horizon]}
        norm = normalize(window, stats)
        padded = np.zeros((self.horizon, MAX_DIM), np.float32)
        padded[:, :norm.shape[1]] = norm
        return padded

    def blind_images(self):
        """+blind: every slot of every camera = the constant raw frame through resize_with_pad (no augmentation)."""
        frame = np.asarray(resize_with_pad(blind_frame(self.env)), np.uint8)
        if frame.shape != (IMAGE_SIZE, IMAGE_SIZE, 3) or frame.any():
            raise RuntimeError('blind frame is not the all-zero %dx%d frame' % (IMAGE_SIZE, IMAGE_SIZE))
        return {key: np.repeat(frame[None], self.history, axis=0) for key in hy_keys(self.env)}

    def build(self, source, row, sample_key):
        start, end = source.bounds(row)
        rows, valid = self.history_rows(row, start)
        arrays = source.arrays()
        if getattr(source, 'blind', False):  # 2026-11-05 +blind: no pixel is read
            images = self.blind_images()
        else:
            frames = source.frames([r for r, ok in zip(rows, valid) if ok])
            images = self.images(frames, valid, sample_key)
        return {'images': images, 'action': self.actions(arrays, row, end),
                'state': np.zeros(MAX_DIM, np.float32), 'task': source.prompt(row), 'row': int(row),
                'valid': np.asarray(valid)}


class StreamDataset:
    """Map-style dataset over pi0.5's sample stream: index i of the run = pi0.5's sample i (global batch i // 256)."""

    def __init__(self, source, builder):
        self.source, self.builder = source, builder

    def __len__(self):
        return 1 << 62

    def __getitem__(self, index):
        row = self.source.row(int(index))
        sample = self.builder.build(self.source, row, ('stream', int(index)))
        sample['index'] = int(index)
        return sample


class StreamBatchSampler:
    """Global step s covers stream samples [s*B, (s+1)*B) (B = global batch), exactly pi0.5's batch s; rank r,
    accumulation micro-step a gets the slice [s*B + (a*W + r)*m, +m) (m = per-device batch)."""

    def __init__(self, start_step, total_steps, global_batch, world, rank, micro):
        if global_batch % (world * micro):
            raise ValueError('global batch %d is not a multiple of world %d x micro %d' % (global_batch, world, micro))
        self.start, self.total = int(start_step), int(total_steps)
        self.B, self.W, self.r, self.m = int(global_batch), int(world), int(rank), int(micro)
        self.accum = self.B // (self.W * self.m)

    def __len__(self):
        return (self.total - self.start) * self.accum

    def __iter__(self):
        for s in range(self.start, self.total):
            for a in range(self.accum):
                first = s * self.B + (a * self.W + self.r) * self.m
                yield list(range(first, first + self.m))


def collate(samples):
    import torch
    keys = [k for k in HY_KEYS if k in samples[0]['images']]
    batch = {k: torch.from_numpy(np.stack([s['images'][k] for s in samples])).permute(0, 1, 4, 2, 3).float() / 255.0
             for k in keys}
    batch['action'] = torch.from_numpy(np.stack([s['action'] for s in samples]))
    batch['observation.state'] = torch.from_numpy(np.stack([s['state'] for s in samples]))
    batch['task'] = [s['task'] for s in samples]
    batch['cvla_index'] = [s.get('index') for s in samples]
    batch['cvla_row'] = [s['row'] for s in samples]
    batch['cvla_valid'] = torch.from_numpy(np.stack([s['valid'] for s in samples]))
    return batch


# ------------------------------------------------------------------------------------------- RoboCasa windows


GOP = 250

try:  # RobocasaWindows must be a torch IterableDataset (the DataLoader otherwise treats it as map-style and asks len())
    from torch.utils.data import IterableDataset as _IterableBase
except ImportError:  # dev-host tools without torch (statistics) never build a DataLoader
    _IterableBase = object


class SegmentDecoder:
    """Decode the frames of one official RoboCasa mp4 (h264, 20 fps, keyframes every 250 frames, B-frames) that a set
    of anchors needs, in one pass from the keyframe at or before the earliest frame: frame-exact by pts (as
    w1_data.decode_video_frame, which pi0.5 used per frame; PyAV, one thread)."""

    @staticmethod
    def decode(path, wanted):
        import av
        wanted = sorted(set(int(w) for w in wanted))
        out = {}
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = 'NONE'
            step = round(1.0 / (float(stream.average_rate) * float(stream.time_base)))
            base = int(stream.start_time or 0)
            container.seek(base + wanted[0] * step, stream=stream, backward=True, any_frame=False)
            todo = set(wanted)
            last = wanted[-1]
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                idx = (frame.pts - base) // step
                if (frame.pts - base) % step == 0 and idx in todo:
                    out[idx] = frame.to_ndarray(format='rgb24')
                    todo.discard(idx)
                if idx >= last or not todo:
                    break
        missing = sorted(set(wanted) - set(out))
        if missing:
            raise ValueError('frames %s not found in %s' % (missing[:5], path))
        return out


class RobocasaWindows(_IterableBase):
    """Iterable of collated micro-batches for one rank: window sampling with the pi0.5 W1 distribution (tasks balanced;
    within a task every training frame has the same expected number of samples). Per window: a task (seeded per-cycle
    task permutation, as w1_data.EnvStream), a frame uniform among the task's training frames, the GOP-aligned segment
    containing it (chosen with probability proportional to its length), then `anchors` rows uniform within the segment
    (without replacement; with replacement in a segment shorter than `anchors`, i.e. an episode tail); every frame the
    anchors' K-frame histories need is decoded once per camera. Windows of a DataLoader worker go into a buffer of `buffer_windows` windows; micro-batches
    are drawn uniformly from the buffered samples. Seeded by (run seed, rank, worker, resume step)."""

    def __init__(self, source, builder, micro, rank, world, start_step, anchors=32, buffer_windows=8):
        if getattr(source, 'blind', False):  # 2026-11-05: +blind is LIBERO-only (blind_of refuses earlier anyway)
            raise ValueError('+blind is not implemented for RoboCasa window sampling')
        self.source, self.builder = source, builder
        self.micro, self.rank, self.world, self.start_step = int(micro), int(rank), int(world), int(start_step)
        self.anchors, self.buffer_windows = int(anchors), int(buffer_windows)

    def _tables(self):
        stream = self.source.dataset.streams[self.source.env]
        return stream.tasks, stream._starts, stream._cum, stream.task_frames

    def __iter__(self):
        import torch
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        seed = stable_int('hyvla-robocasa-windows', self.builder.seed, self.rank, wid, self.start_step)
        rng = np.random.default_rng(seed)
        tasks, starts, cums, frames = self._tables()
        buffer, counter, cycle, order = [], 0, 0, []
        release = self.source.release
        while True:
            while len(buffer) < self.buffer_windows * self.anchors:
                if not order:
                    order = list(np.random.default_rng([seed, 11, cycle]).permutation(len(tasks)))
                    cycle += 1
                t = int(order.pop())
                local = int(rng.integers(frames[t]))
                ep = int(np.searchsorted(cums[t], local, side='right'))
                before = int(cums[t][ep - 1]) if ep else 0
                row = int(starts[t][ep] + (local - before))
                start, end = self.source.bounds(row)
                g = (row - start) // GOP
                seg_lo, seg_hi = start + g * GOP, min(end, start + (g + 1) * GOP)
                # always `anchors` draws: without replacement from a full segment, with replacement from a short
                # episode-tail segment, so every training frame of the task has the same expected sample count
                short = seg_hi - seg_lo < self.anchors
                anchor_rows = sorted(int(x) for x in rng.choice(np.arange(seg_lo, seg_hi), size=self.anchors, replace=short))
                need = sorted({r - start for a in anchor_rows for r, ok in zip(*self.builder.history_rows(a, start)) if ok})
                episode = release.episodes[release.episode_index_of_row(row)]
                offset = int(episode.get('video_frame_offset', 0))
                import w1_data
                videos = {w1_data.normalize_camera(k): v for k, v in episode['videos'].items()}
                decoded = {cam: SegmentDecoder.decode(release.data_root / videos[cam], [n + offset for n in need])
                           for cam in ENV_SPEC['robocasa']['cameras']}
                arrays = self.source.arrays()
                for a in anchor_rows:
                    rows, valid = self.builder.history_rows(a, start)
                    fr = {cam: [decoded[cam][r - start + offset] for r, ok in zip(rows, valid) if ok]
                          for cam in decoded}
                    key = ('window', self.rank, wid, counter)
                    counter += 1
                    sample = {'images': self.builder.images(fr, valid, key), 'action': self.builder.actions(arrays, a, end),
                              'state': np.zeros(MAX_DIM, np.float32), 'task': self.source.prompt(a), 'row': int(a),
                              'valid': np.asarray(valid), 'index': None}
                    buffer.append(sample)
            picks = sorted(rng.choice(len(buffer), size=self.micro, replace=False), reverse=True)
            yield collate([buffer.pop(i) for i in picks])


# ------------------------------------------------------------------------------------------- run-level helpers


def load_stats(path):
    rec = json.loads(Path(path).read_text())
    return rec


def make_source(env, run, local_root, sample_count, start_sample=0):
    """Source for a run.json (paths with {LOCAL_ROOT} resolved by the caller); 2026-11-05: marked blind (source.blind)
    when the run is +blind (blind_of), which SampleBuilder.build reads."""
    blind = blind_of(run)
    data = run['hyvla']['data']
    if env == 'libero':
        source = LiberoSource(data['release'], data['episodes_root'], run['condition'], run['subset'], run['seed'],
                              sample_count, start_sample)
    else:
        source = W1Source(env, data['release'], data['data_root'], run['condition'], run['subset'], run['seed'],
                          sample_count, start_sample, batch_size=int(run['recipe']['global_batch_size']))
    source.blind = blind
    return source
