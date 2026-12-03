"""Context-for-VLA training data for OpenVLA-OFT (2026-10-06; project notes).

+blind version (2026-11-05, a project note; scripts/oft/blind/): scripts/oft/cvla_oft_data.py
(v1, sha256 fc384919...) plus ONE switch, OftSampleBuilder(blind=True) (train_oft_ctx.py passes run.json "blind"):
  * every camera frame is replaced at the raw-frame level -- the decoded frame, before resize_with_pad -- by one constant
    all-zero image of the same shape and dtype (blank_like; the eval server blanks the runner's frames the same way:
    scripts/oft/blind/oft_policy.py OftAdapter.model_images), so the 224 image is all zero for every sample and camera;
  * OFT's image augmentation is not applied to a blank frame: on a constant image its brightness step (x + U(-0.2, 0.2),
    clipped to [0, 1]) turns black into a random gray level (0..51 after the uint8 cast, half the draws), different per
    sample and camera -- the only one of the five ops that can change a constant image (crop / resize, contrast,
    saturation and hue leave a constant gray image unchanged). Its draws come from a fresh generator per (seed, sample,
    camera), so skipping it changes no other random number (rows, prompts, actions, LoRA / head init);
  * hence every pixel_values tensor is blank_pixel_values(): the base processor transform of the all-zero 224 image per
    camera, bit for bit (checked on every batch by the blind train_oft_ctx.py).
blind=False: v1 exactly.

A PyTorch adapter over the pi0.5 / Hy loaders instead of OFT's RLDS (TensorFlow) pipeline: the rows, split membership,
frame/action pairing, pixels and prompt strings are those of the pi0.5 and Hy runs (the sources are
cvla_hyvla_data.LiberoSource / W1Source, i.e. ladder_dataset.LadderDataset and w1_data.W1Dataset, unchanged):
  libero    ladder release (ladder-20260926-v3) + lossless corpus HDF5, sample stream = LadderDataset.identity
  robomme   W1 release (w1-robomme-20260929, release JPEG HDF5), stream = W1Dataset.identity (task-balanced)
  robocasa  W1 release arrays/prompts + official mp4 (scripts/groot/stage_robocasa.py), GOP-window sampling with the
            same task-balanced distribution as W1Dataset (as Hy; OftRobocasaWindows = cvla_hyvla_data.RobocasaWindows
            with one frame per sample)
Why not RLDS: identical samples to the other families (step s of a run = pi0.5's global batch s for LIBERO/RoboMME, so a
resumed run continues the exact stream), no TensorFlow in the training process, and no multi-hour RLDS conversion;
the OFT-specific pieces of the RLDS pipeline are reproduced here:
  * prompt: upstream human turn "What action should the robot take to {text}?" in PurePromptBuilder ("In: ...\nOut: "),
    text VERBATIM (upstream lower-cases it) -- an empty L0 prompt is a normal sample (upstream skip_unlabeled would
    drop it); input ids / labels exactly as RLDSBatchTransform (oft_model.training_ids, checked against upstream's
    character route), stop token predicted;
  * actions: H=10 window of the pi0.5 rule (actions[min(t+k, end-1)], every training row is a sample; upstream chunking
    would drop the last H-1 rows of an episode), RoboMME arm dims minus the current joints (gripper absolute), then the
    upstream normalization of this environment's constant set (BOUNDS_Q99 for LIBERO/RoboMME, BOUNDS for RoboCasa):
    2 (x - low) / (high - low + 1e-8) - 1 clipped to [-1, 1], dims with min == max -> 0, statistics over this subset's
    training windows (all H positions pooled, as the RoboMME authors' OFT statistics);
  * images: per camera the frame at row t, the runners' resize_with_pad to 224 (pi0.5/Hy training resize), OFT image
    augmentation (dlimp augment_image with OFT's kwargs: random_resized_crop scale 0.9 ratio 1 -- whose stateless draws
    put the crop on the diagonal --, brightness +-0.2, contrast [0.8, 1.2], saturation [0.8, 1.2], hue +-0.05, clip
    after each op; independent per camera; seeded by (run seed, sample, camera) so every condition sees the same
    augmentation), then the base PrismaticImageProcessor transform (DINOv2 + SigLIP normalization, 6 channels per
    image); cameras in pi0.5's order (primary first, then wrists), concatenated on channels.
  * no proprio (use_proprio False).
Numpy-only at import (torch, PIL, h5py, av load lazily).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

VERSION = 'oft-data-v1-blind1'
BLIND = {'version': 'blind1', 'fill': 0, 'level': 'raw frame (decoded, before resize_with_pad)',
         'augmentation': 'not applied to blank frames (brightness would turn black into a random gray level)'}
HORIZON = 10
IMAGE_SIZE = 224
CROP_SCALE = 0.9
ENV_SPEC = {
    'libero': {'action_dim': 7, 'cameras': ('image', 'wrist_image'), 'delta': None, 'norm': 'bounds_q99'},
    'robomme': {'action_dim': 8, 'cameras': ('front', 'wrist'), 'delta': (0, 7), 'norm': 'bounds_q99'},
    'robocasa': {'action_dim': 12, 'cameras': ('agentview_left', 'eye_in_hand', 'agentview_right'), 'delta': None,
                 'norm': 'bounds'},
}
AUGMENT = {'random_resized_crop': {'scale': [0.9, 0.9], 'ratio': [1.0, 1.0]}, 'random_brightness': 0.2,
           'random_contrast': [0.8, 1.2], 'random_saturation': [0.8, 1.2], 'random_hue': 0.05,
           'order': ['random_resized_crop', 'random_brightness', 'random_contrast', 'random_saturation', 'random_hue']}


def hy():
    import cvla_hyvla_data
    return cvla_hyvla_data


def stable_int(*parts):
    digest = hashlib.sha256('|'.join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], 'little') >> 1


# ------------------------------------------------------------------------------------------------ statistics


def window_stats(actions, state, episodes, horizon, delta, quantile_rows=1_000_000, seed=0):
    """Per-dim statistics of the training targets: the H-step windows of every training row, all H positions pooled
    (RoboMME arm dims minus the current joints). min/max/mean/std are exact (streamed over every window); q01/q99
    (numpy linear quantiles, as the RoboMME authors' compute_robomme_dataset_statistics.py) are exact when the subset
    has at most `quantile_rows` rows, else from a seeded uniform subsample of that many rows (recorded)."""
    rows_all = np.concatenate([np.arange(s, e) for s, e in episodes])
    ends_all = np.concatenate([np.full(e - s, e) for s, e in episodes])
    dim = actions.shape[1]

    def windows(rows, ends):
        idx = np.minimum(rows[:, None] + np.arange(horizon)[None], ends[:, None] - 1)
        w = np.asarray(actions[idx.reshape(-1)], dtype=np.float64).reshape(len(rows), horizon, dim)
        if delta is not None:
            a, b = delta
            w[:, :, a:b] -= np.asarray(state[rows][:, a:b], dtype=np.float64)[:, None]
        return w.reshape(-1, dim)

    n, s1, s2 = 0, np.zeros(dim), np.zeros(dim)
    lo, hi = np.full(dim, np.inf), np.full(dim, -np.inf)
    for i in range(0, len(rows_all), 1 << 16):
        x = windows(rows_all[i:i + (1 << 16)], ends_all[i:i + (1 << 16)])
        n += len(x)
        s1 += x.sum(0)
        s2 += (x * x).sum(0)
        lo, hi = np.minimum(lo, x.min(0)), np.maximum(hi, x.max(0))
    mean = s1 / n
    out = {'mean': mean.tolist(), 'std': np.sqrt(np.maximum(s2 / n - mean * mean, 0)).tolist(), 'min': lo.tolist(),
           'max': hi.tolist(), 'rows': int(len(rows_all)), 'values_per_dim': int(n), 'horizon': int(horizon),
           'action_dim': int(dim), 'delta_dims': list(delta) if delta else None, 'pooled_positions': True}
    q_rows, q_ends = rows_all, ends_all
    if len(rows_all) > quantile_rows:
        pick = np.sort(np.random.default_rng(seed).choice(len(rows_all), quantile_rows, replace=False))
        q_rows, q_ends = rows_all[pick], ends_all[pick]
    x = np.concatenate([windows(q_rows[i:i + (1 << 16)], q_ends[i:i + (1 << 16)]) for i in range(0, len(q_rows), 1 << 16)])
    out['q01'] = np.quantile(x, 0.01, axis=0).tolist()
    out['q99'] = np.quantile(x, 0.99, axis=0).tolist()
    out['quantiles'] = 'exact' if len(q_rows) == len(rows_all) else 'subsample of %d rows (seed %d)' % (len(q_rows), seed)
    q01, q99 = np.asarray(out['q01']), np.asarray(out['q99'])
    out['frac_outside_q01_q99'] = (((x < q01) | (x > q99)).mean(0)).tolist()
    return out


def bounds(stats, norm):
    if norm == 'bounds_q99':
        return np.asarray(stats['q01'], np.float64), np.asarray(stats['q99'], np.float64)
    if norm == 'bounds':
        return np.asarray(stats['min'], np.float64), np.asarray(stats['max'], np.float64)
    raise ValueError(norm)


def normalize(window, stats, norm):
    """Upstream normalize_action_and_proprio for BOUNDS / BOUNDS_Q99 (mask all True): clip(2 (x-low)/(high-low+1e-8)-1,
    -1, 1); then dims whose min == max -> 0 (upstream's zeros_mask)."""
    low, high = bounds(stats, norm)
    x = np.clip(2.0 * (np.asarray(window, np.float64) - low) / (high - low + 1e-8) - 1.0, -1.0, 1.0)
    dead = np.asarray(stats['min']) == np.asarray(stats['max'])
    x[..., dead] = 0.0
    return x.astype(np.float32)


def unnormalize(normalized, stats, norm):
    """Upstream OpenVLAForActionPrediction._unnormalize_actions (mask all True)."""
    low, high = bounds(stats, norm)
    return (0.5 * (np.asarray(normalized, np.float64) + 1.0) * (high - low + 1e-8) + low).astype(np.float32)


# ------------------------------------------------------------------------------------------------ images


def tf_crop_and_resize(image, box, out_h, out_w):
    """tf.image.crop_and_resize (bilinear, one box) on a float32 HxWxC image; box = (y1, x1, y2, x2) normalized."""
    h, w = image.shape[:2]
    y1, x1, y2, x2 = [float(v) for v in box]
    if out_h > 1:
        ys = y1 * (h - 1) + np.arange(out_h) * ((y2 - y1) * (h - 1) / (out_h - 1))
    else:
        ys = np.array([0.5 * (y1 + y2) * (h - 1)])
    if out_w > 1:
        xs = x1 * (w - 1) + np.arange(out_w) * ((x2 - x1) * (w - 1) / (out_w - 1))
    else:
        xs = np.array([0.5 * (x1 + x2) * (w - 1)])
    if ys.min() < 0 or ys.max() > h - 1 or xs.min() < 0 or xs.max() > w - 1:
        raise ValueError('crop box outside the image (TF would extrapolate)')
    top, left = np.floor(ys).astype(np.int64), np.floor(xs).astype(np.int64)
    bottom, right = np.ceil(ys).astype(np.int64), np.ceil(xs).astype(np.int64)
    yl, xl = (ys - top)[:, None, None], (xs - left)[None, :, None]
    img = np.asarray(image, np.float32)
    tl, tr = img[top][:, left], img[top][:, right]
    bl, br = img[bottom][:, left], img[bottom][:, right]
    t = tl + (tr - tl) * xl
    b = bl + (br - bl) * xl
    return (t + (b - t) * yl).astype(np.float32)


def to_float(image):
    return np.asarray(image, np.float32) / 255.0


def to_uint8(image):
    """tf.image.convert_image_dtype(float32 -> uint8, saturate=True): saturate_cast(x * 255.5)."""
    return np.clip(np.asarray(image, np.float32) * 255.5, 0, 255).astype(np.uint8)


def rgb_to_hsv(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    d = mx - mn
    v = mx
    s = np.where(mx > 0, d / np.where(mx > 0, mx, 1), 0.0)
    safe = np.where(d > 0, d, 1)
    h = np.where(mx == r, (g - b) / safe, np.where(mx == g, 2.0 + (b - r) / safe, 4.0 + (r - g) / safe)) / 6.0
    h = np.where(d > 0, h % 1.0, 0.0)
    return np.stack([h, s, v], -1)


def hsv_to_rgb(hsv):
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    i = np.floor(h * 6.0)
    f = h * 6.0 - i
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    i = i.astype(np.int64) % 6
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], -1)


def oft_augment(image_u8, rng):
    """dlimp augment_image with OFT's image_augment_kwargs (see module docstring); uint8 in, uint8 out."""
    x = to_float(image_u8)
    h, w = x.shape[:2]
    side = math.sqrt(AUGMENT['random_resized_crop']['scale'][0] / AUGMENT['random_resized_crop']['ratio'][0])
    u = rng.uniform(0.0, 1.0)  # dlimp draws the height and width offsets with the same stateless seed -> same u
    off = u * (1.0 - side)
    x = np.clip(tf_crop_and_resize(x, (off, off, off + side, off + side), h, w), 0, 1)
    x = np.clip(x + rng.uniform(-AUGMENT['random_brightness'], AUGMENT['random_brightness']), 0, 1)
    f = rng.uniform(*AUGMENT['random_contrast'])
    mean = x.mean(axis=(0, 1), keepdims=True)
    x = np.clip((x - mean) * f + mean, 0, 1)
    hsv = rgb_to_hsv(x)
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(*AUGMENT['random_saturation']), 0, 1)
    x = np.clip(hsv_to_rgb(hsv), 0, 1)
    hsv = rgb_to_hsv(x)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-AUGMENT['random_hue'], AUGMENT['random_hue'])) % 1.0
    x = np.clip(hsv_to_rgb(hsv), 0, 1)
    return to_uint8(x)


def center_crop(image_u8):
    """OFT evaluation (experiments/robot/openvla_utils.center_crop_image): the centered 90 %-area crop resized back."""
    x = to_float(image_u8)
    h, w = x.shape[:2]
    side = math.sqrt(CROP_SCALE)
    off = (1.0 - side) / 2.0
    return to_uint8(np.clip(tf_crop_and_resize(x, (off, off, off + side, off + side), h, w), 0, 1))


def pixel_values(image_transform, images):
    """[uint8 HxWx3 per camera, primary first] -> float32 (6 N, 224, 224): the base PrismaticImageProcessor transform
    per image, channels concatenated as upstream's collator (primary, then wrists)."""
    import torch
    from PIL import Image
    return torch.cat([image_transform(Image.fromarray(np.ascontiguousarray(im)).convert('RGB')) for im in images], 0)


def blank_like(frame):
    """+blind: the one constant image that replaces a camera frame (all zero, same shape and dtype as the frame)."""
    frame = np.asarray(frame)
    return np.full(frame.shape, BLIND['fill'], dtype=frame.dtype)


def blank_pixel_values(image_transform, n_images):
    """+blind: the model input of every sample = pixel_values of the all-zero 224 image for each of n_images cameras."""
    return pixel_values(image_transform, [np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)] * int(n_images))


# ------------------------------------------------------------------------------------------------ samples


class OftSampleBuilder:
    def __init__(self, env, stats, tokenizer, image_transform, oft, horizon=HORIZON, augment=True, seed=0,
                 max_prompt_tokens=None, blind=False):
        """oft: a namespace with U (oft_model.import_oft), om (oft_model), action_tokenizer. blind: +blind (module
        docstring)."""
        self.env, self.spec = env, ENV_SPEC[env]
        self.stats, self.horizon = stats, int(horizon)
        self.tokenizer, self.image_transform, self.oft = tokenizer, image_transform, oft
        self.augment, self.seed = bool(augment), int(seed)
        self.blind = bool(blind)
        self.max_prompt_tokens = max_prompt_tokens
        self._prompt_cache = {}
        if int(stats['action_dim']) != self.spec['action_dim']:
            raise ValueError('statistics dim %s != %d' % (stats['action_dim'], self.spec['action_dim']))
        if self.spec['norm'] != oft.U.norm or self.horizon != oft.U.H or self.spec['action_dim'] != oft.U.D:
            raise ValueError('data spec %s/%d/%d != OFT constants %s/%d/%d' % (
                self.spec['norm'], self.horizon, self.spec['action_dim'], oft.U.norm, oft.U.H, oft.U.D))

    def history_rows(self, row, start):  # interface of cvla_hyvla_data's window sampler (one frame per sample)
        return [row], [True]

    def images(self, frames_by_cam, sample_key):
        """{cam: [uint8 frame]} -> float32 (6 N, 224, 224)."""
        out = []
        resize = hy().resize_with_pad
        for ci, cam in enumerate(self.spec['cameras']):
            frame = np.ascontiguousarray(frames_by_cam[cam][0])
            if self.blind:  # +blind: the raw frame -> the constant all-zero image, before any preprocessing
                frame = blank_like(frame)
            image = resize(frame)
            if self.augment and not self.blind:  # +blind: no augmentation of the blank frame (module docstring)
                image = oft_augment(image, np.random.default_rng(stable_int('oft-aug', self.seed, sample_key, ci)))
            out.append(image)
        return pixel_values(self.image_transform, out)

    def actions(self, arrays, row, end):
        window = hy().action_window(arrays['actions'], arrays['state'], row, end, self.horizon, self.spec['delta'])
        return normalize(window, self.stats, self.spec['norm'])

    def ids(self, text, normalized):
        U, om = self.oft.U, self.oft.om
        if text not in self._prompt_cache:
            p = om.prompt_ids(U, self.tokenizer, text)
            if self.max_prompt_tokens and len(p) > self.max_prompt_tokens:
                raise ValueError('prompt has %d OpenVLA tokens > %d (never truncated): %r' % (
                    len(p), self.max_prompt_tokens, text[:120]))
            if len(self._prompt_cache) > 200000:
                self._prompt_cache.clear()
            self._prompt_cache[text] = np.asarray(p, np.int64)
        p = self._prompt_cache[text]
        a = om.action_token_ids(self.oft.action_tokenizer, normalized)
        ids = np.concatenate([p, a, [U.STOP_INDEX]])
        labels = ids.copy()
        labels[:len(p)] = U.IGNORE_INDEX
        return ids, labels

    def build(self, source, row, sample_key):
        start, end = source.bounds(row)
        frames = source.frames([row])
        actions = self.actions(source.arrays(), row, end)
        text = source.prompt(row)
        ids, labels = self.ids(text, actions)
        return {'pixel_values': self.images(frames, sample_key), 'input_ids': ids, 'labels': labels, 'actions': actions,
                'row': int(row), 'text': text}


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


class Collator:
    """upstream PaddedCollatorForActionPrediction (right padding with the pad token, labels IGNORE, attention mask =
    input_ids != pad), except that a batch longer than model_max_length raises instead of being truncated."""

    def __init__(self, pad_token_id, model_max_length, ignore_index=-100):
        self.pad, self.max_len, self.ignore = int(pad_token_id), int(model_max_length), int(ignore_index)

    def __call__(self, samples):
        import torch
        n = max(len(s['input_ids']) for s in samples)
        if n > self.max_len:
            raise ValueError('sequence of %d tokens > model_max_length %d (never truncated)' % (n, self.max_len))
        ids = torch.full((len(samples), n), self.pad, dtype=torch.long)
        labels = torch.full((len(samples), n), self.ignore, dtype=torch.long)
        for i, s in enumerate(samples):
            ids[i, :len(s['input_ids'])] = torch.from_numpy(s['input_ids'])
            labels[i, :len(s['labels'])] = torch.from_numpy(s['labels'])
        return {'pixel_values': torch.stack([s['pixel_values'] for s in samples]), 'input_ids': ids,
                'attention_mask': ids.ne(self.pad), 'labels': labels,
                'actions': torch.from_numpy(np.stack([s['actions'] for s in samples])),
                'cvla_index': [s.get('index') for s in samples], 'cvla_row': [s['row'] for s in samples],
                'cvla_text': [s['text'] for s in samples]}


# ------------------------------------------------------------------------------------------------ RoboCasa windows


try:
    from torch.utils.data import IterableDataset as _IterableBase
except ImportError:  # dev-host statistics tools without torch
    _IterableBase = object


class OftRobocasaWindows(_IterableBase):
    """cvla_hyvla_data.RobocasaWindows with one frame per sample (Hy's RoboCasa sampling: tasks
    balanced as w1_data.EnvStream, a frame uniform among the task's training frames, its GOP-aligned 250-frame segment,
    `anchors` rows uniform in the segment, decoded once per camera; micro-batches drawn uniformly from a buffer of
    `buffer_windows` windows). Seeded by (run seed, rank, worker, resume step)."""

    def __init__(self, source, builder, collate, micro, rank, world, start_step, anchors=32, buffer_windows=8):
        self.source, self.builder, self.collate = source, builder, collate
        self.micro, self.rank, self.world, self.start_step = int(micro), int(rank), int(world), int(start_step)
        self.anchors, self.buffer_windows = int(anchors), int(buffer_windows)

    def __iter__(self):
        import torch
        H = hy()
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        seed = stable_int('oft-robocasa-windows', self.builder.seed, self.rank, wid, self.start_step)
        rng = np.random.default_rng(seed)
        stream = self.source.dataset.streams[self.source.env]
        tasks, starts, cums, frames = stream.tasks, stream._starts, stream._cum, stream.task_frames
        buffer, counter, cycle, order = [], 0, 0, []
        release = self.source.release
        import w1_data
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
                g = (row - start) // H.GOP
                seg_lo, seg_hi = start + g * H.GOP, min(end, start + (g + 1) * H.GOP)
                short = seg_hi - seg_lo < self.anchors
                anchor_rows = sorted(int(x) for x in rng.choice(np.arange(seg_lo, seg_hi), size=self.anchors, replace=short))
                episode = release.episodes[release.episode_index_of_row(row)]
                offset = int(episode.get('video_frame_offset', 0))
                videos = {w1_data.normalize_camera(k): v for k, v in episode['videos'].items()}
                need = sorted({a - start for a in anchor_rows})
                decoded = {cam: H.SegmentDecoder.decode(release.data_root / videos[cam], [n + offset for n in need])
                           for cam in ENV_SPEC['robocasa']['cameras']}
                arrays = self.source.arrays()
                for a in anchor_rows:
                    key = ('window', self.rank, wid, counter)
                    counter += 1
                    fr = {cam: [decoded[cam][a - start + offset]] for cam in decoded}
                    actions = self.builder.actions(arrays, a, end)
                    text = self.source.prompt(a)
                    ids, labels = self.builder.ids(text, actions)
                    buffer.append({'pixel_values': self.builder.images(fr, key), 'input_ids': ids, 'labels': labels,
                                   'actions': actions, 'row': int(a), 'text': text, 'index': None})
            picks = sorted(rng.choice(len(buffer), size=self.micro, replace=False), reverse=True)
            yield self.collate([buffer.pop(i) for i in picks])


def make_source(env, run, local_root, sample_count, start_sample=0):
    """cvla_hyvla_data.make_source with this run's data paths ({LOCAL_ROOT} resolved by the caller)."""
    data = run['oft']['data']
    H = hy()
    if env == 'libero':
        return H.LiberoSource(data['release'], data['episodes_root'], run['condition'], run['subset'], run['seed'],
                              sample_count, start_sample)
    return H.W1Source(env, data['release'], data['data_root'], run['condition'], run['subset'], run['seed'],
                      sample_count, start_sample, batch_size=int(run['recipe']['global_batch_size']))
