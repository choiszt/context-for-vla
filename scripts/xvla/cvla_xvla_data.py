"""Context-for-VLA training data for X-VLA.

X-VLA reads the pi0.5 sources through the same loaders as Hy (scripts/hyvla/cvla_hyvla_data.py, which wraps pi0.5's own
ladder_dataset.LadderDataset / w1_data.W1Dataset), so rows, split membership, frame/action pairing, pixels and prompt
strings are those of the pi0.5 (and Hy) runs:
  libero    ladder release + lossless corpus HDF5 frames; sample stream = LadderDataset.identity
            (frame-uniform per-epoch permutation of the subset's rows; depends on (subset, seed) only)
  robomme   W1 release (arrays, prompts, release JPEG HDF5), stream = W1Dataset.identity
            (task-balanced, condition-independent)
  robocasa  W1 release arrays/prompts + the official mp4 (staged beforehand), window sampling as
            Hy (same task-balanced distribution over (task, frame), GOP-aligned windows decoded once, several anchors
            per window) -- with one frame per sample instead of Hy's six.
A sample at release row t (episode [start, end)):
  images   the current frame of each camera in pi0.5's camera order (main view first: LIBERO agentview, RoboMME front,
           RoboCasa left agentview; then the wrist / other views), resized with the runners' resize_with_pad to 224x224
           (RoboMME: release JPEG decodes, as pi0.5 trained; its server adds the JPEG q95 round trip), then X-VLA's
           training augmentation ColorJitter(brightness 0.2, contrast 0.2, saturation 0.2, hue 0) in random order (the
           pretraining/fine-tuning pipeline's transform, reimplemented with a per-sample numpy RNG seeded by (run seed,
           sample key): identical across conditions, no global RNG touched). Missing third view: zeros, masked.
  actions  the H=30-step window actions[min(t+k, end-1)] (pi0.5's window rule; its first 10 rows are pi0.5's targets);
           RoboMME arm dims minus the current joints (pi0.5/GR00T/Hy delta); per-position z-score with this subset's
           training-row statistics (X-VLA itself does not normalize its EE6D targets; our native action spaces need it).
  state    none (the model gets zero proprioception).
  task     the condition's prompt string of row t, verbatim.
Pixel augmentation (recipe 'image_aug', default absent = off): X-VLA trained on the RoboCasa365 mp4 frames (x264 crf 23)
did not recognise live simulator renders of the same state in a pipeline check. With recipe['image_aug'] (a dict,
AUG_PRESETS['pixel-v1'] for the augmented runs) each camera
image, after resize_with_pad, gets: random crop (side x crop_scale, resized back) and rotation (uniform +-rotate_deg) on
the non-wrist cameras (openpi's pi0.5 training augmentation), the unchanged ColorJitter (same factors as without the
switch), then independently drawn Gaussian blur / unsharp mask, JPEG or one-frame libx264 (yuv420p) re-encode, and
additive Gaussian noise. Its RNG is a separate per-(run seed, sample key, camera) stream, so the jitter draws are those
of the switch-off pipeline; with the switch off, images() is bit-identical to xvla-data-v1.
Numpy-only at import; PIL, torch, torchvision, av load lazily.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / 'hyvla', HERE.parent, HERE.parent / 'w1'):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))
import cvla_hyvla_data as hd  # noqa: E402  (Hy's wrappers of the pi0.5 loaders)

VERSION = 'xvla-data-v1'
IMAGE_SIZE = 224
HORIZON = 30
NUM_VIEWS = 3
ENV_SPEC = {
    'libero': {'action_dim': 7, 'state_dim': 8, 'cameras': ('image', 'wrist_image'), 'delta': None,
               'max_text_tokens': 128, 'budget': 200},
    'robomme': {'action_dim': 8, 'state_dim': 8, 'cameras': ('front', 'wrist'), 'delta': (0, 7),
                'max_text_tokens': 144, 'budget': 120},
    'robocasa': {'action_dim': 12, 'state_dim': 16, 'cameras': ('agentview_left', 'eye_in_hand', 'agentview_right'),
                 'delta': None, 'max_text_tokens': 208, 'budget': 152},
}
JITTER = (0.2, 0.2, 0.2, 0.0)  # X-VLA datasets/dataset.py and paper Tab. 3: ColorJitter(0.2, 0.2, 0.2, 0)
WRIST_CAMERAS = ('wrist_image', 'wrist', 'eye_in_hand')
# recipe['image_aug'] presets (the recipe stores the full dict, so a run.json is self-describing)
AUG_PRESETS = {
    'pixel-v1': {
        'name': 'pixel-v1',
        'crop_scale': 0.95,            # openpi RandomCrop(0.95 x side) + Resize back (non-wrist cameras)
        'rotate_deg': 5.0,             # openpi Rotate((-5, 5)), bilinear, black corners (non-wrist cameras)
        'blur_p': 0.25, 'blur_sigma': [0.3, 1.2],          # PIL GaussianBlur(radius = sigma px at 224)
        'sharpen_p': 0.15, 'sharpen_percent': [40, 120],   # PIL UnsharpMask(radius 1, percent, threshold 0)
        'jpeg_p': 0.25, 'jpeg_quality': [40, 95],          # PIL JPEG (4:2:0) round trip
        'h264_p': 0.25, 'h264_crf': [18, 35],              # one-frame libx264 (yuv420p, veryfast) round trip
        'noise_p': 0.5, 'noise_sigma': [0.5, 4.0],         # additive N(0, sigma^2) gray levels, rounded, clipped
    },
}

stable_int = hd.stable_int
resize_with_pad = hd.resize_with_pad
compute_stats = hd.compute_stats
normalize = hd.normalize
unnormalize = hd.unnormalize
action_window = hd.action_window
LiberoSource = hd.LiberoSource
W1Source = hd.W1Source
StreamDataset = hd.StreamDataset
StreamBatchSampler = hd.StreamBatchSampler
SegmentDecoder = hd.SegmentDecoder
GOP = hd.GOP


class Jitter:
    """torchvision ColorJitter(0.2, 0.2, 0.2, 0) semantics (random order of the adjustments, factors uniform in
    [0.8, 1.2], hue off) with an explicit numpy generator instead of the global torch RNG."""

    def __init__(self, enabled=True):
        self.enabled = enabled

    def __call__(self, image, rng):
        if not self.enabled:
            return image
        from PIL import Image
        from torchvision.transforms import functional as F
        b, c, s, _ = JITTER
        order = rng.permutation(4)
        factors = [rng.uniform(1 - b, 1 + b), rng.uniform(1 - c, 1 + c), rng.uniform(1 - s, 1 + s), None]
        pil = Image.fromarray(image)
        for fn in order:
            f = factors[int(fn)]
            if f is None:
                continue
            if fn == 0:
                pil = F.adjust_brightness(pil, f)
            elif fn == 1:
                pil = F.adjust_contrast(pil, f)
            elif fn == 2:
                pil = F.adjust_saturation(pil, f)
        return np.asarray(pil)


def h264_roundtrip(image, crf):
    """uint8 HxWx3 (even H, W) -> the same frame after a one-frame libx264 encode (yuv420p, crf, preset veryfast,
    zerolatency, 1 thread) and decode: the codec family of the RoboCasa365 training videos (x264 crf 23, yuv420p)."""
    import fractions
    import av
    h, w = image.shape[:2]
    enc = av.CodecContext.create('libx264', 'w')
    enc.width, enc.height, enc.pix_fmt = w, h, 'yuv420p'
    enc.time_base = fractions.Fraction(1, 20)
    enc.thread_count = 1  # one thread: output independent of the machine's core count, no thread pool per call
    enc.options = {'crf': str(int(crf)), 'preset': 'veryfast', 'tune': 'zerolatency', 'threads': '1'}
    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format='rgb24').reformat(format='yuv420p')
    frame.pts = 0
    packets = list(enc.encode(frame)) + list(enc.encode(None))
    dec = av.CodecContext.create('h264', 'r')
    dec.thread_count = 1
    frames = []
    for p in packets:
        frames += dec.decode(p)
    frames += dec.decode(None)
    if len(frames) != 1:
        raise RuntimeError('h264 round trip returned %d frames' % len(frames))
    return frames[0].to_ndarray(format='rgb24')


class PixelAug:
    """recipe['image_aug'] (a dict; see AUG_PRESETS): geometric part before the ColorJitter, pixel part after it."""

    def __init__(self, cfg):
        self.cfg = dict(cfg)
        unknown = set(self.cfg) - set(AUG_PRESETS['pixel-v1'])
        if unknown:
            raise ValueError('unknown image_aug keys %s' % sorted(unknown))

    def geometric(self, image, rng, wrist):
        """Draws are made for every camera (wrist too) so the stream does not depend on the camera set."""
        from PIL import Image
        c = self.cfg
        h, w = image.shape[:2]
        side_h, side_w = int(round(h * c['crop_scale'])), int(round(w * c['crop_scale']))
        y0, x0 = int(rng.integers(0, h - side_h + 1)), int(rng.integers(0, w - side_w + 1))
        angle = float(rng.uniform(-c['rotate_deg'], c['rotate_deg']))
        if wrist:
            return image
        pil = Image.fromarray(image)
        if (side_h, side_w) != (h, w):
            pil = pil.crop((x0, y0, x0 + side_w, y0 + side_h)).resize((w, h), resample=Image.BILINEAR)
        if angle:
            pil = pil.rotate(angle, resample=Image.BILINEAR, fillcolor=(0, 0, 0))
        return np.asarray(pil)

    def pixel(self, image, rng):
        import io
        from PIL import Image, ImageFilter
        c = self.cfg
        u = rng.random(5)
        blur_s = float(rng.uniform(*c['blur_sigma']))
        sharp = int(rng.integers(c['sharpen_percent'][0], c['sharpen_percent'][1] + 1))
        quality = int(rng.integers(c['jpeg_quality'][0], c['jpeg_quality'][1] + 1))
        crf = int(rng.integers(c['h264_crf'][0], c['h264_crf'][1] + 1))
        sigma = float(rng.uniform(*c['noise_sigma']))
        noise_seed = int(rng.integers(1 << 62))
        out = image
        if u[0] < c['blur_p']:
            out = np.asarray(Image.fromarray(out).filter(ImageFilter.GaussianBlur(radius=blur_s)))
        elif u[1] < c['sharpen_p']:
            out = np.asarray(Image.fromarray(out).filter(ImageFilter.UnsharpMask(radius=1, percent=sharp, threshold=0)))
        if u[2] < c['jpeg_p']:
            buf = io.BytesIO()
            Image.fromarray(out).save(buf, format='JPEG', quality=quality)
            buf.seek(0)
            with Image.open(buf) as im:
                out = np.asarray(im.convert('RGB'))
        elif u[3] < c['h264_p']:
            out = h264_roundtrip(out, crf)
        if u[4] < c['noise_p']:
            noise = np.random.default_rng(noise_seed).normal(0.0, sigma, out.shape)
            out = np.clip(np.rint(out.astype(np.float32) + noise), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(out)


class SampleBuilder:
    def __init__(self, env, stats, horizon=HORIZON, augment=True, seed=0, tokenizer=None, max_tokens=None,
                 image_aug=None):
        self.env, self.spec = env, ENV_SPEC[env]
        self.stats, self.horizon = stats, int(horizon)
        self.jitter = Jitter(augment)
        self.pixel_aug = PixelAug(image_aug) if image_aug else None
        self.seed = int(seed)
        self.tokenizer, self.max_tokens = tokenizer, max_tokens  # set: samples carry X-VLA token ids (worker side)
        if self.stats is not None and (int(self.stats['horizon']) < self.horizon
                                       or int(self.stats['action_dim']) != self.spec['action_dim']):
            raise ValueError('statistics horizon/dim %s/%s do not fit H=%d, D=%d' % (
                self.stats['horizon'], self.stats['action_dim'], self.horizon, self.spec['action_dim']))

    def images(self, frames, sample_key):
        """frames: {cam: HWC uint8} -> (uint8 (3, 224, 224, 3), bool mask (3,)), main camera first."""
        rng = np.random.default_rng(stable_int('xvla-aug', self.seed, sample_key))
        out = np.zeros((NUM_VIEWS, IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
        mask = np.zeros(NUM_VIEWS, bool)
        for i, cam in enumerate(self.spec['cameras']):
            image = resize_with_pad(np.ascontiguousarray(frames[cam]))
            if self.pixel_aug is None:
                out[i] = self.jitter(np.ascontiguousarray(image), rng)
            else:
                prng = np.random.default_rng(stable_int('xvla-pixel-aug', self.pixel_aug.cfg['name'], self.seed,
                                                        sample_key, i))
                image = self.pixel_aug.geometric(np.ascontiguousarray(image), prng, cam in WRIST_CAMERAS)
                image = self.jitter(np.ascontiguousarray(image), rng)
                out[i] = self.pixel_aug.pixel(np.ascontiguousarray(image), prng)
            mask[i] = True
        return out, mask

    def actions(self, arrays, row, end):
        window = action_window(arrays['actions'], arrays['state'], row, end, self.horizon, self.spec['delta'])
        stats = {'mean': np.asarray(self.stats['mean'])[:self.horizon], 'std': np.asarray(self.stats['std'])[:self.horizon]}
        return normalize(window, stats)

    def text(self, prompt):
        """(X-VLA token ids of the verbatim prompt padded to max_tokens, true length) -- xvla_model.tokenize, which
        raises if the prompt is longer than max_tokens."""
        if self.tokenizer is None:
            return None, None
        import xvla_model
        ids, lengths = xvla_model.tokenize(self.tokenizer, [prompt], self.max_tokens)
        return np.asarray(ids[0], np.int64), int(lengths[0])

    def sample(self, frames, sample_key, arrays, row, end, prompt):
        images, mask = self.images(frames, sample_key)
        ids, length = self.text(prompt)
        return {'images': images, 'mask': mask, 'action': self.actions(arrays, row, end), 'task': prompt,
                'ids': ids, 'length': length, 'row': int(row)}

    def build(self, source, row, sample_key):
        start, end = source.bounds(row)
        frames = {c: v[0] for c, v in source.frames([row]).items()}
        return self.sample(frames, sample_key, source.arrays(), row, end, source.prompt(row))


def collate(samples):
    import torch
    out = {'images': torch.from_numpy(np.stack([s['images'] for s in samples])),
           'mask': torch.from_numpy(np.stack([s['mask'] for s in samples])),
           'action': torch.from_numpy(np.stack([s['action'] for s in samples]).astype(np.float32)),
           'task': [s['task'] for s in samples], 'cvla_index': [s.get('index') for s in samples],
           'cvla_row': [s['row'] for s in samples]}
    if samples[0].get('ids') is not None:
        out['input_ids'] = torch.from_numpy(np.stack([s['ids'] for s in samples]))
        out['lengths'] = torch.tensor([s['length'] for s in samples], dtype=torch.long)
    return out


try:
    from torch.utils.data import IterableDataset as _IterableBase
except ImportError:  # tools without torch (statistics) never build a DataLoader
    _IterableBase = object


class RobocasaWindows(_IterableBase):
    """Hy's RobocasaWindows (cvla_hyvla_data.py) for single-frame samples: per window a task (seeded per-cycle task
    permutation, as w1_data.EnvStream), a frame uniform among the task's training frames, the GOP-aligned segment
    containing it, then `anchors` rows uniform within the segment (with replacement in a short episode-tail segment,
    so every training frame of the task keeps the same expected sample count); the anchors' frames are decoded once
    per camera. Micro-batches are drawn uniformly from a buffer of `buffer_windows` windows. Seeded by
    (run seed, rank, worker, resume step)."""

    def __init__(self, source, builder, micro, rank, world, start_step, anchors=32, buffer_windows=8):
        self.source, self.builder = source, builder
        self.micro, self.rank, self.world, self.start_step = int(micro), int(rank), int(world), int(start_step)
        self.anchors, self.buffer_windows = int(anchors), int(buffer_windows)

    def _tables(self):
        stream = self.source.dataset.streams[self.source.env]
        return stream.tasks, stream._starts, stream._cum, stream.task_frames

    def windows(self, rng, seed):
        """Yields (row of the drawn frame, anchor rows) forever (the sampling only; tested against Hy's)."""
        tasks, starts, cums, frames = self._tables()
        cycle, order = 0, []
        while True:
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
            short = seg_hi - seg_lo < self.anchors
            yield row, sorted(int(x) for x in rng.choice(np.arange(seg_lo, seg_hi), size=self.anchors, replace=short))

    def __iter__(self):
        import torch
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        seed = stable_int('xvla-robocasa-windows', self.builder.seed, self.rank, wid, self.start_step)
        rng = np.random.default_rng(seed)
        release = self.source.release
        buffer, counter = [], 0
        import w1_data
        for row, anchor_rows in self.windows(rng, seed):
            start, end = self.source.bounds(row)
            episode = release.episodes[release.episode_index_of_row(row)]
            offset = int(episode.get('video_frame_offset', 0))
            videos = {w1_data.normalize_camera(k): v for k, v in episode['videos'].items()}
            decoded = {cam: SegmentDecoder.decode(release.data_root / videos[cam], [a - start + offset for a in anchor_rows])
                       for cam in ENV_SPEC['robocasa']['cameras']}
            arrays = self.source.arrays()
            for a in anchor_rows:
                frames = {cam: decoded[cam][a - start + offset] for cam in decoded}
                key = ('window', self.rank, wid, counter)
                counter += 1
                sample = self.builder.sample(frames, key, arrays, a, end, self.source.prompt(a))
                sample['index'] = None
                buffer.append(sample)
            while len(buffer) >= self.buffer_windows * self.anchors:
                picks = sorted(rng.choice(len(buffer), size=self.micro, replace=False), reverse=True)
                yield collate([buffer.pop(i) for i in picks])


def make_source(env, run, local_root, sample_count, start_sample=0):
    """Source for a run.json (paths with {LOCAL_ROOT} resolved by the caller)."""
    data = run['xvla']['data']
    if env == 'libero':
        return LiberoSource(data['release'], data['episodes_root'], run['condition'], run['subset'], run['seed'],
                            sample_count, start_sample)
    return W1Source(env, data['release'], data['data_root'], run['condition'], run['subset'], run['seed'], sample_count,
                    start_sample, batch_size=int(run['recipe']['global_batch_size']))


def load_stats(path):
    return json.loads(Path(path).read_text())
