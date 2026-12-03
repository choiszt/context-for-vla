#!/usr/bin/env python3
"""NEO-VLA (VLAKit, torch) features for the information probes.

The features stored here are the action-expert input of the model; the I_feat read-out (see probe.py) is computed on
them. Runs on a GPU; a CPU run with --max-frames (--device cpu) is the quick check.

What the action expert reads (VLAKit code used for the NEO runs: model/encoder.py PrefixEncoder.encode,
model/policy.py VLAPolicy.predict, model/prefix.py PrefixContext): the prefix row is the chat open, the axis header,
"Earlier:" and one block per camera slot for the history frames, "Now:" and one block per slot for the current
frames (a block = <cam_k>, 6 calibration columns, 6 rotation columns, the picture's <img> .. </img> with up to
max_grid = 8 x 11 image tokens), the rendered prompt line, the six <state> columns (the history state, then the
current state; each arm slot, then the body) and the chat close, under a block-causal mask (an image's tokens attend
to each other; everything else is causal), so no image token sees the text. The backbone (Qwen3-style, 40 layers,
8 KV heads x 128) keeps every built layer's K and V; the 28-layer action expert reads layer_map's layers. This script
runs exactly VLAPolicy.predict up to encode_prefix (Predictor.batch -> check_batch -> prefix_state ->
suffix_positions -> encode_prefix): no flow steps, no noise.

Inputs as evaluation feeds the model (scripts/neo/neo_w1_policy.py NeoW1Adapter._infer, the evaluation server),
from the raw 256 x 256 bundle frames (build_frames.py):
  robomme   front, wrist, slot 2 empty: the release JPEG decoded once, which is what the server's q95 round trip makes
            of a live frame and what training read; state record = joints 0-6 + canonical aperture; no geometry.
  robocasa  agentview_left, eye_in_hand, agentview_right through robocasa_obs.policy_images (resize_with_pad 224, the
            runner's frames); record = position, 6D of R(quat), aperture; poses = the geometry's scene cameras and the
            wrist R_base<-ee . C; intrinsics = the geometry's intrinsics_256.
  prompt    head + the bundle frame's condition prompt + tail, (head, tail) = render_prompt(key, frame_ref, 20 Hz)
            split at a marker (neo_policy.prompt_parts, the server's splice).
  history   the same episode's bundle frame 20 rows earlier (the bundle's grid; the evaluation's 16-row gap is not
            in the bundle). NEO receives no gap value (encode takes none); training drew the history step uniformly
            with gap 8 .. t (VLAKit data/history.py draw_history_step), so a 20-row gap is a training input. Frames at
            row 0 have no history, as an episode's first request.
Features (ip_common.FeatureWriter, float16), at each of the 28 backbone layers the expert reads (layer_map order),
V only (K carries the 3-axis rotary phase of each column; pooling it over columns would mix the phases), the 1024
values per column (8 KV heads x 128) mapped to --proj-dim by one fixed orthonormal random matrix (seed PROJ_SEED, the
same for every layer and checkpoint; its sha256 in the json), then means over each segment's real columns:
  head_v    F x 28 x 10 x D   segments SEGMENTS: the current base / wrist / right pictures, the history pictures, the
                              cameras' calibration and rotation columns (geo), the prompt line's tokens (text), the
                              six <state> columns, the last real column (the chat close)
  g_v_base  F x 28 x 4 x D    2 x 2 grid means of the current base picture's tokens (its own grid, row-major)
--parity N recomputes the first N frames one at a time; the json records the largest difference to the batched run.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import ip_common as ipc  # noqa: E402

VERSION = 'extract-neo-v1'
FAMILY = 'neo'
SEGMENTS = ('base', 'wrist', 'right', 'hist_base', 'hist_wrist', 'hist_right', 'geo', 'text', 'state', 'last')
PROJ_SEED = 20261109
HISTORY_ROWS = 20


def projection(width, dim, seed=PROJ_SEED):
    """width x dim orthonormal columns (QR of a seeded Gaussian), float32."""
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((width, dim)))
    return (q * np.sign(np.diag(r))[None, :]).astype(np.float32)


def quadrant_means(tokens, rows, cols):
    """tokens: rows*cols x D row-major -> 4 x D (2 x 2 quadrants; odd sizes: the middle row / column goes top / left)."""
    x = tokens[:rows * cols].reshape(rows, cols, -1)
    h, w = (rows + 1) // 2, (cols + 1) // 2
    return np.stack([x[:h, :w].mean((0, 1)), x[:h, w:].mean((0, 1)), x[h:, :w].mean((0, 1)), x[h:, w:].mean((0, 1))])


class Requests:
    """Bundle frames -> NEO Predictor payloads, as the evaluation server builds them."""

    def __init__(self, env, frames, geometry_dir, blank):
        import neo_policy as NP
        import neo_w1_policy as W
        from neo_vla.serve.prompt import render_prompt
        if env not in W.ENVS:
            raise SystemExit('extract_neo.py: %s is not done yet (RoboMME and RoboCasa365 only)' % env)
        self.env, self.NP, self.W, self.frames, self.blank = env, NP, W, frames, blank
        self.key, self.frame_ref, self.directory = W.KEY[env], W.FRAME_REF[env], W.DIRECTORY[env]
        self.head, self.tail = NP.prompt_parts(render_prompt, key=self.key, frame_ref=self.frame_ref,
                                               control_hz=W.CONTROL_HZ)
        if self.head + 'warm up' + self.tail != render_prompt(self.key, self.frame_ref, W.CONTROL_HZ, 'warm up'):
            raise SystemExit('head + task + tail differs from render_prompt')
        self.geo = W.W1Geometry(env, geometry_dir)
        arr = np.load(frames.prefix + '.npz')
        self.episode, self.local = arr['episode'].astype(np.int64), arr['local'].astype(np.int64)
        index = {(int(e), int(l)): i for i, (e, l) in enumerate(zip(self.episode, self.local))}
        self.prev = np.array([index.get((int(e), int(l) - HISTORY_ROWS), -1) if l >= HISTORY_ROWS else -1
                              for e, l in zip(self.episode, self.local)], dtype=np.int64)
        missing = int(((self.local >= HISTORY_ROWS) & (self.prev < 0)).sum())
        if missing:
            raise SystemExit('%d frames at or past row %d have no bundle frame %d rows earlier' % (missing, HISTORY_ROWS,
                                                                                                 HISTORY_ROWS))

    def images(self, i):
        raw = np.asarray(self.frames.images[i])                  # C x 256 x 256 x 3 uint8
        if self.blank:
            raw = np.zeros_like(raw)
        if self.env == 'robomme':
            return [np.ascontiguousarray(raw[0]), np.ascontiguousarray(raw[1]), None]
        from openpi_client import image_tools
        return [image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(raw[c]), 224, 224))
                for c in range(3)]

    def view(self, i):
        record, R_ee = self.W.state_record(self.env, self.frames.state[i])
        if self.env == 'robocasa':
            poses = [self.geo.scene[0], self.NP.extrinsics_6(R_ee @ self.geo.C), self.geo.scene[2]]
        else:
            poses = [None, None, None]
        return self.images(i), record, poses

    def payload(self, i):
        frames, record, poses = self.view(i)
        history = None
        if self.prev[i] >= 0:
            h_frames, h_record, h_poses = self.view(int(self.prev[i]))
            history = {'images': h_frames, 'state': [h_record], 'body': None, 'camera_extrinsics': h_poses,
                       'gap': HISTORY_ROWS}
        return {'embodiment': self.key, 'directory': self.directory, 'prompt': self.head + self.frames.prompts[i] + self.tail,
                'images': frames, 'arm_slots': [0], 'state': [record], 'body': None,
                'intrinsics': list(self.geo.intrinsics), 'camera_extrinsics': poses, 'frame_ref': self.frame_ref,
                'dim_valid': None, 'body_dim_valid': None, 'history': history, 'noise_seed': 0}


def hydra_layer_map(step_dir):
    """model.layer_map of the step's hydra/config.yaml (the backbone layers the expert reads), or None."""
    path = Path(step_dir) / 'hydra' / 'config.yaml'
    if not path.is_file():
        return None
    try:
        import yaml
        cfg = yaml.safe_load(path.read_text())
    except Exception:  # noqa: BLE001 (interpolations such as ${oc.env:...} are strings to yaml)
        return None
    lm = ((cfg or {}).get('model') or {}).get('layer_map')
    return [int(x) for x in lm] if lm else None


class Extractor:
    def __init__(self, model, proj_dim, layer_map=None):
        import torch
        from neo_vla.model.policy import batch_field
        self.torch, self.batch_field, self.model = torch, batch_field, model
        self.policy = model.policy
        enc = self.policy.encoder
        self.enc = enc
        self.layer_map = layer_map
        self.n_blocks, self.n_views = int(enc.n_blocks), int(enc.n_views)
        self.tpv = int(enc.tokens_per_view)
        self.image_first = [int(x) for x in enc.image_columns]
        geo_cols = [c for first in enc.intrinsics_columns for c in range(first, first + int(enc.tokens_per_calibration))]
        geo_cols += [c for first in enc.extrinsics_columns for c in range(first, first + int(enc.tokens_per_extrinsics))]
        self.geo_cols = np.array(sorted(geo_cols), dtype=np.int64)
        self.text_first = len(enc.pre_ids)
        self.proj = None
        self.proj_dim = int(proj_dim)

    def segments(self, prompts, pad_mask, image_shapes):
        """[B, S, Lp] bool masks of SEGMENTS, the real columns only; the base grid (rows, cols) per row."""
        torch = self.torch
        real = pad_mask.bool().cpu().numpy()
        B, Lp = real.shape
        masks = np.zeros((B, len(SEGMENTS), Lp), dtype=bool)
        now = {0: 'base', 1: 'wrist', 2: 'right'}
        for block, first in enumerate(self.image_first):
            name = now[block % self.n_views] if block >= self.n_views else 'hist_' + now[block % self.n_views]
            span = slice(first, min(first + self.tpv, Lp))
            masks[:, SEGMENTS.index(name), span] = real[:, span]
        geo = self.geo_cols[self.geo_cols < Lp]
        masks[:, SEGMENTS.index('geo'), geo] = real[:, geo]
        lengths = self.enc.text_lengths(prompts)
        state_cols = self.enc.state_columns(lengths.cpu() if torch.is_tensor(lengths) else torch.tensor(lengths))
        lengths = np.asarray(lengths.cpu() if torch.is_tensor(lengths) else lengths, dtype=np.int64)
        state_cols = np.asarray(state_cols.cpu(), dtype=np.int64)
        for b in range(B):
            t = slice(self.text_first, min(self.text_first + int(lengths[b]), Lp))
            masks[b, SEGMENTS.index('text'), t] = real[b, t]
            sc = state_cols[b][state_cols[b] < Lp]
            masks[b, SEGMENTS.index('state'), sc] = real[b, sc]
            last = int(np.nonzero(real[b])[0].max())
            masks[b, SEGMENTS.index('last'), last] = True
        grid = self.enc.vision.grid_of(image_shapes.cpu())
        base_block = self.n_views   # the first Now block is the base camera
        rows_cols = [(int(grid[b, base_block, 0]), int(grid[b, base_block, 1])) for b in range(B)]
        return masks, rows_cols, lengths

    def prefix(self, observations):
        torch, bf = self.torch, self.batch_field
        with torch.inference_mode():
            batch = self.model.predictor.batch(observations)
            self.policy.check_batch(batch, train=False)
            self.policy.check_body(batch, train=False)
            slot_valid = bf(batch, 'slot_valid')
            n_slots = int(slot_valid.shape[1])
            state, _ = self.policy.prefix_state(batch)
            suffix_pos = self.policy.decoder.suffix_positions(n_slots * self.policy.decoder.chunk, n_slots=n_slots,
                                                              device=slot_valid.device)
            ctx = self.policy.encode_prefix(batch, suffix_pos, state=state)
        return batch, ctx

    def features(self, observations):
        torch = self.torch
        batch, ctx = self.prefix(observations)
        masks, rows_cols, lengths = self.segments(list(batch['prompt']), ctx.pad_mask, self._all_shapes(batch))
        n_built = len(ctx.key_values)
        layers = self.layer_map if self.layer_map is not None else list(range(n_built))
        if max(layers) >= n_built:
            raise SystemExit('layer_map %s reaches past the %d built layers' % (layers, n_built))
        B, S = masks.shape[:2]
        m = torch.from_numpy(masks).to(ctx.pad_mask.device)
        counts = m.sum(-1).clamp(min=1).to(torch.float32)                                   # B x S
        out_v, out_g = [], []
        for li in layers:
            kv = ctx.key_values[li]
            v = kv[1] if isinstance(kv, (tuple, list)) else kv.value
            Bv, H, Lp, D = v.shape
            v = v.permute(0, 2, 1, 3).reshape(Bv, Lp, H * D).to(torch.float32)              # B x Lp x 1024
            if self.proj is None:
                self.proj = torch.from_numpy(projection(H * D, self.proj_dim)).to(v.device)
                self.width = H * D
            pv = v @ self.proj                                                                # B x Lp x D'
            seg = torch.einsum('bsl,bld->bsd', m[:, :, :Lp].to(torch.float32), pv) / counts[..., None]
            out_v.append(seg.cpu().numpy())
            base = m[:, SEGMENTS.index('base'), :Lp]
            grids = []
            for b in range(B):
                cols = torch.nonzero(base[b]).flatten()
                rows, ncols = rows_cols[b]
                if len(cols) < rows * ncols or rows * ncols == 0:
                    grids.append(np.zeros((4, self.proj_dim), np.float32))
                else:
                    grids.append(quadrant_means(pv[b, cols].cpu().numpy(), rows, ncols))
            out_g.append(np.stack(grids))
        head_v = np.stack(out_v, 1)        # B x L x S x D'
        g_v = np.stack(out_g, 1)           # B x L x 4 x D'
        return head_v, g_v, masks.sum(-1), lengths, layers

    @staticmethod
    def _all_shapes(batch):
        """[B, n_blocks, 2]: the Earlier blocks' image shapes, then the Now blocks' (the encoder's block order)."""
        import torch
        return torch.cat([batch['history_image_shapes'], batch['image_shapes']], dim=1)


def main():
    ap = ipc.common_args(__doc__)
    ap.add_argument('--geometry', default=str(HERE / 'neo_geometry'), help='robocasa.json (RoboCasa365)')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--proj-dim', type=int, default=256)
    ap.add_argument('--parity', type=int, default=2)
    ap.add_argument('--weights', choices=['auto', 'model', 'ema'], default='auto')
    a = ap.parse_args()
    t0 = time.time()
    if not os.environ.get('NEO_VLA_BACKBONE'):
        raise SystemExit('NEO_VLA_BACKBONE (stage2_backbone: tokenizer and modeling code) is not set')
    import torch
    if a.require_gpu and not torch.cuda.is_available():
        raise SystemExit('torch sees no GPU')
    import neo_policy as NP
    frames = ipc.Frames(a.frames, a.env, a.condition, a.blank_images)
    req = Requests(a.env, frames, a.geometry, a.blank_images)
    step_dir = Path(a.checkpoint)
    cfg = step_dir / 'hydra' / 'config.yaml'
    model = NP.NeoModel(step_dir, config_path=str(cfg) if cfg.is_file() else None, device=a.device, weights=a.weights)
    load_s = time.time() - t0
    run = json.loads(Path(a.run_json).read_text())
    layer_map = hydra_layer_map(step_dir)
    if layer_map is None:
        raise SystemExit('no model.layer_map in %s/hydra/config.yaml' % step_dir)
    ex = Extractor(model, a.proj_dim, layer_map)
    n = min(frames.n, a.max_frames) if a.max_frames else frames.n
    writer = ipc.FeatureWriter(a.out, n)
    tokens, seg_counts, no_hist, too_long = [], [], 0, 0
    layers = None
    for s, e in ipc.batches(frames.n, a.batch, a.max_frames):
        payloads = [req.payload(i) for i in range(s, e)]
        for p in payloads:
            if model.tokens(p['prompt']) > model.max_text_tokens:
                too_long += 1
        no_hist += sum(p['history'] is None for p in payloads)
        obs = [model.observation(p) for p in payloads]
        head_v, g_v, counts, lengths, layers = ex.features(obs)
        writer.add('head_v', s, head_v)
        writer.add('g_v_base', s, g_v)
        seg_counts.append(counts)
        tokens.extend(int(x) for x in lengths)
        if s == 0 or (s // a.batch) % 20 == 0:
            print(json.dumps({'done': e, 'of': n, 'elapsed_s': round(time.time() - t0, 1)}), flush=True)
    parity = None
    if a.parity:
        diffs = []
        for i in range(min(a.parity, n)):
            hv, gv, _, _, _ = ex.features([model.observation(req.payload(i))])
            diffs.append(float(np.max(np.abs(hv[0] - writer.arrays['head_v'][i].astype(np.float32)))))
        parity = {'frames': len(diffs), 'max_abs_diff_head_v': max(diffs) if diffs else None}
    counts = np.concatenate(seg_counts, 0)
    proj = projection(ex.width, a.proj_dim)
    extra = {'family': FAMILY, 'version': VERSION, 'host': os.uname().nodename,
             'checkpoint': str(step_dir), 'run_id': run.get('run_id'), 'condition_run': run.get('condition'),
             'segments': {'names': list(SEGMENTS), 'columns_mean': {k: round(float(counts[:, i].mean()), 2)
                                                                    for i, k in enumerate(SEGMENTS)}},
             'layers': {'backbone_layers_read': layers, 'n_built': None, 'note': "layer_map: the 28 backbone layers "
                        "the action expert reads; head_v's layer axis follows it"},
             'value': {'width': ex.width, 'proj_dim': a.proj_dim, 'proj_seed': PROJ_SEED,
                       'proj_sha256': hashlib.sha256(proj.tobytes()).hexdigest()},
             'history': {'rows': HISTORY_ROWS, 'frames_without_history': int(no_hist),
                         'note': 'bundle frame 20 rows earlier; evaluation uses 16; NEO takes no gap input'},
             'prompt': {'head_sha256': hashlib.sha256(req.head.encode()).hexdigest(),
                        'tail_sha256': hashlib.sha256(req.tail.encode()).hexdigest(),
                        'text_tokens_mean': round(float(np.mean(tokens)), 1), 'text_tokens_max': int(np.max(tokens)),
                        'over_max_text_tokens': int(too_long)},
             'parity': parity, 'load_s': round(load_s, 1), 'device': a.device,
             'torch': torch.__version__}
    rec = writer.finish(frames.identity(), extra)
    print(json.dumps({'written': a.out, 'features': rec['features'], 'wall_s': rec['wall_s'], 'parity': parity}),
          flush=True)


if __name__ == '__main__':
    main()
