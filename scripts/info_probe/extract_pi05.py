#!/usr/bin/env python3
"""pi0.5 (openpi, JAX) features for the information probes. GPU only.

The features stored here are the action-expert input of the model (the prefix K / V); the I_feat read-out (see probe.py)
is computed on them.

What the action expert reads (openpi pin 215abfb, src/openpi/models/pi0.py sample_actions:233-237, gemma.py): pi0.5
runs the prefix once through PaliGemma (Gemma-2B: 18 layers, 8 query heads sharing one KV head of 256) and keeps every
layer's K and V; in each of its 10 flow steps the action expert attends, layer by layer, to these 18 x (K, V) at the
valid prefix positions (pi0.py:249). Prefix = [base_0_rgb | left_wrist_0_rgb | right_wrist_0_rgb] x 256 SigLIP tokens
(16 x 16, row-major) + max_token_len prompt slots (BOS, prompt, '\\n', padding), fully bidirectional. No state tokens:
every run here has discrete_state_input=False, and the pi0.5 suffix has no state token (pi0.py:151). This script runs
exactly that prefix pass (embed_prefix -> make_attn_mask -> PaliGemma.llm([prefix, None])): no sample_actions, no
noise, no actions, no action-expert weights; the final prefix hidden state, which nothing reads, is dropped.

Inputs exactly as evaluation feeds the model, from the raw 256 x 256 bundle frames (build_frames.py):
  libero    corpus frames already flipped like the runner's; openpi_client resize_with_pad 224 + convert_to_uint8
            (run_libero_condition_pilot.prepare_policy_observation); then the input transform of the LIBERO serving
              policy (its config rebuilt here: pi05_libero, assets <step>/assets/norm-<subset>, max_token_len 200,
              discrete_state_input False; openpi create_trained_policy):
            LiberoInputs (third camera zeros, masked) -> Normalize -> ResizeImages (no-op) -> TokenizePrompt -> Pad.
  robomme   the release JPEG decoded once is what the server's q95 round trip makes of a live frame, so
            W1Pipeline(jpeg_quality=0) with the run's max_token_len (the serving policy's pipeline for RoboMME and
              RoboCasa365; its request checks W1Pipeline.validate run on every frame): W1Inputs (front, wrist, third camera zeros, masked) ->
            ResizeImages 256 -> 224 (PIL bilinear) -> TokenizePrompt -> Pad.
  robocasa  robocasa_obs.policy_images (openpi_client resize_with_pad 224 per camera, as the runner) -> W1Pipeline
            (agentview_left, eye_in_hand, agentview_right; all valid).
  Then as Policy.infer / W1Model.sample: params restored as bfloat16, batch dimension and Observation.from_dict
  (uint8 -> [-1, 1]) eagerly, preprocess_observation(train=False) (no augmentation) inside the jitted function.

Features (ip_common.FeatureWriter, float16 on disk), every one of the 18 layers, 5 segments [base, left_wrist,
right_wrist, text, last]: means over the segment's valid tokens (a masked camera gives zeros; text = the valid prompt
tokens incl. BOS and the final '\\n'), last = the last valid prompt token ('\\n', where the answer would start):
  head_v    F x 18 x 5 x 256   V
  head_k    F x 18 x 5 x 256   K with RoPE removed (rotated back by -position in float32), pooled the same way
  g_v_base  F x 18 x 4 x 256   ip_common.grid_means of the base camera's 16 x 16 V patches, every layer
One jitted function with a fixed batch shape (the last batch is filled with copies of its last frame, whose outputs are
dropped). --parity N: the first N frames again at batch 1; the json records max |diff| against the batched features,
against a host recomputation with ip_common.masked_mean on the raw cache, and the RoPE round trip of K.

Runtime: the policy python environment (/tmp/context-vla-runtime-20260918/policy/bin/python) with
PYTHONPATH=<openpi pin>/src:<openpi pin>/packages/openpi-client/src:<code dir> and
OPENPI_DATA_HOME=<dir with big_vision/paligemma_tokenizer.model>.
"""
import dataclasses
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import ip_common as ipc  # noqa: E402

VERSION = 'extract-pi05-v1'
FAMILY = 'pi05'
N_IMG, SIDE = 256, 16            # SigLIP So400m/14 at 224 x 224: 16 x 16 patch tokens per camera, row-major
N_LAYERS = 18                    # gemma_2b depth
IMAGE_KEYS = ('base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb')   # openpi model.IMAGE_KEYS = prefix order
SEGMENTS = ('base', 'left_wrist', 'right_wrist', 'text', 'last')
RESIZE = 224
LADDER_MAX_TOKEN_LEN = 200       # the max_token_len of the LIBERO serving policy and of the LIBERO training
CAMERA_MAP = {  # model image key -> bundle camera (None: zero image, masked)
    'libero': ('agentview', 'wrist', None),
    'robomme': ('front', 'wrist', None),
    'robocasa': ('agentview_left', 'eye_in_hand', 'agentview_right'),
}


def segment_bounds(prefix_len):
    return ((0, N_IMG), (N_IMG, 2 * N_IMG), (2 * N_IMG, 3 * N_IMG), (3 * N_IMG, prefix_len))


def count_stats(values):
    v = np.asarray(values, np.float64)
    if v.size == 0:
        return {}
    return {'min': int(v.min()), 'mean': round(float(v.mean()), 2), 'max': int(v.max())}


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def token_count(sp, text):
    """Tokens of openpi PaligemmaTokenizer.tokenize(text) without state, before truncation (= the serving
    policy's token count and its audit): BOS + cleaned prompt + '\\n'."""
    cleaned = text.strip().replace('_', ' ').replace('\n', ' ')
    return len(sp.encode(cleaned, add_bos=True)) + len(sp.encode('\n'))


def checkpoint_fingerprint(step_dir):
    """The fields of the serving policy's checkpoint fingerprint, for the LIBERO checkpoints too."""
    out = {'checkpoint': str(step_dir)}
    for name, rel in (('params_metadata_sha256', 'params/_METADATA'),
                      ('transfer_manifest_sha256', 'transfer-manifest.json'),
                      ('checkpoint_metadata_sha256', '_CHECKPOINT_METADATA')):
        path = step_dir / rel
        out[name] = sha_bytes(path.read_bytes()) if path.is_file() else None
    return out


def host_pool(x, mask):
    """Reference pooling of a raw cache with ip_common.masked_mean: x L x B x P x H, mask B x P -> B x L x 5 x H."""
    bounds = segment_bounds(mask.shape[1])
    last = 3 * N_IMG + mask[:, 3 * N_IMG:].sum(1) - 1
    rows = np.arange(mask.shape[0])
    per_layer = []
    for layer in x:                                                     # B x P x H
        segs = [ipc.masked_mean(layer[:, a:b], mask[:, a:b]) for a, b in bounds]
        segs.append(np.asarray(layer[rows, last], np.float32))
        per_layer.append(np.stack(segs, 1))                             # B x 5 x H
    return np.stack(per_layer, 1)


class LadderFeed:
    """LIBERO checkpoints: the LIBERO serving policy (config rebuilt here; the server module is not imported) fed what
    run_libero_condition_pilot.prepare_policy_observation sends."""

    def __init__(self, step_dir, run):
        import openpi.training.config as config
        from openpi.policies import policy_config
        from openpi_client import image_tools
        self.image_tools = image_tools
        subset = run['subset']
        base = config.get_config('pi05_libero')
        data = dataclasses.replace(base.data, repo_id='context-vla/ladder',
                                   assets=config.AssetsConfig(assets_dir=str(step_dir / 'assets'),
                                                              asset_id='norm-' + subset))
        self.train_config = dataclasses.replace(
            base, name='pi05_ladder', data=data,
            model=dataclasses.replace(base.model, max_token_len=LADDER_MAX_TOKEN_LEN, discrete_state_input=False))
        # params restored as bfloat16, norm stats from the checkpoint (policy_config.py:57,64)
        self.policy = policy_config.create_trained_policy(self.train_config, step_dir)
        self.model, self.model_cfg = self.policy._model, self.train_config.model
        norm = step_dir / 'assets' / ('norm-' + subset) / 'norm_stats.json'
        self.norm_info = {'path': str(norm), 'sha256': sha_bytes(norm.read_bytes()), 'asset_id': 'norm-' + subset,
                          'normalization': 'openpi Normalize, quantile (pi0.5); state only, never read by the model'}
        self.config_name = 'pi05_ladder = pi05_libero, max_token_len 200, discrete_state_input False'
        self.preprocessing = {
            'server': 'scripts/serve_ladder_policy.py policy (openpi create_trained_policy), config rebuilt here',
            'images': 'bundle LIBERO corpus frames (256 x 256, already flipped as the runner flips) -> openpi_client '
                      'resize_with_pad 224 + convert_to_uint8 (the runner) -> LiberoInputs: base = agentview, '
                      'left_wrist = wrist, right_wrist = zeros (masked) -> ResizeImages 224 (no-op)',
            'text': 'bundle prompt of the condition -> TokenizePrompt (PaligemmaTokenizer(200), no state)',
            'state': 'release state (8) -> Normalize (quantile) -> PadStatesAndActions(32); not read by the model'}

    def _resize(self, image):
        t = self.image_tools
        return t.convert_to_uint8(t.resize_with_pad(np.ascontiguousarray(image), RESIZE, RESIZE))

    def __call__(self, images, state, prompt):
        obs = {'observation/image': self._resize(images['agentview']),
               'observation/wrist_image': self._resize(images['wrist']),
               'observation/state': np.asarray(state, np.float32), 'prompt': prompt}
        return self.policy._input_transform(obs)


class W1Feed:
    """RoboMME / RoboCasa365 checkpoints: the W1Pipeline and the model as the serving policy builds them."""

    def __init__(self, env, step_dir, run):
        import jax.numpy as jnp
        import w1_policy as wp
        from openpi.models import model as _model
        self.env = env
        self.model_cfg = wp.model_config(run.get('max_token_len'))
        norm, info = wp.load_checkpoint_norm(step_dir, run, env)
        self.norm_info = dict(info, asset_id='w1-' + run['subset'],
                              normalization='%s (W1Inputs; state only, which the model never reads)'
                                            % wp.wd.NORM_TYPES[env])
        # The release frames already are one JPEG generation (what the server's q95 round trip makes of a live
        # frame): no second round trip.
        self.pipeline = wp.W1Pipeline(env, norm, self.model_cfg, jpeg_quality=0)
        self.model = self.model_cfg.load(_model.restore_params(step_dir / 'params', dtype=jnp.bfloat16))  # = W1Model
        self.ro = None
        if env == 'robocasa':
            import robocasa_obs
            self.ro = robocasa_obs
        self.config_name = '%s (pi05_libero model, max_token_len %d)' % (run.get('config_name'),
                                                                         self.model_cfg.max_token_len)
        cams = CAMERA_MAP[env]
        self.preprocessing = {
            'server': 'scripts/w1/serve_w1_policy.py: W1Pipeline(%s, checkpoint norms, model_config(run max_token_len))'
                      % env,
            'images': ('bundle RoboMME release frames (256 x 256, JPEG q95 decoded once = the server round trip; '
                       'jpeg_quality=0) -> W1Pipeline.validate -> W1Inputs: base = front, left_wrist = wrist, '
                       'right_wrist = zeros (masked) -> ResizeImages 256 -> 224 (PIL bilinear)' if env == 'robomme' else
                       'bundle RoboCasa lossless re-render frames (256 x 256) -> robocasa_obs.policy_images '
                       '(openpi_client resize_with_pad 224 per camera, the runner) -> W1Pipeline.validate -> W1Inputs: '
                       'base = %s, left_wrist = %s, right_wrist = %s (all valid) -> ResizeImages (no-op)' % cams),
            'text': 'bundle prompt of the condition -> TokenizePrompt (PaligemmaTokenizer(%d), no state)'
                    % self.model_cfg.max_token_len,
            'state': 'release state -> W1Inputs normalization -> PadStatesAndActions(32); not read by the model'}

    def __call__(self, images, state, prompt):
        if self.env == 'robomme':
            obs = {'observation/image': np.asarray(images['front']),
                   'observation/wrist_image': np.asarray(images['wrist'])}
        else:
            obs = self.ro.policy_images({'video.robot0_agentview_left': images['agentview_left'],
                                         'video.robot0_eye_in_hand': images['eye_in_hand'],
                                         'video.robot0_agentview_right': images['agentview_right']}, RESIZE)
        obs['observation/state'] = np.asarray(state, np.float32)
        obs['prompt'] = prompt
        prompt, state = self.pipeline.validate(obs)   # the server's request checks (shapes, uint8, state dim)
        return self.pipeline.inputs(self.pipeline.raw_sample(obs, prompt, state))


class Prefix:
    """The prefix pass of pi0.5 sample_actions and the pooling of its per-layer cache, jitted."""

    def __init__(self, model):
        import flax.nnx as nnx
        import jax
        import jax.numpy as jnp
        from openpi.models import gemma as _gemma
        from openpi.models import model as _model
        from openpi.models import pi0 as _pi0
        self.jax, self.jnp, self.Observation = jax, jnp, _model.Observation
        self.modules = {'pi0.py': _pi0.__file__, 'gemma.py': _gemma.__file__, 'model.py': _model.__file__}
        graphdef, self.state = nnx.split(model)   # the nnx_utils.module_jit pattern, for free functions

        def cache(state, obs):
            m = nnx.merge(graphdef, state)
            obs = _model.preprocess_observation(None, obs, train=False)       # as sample_actions: no augmentation
            tokens, mask, ar_mask = m.embed_prefix(obs)                       # B x P x 2048, B x P, P (all False)
            positions = jnp.cumsum(mask, axis=1) - 1
            _, (k, v) = m.PaliGemma.llm([tokens, None], mask=_pi0.make_attn_mask(mask, ar_mask), positions=positions)
            # k, v: L x B x P x 1 x 256 bfloat16 (one KV head), exactly the cache sample_actions builds; k carries
            # RoPE(positions): rotate it back by -positions, in float32
            k_rope = k.astype(jnp.float32)
            k_plain = jax.vmap(lambda x: _gemma._apply_rope(x, positions=-positions))(k_rope)
            return k_plain[:, :, :, 0], v[:, :, :, 0].astype(jnp.float32), mask, positions, k_rope[:, :, :, 0]

        def features(state, obs):
            k, v, mask = cache(state, obs)[:3]
            w = mask.astype(jnp.float32)
            bounds = segment_bounds(mask.shape[1])
            last = 3 * N_IMG + jnp.sum(mask[:, 3 * N_IMG:], axis=1) - 1         # last valid prompt token ('\n')
            rows = jnp.arange(mask.shape[0])

            def pool(x):                                                        # L x B x P x H -> B x L x 5 x H
                outs = [jnp.sum(x[:, :, a:b] * w[None, :, a:b, None], axis=2)
                        / jnp.maximum(jnp.sum(w[:, a:b], axis=1), 1.0)[None, :, None] for a, b in bounds]
                outs.append(x[:, rows, last])
                return jnp.transpose(jnp.stack(outs, axis=2), (1, 0, 2, 3))

            counts = jnp.stack([jnp.sum(mask[:, a:b], axis=1) for a, b in bounds], axis=1)
            return {'head_v': pool(v), 'head_k': pool(k), 'counts': counts,
                    'v_base': jnp.transpose(v[:, :, :N_IMG], (1, 0, 2, 3))}  # B x L x 256 x H, row-major patches

        def raw(state, obs):
            k, v, mask, positions, k_rope = cache(state, obs)
            back = jax.vmap(lambda x: _gemma._apply_rope(x, positions=positions))(k[:, :, :, None])[:, :, :, 0]
            valid = mask[None, :, :, None]
            err = jnp.max(jnp.where(valid, jnp.abs(back - k_rope), 0.0))
            scale = jnp.max(jnp.where(valid, jnp.abs(k_rope), 0.0))
            return k, v, mask, err, scale

        self.features = jax.jit(features)
        self.raw = jax.jit(raw)

    def observation(self, items):
        """Per-frame transform outputs -> batched Observation, built eagerly as Policy.infer / W1Model.sample do."""
        jnp = self.jnp
        batch = self.jax.tree.map(lambda *xs: jnp.asarray(np.stack([np.asarray(x) for x in xs])), *items)
        return self.Observation.from_dict(batch)


def main():
    ap = ipc.common_args(__doc__)
    ap.add_argument('--parity', type=int, default=2, help='the first N frames again at batch 1 (0: off)')
    a = ap.parse_args()
    if a.batch < 1 or a.parity < 0:
        raise SystemExit('--batch must be >= 1 and --parity >= 0')
    started = time.time()
    import jax
    devices = jax.devices()
    if a.require_gpu and not any(d.platform == 'gpu' for d in devices):
        raise SystemExit('JAX did not find a GPU: %s' % devices)
    step_dir = Path(a.checkpoint)
    run = json.loads(Path(a.run_json).read_text())
    frames = ipc.Frames(a.frames, a.env, a.condition, a.blank_images)
    n = min(frames.n, a.max_frames) if a.max_frames else frames.n
    if n < 1:
        raise SystemExit('no frames in %s' % a.frames)
    print(json.dumps({'phase': 'start', 'frames': n, 'env': a.env, 'condition': a.condition, 'blank': a.blank_images,
                      'checkpoint': str(step_dir), 'run_id': run.get('run_id'), 'devices': [str(d) for d in devices],
                      'batch': a.batch}), flush=True)

    t = time.time()
    adapter = LadderFeed(step_dir, run) if a.env == 'libero' else W1Feed(a.env, step_dir, run)
    cfg = adapter.model_cfg
    if not (cfg.pi05 and cfg.action_horizon == 10 and not cfg.discrete_state_input):
        raise SystemExit('unexpected model config: %s' % (cfg,))
    from openpi.models.tokenizer import PaligemmaTokenizer
    sp = PaligemmaTokenizer(cfg.max_token_len)._tokenizer
    newline = sp.encode('\n')[-1]
    pre = Prefix(adapter.model)
    load_s = time.time() - t
    max_len = int(cfg.max_token_len)
    prefix_len = 3 * N_IMG + max_len

    tok_full, mask_values = [], {k: set() for k in IMAGE_KEYS}
    checks = {'truncated_frames': 0, 'last_token_not_newline': 0}

    def prepare(start, stop, record=True):
        b = frames.batch(start, stop)
        items = []
        for j in range(stop - start):
            prompt = b['prompt'][j]
            item = adapter({c: b['images'][c][j] for c in frames.cameras}, b['state'][j], prompt)
            ids = np.asarray(item['tokenized_prompt'])
            valid = int(np.asarray(item['tokenized_prompt_mask'], bool).sum())
            full = token_count(sp, prompt)
            if ids.shape != (max_len,) or valid != min(full, max_len):   # the servers' token audit
                raise RuntimeError('frame %d: %d valid of %s prompt tokens, tokenizer count %d'
                                   % (start + j, valid, ids.shape, full))
            for key in IMAGE_KEYS:
                image = np.asarray(item['image'][key])
                if image.shape != (RESIZE, RESIZE, 3) or image.dtype != np.uint8:
                    raise RuntimeError('frame %d: %s is %s %s' % (start + j, key, image.shape, image.dtype))
                if record:
                    mask_values[key].add(bool(item['image_mask'][key]))
            if record:
                tok_full.append(full)
                checks['truncated_frames'] += int(full > max_len)
                checks['last_token_not_newline'] += int(ids[valid - 1] != newline)
            items.append(item)
        return items

    writer = ipc.FeatureWriter(a.out, n)
    counts_all, first = [], {}
    n_par = min(a.parity, n, a.batch)
    clock = {'prepare_s': 0.0, 'device_wait_s': 0.0, 'pool_s': 0.0}
    tally = {'batches': 0, 'fill_frames': 0}

    def consume(start, real, out):
        t1 = time.time()
        hv = np.asarray(out['head_v'])[:real]             # blocks until this batch is computed
        t2 = time.time()
        hk = np.asarray(out['head_k'])[:real]
        vb = np.asarray(out['v_base'])[:real]
        layers, width = hv.shape[1], hv.shape[-1]
        if layers != N_LAYERS or hv.shape[2] != len(SEGMENTS) or vb.shape[2] != N_IMG:
            raise RuntimeError('unexpected feature shapes %s %s' % (hv.shape, vb.shape))
        g = ipc.grid_means(vb.reshape(real * layers, N_IMG, width), SIDE).reshape(real, layers, 4, width)
        writer.add('head_v', start, hv)
        writer.add('head_k', start, hk)
        writer.add('g_v_base', start, g)
        counts_all.append(np.asarray(out['counts'])[:real])
        if start == 0 and n_par:
            first.update(head_v=hv[:n_par].copy(), head_k=hk[:n_par].copy(), g_v_base=g[:n_par].copy())
        clock['device_wait_s'] += t2 - t1
        clock['pool_s'] += time.time() - t2

    t_loop = time.time()
    first_batch_s, pending = None, None
    for start, stop in ipc.batches(frames.n, a.batch, a.max_frames):
        t1 = time.time()
        items = prepare(start, stop)
        real = len(items)
        items += [items[-1]] * (a.batch - real)             # one batch shape: fill with copies of the last frame
        out = pre.features(pre.state, pre.observation(items))   # dispatched asynchronously
        clock['prepare_s'] += time.time() - t1
        if pending is not None:
            consume(*pending)
            if first_batch_s is None:
                first_batch_s = time.time() - t_loop
        pending = (start, real, out)
        tally['batches'] += 1
        tally['fill_frames'] += a.batch - real
        if tally['batches'] % 25 == 0:
            print(json.dumps({'phase': 'extract', 'frames_done': stop, 'of': n,
                              'elapsed_s': round(time.time() - started, 1)}), flush=True)
    consume(*pending)
    if first_batch_s is None:
        first_batch_s = time.time() - t_loop
    extract_s = time.time() - t_loop

    parity = {'frames': n_par, 'batch': a.batch}
    if n_par:
        t = time.time()
        diff = {k: 0.0 for k in ('head_v', 'head_k', 'g_v_base')}
        pool_diff = {'head_v': 0.0, 'head_k': 0.0}
        rope_err = rope_scale = 0.0
        for f in range(n_par):
            obs = pre.observation(prepare(f, f + 1, record=False))
            out = pre.features(pre.state, obs)
            hv, hk, vb = (np.asarray(out[k]) for k in ('head_v', 'head_k', 'v_base'))
            g = ipc.grid_means(vb.reshape(-1, N_IMG, vb.shape[-1]), SIDE).reshape(1, vb.shape[1], 4, vb.shape[-1])
            for name, value in (('head_v', hv), ('head_k', hk), ('g_v_base', g)):
                diff[name] = max(diff[name], float(np.abs(value[0] - first[name][f]).max()))
            k, v, mask, err, scale = (np.asarray(x) for x in pre.raw(pre.state, obs))
            for name, x, ref in (('head_v', v, hv), ('head_k', k, hk)):
                pool_diff[name] = max(pool_diff[name], float(np.abs(host_pool(x, mask.astype(bool)) - ref).max()))
            rope_err, rope_scale = max(rope_err, float(err)), max(rope_scale, float(scale))
        parity.update({
            'batch1_vs_batched_max_abs_diff': diff,
            'max_abs_value': {k: float(np.abs(first[k]).max()) for k in diff},
            'device_pool_vs_ip_common_masked_mean_max_abs_diff': pool_diff,
            'k_rope_roundtrip_max_abs_diff': rope_err, 'k_rope_max_abs': rope_scale,
            'note': 'batch 1 is a separate XLA program: bfloat16 differences are expected, not bit equality',
            'parity_s': round(time.time() - t, 1)})

    counts = np.concatenate(counts_all)
    try:
        peak = (devices[0].memory_stats() or {}).get('peak_bytes_in_use')
    except Exception:  # noqa: BLE001 - backend without memory stats
        peak = None
    import flax
    import jaxlib
    staged = ('extract_pi05.py', 'ip_common.py', 'w1_policy.py', 'w1_data.py', 'robocasa_obs.py')
    code = {name: ipc.sha_file(HERE / name) for name in staged if (HERE / name).is_file()}
    code.update({'openpi/' + name: ipc.sha_file(path) for name, path in pre.modules.items()})
    trained = run.get('condition') or run.get('level')
    extra = {
        'family': FAMILY, 'extractor': VERSION,
        'read_by_action_head': 'per-layer K / V of the PaliGemma prefix pass (pi0.py sample_actions:233-237), which '
                               'every action-expert layer attends to at the valid prefix positions (pi0.py:249)',
        'model': {'config': adapter.config_name, 'pi05': bool(cfg.pi05), 'paligemma_variant': cfg.paligemma_variant,
                  'action_expert_variant': cfg.action_expert_variant, 'action_horizon': cfg.action_horizon,
                  'action_dim': cfg.action_dim, 'max_token_len': max_len, 'dtype': cfg.dtype,
                  'discrete_state_input': bool(cfg.discrete_state_input),
                  'state_input': 'none (not tokenized; no state token in the pi0.5 suffix)'},
        'norm_stats': adapter.norm_info,
        'preprocessing': dict(adapter.preprocessing, blank_images=bool(a.blank_images),
                              observation='batch dim + Observation.from_dict eagerly (uint8 -> [-1, 1]), '
                                          'preprocess_observation(train=False) in the jitted function'),
        'layers': {'indices': list(range(N_LAYERS)), 'of': N_LAYERS, 'index_base': 0,
                   'note': 'every PaliGemma layer (the K / V entering layer l); --layers is ignored'},
        'segments': {'names': list(SEGMENTS),
                     'token_ranges': [[x, y] for x, y in segment_bounds(prefix_len)] + ['last valid prompt token'],
                     'pooling': 'mean over valid tokens (masked camera / padding excluded; empty -> zeros)'},
        'P': prefix_len, 'max_token_len': max_len,
        'segment_token_counts': {name: count_stats(counts[:, i]) for i, name in enumerate(SEGMENTS[:4])},
        'camera_map': {k: c for k, c in zip(IMAGE_KEYS, CAMERA_MAP[a.env])},
        'image_masks': {k: sorted(mask_values[k]) for k in IMAGE_KEYS},
        'masked_cameras': [k for k in IMAGE_KEYS if mask_values[k] == {False}],
        'tokens': {'unit': 'PaliGemma SentencePiece incl. BOS and the final newline token',
                   'prompt_before_truncation': count_stats(tok_full), **checks,
                   'prompt_source': 'frame bundle json prompts[%s] (release prompt table), verbatim' % a.condition},
        'dtype': {'params': 'bfloat16 (restore_params dtype=bfloat16, as both servers)',
                  'compute': 'bfloat16 activations; float32 attention logits, RMSNorm statistics and RoPE (gemma.py)',
                  'cache': 'bfloat16 K / V; K rotated back in float32', 'pooling': 'float32', 'storage': 'float16'},
        'parity': parity,
        'checks': {'condition_trained': trained, 'condition_served': a.condition,
                   'condition_matches_training': trained == a.condition, 'fixed_batch': a.batch, **tally},
        'timing': {'load_s': round(load_s, 1), 'first_batch_s_incl_compile': round(first_batch_s, 1),
                   'extract_s': round(extract_s, 1), 'frames_per_s': round(n / max(extract_s, 1e-9), 1),
                   **{k: round(v, 1) for k, v in clock.items()},
                   'peak_gpu_gib': round(peak / 2 ** 30, 2) if peak else None},
        'code': code,
        'runtime': {'python': sys.version.split()[0], 'jax': jax.__version__, 'jaxlib': jaxlib.__version__,
                    'flax': flax.__version__, 'numpy': np.__version__, 'devices': [str(d) for d in devices],
                    'host': socket.gethostname(),
                    'xla_mem_fraction': os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION'),
                    'openpi_data_home': os.environ.get('OPENPI_DATA_HOME')},
    }
    identity = dict(frames.identity(), n_written=n, family=FAMILY, run_id=run.get('run_id'),
                    step=int(step_dir.name) if step_dir.name.isdigit() else step_dir.name, subset=run.get('subset'),
                    seed=run.get('seed'), mode=run.get('mode'), condition_trained=trained,
                    **checkpoint_fingerprint(step_dir))
    rec = writer.finish(identity, extra)
    print(json.dumps({'phase': 'done', 'features': rec['features'], 'nonfinite': rec['nonfinite'],
                      'features_sha256': rec['features_sha256'], 'P': prefix_len, 'parity': parity,
                      'timing': extra['timing'], 'wall_s': round(time.time() - started, 1)}), flush=True)


if __name__ == '__main__':
    main()
