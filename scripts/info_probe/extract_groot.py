#!/usr/bin/env python3
"""GR00T N1.6 features for the information probes.

The features stored here are the action-head input of the model; the I_feat read-out (see probe.py) is computed on them.

Where the action head reads (third_party/Isaac-GR00T-n16 @ 9b37aa1c = the runtime's editable gr00t package):
  Gr00tN1d6.get_action = prepare_input -> backbone -> action_head.get_action (gr00t/model/gr00t_n1d6/gr00t_n1d6.py
  515-526). EagleBackbone.forward keeps input_ids, attention_mask and pixel_values only (gr00t/model/modules/
  eagle_backbone.py:108-109), so state, embodiment id and actions never reach it; Qwen3-1.7B is cut to its first 16
  decoder layers (:52-53) and backbone_features = hidden_states[-1] = language_model.model.norm(output of layer 15),
  B x S x 2048. The action head's only transform before the DiT is vlln = LayerNorm(2048) (gr00t_n1d6.py:65-67,
  142-146): vl = vlln(backbone_features) is the encoder input of all 16 cross-attention blocks (blocks 0, 4, .., 28
  attend to the non-image tokens, 2, 6, .., 30 to the image tokens; gr00t/model/modules/dit.py:357-389), whose keys
  and values are to_k(vl), to_v(vl). This script runs the backbone and vlln only: no action tensor, no noise, no DiT
  (apart from one Gr00tPolicy.get_action call in the parity check, whose action sample is discarded).

Inputs exactly as evaluation feeds the model (scripts/groot/groot_policy.py GrootModel / IOSpec):
  model     Gr00tPolicy(EmbodimentTag(tag), checkpoint, device='cuda', strict=True): AutoModel.from_pretrained ->
            eval() -> bfloat16 on cuda (Eagle runs flash-attention 2), AutoProcessor.from_pretrained(checkpoint).eval()
            (eval image transform, formalize_language off). Tag libero_panda (LIBERO) or new_embodiment (RoboMME,
            RoboCasa365); io spec groot_policy.DEFAULT_IO (the per-environment io spec used in evaluation) unless the checkpoint
            carries groot-io.json, as the evaluation does
  images    frame bundle (ip_common.CAMERAS order) -> the runner's request: LIBERO and RoboCasa365
            openpi_client.image_tools.resize_with_pad to 224 (PIL bilinear; LIBERO corpus frames are already flipped
            like the runner's), RoboMME as stored (256: the release JPEG decode is the server's q95 round trip, so it
            is not re-encoded) -> GR00T video keys by the io spec, in the checkpoint's modality order (RoboCasa365:
            eye_in_hand, agentview_left, agentview_right) -> processor eval transform (SmallestMaxSize 256, centre
            crop 0.95, 256) -> Eagle 252 x 252 -> 81 <IMG_CONTEXT> tokens per view (9 x 9, row-major)
  text      the bundle prompt of --condition, verbatim, in the chat template (text first, then the images):
            <|im_start|>system\\nYou are a helpful assistant.<|im_end|>\\n<|im_start|>user\\n{prompt}<image 1><img>
            {81 x <IMG_CONTEXT>}</img><image 2><img>...</img><|im_end|>\\n
  state     the bundle's raw release state cut into the io spec's state keys (validated and normalized by the
            evaluation path, read only by the action head's state encoder; it never reaches the backbone)
  batches   frames grouped by input length, so no row is padded and no position shifts; the first --parity frames
            run again at batch size 1, and frame 0 once through Gr00tPolicy.get_action itself

Outputs (ip_common.FeatureWriter, float16); F frames, L = ip_common.select_layers(16, --layers) Qwen3 decoder layers
(forward hooks on the layer outputs; the last selected layer is stored as backbone_features, i.e. after the final
RMSNorm, exactly as the backbone returns it):
  h_img        F x L x C x 2048  mean over each view's 81 image tokens, views in CAMERAS order
  h_txt        F x L x 2048      mean over the prompt span: after the chat header, before the first image token (the
                                 prompt, the processor's '<image 1>' marker and the first <img>; attention is causal
                                 and the text precedes the images, so this part is image-independent; the constant
                                 header, which holds the attention-sink token, is excluded)
  g_img        F x 4 x 2048      ip_common.grid_means of the third-person camera's 81 tokens (9 x 9) at the last layer
  head_vl_img  F x C x 2048      vl = vlln(backbone_features), mean over each view's image tokens (CAMERAS order)
  head_vl_pre  F x 2048          vl over the prompt span (as h_txt)
  head_vl_post F x 2048          vl over the non-image tokens after the first image token (</img>, <image k>, <img>,
                                 <|im_end|>, newline): the only text-stream tokens that can carry image information
Mean-pooled cross-attention keys / values are affine maps of the pooled vl (K = to_k(vl), V = to_v(vl), no norm in
between), so they are not stored.

Runtime: the GR00T N1.6 python environment, with this directory and the openpi client package
(<openpi pin>/packages/openpi-client/src) on PYTHONPATH.
"""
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
import groot_policy as gp  # noqa: E402  (the evaluation adapter: io spec, checkpoint checks; imports without torch)

VERSION = 'extract-groot-v1'
FAMILY = 'groot'
# bundle camera (ip_common.CAMERAS) -> the runner request field the evaluation io spec maps to a GR00T video key:
# LIBERO runner prepare_policy_observation (agentview, wrist), robomme_eval_w1.py (front, wrist), robocasa_obs.CAMERAS
CAMERA_FIELD = {
    'libero': {'agentview': 'observation/image', 'wrist': 'observation/wrist_image'},
    'robomme': {'front': 'observation/image', 'wrist': 'observation/wrist_image'},
    'robocasa': {'agentview_left': 'observation/image', 'eye_in_hand': 'observation/wrist_image',
                 'agentview_right': 'observation/right_image'},
}
RUNNER_RESIZE = {'libero': 224, 'robomme': 0, 'robocasa': 224}  # the runner's resize_with_pad target; 0 = as rendered
MAIN_CAMERA = {'libero': 'agentview', 'robomme': 'front', 'robocasa': 'agentview_left'}
CHAT_HEADER = '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'
TOKENS_PER_VIEW = 81  # Eagle input 252 x 252 (smart_resize of 256) // 784 pixels per token
GRID = 9              # SigLIP2 18 x 18 patches, pixel-unshuffle 2 -> 9 x 9 tokens, row-major
LLM_LAYERS = 16       # Qwen3 decoder layers kept by EagleBackbone (select_layer 16)


def count_stats(values):
    v = [float(x) for x in values]
    if not v:
        return {}
    return {'min': int(min(v)), 'mean': round(sum(v) / len(v), 2), 'max': int(max(v))}


def sha_tensor(t):
    """sha256 of a tensor's float32 bytes (CPU, C order)."""
    return hashlib.sha256(t.detach().to('cpu').float().contiguous().numpy().tobytes()).hexdigest()


def run_problems(run, env, io, info):
    """run.json against the environment, the io spec and the checkpoint's processor config."""
    problems = []
    if not gp.is_groot(run):
        problems.append('run.json model family %r is not GR00T N1.6' % gp.run_family(run))
    mode = gp.run_mode(run, env)
    if env not in gp.MODES.get(mode, ()):
        problems.append('run mode %r does not cover %s' % (mode, env))
    tag = str(run.get('embodiment_tag') or '').lower()
    if tag and tag != io.embodiment_tag:
        problems.append('run.json embodiment_tag %r, io spec %r' % (run.get('embodiment_tag'), io.embodiment_tag))
    kw = (info.get('processor_config.json') or {}).get('processor_kwargs') or {}
    lang = (((kw.get('modality_configs') or {}).get(io.embodiment_tag) or {}).get('language') or {})
    if run.get('language_key') and (lang.get('modality_keys') or []) != [run['language_key']]:
        problems.append('processor language keys %s, run.json language_key %r'
                        % (lang.get('modality_keys'), run.get('language_key')))
    return problems


def camera_map(env, io_video, model_keys, cameras):
    """(GR00T video key of each bundle camera, the checkpoint's view index of each bundle camera)."""
    keys = []
    for cam in cameras:
        hit = [k for k, field in io_video.items() if field == CAMERA_FIELD[env][cam]]
        if len(hit) != 1:
            raise SystemExit('%s camera %s: io spec keys %s for runner field %s' % (env, cam, hit, CAMERA_FIELD[env][cam]))
        keys.append(hit[0])
    if sorted(keys) != sorted(model_keys):
        raise SystemExit('bundle cameras map to %s, the checkpoint video keys are %s' % (keys, list(model_keys)))
    return keys, [list(model_keys).index(k) for k in keys]


def token_layout(row, spec, n_views):
    """One unpadded input-id row (list of int) -> view_pos (n_views lists of TOKENS_PER_VIEW positions, in sequence
    order = the checkpoint's view order), pre (prompt-span positions: after the chat header, before the first image
    token), post (non-image positions after the first image token), header_ok. Raises unless the row holds n_views
    contiguous runs of TOKENS_PER_VIEW image tokens, each wrapped in <img> ... </img>."""
    image = [i for i, t in enumerate(row) if t == spec['image']]
    if len(image) != n_views * TOKENS_PER_VIEW:
        raise RuntimeError('%d image tokens, expected %d views x %d' % (len(image), n_views, TOKENS_PER_VIEW))
    views = [image[v * TOKENS_PER_VIEW:(v + 1) * TOKENS_PER_VIEW] for v in range(n_views)]
    for run in views:
        if (run[-1] - run[0] != TOKENS_PER_VIEW - 1 or run[0] < 1 or run[-1] + 1 >= len(row)
                or row[run[0] - 1] != spec['img_start'] or row[run[-1] + 1] != spec['img_end']):
            raise RuntimeError('image tokens are not %d runs of %d wrapped in <img> ... </img>'
                               % (n_views, TOKENS_PER_VIEW))
    header = list(spec['header'])
    header_ok = len(row) > len(header) and list(row[:len(header)]) == header
    first = image[0]
    pre = list(range(len(header) if header_ok else 0, first))
    is_image = set(image)
    post = [i for i in range(first + 1, len(row)) if i not in is_image]
    return {'view_pos': views, 'pre': pre, 'post': post, 'header_ok': header_ok}


def view_means(x, view_pos, torch):
    """x B x S x H, view_pos B x V x T (long) -> B x V x H float32 (views in sequence order)."""
    b = torch.arange(x.shape[0], device=x.device)[:, None, None]
    return x[b, view_pos].float().mean(2)


def masked_means(x, mask, torch):
    """x B x S x H, mask B x S float32 -> B x H float32 (zeros where a mask row is empty)."""
    return torch.einsum('bs,bsh->bh', mask, x.float()) / mask.sum(1, keepdim=True).clamp(min=1.0)


def main():
    ap = ipc.common_args(__doc__)
    ap.set_defaults(batch=16)
    ap.add_argument('--parity', type=int, default=2,
                    help='frames 0..N-1 again at batch size 1 (frame 0 also through Gr00tPolicy.get_action): max |diff| '
                         'into the json; 0 = off')
    a = ap.parse_args()
    if a.batch < 1 or a.layers < 1 or a.parity < 0:
        raise SystemExit('--batch and --layers must be >= 1, --parity >= 0')
    started = time.time()
    env = a.env
    step_dir = Path(a.checkpoint)
    run = json.loads(Path(a.run_json).read_text())
    io_file = step_dir / 'groot-io.json'
    io = gp.IOSpec.load(env, io_file if io_file.is_file() else None)
    info = gp.read_checkpoint(step_dir)
    problems = gp.checkpoint_problems(info, io) + run_problems(run, env, io, info)
    if problems:
        raise SystemExit('checkpoint problems: %s' % problems)
    frames = ipc.Frames(a.frames, env, a.condition, a.blank_images)
    n = min(frames.n, a.max_frames) if a.max_frames else frames.n
    if n < 1:
        raise SystemExit('no frames in %s' % a.frames)
    bad = [f for f in range(n) if not isinstance(frames.prompts[f], str)
           or (env != 'libero' and not frames.prompts[f].strip())]
    if bad:
        raise SystemExit('%d frames without a %s prompt (first: %d)' % (len(bad), a.condition, bad[0]))
    if frames.state.ndim != 2 or frames.state.shape[1] != gp.STATE_DIM[env]:
        raise SystemExit('bundle state %s, the %s runner sends %d values' % (frames.state.shape, env, gp.STATE_DIM[env]))
    print(json.dumps({'phase': 'start', 'frames': n, 'env': env, 'condition': a.condition, 'blank': a.blank_images,
                      'checkpoint': str(step_dir), 'batch': a.batch, 'io_spec': io.path or 'built-in default'}),
          flush=True)

    import torch
    if a.require_gpu and not torch.cuda.is_available():
        raise SystemExit('torch sees no GPU (--require-gpu)')
    if not torch.cuda.is_available():
        raise SystemExit('GR00T N1.6 runs Eagle with flash-attention 2 in bfloat16: a CUDA device is required')
    import transformers
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.types import MessageType
    from gr00t.policy.gr00t_policy import Gr00tPolicy, _rec_to_dtype
    image_tools = None
    if RUNNER_RESIZE[env]:
        from openpi_client import image_tools

    t = time.time()
    pol = Gr00tPolicy(EmbodimentTag(io.embodiment_tag), str(step_dir), device='cuda', strict=True)  # = GrootModel
    load_s = time.time() - t
    model, proc = pol.model, pol.processor
    eagle = model.backbone.model
    llm = eagle.language_model.model
    model_keys = list(pol.modality_configs['video'].modality_keys)
    keys, model_view = camera_map(env, io.video, model_keys, frames.cameras)
    v_main = model_view[list(frames.cameras).index(MAIN_CAMERA[env])]
    tok = pol.collate_fn.processor.tokenizer  # the tokenizer the collator runs (left padding, never used here)
    spec = {'image': int(eagle.config.image_token_index), 'img_start': int(tok.convert_tokens_to_ids('<img>')),
            'img_end': int(tok.convert_tokens_to_ids('</img>')),
            'header': [int(x) for x in tok(CHAT_HEADER)['input_ids']]}
    dtypes = sorted({str(p.dtype) for p in model.parameters()})
    attention = {'text': getattr(eagle.config.text_config, '_attn_implementation', None),
                 'vision': getattr(eagle.config.vision_config, '_attn_implementation', None)}
    layers = ipc.select_layers(len(llm.layers), a.layers)
    fails = []
    if proc.formalize_language is not False:
        fails.append('processor formalize_language=%r' % proc.formalize_language)
    if getattr(proc, 'training', True):
        fails.append('processor not in eval mode (random crop and colour jitter)')
    if any(m.training for m in model.modules()):
        fails.append('model not in eval mode')
    if dtypes != ['torch.bfloat16']:
        fails.append('parameter dtypes %s (evaluation runs everything in bfloat16)' % dtypes)
    if len(llm.layers) != LLM_LAYERS or layers[-1] != LLM_LAYERS - 1:
        fails.append('%d Qwen3 layers, selection %s' % (len(llm.layers), layers))
    if int(tok.convert_tokens_to_ids('<IMG_CONTEXT>')) != spec['image']:
        fails.append('<IMG_CONTEXT> id %s != image_token_index %d' % (tok.convert_tokens_to_ids('<IMG_CONTEXT>'),
                                                                     spec['image']))
    if run.get('language_key') and pol.language_key != run['language_key']:
        fails.append('policy language key %r, run.json %r' % (pol.language_key, run['language_key']))
    if not (model.config.use_alternate_vl_dit and model.config.use_vlln):
        fails.append('use_alternate_vl_dit=%s use_vlln=%s' % (model.config.use_alternate_vl_dit, model.config.use_vlln))
    if fails:
        raise SystemExit('model checks failed: %s' % fails)

    def observation(idx):
        """The Gr00tPolicy observation the evaluation adapter builds (IOSpec.groot_observation), for bundle rows idx."""
        idx = np.asarray(idx, np.int64)
        imgs = np.asarray(frames.images[idx])
        if frames.blank:
            imgs = np.zeros_like(imgs)
        video = {}
        for c, cam in enumerate(frames.cameras):
            x = np.ascontiguousarray(imgs[:, c])
            if RUNNER_RESIZE[env]:
                x = image_tools.convert_to_uint8(image_tools.resize_with_pad(x, RUNNER_RESIZE[env], RUNNER_RESIZE[env]))
            want = tuple(gp.REQUEST_IMAGES[env][CAMERA_FIELD[env][cam]])
            if tuple(x.shape[1:]) != want or x.dtype != np.uint8:
                raise RuntimeError('%s request image %s %s; the runner sends %s uint8' % (cam, x.shape[1:], x.dtype, want))
            video[keys[c]] = np.ascontiguousarray(x)[:, None]
        state = np.asarray(frames.state[idx], np.float32)
        states = {k: np.ascontiguousarray(state[:, lo:hi], np.float32)[:, None] for k, (lo, hi) in io.state.items()}
        prompts = [frames.prompts[int(i)] for i in idx]
        return {'video': video, 'state': states, 'language': {pol.language_key: [[p] for p in prompts]}}

    def collate(obs):
        """Gr00tPolicy._get_action up to the model call: check, processor per frame, collator, bfloat16."""
        pol.check_observation(obs)
        msgs = [[{'type': MessageType.EPISODE_STEP.value, 'content': pol._to_vla_step_data(o)}]
                for o in pol._unbatch_observation(obs)]
        return _rec_to_dtype(pol.collate_fn([proc(m) for m in msgs]), torch.bfloat16)['inputs']

    # input length per prompt (images are fixed size, so the length depends on the prompt only)
    t = time.time()
    first_of = {}
    for f in range(n):
        first_of.setdefault(frames.prompts[f], f)
    length_of = {p: int(collate(observation([f]))['input_ids'].shape[1]) for p, f in first_of.items()}
    text_tokens = {p: len(tok(p, add_special_tokens=False)['input_ids']) for p in first_of}
    groups = {}
    for f in range(n):
        groups.setdefault(length_of[frames.prompts[f]], []).append(f)
    lengths_s = time.time() - t

    captured = {}

    def hook_for(i):
        def hook(module, args, output):  # Qwen3DecoderLayer returns (hidden_states, ...): observed, not changed
            captured[i] = output[0] if isinstance(output, (tuple, list)) else output
        return hook

    handles = [llm.layers[i].register_forward_hook(hook_for(i)) for i in layers]
    clock = {'prepare_s': 0.0, 'forward_s': 0.0, 'pool_s': 0.0}
    checks = {}
    example = {}

    def features(idx, keep_h16=False):
        t1 = time.time()
        inputs = collate(observation(idx))
        ids = inputs['input_ids']
        if not bool(inputs['attention_mask'].bool().all()):
            raise RuntimeError('a padded row inside a length group')
        rows = ids.tolist()
        lays = [token_layout(r, spec, len(model_keys)) for r in rows]
        with torch.inference_mode():
            bb_in, _ = model.prepare_input(inputs)  # the second value (state, embodiment_id) is the action head's
            torch.cuda.synchronize()
            t2 = time.time()
            captured.clear()
            out = model.backbone(bb_in)
            h16 = out['backbone_features']
            vl = model.action_head.vlln(h16)
            torch.cuda.synchronize()
            t3 = time.time()
            missing = [i for i in layers if i not in captured]
            if missing:
                raise RuntimeError('no hook output from Qwen3 layers %s' % missing)
            if not bool(out['backbone_attention_mask'].all()):
                raise RuntimeError('backbone attention mask has padding')
            if not torch.equal(out['image_mask'].cpu(), ids == spec['image']):
                raise RuntimeError('backbone image mask differs from the <IMG_CONTEXT> positions')
            if not checks:
                checks['last_hook_final_norm_equals_backbone_features'] = bool(
                    torch.equal(llm.norm(captured[layers[-1]]), h16))
                checks['image_mask_matches_input_ids'] = True
                example.update(length=len(rows[0]), pre=tok.convert_ids_to_tokens([rows[0][i] for i in lays[0]['pre']]),
                               post=tok.convert_ids_to_tokens([rows[0][i] for i in lays[0]['post']]),
                               view_spans=[[v[0], v[-1]] for v in lays[0]['view_pos']])
            dev = h16.device
            bsz, length = ids.shape
            vp = torch.tensor([lay['view_pos'] for lay in lays], dtype=torch.long, device=dev)
            pre = torch.zeros(bsz, length, dtype=torch.float32, device=dev)
            post = torch.zeros_like(pre)
            for b, lay in enumerate(lays):
                for mask, key in ((pre, 'pre'), (post, 'post')):
                    if lay[key]:
                        mask[b, torch.tensor(lay[key], dtype=torch.long, device=dev)] = 1.0
            order = torch.tensor(model_view, dtype=torch.long, device=dev)
            hs = [captured[i] for i in layers[:-1]] + [h16]
            res = {'h_img': torch.stack([view_means(x, vp, torch)[:, order] for x in hs], 1),
                   'h_txt': torch.stack([masked_means(x, pre, torch) for x in hs], 1),
                   'head_vl_img': view_means(vl, vp, torch)[:, order],
                   'head_vl_pre': masked_means(vl, pre, torch),
                   'head_vl_post': masked_means(vl, post, torch)}
            main_tokens = h16[torch.arange(bsz, device=dev)[:, None], vp[:, v_main]].float().cpu().numpy()
            feats = {k: v.float().cpu().numpy() for k, v in res.items()}
            feats['g_img'] = ipc.grid_means(main_tokens, GRID)
            kept = h16.detach().clone() if keep_h16 else None
        t4 = time.time()
        clock['prepare_s'] += t2 - t1
        clock['forward_s'] += t3 - t2
        clock['pool_s'] += t4 - t3
        counts = {'length': int(length), 'pre': [len(x['pre']) for x in lays], 'post': [len(x['post']) for x in lays],
                  'header_ok': [bool(x['header_ok']) for x in lays]}
        return feats, counts, kept

    writer = ipc.FeatureWriter(a.out, n)
    written = np.zeros(n, bool)
    absmax, parity_ref = {}, {}
    stats = {'length': [], 'pre': [], 'post': [], 'header_ok': []}
    n_batches = 0
    torch.cuda.reset_peak_memory_stats()
    for length in sorted(groups):
        members = groups[length]
        for i in range(0, len(members), a.batch):
            idx = members[i:i + a.batch]
            feats, cnt, _ = features(idx)
            if cnt['length'] != length:
                raise RuntimeError('input length %d, expected %d' % (cnt['length'], length))
            for name, value in feats.items():
                absmax[name] = max(absmax.get(name, 0.0), float(np.nanmax(np.abs(value))))
                for j, f in enumerate(idx):
                    writer.add(name, f, value[j:j + 1])
            for j, f in enumerate(idx):
                written[f] = True
                if f < a.parity:
                    parity_ref[f] = ({k: v[j].copy() for k, v in feats.items()}, len(idx))
            stats['length'] += [cnt['length']] * len(idx)
            for key in ('pre', 'post', 'header_ok'):
                stats[key] += cnt[key]
            n_batches += 1
            if n_batches % 25 == 0:
                print(json.dumps({'phase': 'extract', 'frames_done': int(written.sum()), 'of': n,
                                  'elapsed_s': round(time.time() - started, 1)}), flush=True)
    if not written.all():
        raise RuntimeError('%d frames not extracted' % int((~written).sum()))
    clock_main = dict(clock)
    extract_s = sum(clock_main.values())

    parity = {'frames': {}, 'note': 'batched features (one input length per batch, no padding) against the same frame '
                                    'alone; eval_get_action_frame0 compares backbone_features inside '
                                    'Gr00tPolicy.get_action (the evaluation call, its action sample discarded) with '
                                    'this script\'s batch-size-1 path'}
    t = time.time()
    if a.parity:
        try:
            h16_0 = None
            for f in range(min(a.parity, n)):
                one, _, kept = features([f], keep_h16=(f == 0))
                ref, size = parity_ref[f]
                parity['frames'][str(f)] = {'batched_with': size, 'max_abs_diff': {
                    k: float(np.abs(one[k][0] - ref[k]).max()) for k in sorted(ref)}}
                if f == 0:
                    h16_0 = kept
            grabbed = {}

            def grab(module, args, output):
                grabbed['h16'] = output['backbone_features'].detach().clone()

            hook = model.backbone.register_forward_hook(grab)
            try:
                action, _ = pol.get_action(observation([0]))
            finally:
                hook.remove()
            same_shape = tuple(grabbed['h16'].shape) == tuple(h16_0.shape)
            parity['eval_get_action_frame0'] = {
                'backbone_features_max_abs_diff': (float((grabbed['h16'].float() - h16_0.float()).abs().max())
                                                   if same_shape else None),
                'shapes': [list(grabbed['h16'].shape), list(h16_0.shape)],
                'action_keys': sorted(action)}
        except Exception as exc:  # recorded, never fatal: the features above are complete
            parity['error'] = '%s: %s' % (type(exc).__name__, str(exc)[:500])
        diffs = [d for fr in parity['frames'].values() for d in fr['max_abs_diff'].values()]
        parity['max_abs_diff_all'] = max(diffs) if diffs else None
    parity_s = time.time() - t
    for h in handles:
        h.remove()

    import flash_attn
    import PIL
    import albumentations
    import gr00t.model.gr00t_n1d6.gr00t_n1d6 as g_model
    import gr00t.model.gr00t_n1d6.processing_gr00t_n1d6 as g_proc
    import gr00t.model.modules.eagle_backbone as g_backbone
    import gr00t.policy.gr00t_policy as g_policy
    commit_file = Path(g_model.__file__).resolve().parents[3] / 'GIT_COMMIT'
    blocks = model.action_head.model.transformer_blocks
    every = int(model.config.attend_text_every_n_blocks)
    cams = list(frames.cameras)
    extra = {
        'family': FAMILY, 'extractor': VERSION,
        'embodiment_tag': io.embodiment_tag, 'embodiment_id': int(proc.embodiment_id_mapping[io.embodiment_tag]),
        'language_key': pol.language_key, 'formalize_language': proc.formalize_language,
        'io_spec': io.describe(),
        'layers': {'selected': layers, 'of': len(llm.layers), 'index_base': 0,
                   'module': 'Qwen3 decoder layers backbone.model.language_model.model.layers[i] (forward hooks on the '
                             'layer outputs, the residual stream); the last selected layer is stored as '
                             'backbone_features = language_model.model.norm(output of layer %d), as the backbone '
                             'returns it' % (LLM_LAYERS - 1),
                   'checks': dict(checks)},
        'cameras': {'bundle': cams, 'groot_keys': keys, 'checkpoint_order': model_keys,
                    'checkpoint_view_of_bundle_camera': model_view, 'g_img_camera': MAIN_CAMERA[env],
                    'runner_fields': [CAMERA_FIELD[env][c] for c in cams]},
        'tokens': {'unit': 'Eagle (Qwen3) input ids of the whole chat sequence',
                   'per_view_image': TOKENS_PER_VIEW, 'views': len(model_keys),
                   'length': count_stats(stats['length']), 'prompt_span': count_stats(stats['pre']),
                   'post_image': count_stats(stats['post']), 'header': len(spec['header']),
                   'header_mismatch_frames': stats['header_ok'].count(False),
                   'prompt_text_tokens': count_stats([text_tokens[frames.prompts[f]] for f in range(n)]),
                   'unique_prompts': len(first_of), 'length_groups': {str(k): len(v) for k, v in sorted(groups.items())},
                   'batches': n_batches, 'ids': {k: v for k, v in spec.items() if k != 'header'},
                   'header_ids': spec['header'], 'example_frame0': example,
                   'prompt_source': 'frame bundle json prompts[%s] (release prompt table), verbatim' % a.condition},
        'masks': {'image': 'input_ids == <IMG_CONTEXT> (the backbone image_mask), 81 contiguous tokens per view in the '
                           'checkpoint view order, reordered to CAMERAS order on output',
                  'prompt_span': 'positions after the chat header (%d tokens, verified per frame) and before the first '
                                 'image token; header_mismatch_frames start at 0' % len(spec['header']),
                  'post_image': 'non-image positions after the first image token'},
        'precision': {'parameters': dtypes, 'attention': attention, 'inputs': 'bfloat16 (_rec_to_dtype), as evaluation',
                      'mode': 'model.eval(), processor.eval(), torch.inference_mode', 'batch': a.batch,
                      'pooling': 'float32 sums of the bfloat16 activations', 'storage': 'float16'},
        'parity': parity,
        'feature_absmax': {k: round(v, 4) for k, v in absmax.items()},
        'action_head_inputs': {
            'vlln': {name: {'shape': list(p.shape), 'sha256': sha_tensor(p)}
                     for name, p in sorted(model.action_head.vlln.state_dict().items())},
            'dit': '%s, %d blocks: even blocks cross-attend to vl (block %% %d == 0: non-image tokens, else image '
                   'tokens), odd blocks self-attend' % (type(model.action_head.model).__name__, len(blocks), 2 * every),
            'attend_text_every_n_blocks': every,
            'state': 'action_head.state_encoder(state, embodiment_id) only; never the backbone'},
        'preprocessing': {
            'images': 'bundle frames %s -> %s -> processor eval transform -> Eagle 252 x 252' % (
                list(frames.images.shape[2:]),
                {'libero': 'openpi_client resize_with_pad 224 (corpus frames already flipped as the runner sends them)',
                 'robomme': 'as stored, 256 (release JPEG q95 decode = the server round trip; not re-encoded)',
                 'robocasa': 'openpi_client resize_with_pad 224 per camera (lossless re-render frames, as '
                             'robocasa_obs.policy_images)'}[env]),
            'text': 'prompt verbatim; chat template text first, then the images; formalize_language False',
            'state': 'bundle raw release state sliced by the io spec (%s)' % {k: list(v) for k, v in io.state.items()},
            'blank_images': bool(a.blank_images)},
        'features_doc': {
            'h_img': 'F x L x C x 2048: mean over each view\'s 81 image tokens after each selected layer, CAMERAS order',
            'h_txt': 'F x L x 2048: mean over the prompt span after each selected layer',
            'g_img': 'F x 4 x 2048: grid_means(9 x 9 tokens of %s, 9) at the last layer (TL, TR, BL, BR)'
                     % MAIN_CAMERA[env],
            'head_vl_img': 'F x C x 2048: vlln(backbone_features) per view, CAMERAS order',
            'head_vl_pre': 'F x 2048: vlln(backbone_features) over the prompt span',
            'head_vl_post': 'F x 2048: vlln(backbone_features) over the non-image tokens after the first image token'},
        'checks': {'eval_mode': True, 'formalize_language_off': True, 'parameters_bfloat16': True,
                   'flash_attention': attention == {'text': 'flash_attention_2', 'vision': 'flash_attention_2'},
                   'condition_trained': run.get('condition'), 'condition_served': a.condition,
                   'condition_matches_training': run.get('condition') == a.condition, **checks},
        'timing': {'load_s': round(load_s, 1), 'lengths_s': round(lengths_s, 1), 'extract_s': round(extract_s, 1),
                   'frames_per_s': round(n / max(extract_s, 1e-9), 1),
                   **{k: round(v, 1) for k, v in clock_main.items()}, 'parity_s': round(parity_s, 1),
                   'peak_gpu_gib': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)},
        'code': {'extract_groot.py': ipc.sha_file(Path(__file__).resolve()), 'ip_common.py': ipc.sha_file(ipc.__file__),
                 'groot_policy.py': ipc.sha_file(gp.__file__), 'gr00t_n1d6.py': ipc.sha_file(g_model.__file__),
                 'processing_gr00t_n1d6.py': ipc.sha_file(g_proc.__file__),
                 'eagle_backbone.py': ipc.sha_file(g_backbone.__file__), 'gr00t_policy.py': ipc.sha_file(g_policy.__file__),
                 'gr00t_root': str(Path(g_model.__file__).resolve().parents[2]),
                 'gr00t_commit': (commit_file.read_text().strip() if commit_file.is_file()
                                  else os.environ.get('GROOT_COMMIT_HASH'))},
        'runtime': {'python': sys.version.split()[0], 'torch': torch.__version__, 'cuda': torch.version.cuda,
                    'transformers': transformers.__version__, 'flash_attn': getattr(flash_attn, '__version__', None),
                    'numpy': np.__version__, 'PIL': PIL.__version__, 'albumentations': albumentations.__version__,
                    'host': socket.gethostname(), 'gpu': torch.cuda.get_device_name(0)},
    }
    identity = dict(frames.identity(), n_written=n, family=FAMILY, run_id=run.get('run_id'), alias_of=run.get('alias_of'),
                    step=int(step_dir.name) if step_dir.name.isdigit() else None,
                    condition_trained=run.get('condition'), subset=run.get('subset'), seed=run.get('seed'),
                    **gp.checkpoint_fingerprint(step_dir))
    rec = writer.finish(identity, extra)
    print(json.dumps({'phase': 'done', 'features': rec['features'], 'nonfinite': rec['nonfinite'],
                      'features_sha256': rec['features_sha256'], 'tokens': extra['tokens']['length'],
                      'parity_max_abs_diff': parity.get('max_abs_diff_all'),
                      'eval_parity': parity.get('eval_get_action_frame0'), 'timing': extra['timing'],
                      'wall_s': round(time.time() - started, 1)}), flush=True)


if __name__ == '__main__':
    main()
