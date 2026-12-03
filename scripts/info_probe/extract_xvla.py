#!/usr/bin/env python3
"""X-VLA features for the information probes.

The features stored here are the action-head input of the model; the I_feat read-out (see probe.py) is computed on them.

Where the action head reads (scripts/xvla/xvla_model.py, the code the evaluation server runs):
Wrapper.encode(input_ids, lengths, image_input, image_mask) -> (enc, aux, overflow mask):
  enc  B x (50 + L) x 1024  Florence-2 language-encoder output over [main view: 1 spatial-mean + 7x7 grid DaViT tokens
                            | text: <s> prompt </s> + <pad> to the 50-slot window, all attended]; L = 50 for every
                            prompt of <= 50 X-VLA tokens (LIBERO L3 <= 21, RoboMME I <= 50); longer prompts continue
                            after the window with their padding masked
  aux  B x 100 x 1024       DaViT + image-projection tokens of the other views, never through the text encoder:
                            wrist (1 spatial-mean + 7x7 grid), then the empty third view (exact zeros)
The action transformer (Wrapper.transformer_forward) reads vlm_proj(enc) and aux_visual_proj(aux) beside 30 action
tokens that carry the noised actions, the flow time and the (zero) proprioception; its 24 blocks mix them, so encode()
is the last action-free point. This script runs encode() only: no action tensor, no noise, no action transformer.

Inputs exactly as evaluation feeds the model (scripts/xvla/xvla_policy.py XVLAAdapter.model_images, sample_chunk):
  images    frame bundle (LIBERO corpus frames, already flipped like the runner's; RoboMME release JPEG decoded, which
            is the server's cv2 q95 + PIL round trip, so not re-encoded) -> resize_with_pad 256 -> 224 (PIL bilinear,
            zero pad) -> [main, wrist, empty third view (zero, masked)] -> /255, ImageNet mean / std
  text      the bundle's prompt of --condition, verbatim -> the checkpoint's X-VLA tokenizer (<s> ... </s>, never
            truncated)
  state     not a model input (zero proprioception, enters after encode())
  numerics  fp32 weights, bf16 autocast on CUDA, eval mode, torch.no_grad, one fixed batch shape (the last batch is
            filled with copies of its last frame, whose outputs are dropped)

Outputs (ip_common.FeatureWriter, float16); F frames, L selected encoder layers (forward hooks; the last one is enc):
  h_img         F x L x 1 x 1024  mean of positions 0..49 (main view) after each selected Florence-2 encoder layer
                                  (C = 1: only the main view passes the encoder; the wrist is in head_wrist)
  h_txt         F x L x 1024      mean over the real prompt tokens, positions 50 .. 50+len-1 (<pad> excluded)
  g_img         F x 4 x 1024      ip_common.grid_means(enc[:, 1:50], 7) at the last layer
  head_enc_pad  F x 1024          mean of enc over the attended <pad> slots 50+len .. 99 (zeros when len >= 50)
  head_wrist    F x 2 x 1024      aux[:, 0] (wrist spatial mean) and the mean of aux[:, 1:50] (wrist 7x7 grid)
The json adds the selected layers, prompt token counts, precision, domain id, the cameras the model sees and the sha256
of vlm_proj / aux_visual_proj (the fixed affine maps from these tokens to the action transformer's inputs).

Runtime: the X-VLA python environment with XVLA_REPO pointing at the upstream X-VLA checkout and
PYTHONPATH=<code dir>:$XVLA_REPO.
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

VERSION = 'extract-xvla-v1'
FAMILY = 'xvla'
ENVS = ('libero', 'robomme')
# checkpoint sidecar camera names (cvla_xvla_data.ENV_SPEC) -> frame-bundle names (ip_common.CAMERAS); same order
SIDECAR_CAMERAS = {'image': 'agentview', 'wrist_image': 'wrist', 'front': 'front', 'wrist': 'wrist'}
IMAGE_TOKENS = 50   # per view: 1 spatial-mean token + 7 x 7 grid (xvla_model.IMAGE_TOKENS)
WINDOW = 50         # pretrained text window (xvla_model.WINDOW)
GRID = 7


def sha_tensor(t):
    """sha256 of a tensor's float32 bytes (CPU, C order)."""
    return hashlib.sha256(t.detach().to('cpu').float().contiguous().numpy().tobytes()).hexdigest()


def module_digest(module):
    return {name: {'shape': list(p.shape), 'sha256': sha_tensor(p)} for name, p in sorted(module.state_dict().items())}


def count_stats(values):
    v = np.asarray(values, np.float64)
    if v.size == 0:
        return {}
    return {'min': int(v.min()), 'mean': round(float(v.mean()), 2), 'max': int(v.max())}


def checkpoint_problems(xm, env, run, side, cameras):
    problems = []
    family = str(run.get('model_family') or run.get('model') or '').lower()
    if family != 'x-vla':
        problems.append('run.json model family %r is not x-vla' % family)
    if side.get('env') != env:
        problems.append('checkpoint trained on %r, extracting on %s' % (side.get('env'), env))
    want = run.get('alias_of') or run.get('run_id')
    if side.get('run_id') != want:
        problems.append('sidecar run_id %r != run.json %r' % (side.get('run_id'), want))
    if int(side.get('domain_id', -1)) != xm.DOMAIN_IDS[env]:
        problems.append('domain_id %s != %d' % (side.get('domain_id'), xm.DOMAIN_IDS[env]))
    seen = tuple(SIDECAR_CAMERAS.get(c, c) for c in side.get('cameras') or ())
    if seen != tuple(cameras):
        problems.append('checkpoint cameras %s (= %s), bundle cameras %s' % (side.get('cameras'), seen, list(cameras)))
    if str(side.get('state_input', '')).split(' ')[0] != 'zeros':
        problems.append('state input %r (these runs take none)' % side.get('state_input'))
    if int(side.get('num_views', xm.NUM_VIEWS)) != xm.NUM_VIEWS or int(side.get('text_window', xm.WINDOW)) != WINDOW:
        problems.append('num_views %s / text_window %s' % (side.get('num_views'), side.get('text_window')))
    if side.get('tiny'):
        problems.append('tiny test checkpoint')
    return problems


def main():
    a = ipc.common_args(__doc__).parse_args()
    if a.env not in ENVS:
        raise SystemExit('X-VLA information probes cover %s only (RoboCasa365 is not maintained for X-VLA)'
                         % ', '.join(ENVS))
    if a.batch < 1 or a.layers < 1:
        raise SystemExit('--batch and --layers must be >= 1')
    started = time.time()
    import torch
    if a.require_gpu and not torch.cuda.is_available():
        raise SystemExit('torch sees no GPU (--require-gpu)')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    autocast = device.type == 'cuda'  # xvla_model.sample_chunk: bf16 autocast on CUDA only, fp32 weights
    import transformers
    import xvla_model as xm
    import xvla_policy as xp
    repo = xm.ensure_xvla_importable()  # $XVLA_REPO/models (upstream 2toINF/X-VLA, pinned)

    step_dir = Path(a.checkpoint)
    run = json.loads(Path(a.run_json).read_text())
    side = json.loads((step_dir / xm.SIDECAR).read_text())
    frames = ipc.Frames(a.frames, a.env, a.condition, a.blank_images)
    problems = checkpoint_problems(xm, a.env, run, side, frames.cameras)
    if problems:
        raise SystemExit('checkpoint problems: %s' % problems)
    n = min(frames.n, a.max_frames) if a.max_frames else frames.n
    if n < 1:
        raise SystemExit('no frames in %s' % a.frames)
    print(json.dumps({'phase': 'start', 'frames': n, 'env': a.env, 'condition': a.condition, 'blank': a.blank_images,
                      'checkpoint': str(step_dir), 'device': str(device), 'batch': a.batch}), flush=True)

    t = time.time()
    policy, side, _ = xm.load_published(step_dir, device=device)  # strict load, fp32, .eval() (= the server)
    load_s = time.time() - t
    if any(m.training for m in policy.modules()):
        raise SystemExit('model not in eval mode')
    xv = policy.xvla
    encoder = xv.vlm.language_model.model.encoder
    n_layers = len(encoder.layers)
    layers = ipc.select_layers(n_layers, a.layers)
    if layers[-1] != n_layers - 1:
        raise SystemExit('layer selection %s misses the last encoder layer' % layers)
    captured = {}

    def hook_for(i):
        def hook(module, args, output):  # Florence2EncoderLayer returns (hidden_states,): observed, not changed
            captured[i] = output[0] if isinstance(output, (tuple, list)) else output
        return hook

    handles = [encoder.layers[i].register_forward_hook(hook_for(i)) for i in layers]
    writer = ipc.FeatureWriter(a.out, n)
    lengths, enc_len_max, fill_total, aux3_absmax, n_batches = [], 0, 0, 0.0, 0
    mask_ok = None
    clock = {'prepare_s': 0.0, 'encode_s': 0.0, 'pool_s': 0.0}
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    for start, stop in ipc.batches(frames.n, a.batch, a.max_frames):
        t1 = time.time()
        real = stop - start
        fill = a.batch - real
        b = frames.batch(start, stop)
        imgs = [np.asarray(b['images'][c]) for c in frames.cameras]  # main view first, then wrist
        prompts = list(b['prompt'])
        if fill > 0:  # one batch shape for every frame: repeat the last frame, drop its outputs below
            imgs = [np.concatenate([x, np.repeat(x[-1:], fill, 0)], 0) for x in imgs]
            prompts += [prompts[-1]] * fill
        views = [[np.asarray(xp.resize_with_pad(x[i]), np.uint8) for x in imgs] for i in range(a.batch)]
        image_input, image_mask = xm.views_to_input(views, device)
        ids, lens = xm.tokenize(policy.tokenizer, prompts, policy.max_text_tokens)
        ids, lens = xm.batch_text(torch.tensor(ids, dtype=torch.long, device=device), lens)
        if mask_ok is None:
            mask_ok = bool(image_mask[:, :len(imgs)].all()) and not bool(image_mask[:, len(imgs):].any())
            if not mask_ok:
                raise RuntimeError('unexpected view mask %s' % image_mask[0].tolist())
        t2 = time.time()
        captured.clear()
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast):
            enc, aux, _ = policy.encode(ids, lens, image_input, image_mask)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t3 = time.time()
        missing = [i for i in layers if i not in captured]
        if missing:
            raise RuntimeError('no hook output from encoder layers %s' % missing)
        last = captured[layers[-1]]
        same = last.data_ptr() == enc.data_ptr() and tuple(last.shape) == tuple(enc.shape)
        if not same and not torch.equal(torch.nan_to_num(last.float()), torch.nan_to_num(enc.float())):
            raise RuntimeError('the last encoder layer output differs from the encode() output')
        hs = {i: captured[i].float().cpu().numpy() for i in layers}
        encf = hs[layers[-1]]
        auxf = aux.float().cpu().numpy()
        lens_np = lens.cpu().numpy().astype(np.int64)
        pos = np.arange(encf.shape[1])[None, :]
        txt = (pos >= IMAGE_TOKENS) & (pos < IMAGE_TOKENS + lens_np[:, None])
        pad = (pos >= IMAGE_TOKENS + lens_np[:, None]) & (pos < IMAGE_TOKENS + WINDOW)
        out = {'h_img': np.stack([hs[i][:, :IMAGE_TOKENS].mean(1) for i in layers], 1)[:, :, None, :],
               'h_txt': np.stack([ipc.masked_mean(hs[i], txt) for i in layers], 1),
               'g_img': ipc.grid_means(encf[:, 1:IMAGE_TOKENS], GRID),
               'head_enc_pad': ipc.masked_mean(encf, pad),
               'head_wrist': np.stack([auxf[:, 0], auxf[:, 1:IMAGE_TOKENS].mean(1)], 1)}
        for name, value in out.items():
            writer.add(name, start, value[:real])
        if auxf.shape[1] > IMAGE_TOKENS:
            aux3_absmax = max(aux3_absmax, float(np.abs(auxf[:real, IMAGE_TOKENS:]).max()))
        lengths += [int(x) for x in lens_np[:real]]
        enc_len_max = max(enc_len_max, int(encf.shape[1]))
        fill_total += max(0, fill)
        n_batches += 1
        t4 = time.time()
        clock['prepare_s'] += t2 - t1
        clock['encode_s'] += t3 - t2
        clock['pool_s'] += t4 - t3
        if n_batches % 25 == 0:
            print(json.dumps({'phase': 'extract', 'frames_done': stop, 'of': n,
                              'elapsed_s': round(time.time() - started, 1)}), flush=True)
    for h in handles:
        h.remove()

    tr = xv.transformer
    domain = int(side['domain_id'])
    lens_arr = np.asarray(lengths)
    git = repo / 'GIT_COMMIT'
    extract_s = sum(clock.values())
    extra = {
        'family': FAMILY, 'extractor': VERSION, 'domain_id': domain,
        'layers': {'selected': layers, 'of': n_layers, 'index_base': 0,
                   'module': 'Florence-2 language encoder (BART-style, post-LN) layer outputs, forward hooks on '
                             'vlm.language_model.model.encoder.layers[i]; the last selected layer is enc, the encoder '
                             'output the action transformer reads (checked identical in every batch)',
                   'florence_attention': type(encoder.layers[0].self_attn).__name__},
        'tokens': {'unit': 'X-VLA BartTokenizerFast tokens incl. <s> and </s>', 'prompt': count_stats(lens_arr),
                   'text_window': WINDOW, 'frames_without_window_pad': int((lens_arr >= WINDOW).sum()),
                   'frames_over_window': int((lens_arr > WINDOW).sum()), 'enc_length_max': enc_len_max,
                   'prompt_source': 'frame bundle json prompts[%s] (release prompt table), verbatim' % a.condition},
        'precision': {'weights': 'float32 (published checkpoint)',
                      'compute': 'bfloat16 autocast (CUDA), as xvla_model.sample_chunk' if autocast else
                                 'float32 (no CUDA device)',
                      'mode': 'eval, torch.no_grad', 'batch': a.batch, 'fixed_batch_fill_frames': fill_total,
                      'storage': 'float16'},
        'cameras_seen': {'encoder_with_text': [frames.cameras[0]], 'aux_vision_only': list(frames.cameras[1:]),
                         'third_view': 'absent: zero image masked from the vision tower; its 50 aux tokens are exact '
                                       'zeros (max |x| %g) and are not stored' % aux3_absmax,
                         'checkpoint_cameras': side.get('cameras')},
        'preprocessing': {
            'images': 'bundle frames %s (%s) -> xvla_policy.resize_with_pad to 224 (PIL bilinear, zero pad) -> '
                      'xvla_model.views_to_input: [main, wrist, empty third view (zero, masked)], /255, ImageNet '
                      'mean/std' % (list(frames.images.shape[2:]),
                                    'LIBERO corpus frames already flipped as the runner sends them' if a.env == 'libero'
                                    else 'RoboMME release JPEG decoded = the server JPEG q95 round trip; not '
                                         're-encoded'),
            'text': 'xvla_model.tokenize (<s> ... </s>, <pad> to the 50-slot window, never truncated) + batch_text',
            'state': 'not a model input (zero proprioception after encode())',
            'blank_images': bool(a.blank_images)},
        'features_doc': {
            'h_img': 'F x L x 1 x 1024: mean of enc positions 0..49 (main view: spatial-mean token + 7x7 grid) after '
                     'each selected encoder layer',
            'h_txt': 'F x L x 1024: mean over the real prompt tokens, positions 50..50+len-1 (<s> ... </s>)',
            'g_img': 'F x 4 x 1024: grid_means(enc[:, 1:50], 7) at the last layer (TL, TR, BL, BR)',
            'head_enc_pad': 'F x 1024: mean of enc over the attended <pad> slots 50+len..99 (zeros when len >= 50)',
            'head_wrist': 'F x 2 x 1024: aux[:, 0] (wrist spatial mean), mean of aux[:, 1:50] (wrist grid); DaViT + '
                          'image projection only'},
        'action_head_inputs': {
            'vlm_proj': module_digest(tr.vlm_proj), 'aux_visual_proj': module_digest(tr.aux_visual_proj),
            'use_hetero_proj': bool(getattr(tr, 'use_hetero_proj', False)),
            'pos_emb_rows_30_230_sha256': sha_tensor(tr.pos_emb[0, 30:230]),
            'soft_prompt_row_sha256': sha_tensor(tr.soft_prompt_hub.weight[domain]) if tr.len_soft_prompts else None,
            'layout': '[30 action tokens (noised actions, zero proprio, flow time; domain action encoder) | '
                      'vlm_proj(enc[:, :100]) + pos_emb[30:130] | aux_visual_proj(aux) + pos_emb[130:230] | '
                      'vlm_proj(enc[:, 100:]) + pos_emb[230:] | 32 domain soft prompts]; block inputs not stored '
                      '(affine in the stored tokens)'},
        'checks': {'eval_mode': True, 'last_layer_is_enc': True, 'view_mask_ok': bool(mask_ok),
                   'aux_third_view_absmax': aux3_absmax, 'condition_trained': side.get('condition'),
                   'condition_served': a.condition, 'condition_matches_training': side.get('condition') == a.condition},
        'timing': {'load_s': round(load_s, 1), 'extract_s': round(extract_s, 1),
                   'frames_per_s': round(n / max(extract_s, 1e-9), 1),
                   **{k: round(v, 1) for k, v in clock.items()},
                   'peak_gpu_gib': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if autocast else None},
        'code': {'extract_xvla.py': ipc.sha_file(Path(__file__).resolve()), 'ip_common.py': ipc.sha_file(ipc.__file__),
                 'xvla_model.py': ipc.sha_file(xm.__file__), 'xvla_policy.py': ipc.sha_file(xp.__file__),
                 'xvla_repo': str(repo),
                 'xvla_commit': git.read_text().strip() if git.is_file() else os.environ.get('XVLA_COMMIT')},
        'runtime': {'python': sys.version.split()[0], 'torch': torch.__version__, 'cuda': torch.version.cuda,
                    'transformers': transformers.__version__, 'numpy': np.__version__, 'host': socket.gethostname(),
                    'gpu': torch.cuda.get_device_name(0) if autocast else None},
    }
    identity = dict(frames.identity(), n_written=n, family=FAMILY, run_id=run.get('run_id'), alias_of=run.get('alias_of'),
                    checkpoint_run_id=side.get('run_id'), step=side.get('step'), condition_trained=side.get('condition'),
                    subset=side.get('subset'), seed=side.get('seed'), **xp.checkpoint_fingerprint(step_dir))
    rec = writer.finish(identity, extra)
    print(json.dumps({'phase': 'done', 'features': rec['features'], 'nonfinite': rec['nonfinite'],
                      'features_sha256': rec['features_sha256'], 'tokens': extra['tokens']['prompt'],
                      'timing': extra['timing'], 'wall_s': round(time.time() - started, 1)}), flush=True)


if __name__ == '__main__':
    main()
