#!/usr/bin/env python3
"""Hy-Embodied-0.5-VLA features for the information probes.

The features stored here are the action-head input of the model; the I_feat read-out (see probe.py) is computed on them.


What the action head reads (upstream hy_vla af57e750, the code the evaluation server runs): the flow-matching expert
attends, in each of the 32 decoder layers, to the VLM prefix's cached key_states / value_states of every non-pad prefix
token (HyVLAFlowMatching.sample_actions fills the cache once; every denoise_step deep-copies and reads it). This script
runs exactly that prefix pass and nothing after it:
  embed_prefix -> make_att_2d_masks -> positions cumsum(pad) - 1 -> _apply_visual_segment_mask ->
  dual_tower.forward(inputs_embeds=[prefix, None], use_cache=True, fill_kv_cache=True)
No state, noise or action enters: the (zero) state token and the action tokens exist only in the expert's suffix.

Inputs as evaluation builds them (scripts/hyvla/hyvla_policy.py HyAdapter + HyModel.sample, hyvla_model.sample_chunk):
  images  per camera a K-frame stack (K = sidecar history, 6): slot k = bundle frame t - (K-1-k) * S of the same
          episode (S = sidecar spacing, 20 rows), oldest first, current last, zeros before the episode start; the
          bundle keeps every point of its 20-row grid, so each history frame is a bundle frame (a missing one aborts).
          Every 256 x 256 bundle frame -> cvla_hyvla_data.resize_with_pad to 224 (PIL bilinear): the LIBERO and
          RoboCasa runners send 224, the RoboMME server resizes after its JPEG q95 round trip and the bundle's RoboMME
          frames already are that JPEG, so nothing is re-encoded. uint8 / 255 in float32, then bfloat16.
  text    the bundle's prompt of --condition, verbatim + <｜hy_Assistant｜>, right-padded to the sidecar max_text_tokens
          (hyvla_model.patch_language: no stripping, never truncated)
  model   hyvla_model.load_published (bf16, eval), sync-free MoT routing (the evaluation server's --sync-free-routing,
          bit-identical); one fixed batch shape (the last batch is filled with copies of its last frame, dropped)
Prefix layout (C cameras, T = max_text_tokens, length 2 + 58 C + T), checked in every batch against embed_prefix:
  0 BOS, 1 <｜hy_User｜>; camera c from 2 + 58 c: vision_start, 7 rows of (7 patches + 1 split token), vision_end, so
  patch (r, col) sits at 3 + 58 c + 8 r + col; text from 2 + 58 C: prompt tokens, the assistant tag, pads.

Outputs (ip_common.FeatureWriter, float16). L = select_layers(32, --layers) over decoder-layer INPUTS (layer 0: the
token / merger embeddings; layer l > 0: the output of layer l - 1), i.e. the hidden state layer l's K and V come from:
  h_img       F x L x C x 2048  mean over each camera's 49 patch tokens (the current frame: the MEM video encoder
                                fuses the history into them inside the ViT and keeps only the current frame)
  h_txt       F x L x 2048      mean over the prompt tokens (pads and the assistant tag excluded)
  g_img       F x 4 x 2048      ip_common.grid_means of the main camera's 7 x 7 patches (row-major), last selected layer
  head_k_img  F x L x C x 512   layer l's cached K (4 KV heads x 128, after RoPE and the q/k RMSNorm), camera patch mean
  head_v_img  F x L x C x 512   the same for V
  head_k_txt, head_v_txt  F x L x 512  the same over the prompt tokens
--parity N: the first N frames also go through hyvla_model.sample_chunk at batch 1 (the server path, explicit noise);
the prefix K/V and selected layer inputs captured from its fill_kv_cache=True call are compared with this script's
(max |diff| per tensor in the json). A shape or token-layout disagreement aborts; a numeric one is only recorded.

Runtime: the Hy-Embodied python environment, with extract_hy.py, ip_common.py, hyvla_model.py and cvla_hyvla_data.py
in one directory.
"""
import json
import os
import socket
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import ip_common as ipc  # noqa: E402

VERSION = 'extract-hy-v1'
FAMILY = 'hy'
MODEL_FAMILIES = ('hy-vla', 'hy-vla-k1')
HYVLA_REPO = os.environ.get('HYVLA_REPO', '/tmp/context-vla-hyvla-20261004/Hy-Embodied-0.5-VLA')
# checkpoint sidecar camera names (cvla_hyvla_data.ENV_SPEC) -> frame-bundle names (ip_common.CAMERAS); same order
SIDECAR_CAMERAS = {'image': 'agentview', 'wrist_image': 'wrist'}
GRID, ROW, PER_CAMERA, HEAD = 7, 8, 58, 2  # patch grid side; tokens per grid row (7 patches + split);
#                                            tokens per camera (start + 7 x 8 + end); BOS + <｜hy_User｜>
IMAGE_SIZE = 224
CACHE_FRAMES = 1024
FEATURES = ('h_img', 'h_txt', 'g_img', 'head_k_img', 'head_v_img', 'head_k_txt', 'head_v_txt')


def count_stats(values):
    v = np.asarray(values, np.float64)
    if v.size == 0:
        return {}
    return {'min': int(v.min()), 'mean': round(float(v.mean()), 2), 'max': int(v.max())}


def layout(n_cams, text_tokens):
    """Prefix positions of HyVLAFlowMatching.embed_prefix for n_cams images and a text block of text_tokens slots."""
    cams = []
    for c in range(n_cams):
        base = HEAD + PER_CAMERA * c
        cams.append({'vision_start': base, 'vision_end': base + PER_CAMERA - 1,
                     'patches': [base + 1 + ROW * r + col for r in range(GRID) for col in range(GRID)],
                     'splits': [base + 1 + ROW * r + GRID for r in range(GRID)]})
    text_start = HEAD + PER_CAMERA * n_cams
    return {'cameras': cams, 'text_start': text_start, 'length': text_start + text_tokens}


def frame_index(episode, local):
    """(episode, local) -> bundle index; a duplicate aborts."""
    index = {}
    for i, key in enumerate(zip(episode.tolist(), local.tolist())):
        if key in index:
            raise SystemExit('bundle frames %d and %d are both (episode, local) = %s' % (index[key], i, key))
        index[key] = i
    return index


class Stacks:
    """K-frame image stacks per camera, built like the evaluation server's per-episode history buffer
    (hyvla_policy.HyAdapter.history_slots / stacks): slot k = frame t - (K-1-k) * spacing of the same episode, oldest
    first, current last, zeros before the episode start. Resized frames are cached (decision points share history)."""

    def __init__(self, images, episode, local, index, history, spacing, n_cams, blank, resize, cache=CACHE_FRAMES):
        self.images, self.episode, self.local, self.index = images, episode, local, index
        self.history, self.spacing, self.n_cams, self.blank, self.resize = history, spacing, n_cams, blank, resize
        self.cache, self.capacity = OrderedDict(), cache
        self.resized = self.hits = 0

    def frame(self, j):
        """Bundle frame j as C x 224 x 224 x 3 uint8."""
        hit = self.cache.get(j)
        if hit is not None:
            self.cache.move_to_end(j)
            self.hits += 1
            return hit
        raw = np.asarray(self.images[j])
        out = np.stack([np.asarray(self.resize(np.array(raw[c])), dtype=np.uint8) for c in range(self.n_cams)])
        if out.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE, 3):
            raise SystemExit('frame %d resized to %s, expected %d x %d x 3' % (j, out.shape[1:], IMAGE_SIZE, IMAGE_SIZE))
        self.cache[j] = out
        self.resized += 1
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return out

    def slots(self, i):
        """Bundle indices of frame i's K history slots, oldest first; None = before the episode start."""
        ep, t = int(self.episode[i]), int(self.local[i])
        out = []
        for k in range(self.history):
            row = t - (self.history - 1 - k) * self.spacing
            if row < 0:
                out.append(None)
                continue
            j = self.index.get((ep, row))
            if j is None:
                raise SystemExit('frame %d (episode %d, local %d): history frame local %d is not in the bundle'
                                 % (i, ep, t, row))
            out.append(j)
        if out[-1] != i:
            raise SystemExit('frame %d: its current slot resolves to bundle frame %s' % (i, out[-1]))
        return out

    def get(self, i):
        """([C stacks of K x 224 x 224 x 3 uint8], slots)."""
        slots = self.slots(i)
        stacks = [np.zeros((self.history, IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8) for _ in range(self.n_cams)]
        if not self.blank:
            for k, j in enumerate(slots):
                if j is not None:
                    fr = self.frame(j)
                    for c in range(self.n_cams):
                        stacks[c][k] = fr[c]
        return stacks, slots


def checkpoint_problems(run, side, env, cameras):
    problems = []
    family = str(run.get('model_family') or run.get('model') or '').lower()
    if family not in MODEL_FAMILIES:
        problems.append('run.json model family %r is not Hy-VLA' % family)
    mode = run.get('mode') or run.get('env')
    if mode != env:
        problems.append('run.json mode %r, extracting on %s' % (mode, env))
    if side.get('env') != env:
        problems.append('checkpoint trained on %r, extracting on %s' % (side.get('env'), env))
    want = run.get('alias_of') or run.get('run_id')
    if side.get('run_id') != want:
        problems.append('sidecar run_id %r != run.json %r' % (side.get('run_id'), want))
    seen = tuple(SIDECAR_CAMERAS.get(c, c) for c in side.get('cameras') or ())
    if seen != tuple(cameras):
        problems.append('checkpoint cameras %s (= %s), bundle cameras %s' % (side.get('cameras'), seen, list(cameras)))
    if len(side.get('image_keys') or ()) != len(cameras):
        problems.append('image keys %s for %d bundle cameras' % (side.get('image_keys'), len(cameras)))
    if str(side.get('state_input', '')).split(' ')[0] != 'zeros':
        problems.append('state input %r (these runs take none)' % side.get('state_input'))
    if side.get('tiny_vit') or side.get('tiny_random'):
        problems.append('tiny test checkpoint')
    for key in ('history', 'spacing', 'max_text_tokens', 'horizon'):
        if int(side.get(key) or 0) < 1:
            problems.append('sidecar %s = %r' % (key, side.get(key)))
    return problems


TRAIN_MODE = {}


def model_problems(torch, hm, mdt, policy, side):
    cfg = policy.config
    problems = []
    if list(cfg.image_features) != list(side['image_keys']):
        problems.append('config image features %s != sidecar image keys %s' % (list(cfg.image_features),
                                                                               side['image_keys']))
    t = int(side['max_text_tokens'])
    if int(cfg.tokenizer_max_length) != t or int(getattr(policy, 'cvla_max_text_tokens', -1)) != t:
        problems.append('text slots: config %s, patched %s, sidecar %d' % (cfg.tokenizer_max_length,
                                                                           getattr(policy, 'cvla_max_text_tokens', None), t))
    if not cfg.use_video_encoder or not cfg.use_cache:
        problems.append('use_video_encoder %s / use_cache %s' % (cfg.use_video_encoder, cfg.use_cache))
    if tuple(cfg.resize_imgs_with_padding or ()) != (IMAGE_SIZE, IMAGE_SIZE) or int(cfg.empty_cameras or 0):
        problems.append('resize %s / empty cameras %s' % (cfg.resize_imgs_with_padding, cfg.empty_cameras))
    p = next(policy.parameters())
    if p.dtype != torch.bfloat16 or p.device.type != 'cuda':
        problems.append('parameters %s on %s' % (p.dtype, p.device))
    # The vision-tower wrapper of hunyuan_vl_mot overrides train(): eval() sets its own flag and the tower's but does not
    # reach its other children, so after load_published (= the evaluation server) a few modules keep training=True.
    # Keep them exactly as the server has them; record which ones, and whether any of them behaves stochastically.
    TRAIN_MODE['modules'] = [n for n, m in policy.named_modules() if m.training]
    TRAIN_MODE['stochastic'] = [n for n, m in policy.named_modules() if m.training and (
        (isinstance(m, torch.nn.Dropout) and m.p > 0) or isinstance(m, torch.nn.modules.batchnorm._BatchNorm))]
    if mdt.mask_apply is not hm.mask_apply_sync_free:
        problems.append('sync-free routing not installed')
    return problems


def prefix_pass(torch, policy, keys, stacks, prompts, make_att_2d_masks):
    """The prefix half of HyVLAFlowMatching.sample_actions, batched: no expert, no state, no noise."""
    fm = policy.model
    p = next(policy.parameters())
    batch = {}
    for c, key in enumerate(keys):
        arr = np.stack([s[c] for s in stacks])  # B x K x 224 x 224 x 3 uint8
        # HyModel.sample (uint8 -> float32 / 255) + sample_chunk (-> the model dtype); B x K x 3 x 224 x 224
        batch[key] = torch.from_numpy(arr).permute(0, 1, 4, 2, 3).float().div(255.0).to(device=p.device, dtype=p.dtype)
    batch['task'] = list(prompts)
    imgs, img_masks = policy.prepare_images(batch)
    lang, lang_mask, _ = policy.prepare_language(batch)  # hyvla_model.patch_language
    embs, pad, att, mod, rows, full = fm.embed_prefix(imgs, img_masks, lang, lang_mask)
    att2d = make_att_2d_masks(pad, att)
    pos = torch.cumsum(pad, dim=1) - 1
    fm._apply_visual_segment_mask(att2d, rows, full)
    res = fm.dual_tower.forward(attention_mask=att2d, position_ids=pos, past_key_values=None,
                                inputs_embeds=[embs, None], use_cache=bool(policy.config.use_cache),
                                fill_kv_cache=True, modality_masks=[mod, None])
    kv, outs = res[1], res[3]
    del res  # drops the per-layer attention probabilities and the final-norm output (never read by the expert)
    return {'embs': embs, 'pad': pad, 'mod': mod, 'att2d': att2d, 'pos': pos, 'rows': rows, 'full': full,
            'lang': lang, 'lang_mask': lang_mask, 'kv': kv, 'outs': outs}


def layout_problems(torch, pre, lay, n_layers, kv_shape):
    problems = []
    pad, mod = pre['pad'], pre['mod']
    b, s = pad.shape
    if s != lay['length'] or tuple(pre['embs'].shape[:2]) != (b, s):
        return ['prefix length %d (embeddings %s), expected %d' % (s, tuple(pre['embs'].shape), lay['length'])]
    want = torch.zeros(s, dtype=torch.bool, device=mod.device)
    for cam in lay['cameras']:
        want[cam['patches']] = True
    if not torch.equal(mod, want[None].expand(b, s)):
        problems.append('modality mask is not the expected patch layout')
    rows = [(cam['patches'][GRID * r], cam['patches'][GRID * r] + GRID) for cam in lay['cameras'] for r in range(GRID)]
    if [tuple(int(v) for v in x) for x in pre['rows']] != rows:
        problems.append('image row ranges %s ..., expected %s ...' % (list(pre['rows'])[:2], rows[:2]))
    full = [(cam['vision_start'] + 1, cam['vision_end']) for cam in lay['cameras']]
    if [tuple(int(v) for v in x) for x in pre['full']] != full:
        problems.append('image ranges %s, expected %s' % (list(pre['full']), full))
    ts = lay['text_start']
    if not bool(pad[:, :ts].all()):
        problems.append('padding before the text block')
    if not torch.equal(pad[:, ts:], pre['lang_mask']):
        problems.append('text padding differs from the tokenizer mask')
    if len(pre['kv']) != n_layers or len(pre['outs']) != n_layers:
        problems.append('%d cached layers / %d layer outputs, expected %d' % (len(pre['kv']), len(pre['outs']),
                                                                             n_layers))
    else:
        for layer in range(n_layers):
            got = [tuple(pre['kv'][layer][name].shape) for name in ('key_states', 'value_states')]
            if any(g != (b, s) + tuple(kv_shape) for g in got) or tuple(pre['outs'][layer].shape[:2]) != (b, s):
                problems.append('layer %d cache %s / output %s' % (layer, got, tuple(pre['outs'][layer].shape)))
                break
    return problems


def text_problems(torch, pre, tag_id, pad_id):
    """-> (problems, prompt token count per row: the real text tokens minus the assistant tag)."""
    ids, mask = pre['lang'], pre['lang_mask']
    n_valid = mask.sum(1)
    if bool((n_valid < 1).any()):
        return ['empty text block'], None
    problems = []
    j = torch.arange(mask.shape[1], device=mask.device)[None]
    if not torch.equal(mask, j < n_valid[:, None]):
        problems.append('text mask is not a prefix of ones')
    last = ids.gather(1, (n_valid - 1)[:, None])[:, 0]
    if not bool((last == tag_id).all()):
        problems.append('the last real text token is not the assistant tag')
    if not bool((ids[~mask] == pad_id).all()):
        problems.append('text padding is not the pad id')
    return problems, n_valid - 1


def pool(torch, pre, lay, layers, n_prompt):
    """Features of one batch, B x ... float32 numpy (FEATURES); means in float32 on the GPU."""
    embs, outs, kv = pre['embs'], pre['outs'], pre['kv']
    dev = embs.device
    cams = [torch.as_tensor(cam['patches'], device=dev) for cam in lay['cameras']]
    ts = lay['text_start']
    t = pre['lang_mask'].shape[1]
    txt = (torch.arange(t, device=dev)[None] < n_prompt[:, None]).float()[..., None]  # prompt tokens only
    den = txt.sum(1).clamp(min=1.0)

    def img(x):  # B x S x D -> B x C x D
        return torch.stack([x.index_select(1, idx).float().mean(1) for idx in cams], 1)

    def text(x):  # B x S x D -> B x D (= ip_common.masked_mean over the prompt positions)
        return (x[:, ts:].float() * txt).sum(1) / den

    acc = {name: [] for name in FEATURES if name != 'g_img'}
    for layer in layers:
        h = embs if layer == 0 else outs[layer - 1]  # the input of decoder layer `layer`
        k = kv[layer]['key_states'].flatten(2)  # B x S x (4 heads x 128)
        v = kv[layer]['value_states'].flatten(2)
        acc['h_img'].append(img(h))
        acc['h_txt'].append(text(h))
        acc['head_k_img'].append(img(k))
        acc['head_v_img'].append(img(v))
        acc['head_k_txt'].append(text(k))
        acc['head_v_txt'].append(text(v))
    out = {name: torch.stack(vals, 1).cpu().numpy() for name, vals in acc.items()}
    last = embs if layers[-1] == 0 else outs[layers[-1] - 1]
    out['g_img'] = ipc.grid_means(last.index_select(1, cams[0]).float().cpu().numpy(), GRID)
    return out


def parity_check(torch, hm, policy, keys, stacks, prompt, pre, r, layers):
    """One frame through the server path at batch 1 (hyvla_policy.HyModel.sample -> hyvla_model.sample_chunk, explicit
    noise); compares what its fill_kv_cache=True call received and cached with row r of this script's batch."""
    tower = policy.model.dual_tower
    had = 'forward' in tower.__dict__
    original = tower.forward
    cap = {}

    def spy(*args, **kw):
        out = original(*args, **kw)
        if kw.get('fill_kv_cache') and 'kv' not in cap:
            cap['kv'] = [(out[1][layer]['key_states'].detach().clone(), out[1][layer]['value_states'].detach().clone())
                         for layer in sorted(out[1])]
            cap['outs'] = [o.detach().clone() for o in out[3]]
            cap['embs'] = kw['inputs_embeds'][0].detach().clone()
            cap['att'] = kw['attention_mask'].detach().clone()
            cap['pos'] = kw['position_ids'].detach().clone()
            cap['mod'] = kw['modality_masks'][0].detach().clone()
        return out

    tower.forward = spy
    try:
        images = {key: torch.from_numpy(np.ascontiguousarray(stacks[c])).permute(0, 3, 1, 2)[None].float().div(255.0)
                  for c, key in enumerate(keys)}
        noise = np.random.default_rng(0).standard_normal(
            (int(policy.config.n_action_steps), int(policy.config.max_action_dim))).astype(np.float32)
        hm.sample_chunk(policy, images, prompt, noise)
    finally:
        if had:
            tower.forward = original
        else:
            del tower.forward
    if 'kv' not in cap:
        raise SystemExit('parity: sample_chunk made no fill_kv_cache call')
    s = pre['pad'].shape[1]
    problems = []
    if tuple(cap['att'].shape) != (1, s, s) or tuple(cap['embs'].shape) != (1,) + tuple(pre['embs'].shape[1:]):
        problems.append('server prefix %s / mask %s, batch prefix %s' % (tuple(cap['embs'].shape),
                                                                        tuple(cap['att'].shape),
                                                                        tuple(pre['embs'].shape)))
    else:
        for name, server, batch in (('attention mask', cap['att'][0], pre['att2d'][r]),
                                    ('positions', cap['pos'][0], pre['pos'][r]),
                                    ('modality mask', cap['mod'][0], pre['mod'][r])):
            if tuple(server.shape) != tuple(batch.shape) or not torch.equal(server, batch):
                problems.append(name)
    if len(cap['kv']) != len(pre['kv']):
        problems.append('%d vs %d cached layers' % (len(cap['kv']), len(pre['kv'])))
    else:
        for layer, (ck, cv) in enumerate(cap['kv']):
            mine = pre['kv'][layer]
            if (tuple(ck.shape) != (1,) + tuple(mine['key_states'].shape[1:])
                    or tuple(cv.shape) != (1,) + tuple(mine['value_states'].shape[1:])):
                problems.append('layer %d cache %s / %s' % (layer, tuple(ck.shape), tuple(cv.shape)))
                break
    if problems:
        raise SystemExit('parity: the server path and the batch path disagree in shape / layout: %s' % problems)
    valid = pre['pad'][r]
    rec = {'k_max_abs_diff': 0.0, 'v_max_abs_diff': 0.0, 'k_max_abs_diff_valid': 0.0, 'v_max_abs_diff_valid': 0.0,
           'k_abs_max': 0.0, 'v_abs_max': 0.0}
    for layer, (ck, cv) in enumerate(cap['kv']):
        for tag, c, m in (('k', ck[0], pre['kv'][layer]['key_states'][r]),
                          ('v', cv[0], pre['kv'][layer]['value_states'][r])):
            d = (c.float() - m.float()).abs()
            rec[tag + '_max_abs_diff'] = max(rec[tag + '_max_abs_diff'], float(d.max()))
            rec[tag + '_max_abs_diff_valid'] = max(rec[tag + '_max_abs_diff_valid'], float(d[valid].max()))
            rec[tag + '_abs_max'] = max(rec[tag + '_abs_max'], float(m.float().abs().max()))
    rec['h_max_abs_diff'] = {}
    for layer in layers:
        c = cap['embs'] if layer == 0 else cap['outs'][layer - 1]
        m = pre['embs'] if layer == 0 else pre['outs'][layer - 1]
        rec['h_max_abs_diff'][str(layer)] = float((c[0].float() - m[r].float()).abs().max())
    rec['bit_identical'] = bool(rec['k_max_abs_diff'] == 0 and rec['v_max_abs_diff'] == 0
                                and all(v == 0 for v in rec['h_max_abs_diff'].values()))
    rec['cache_dtypes'] = {'key_states': str(cap['kv'][0][0].dtype), 'value_states': str(cap['kv'][0][1].dtype)}
    rec['valid_positions'] = int(valid.sum())
    rec['layout_equal'] = True
    return rec


def checkpoint_fingerprint(step_dir):
    """The evaluation server's identity fields (hyvla_policy.checkpoint_fingerprint)."""
    step_dir = Path(step_dir)
    out = {'checkpoint': str(step_dir)}
    for key, name in (('config_sha256', 'config.json'), ('sidecar_sha256', 'cvla_hyvla.json'),
                      ('statistics_sha256', 'cvla_action_stats.json'),
                      ('transfer_manifest_sha256', 'transfer-manifest.json')):
        p = step_dir / name
        out[key] = ipc.sha_file(p) if p.is_file() else None
    manifest = step_dir / 'transfer-manifest.json'
    if manifest.is_file():
        files = json.loads(manifest.read_text()).get('files', [])
        out['weights_sha256'] = next((f['sha256'] for f in files if f.get('path') == 'model.safetensors'), None)
    return out


def main():
    ap = ipc.common_args(__doc__)
    ap.add_argument('--parity', type=int, default=2, metavar='N',
                    help='compare the first N frames with hyvla_model.sample_chunk at batch 1 (0: off)')
    a = ap.parse_args()
    if a.batch < 1 or a.layers < 1 or a.parity < 0:
        raise SystemExit('--batch and --layers must be >= 1, --parity >= 0')
    started = time.time()
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('torch sees no GPU%s; Hy needs CUDA (flash-attn)' % (' (--require-gpu)' if a.require_gpu else ''))

    frames = ipc.Frames(a.frames, a.env, a.condition, a.blank_images)
    with np.load(frames.prefix + '.npz') as arrays:
        episode = np.asarray(arrays['episode'], np.int64)
        local = np.asarray(arrays['local'], np.int64)
    n_cams = len(frames.cameras)
    shape = tuple(frames.images.shape)
    if len(shape) != 5 or shape[0] != frames.n or shape[1] != n_cams or shape[4] != 3:
        raise SystemExit('bundle images %s, expected %d x %d x H x W x 3' % (shape, frames.n, n_cams))
    if len(episode) != frames.n or len(local) != frames.n:
        raise SystemExit('bundle arrays have %d / %d rows, json %d frames' % (len(episode), len(local), frames.n))
    index = frame_index(episode, local)
    n = min(frames.n, a.max_frames) if a.max_frames else frames.n
    if n < 1:
        raise SystemExit('no frames in %s' % a.frames)

    import hyvla_model as hm
    hm.ensure_hy_importable(HYVLA_REPO)
    hm.enable_sync_free_routing()  # as the evaluation server (sync-free routing)
    import cvla_hyvla_data as cd
    import hy_vla.modeling_dual_tower as mdt
    from hy_vla.modeling_hy_vla import make_att_2d_masks

    step_dir = Path(a.checkpoint)
    run = json.loads(Path(a.run_json).read_text())
    side = json.loads((step_dir / hm.SIDECAR).read_text())
    problems = checkpoint_problems(run, side, a.env, frames.cameras)
    if problems:
        raise SystemExit('checkpoint problems: %s' % problems)
    print(json.dumps({'phase': 'start', 'frames': n, 'env': a.env, 'condition': a.condition,
                      'blank': a.blank_images, 'checkpoint': str(step_dir), 'batch': a.batch,
                      'parity': min(a.parity, n)}), flush=True)
    t = time.time()
    policy, side, _ = hm.load_published(step_dir, device='cuda')  # strict load, bf16, eval (= the server)
    load_s = time.time() - t
    problems = model_problems(torch, hm, mdt, policy, side)
    if problems:
        raise SystemExit('model problems: %s' % problems)

    tower = policy.model.dual_tower
    lm_layers = tower.vlm.language_model.model.layers
    n_layers = len(lm_layers)
    kv_shape = (int(tower.config.vlm_config.num_key_value_heads), int(lm_layers[0].self_attn.head_dim))
    layers = ipc.select_layers(n_layers, a.layers)
    history, spacing = int(side['history']), int(side['spacing'])
    text_slots = int(side['max_text_tokens'])
    keys = list(side['image_keys'])
    lay = layout(n_cams, text_slots)
    tokenizer = policy.language_tokenizer
    _, _, pad_id = hm.tokenize(tokenizer, [''], text_slots)
    tag_id = tokenizer.convert_tokens_to_ids(hm.TAG)
    exec_steps = int(run.get('exec_steps') or 0)

    src = Stacks(frames.images, episode, local, index, history, spacing, n_cams, a.blank_images, cd.resize_with_pad)
    writer = ipc.FeatureWriter(a.out, n)
    n_parity = min(a.parity, n)
    parity, prompt_counts, black, examples = [], [], {}, []
    absmax = {name: 0.0 for name in FEATURES}
    history_used = fill_total = n_batches = 0
    cache_dtypes = None
    clock = {'prepare_s': 0.0, 'prefix_s': 0.0, 'pool_s': 0.0, 'parity_s': 0.0}
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for start, stop in ipc.batches(frames.n, a.batch, a.max_frames):
            t1 = time.time()
            real = stop - start
            fill = a.batch - real
            ids = list(range(start, stop)) + [stop - 1] * fill  # one batch shape: repeat the last frame, drop it below
            built = [src.get(i) for i in ids]
            prompts = [frames.prompts[i] for i in ids]
            t2 = time.time()
            pre = prefix_pass(torch, policy, keys, [b[0] for b in built], prompts, make_att_2d_masks)
            torch.cuda.synchronize()
            t3 = time.time()
            problems = layout_problems(torch, pre, lay, n_layers, kv_shape)
            more, n_prompt = text_problems(torch, pre, tag_id, pad_id)
            if problems or more:
                raise SystemExit('token layout, frames %d-%d: %s' % (start, stop - 1, problems + more))
            if cache_dtypes is None:
                cache_dtypes = {'key_states': str(pre['kv'][0]['key_states'].dtype),
                                'value_states': str(pre['kv'][0]['value_states'].dtype),
                                'hidden': str(pre['embs'].dtype)}
            feats = pool(torch, pre, lay, layers, n_prompt)
            for name in FEATURES:
                value = feats[name][:real]
                writer.add(name, start, value)
                absmax[name] = max(absmax[name], float(np.abs(value).max()))
            t4 = time.time()
            for i in range(start, min(stop, n_parity)):
                rec = parity_check(torch, hm, policy, keys, built[i - start][0], frames.prompts[i], pre, i - start,
                                   layers)
                rec['frame'] = i
                parity.append(rec)
                print(json.dumps({'phase': 'parity', **rec}), flush=True)
            t5 = time.time()
            prompt_counts += [int(x) for x in n_prompt[:real].tolist()]
            for i in range(start, stop):
                slots = built[i - start][1]
                nb = sum(1 for j in slots if j is None)
                black[str(nb)] = black.get(str(nb), 0) + 1
                history_used += sum(1 for j in slots[:-1] if j is not None)
                if len(examples) < 3:
                    examples.append({'frame': i, 'episode': int(episode[i]), 'local': int(local[i]),
                                     'slot_locals': [None if j is None else int(local[j]) for j in slots]})
            del pre, feats, built
            fill_total += fill
            n_batches += 1
            clock['prepare_s'] += t2 - t1
            clock['prefix_s'] += t3 - t2
            clock['pool_s'] += t4 - t3
            clock['parity_s'] += t5 - t4
            if n_batches % 25 == 0:
                print(json.dumps({'phase': 'extract', 'frames_done': stop, 'of': n,
                                  'elapsed_s': round(time.time() - started, 1)}), flush=True)

    cfg = policy.config
    extract_s = sum(clock.values())
    on_cadence = int((local[:n] % exec_steps == 0).sum()) if exec_steps else None
    hy_git = Path(HYVLA_REPO) / 'GIT_COMMIT'
    extra = {
        'family': FAMILY, 'extractor': VERSION,
        'layers': {'selected': layers, 'of': n_layers, 'index_base': 0,
                   'kind': 'decoder-layer inputs: layer 0 = the prefix embeddings (text tokens, ViT merger outputs), '
                           'layer l > 0 = the output of layer l - 1; the hidden state layer l computes its K / V from',
                   'kv': '%d KV heads x %d, flattened head-major to %d' % (kv_shape + (kv_shape[0] * kv_shape[1],))},
        'token_layout': {
            'length': lay['length'], 'text_start': lay['text_start'], 'max_text_tokens': text_slots,
            'cameras': {cam: {'hy_key': key, 'vision_start': c['vision_start'], 'vision_end': c['vision_end'],
                              'patch_positions': c['patches'], 'split_positions': c['splits']}
                        for cam, key, c in zip(frames.cameras, keys, lay['cameras'])},
            'text_positions': 'prompt: text_start + j for j < n_prompt; assistant tag at text_start + n_prompt '
                              '(excluded from *_txt); pads after it (excluded)',
            'g_img_camera': frames.cameras[0], 'grid': 'row-major 7 x 7, patch (r, col) at 3 + 58 c + 8 r + col',
            'visual_segment_isolation': bool(getattr(cfg, 'visual_segment_isolation', False)),
            'checked_batches': n_batches,
            'checks': 'every batch: prefix length, modality mask = patch positions, embed_prefix row / image ranges, '
                      'no padding before the text block, text mask = tokenizer mask, last real text token = '
                      'assistant tag, padding = pad id, cache and layer-output shapes'},
        'tokens': {'unit': 'Hy tokens of the prompt, assistant tag excluded', 'prompt': count_stats(prompt_counts),
                   'assistant_tag_id': int(tag_id), 'pad_id': int(pad_id), 'assistant_tag_in_txt_features': False,
                   'prompt_source': 'frame bundle json prompts[%s] (release prompt table), verbatim' % a.condition},
        'history': {'K': history, 'spacing_rows': spacing,
                    'slot_rule': 'slot k = local t - (K-1-k) * spacing of the same episode; oldest first, current '
                                 'last; zeros before the episode start (hyvla_policy.HyAdapter.history_slots)',
                    'black_slots_per_frame': black, 'black_slots_total': int(sum(int(k) * v for k, v in black.items())),
                    'history_frames_used': history_used, 'missing_history_frames': 0, 'example_slots': examples,
                    'bundle_stride': frames.meta.get('stride'), 'exec_steps_eval': exec_steps or None,
                    'frames_on_eval_query_cadence': on_cadence,
                    'resized_frames': src.resized, 'resize_cache_hits': src.hits},
        'parity': parity,
        'precision': {'weights': 'bfloat16 (hyvla_model.load_published)', 'images': 'uint8 / 255 in float32, then '
                      'bfloat16', 'attention': 'eager, float32 softmax (config %s)' % cfg.attention_implementation,
                      'cache_dtypes': cache_dtypes, 'pooling': 'float32 means on the GPU', 'storage': 'float16',
                      'mode': 'eval, torch.no_grad', 'batch': a.batch, 'fixed_batch_fill_frames': fill_total,
                      'sync_free_routing': True},
        'preprocessing': {
            'images': 'bundle frames %s -> cvla_hyvla_data.resize_with_pad to 224 (PIL bilinear) -> K-frame stack per '
                      'camera (history above) -> uint8 / 255 -> bfloat16 -> prepare_images (resize no-op at 224, '
                      'x * 2 - 1) -> MEM video ViT, current-frame tokens only (%s)'
                      % (list(shape[2:]), {'libero': 'LIBERO corpus frames already flipped as the runner sends them',
                                          'robomme': 'RoboMME release JPEG decoded = the server JPEG q95 round trip; '
                                                     'not re-encoded',
                                          'robocasa': 'RoboCasa lossless re-render = the evaluation renderer'}[a.env]),
            'text': 'prompt verbatim + assistant tag, right-padded to %d slots (hyvla_model.patch_language)'
                    % text_slots,
            'state': 'none: the prefix has no state token and the expert suffix is never run',
            'blank_images': bool(a.blank_images)},
        'features_doc': {
            'h_img': 'F x L x C x 2048: layer-input hidden states, mean over each camera\'s 49 patch tokens',
            'h_txt': 'F x L x 2048: the same over the prompt tokens (pads and assistant tag excluded)',
            'g_img': 'F x 4 x 2048: grid_means(main camera 7 x 7 patches, row-major) at the last selected layer input '
                     '(TL, TR, BL, BR; middle row / column to the top / left)',
            'head_k_img': 'F x L x C x 512: layer l cached K (after RoPE and q/k RMSNorm), camera patch mean',
            'head_v_img': 'F x L x C x 512: layer l cached V, camera patch mean',
            'head_k_txt': 'F x L x 512: layer l cached K, prompt-token mean',
            'head_v_txt': 'F x L x 512: layer l cached V, prompt-token mean'},
        'feature_abs_max': {k: round(v, 3) for k, v in absmax.items()},
        'checks': {'eval_mode': 'as load_published (= the server); modules still in training mode: %d, stochastic among them: %s' % (len(TRAIN_MODE.get('modules', [])), TRAIN_MODE.get('stochastic')), 'train_mode_modules': TRAIN_MODE.get('modules', [])[:40], 'condition_trained': side.get('condition'), 'condition_served': a.condition,
                   'condition_matches_training': side.get('condition') == a.condition,
                   'parity_frames': len(parity),
                   'parity_bit_identical': all(p['bit_identical'] for p in parity) if parity else None},
        'timing': {'load_s': round(load_s, 1), 'extract_s': round(extract_s, 1),
                   'frames_per_s': round(n / max(extract_s, 1e-9), 1), **{k: round(v, 1) for k, v in clock.items()},
                   'peak_gpu_gib': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)},
        'code': {'extract_hy.py': ipc.sha_file(Path(__file__).resolve()), 'ip_common.py': ipc.sha_file(ipc.__file__),
                 'hyvla_model.py': ipc.sha_file(hm.__file__), 'cvla_hyvla_data.py': ipc.sha_file(cd.__file__),
                 'hyvla_repo': HYVLA_REPO,
                 'hyvla_commit': hy_git.read_text().strip() if hy_git.is_file() else os.environ.get('HYVLA_COMMIT')},
        'runtime': {'python': sys.version.split()[0], 'torch': torch.__version__, 'cuda': torch.version.cuda,
                    'transformers': getattr(sys.modules.get('transformers'), '__version__', None),
                    'flash_attn': getattr(sys.modules.get('flash_attn'), '__version__', None),
                    'numpy': np.__version__, 'host': socket.gethostname(), 'gpu': torch.cuda.get_device_name(0)},
    }
    identity = dict(frames.identity(), n_written=n, family=FAMILY, model_family=run.get('model_family'),
                    run_id=run.get('run_id'), alias_of=run.get('alias_of'), checkpoint_run_id=side.get('run_id'),
                    step=side.get('step'), condition_trained=side.get('condition'), subset=side.get('subset'),
                    seed=side.get('seed'), **checkpoint_fingerprint(step_dir))
    rec = writer.finish(identity, extra)
    bad = {k: v for k, v in rec['nonfinite'].items() if v}
    if bad:
        print(json.dumps({'warning': 'non-finite float16 features', 'nonfinite': bad}), flush=True)
    print(json.dumps({'phase': 'done', 'features': rec['features'], 'nonfinite': rec['nonfinite'],
                      'features_sha256': rec['features_sha256'], 'tokens': extra['tokens']['prompt'],
                      'parity_bit_identical': extra['checks']['parity_bit_identical'],
                      'timing': extra['timing'], 'wall_s': round(time.time() - started, 1)}), flush=True)


if __name__ == '__main__':
    main()
