"""Hy-Embodied-0.5-VLA construction for Context-for-VLA: pinned upstream code
(Tencent-Hunyuan/Hy-Embodied-0.5-VLA af57e750, unmodified) plus these runtime patches, all recorded in the checkpoint
sidecar cvla_hyvla.json:

  * text verbatim: upstream prepare_language strips the prompt, maps '_' and newlines to spaces and truncates to
    tokenizer_max_length (64 in the UMI config; the shipped tokenizer.json also pads/truncates to 64). Here the prompt +
    '<｜hy_Assistant｜>' is tokenized as is (add_special_tokens False, as upstream) and right-padded with the pad id to
    max_text_tokens; a longer prompt raises (never truncated). Release strings: max 113 Hy tokens (RoboMME N),
    82 (LIBERO L5/L5N), 153 (RoboCasa I+PM); exact decode round trip.
  * action dimension: upstream hard-codes the loss/serving dimension 20 (dual-arm EEF) in a class attribute; here the
    instance gets the env's native dimension (LIBERO 7, RoboMME 8, RoboCasa 12), actions padded to 32 as upstream.
  * memory encoder on (use_video_encoder; K = history length, also for the K=1 ablation, so only K differs);
    chunk H; camera keys of the env; resize 224 (a no-op: frames arrive at 224).
  * the expert's unused lm_head is dropped (upstream train.py does the same) and the tokenizer files are copied
    byte-identical from the UMI checkpoint into every published checkpoint.
State input is a zero vector (no proprioception, as pi0.5).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import types
from pathlib import Path

TAG = '<｜hy_Assistant｜>'
SIDECAR = 'cvla_hyvla.json'
STATS_NAME = 'cvla_action_stats.json'
WEIGHTS_FILE = 'model.safetensors'
TOKENIZER_FILES = ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'chat_template.jinja',
                   'preprocessor_config.json')
EVAL_FILES = ('config.json', WEIGHTS_FILE, SIDECAR, STATS_NAME) + TOKENIZER_FILES
VERSION = 'hyvla-model-v1'


def ensure_hy_importable(repo=None):
    repo = repo or os.environ.get('HYVLA_REPO')
    if repo and repo not in sys.path:
        sys.path.insert(0, repo)
    import hy_vla  # noqa: F401
    return Path(sys.modules['hy_vla'].__file__).resolve().parent.parent


def install_cpu_flash_shim():
    """CPU tests only: flash_attn_func / flash_attn_varlen_func -> SDPA in the two modules that import them."""
    import torch
    import torch.nn.functional as F

    def fa(q, k, v, softmax_scale=None, causal=False, **_):
        out = F.scaled_dot_product_attention(q.transpose(1, 2).float(), k.transpose(1, 2).float(),
                                             v.transpose(1, 2).float(), scale=softmax_scale, is_causal=causal)
        return out.transpose(1, 2).to(q.dtype)

    def fa_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale=None, causal=False, **_):
        outs = []
        for i in range(len(cu_seqlens_q) - 1):
            a, b = int(cu_seqlens_q[i]), int(cu_seqlens_q[i + 1])
            outs.append(fa(q[None, a:b], k[None, a:b], v[None, a:b], softmax_scale, causal)[0])
        return torch.cat(outs, 0)

    import hy_vla.hunyuan_vl_mot.modeling_hunyuan_vl_mot as m
    import hy_vla.space_time_attention as st
    m.flash_attn_func, m.flash_attn_varlen_func = fa, fa_varlen
    st.flash_attn_func, st.flash_attn_varlen_func = fa, fa_varlen


def hy_keys(env):
    import cvla_hyvla_data as cd
    return cd.hy_keys(env)


def make_config(base_dir, env, horizon, history, max_text_tokens, recipe=None, tiny=False):
    """HyVLAConfig of the UMI checkpoint with the Context-for-VLA settings (tiny: CPU-test geometry, random weights)."""
    from hy_vla.configuration_hy_vla import FeatureType, HyVLAConfig, PolicyFeature
    cfg = HyVLAConfig.from_pretrained(str(base_dir))
    if cfg.freeze_vision_encoder or cfg.train_expert_only:
        raise ValueError('UMI config freezes parts of the model; Context-for-VLA trains all parameters as upstream SFT')
    cfg.chunk_size = cfg.n_action_steps = int(horizon)
    cfg.tokenizer_max_length = int(max_text_tokens)
    cfg.use_video_encoder = True
    cfg.image_features = {k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)) for k in hy_keys(env)}
    cfg.empty_cameras = 0
    cfg.resize_imgs_with_padding = (224, 224)
    if recipe:
        cfg.optimizer_lr = float(recipe['learning_rate'])
        cfg.scheduler_warmup_steps = int(recipe['warmup_steps'])
        cfg.scheduler_decay_steps = int(recipe['decay_steps'])
        cfg.scheduler_decay_lr = float(recipe['decay_lr'])
    if tiny:
        tc = dict(cfg.vlm_config_dict['text_config'])
        tc.update(num_hidden_layers=2, intermediate_size=256)
        cfg.vlm_config_dict = dict(cfg.vlm_config_dict, text_config=tc)
        cfg.proj_width = 128
        tiny_vit()
    cfg.pretrained_path = str(base_dir)
    return cfg


def tiny_vit(layers=4):
    """CPU tests only: the vendor HYViT2 with `layers` blocks (one SpaceTime block at stride 4) instead of 27."""
    import hy_vla.hunyuan_vl_mot.modeling_hunyuan_vl_mot as m
    if getattr(m, '_cvla_tiny_vit', False):
        return
    original = m._create_hyvit2

    def create(select_layer=-1, **kw):
        return original(select_layer=layers, **kw)
    m._create_hyvit2 = create
    m._cvla_tiny_vit = True


def set_action_dim(policy, dim):
    from hy_vla.configuration_hy_vla import FeatureType, PolicyFeature
    policy.config.action_feature = PolicyFeature(type=FeatureType.ACTION, shape=(int(dim),))
    policy.model.config.action_feature = policy.config.action_feature


def tokenize(tokenizer, texts, max_tokens):
    """[prompt + TAG] -> (ids, mask, type ids) lists, right-padded with the pad id; raises if any prompt is longer."""
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.convert_tokens_to_ids('<｜hy_▁pad▁｜>')
    ids, masks = [], []
    for t in texts:
        seq = tokenizer(t + TAG, add_special_tokens=False, padding=False, truncation=False)['input_ids']
        if len(seq) > max_tokens:
            raise ValueError('prompt is %d Hy tokens > max %d (never truncated): %r' % (len(seq), max_tokens, t[:120]))
        ids.append(seq + [pad] * (max_tokens - len(seq)))
        masks.append([1] * len(seq) + [0] * (max_tokens - len(seq)))
    return ids, masks, pad


def patch_language(policy, max_tokens):
    import torch
    tokenizer = policy.language_tokenizer

    def prepare_language(self, batch):
        device = next(v.device for k, v in batch.items() if k.startswith('observation.images'))
        ids, masks, _ = tokenize(tokenizer, list(batch['task']), int(max_tokens))
        ids = torch.tensor(ids, dtype=torch.long, device=device)
        mask = torch.tensor(masks, dtype=torch.bool, device=device)
        return ids, mask, torch.zeros_like(ids)

    policy.prepare_language = types.MethodType(prepare_language, policy)
    policy.cvla_max_text_tokens = int(max_tokens)


# ----------------------------------------------------------------------------- training speed (numerics unchanged)


def enable_vit_checkpointing(policy):
    """Activation checkpointing of every ViT block (vendor blocks and SpaceTime blocks) while gradients are enabled.
    The K-frame ViT activations dominate training memory (RoboMME micro-batch 16 peaked at 73 GB without it and the
    allocator thrashed). The vision tower always runs in eval mode (no dropout/drop-path), so the recomputed forward
    is the same computation; inference (no grad) is untouched."""
    import torch
    from torch.utils.checkpoint import checkpoint
    blocks = policy.model.dual_tower.vlm.model.visual.vision_tower.blocks
    for blk in blocks:
        if getattr(blk, '_cvla_checkpointed', False):
            continue
        orig = blk.forward

        def forward(*args, _orig=orig, **kwargs):
            if torch.is_grad_enabled():
                return checkpoint(_orig, *args, use_reentrant=False, **kwargs)
            return _orig(*args, **kwargs)
        blk.forward = forward
        blk._cvla_checkpointed = True
    return len(blocks)


_ROUTES = []


def _routes(mask):
    """(text rows, vision rows) of a (B, S) modality mask, computed once per mask tensor (the dual tower passes the
    same mask object to all layers); a strong reference is kept so an id can never be reused."""
    for m, r in _ROUTES:
        if m is mask:
            return r
    import torch
    flat = mask.reshape(-1).bool()
    pos = torch.arange(flat.numel(), device=flat.device)
    r = (pos[~flat], pos[flat])
    _ROUTES.insert(0, (mask, r))
    del _ROUTES[8:]
    return r


def mask_apply_sync_free(hidden_states, mask, text_funcs, vision_funcs, out_dims=None):
    """Drop-in for hy_vla.modeling_dual_tower.mask_apply with the same outputs: same zero-initialised outputs, the
    text rows then the vision rows through the same functions in the same order, gathered with index_select and
    written with index_copy instead of boolean indexing (which synchronises the GPU 2 + 2 per output times per
    call: ~1.5k host syncs per forward)."""
    import torch
    B, S, D = hidden_states.size()
    flat = hidden_states.reshape(B * S, D)
    t_idx, v_idx = _routes(mask)
    dims = [D] * len(text_funcs) if out_dims is None else list(out_dims)
    out = [torch.zeros(B * S, od, device=flat.device, dtype=flat.dtype) for od in dims]
    if t_idx.numel():
        hs_t = flat.index_select(0, t_idx)
        for i, fn in enumerate(text_funcs):
            out[i] = out[i].index_copy(0, t_idx, fn(hs_t).to(flat.dtype))
    if v_idx.numel():
        hs_v = flat.index_select(0, v_idx)
        for i, fn in enumerate(vision_funcs):
            out[i] = out[i].index_copy(0, v_idx, fn(hs_v).to(flat.dtype))
    return [o.view(B, S, -1) for o in out]


def enable_sync_free_routing():
    import hy_vla.modeling_dual_tower as mdt
    if getattr(mdt, '_cvla_original_mask_apply', None) is None:
        mdt._cvla_original_mask_apply = mdt.mask_apply
    mdt.mask_apply = mask_apply_sync_free


def disable_sync_free_routing():
    import hy_vla.modeling_dual_tower as mdt
    if getattr(mdt, '_cvla_original_mask_apply', None) is not None:
        mdt.mask_apply = mdt._cvla_original_mask_apply


def apply_speed_options(policy, recipe):
    """Recipe switches (default off): vit_checkpointing, sync_free_routing. Returns what was applied."""
    done = {}
    if recipe.get('vit_checkpointing'):
        done['vit_checkpointing_blocks'] = enable_vit_checkpointing(policy)
    if recipe.get('sync_free_routing'):
        enable_sync_free_routing()
        done['sync_free_routing'] = True
    return done


def strict_load(policy, weights_file, allow_missing=()):
    import safetensors.torch as st
    missing, unexpected = st.load_model(policy, str(weights_file), strict=False)
    missing = [k for k in missing if k not in allow_missing]
    if missing or unexpected:
        raise RuntimeError('weights do not match the model: missing %s, unexpected %s' % (missing[:10], unexpected[:10]))
    return {'missing': missing, 'unexpected': list(unexpected)}


def build_policy(base_dir, env, horizon, history, max_text_tokens, action_dim, recipe=None, tiny=False, weights=None):
    """Training model: UMI weights (or `weights`, a published checkpoint file) into the Context-for-VLA geometry."""
    ensure_hy_importable()
    from hy_vla.modeling_hy_vla import HyVLA
    cfg = make_config(base_dir, env, horizon, history, max_text_tokens, recipe=recipe, tiny=tiny)
    policy = HyVLA(cfg)
    del policy.model.dual_tower.expert.lm_head
    report = {'tiny_random': True} if tiny and weights is None else strict_load(policy, weights or Path(base_dir) / WEIGHTS_FILE)
    set_action_dim(policy, action_dim)
    patch_language(policy, max_text_tokens)
    policy.enable_video_encoder_if_needed()
    return policy, report


def sidecar_record(run, env, horizon, history, spacing, max_text_tokens, action_dim, stats_sha256, step=None, extra=None):
    import cvla_hyvla_data as cd
    rec = {'version': VERSION, 'data_version': cd.VERSION, 'env': env, 'run_id': run.get('run_id'),
           'condition': run.get('condition'), 'subset': run.get('subset'), 'seed': run.get('seed'), 'step': step,
           'model_family': run.get('model_family'), 'action_dim': int(action_dim), 'horizon': int(horizon),
           'history': int(history), 'spacing': int(spacing), 'max_text_tokens': int(max_text_tokens),
           'image_keys': list(cd.hy_keys(env)), 'cameras': list(cd.ENV_SPEC[env]['cameras']),
           'state_input': 'zeros (no proprioception, as pi0.5)', 'delta_dims': cd.ENV_SPEC[env]['delta'],
           'action_stats_file': STATS_NAME, 'action_stats_sha256': stats_sha256, 'assistant_tag': TAG,
           'text': 'verbatim + assistant tag, right-padded, never truncated', 'image_size': cd.IMAGE_SIZE,
           'upstream_commit': os.environ.get('HYVLA_COMMIT')}
    rec.update(extra or {})
    return rec


def weights_for_save(policy):
    """state_dict as contiguous CPU tensors with tied duplicates removed exactly as safetensors.save_model removes them
    (per group of identical views keep the sorted-first name -- lm_head.weight for the tied LLM embedding, the UMI key
    set -- and record {removed: kept} as metadata). Needed under DeepSpeed: ZeRO flattens all parameters into one buffer,
    so the tied tensors are views that cover no storage completely and save_model refuses to save them."""
    model = policy.module if hasattr(policy, 'module') else policy
    sd = model.state_dict()
    groups = {}
    for name, t in sd.items():
        groups.setdefault((str(t.device), t.data_ptr(), str(t.dtype), tuple(t.shape), tuple(t.stride())), []).append(name)
    tensors, meta = {}, {}
    for names in groups.values():
        names = sorted(names)
        t = sd[names[0]].detach()
        tensors[names[0]] = t.to('cpu').contiguous() if t.device.type != 'cpu' else t.contiguous().clone()
        for n in names[1:]:
            meta[n] = names[0]
    return tensors, meta


def save_checkpoint(policy, out_dir, base_dir, sidecar, stats):  # noqa: D401
    """Eval checkpoint: config.json + tokenizer (as upstream HyVLA.save_pretrained) + model.safetensors
    (weights_for_save; same keys/metadata as upstream's safetensors.save_model) + UMI tokenizer files byte-identical
    + action statistics + sidecar (written last)."""
    import safetensors.torch as st
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = policy.module if hasattr(policy, 'module') else policy
    if not getattr(model.config, 'vlm_config_dict', None):  # upstream save_pretrained's backfill
        try:
            model.config.vlm_config_dict = model.model.dual_tower.vlm.config.to_dict()
        except AttributeError:
            pass
    model.config._save_pretrained(out_dir)
    model.language_tokenizer.save_pretrained(str(out_dir))
    tensors, meta = weights_for_save(model)
    st.save_file(tensors, str(out_dir / WEIGHTS_FILE), metadata=meta or None)
    del tensors
    for name in TOKENIZER_FILES:
        src = Path(base_dir) / name
        if src.is_file():
            shutil.copyfile(src, out_dir / name)
    (out_dir / STATS_NAME).write_text(json.dumps(stats, indent=1) + '\n')
    (out_dir / SIDECAR).write_text(json.dumps(sidecar, indent=1) + '\n')


def load_published(step_dir, device='cuda', dtype='bfloat16', cpu_shim=False):  # bf16 only: upstream casts inside
    """A published checkpoint for serving: config + sidecar + strict weights; returns (policy, sidecar, stats)."""
    ensure_hy_importable()
    import torch
    from hy_vla.configuration_hy_vla import HyVLAConfig
    from hy_vla.modeling_hy_vla import HyVLA
    if cpu_shim:
        install_cpu_flash_shim()
    step_dir = Path(step_dir)
    side = json.loads((step_dir / SIDECAR).read_text())
    stats = json.loads((step_dir / STATS_NAME).read_text())
    cfg = HyVLAConfig.from_pretrained(str(step_dir))
    cfg.pretrained_path = str(step_dir)
    if side.get('tiny_vit'):
        tiny_vit()
    if not cfg.use_video_encoder or int(cfg.n_action_steps) != int(side['horizon']):
        raise RuntimeError('config/sidecar mismatch: video %s, H %s vs %s' % (cfg.use_video_encoder, cfg.n_action_steps,
                                                                            side['horizon']))
    policy = HyVLA(cfg)
    del policy.model.dual_tower.expert.lm_head
    strict_load(policy, step_dir / WEIGHTS_FILE)
    set_action_dim(policy, side['action_dim'])
    patch_language(policy, side['max_text_tokens'])
    policy.enable_video_encoder_if_needed()
    policy = policy.to(getattr(torch, dtype)).to(device).eval()
    return policy, side, stats


class NoNoise:
    """Within the block, HyVLAFlowMatching.sample_noise raises: every inference must pass its paired noise."""

    def __init__(self, policy):
        self.inner = policy.model

    def __enter__(self):
        def refuse(*_, **__):
            raise RuntimeError('Hy sampled its own noise; the paired noise must be passed explicitly')
        self.orig = self.inner.sample_noise
        self.inner.sample_noise = refuse
        return self

    def __exit__(self, *exc):
        self.inner.sample_noise = self.orig
        return False


def batch_to(batch, device, dtype):
    """Upstream train.py: every tensor of the batch (images, action, state) in the model dtype (bf16; upstream code
    hard-codes bf16 casts inside the model, so the model always runs in bf16)."""
    import torch
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device=device, dtype=dtype) if isinstance(v, torch.Tensor) and v.is_floating_point() else v
    return out


def sample_chunk(policy, images, prompt, noise, state_dim=32):
    """images: {hy_key: float tensor (1, K, 3, 224, 224) in [0, 1] on the model device}; noise: (H, 32) numpy.
    Returns the normalized (H, D) chunk (float32 numpy). Deterministic given the noise (Euler, eval mode)."""
    import numpy as np
    import torch
    param = next(policy.parameters())
    device, dtype = param.device, param.dtype
    batch = {k: v.to(device=device, dtype=dtype) for k, v in images.items()}
    batch['observation.state'] = torch.zeros((1, state_dim), device=device, dtype=dtype)
    batch['task'] = [prompt]
    with torch.no_grad(), NoNoise(policy):
        imgs, img_masks = policy.prepare_images(batch)
        state = policy.prepare_state(batch)
        lang, lang_mask, _ = policy.prepare_language(batch)
        n = torch.as_tensor(np.asarray(noise, np.float32)[None], device=device, dtype=torch.float32)
        out = policy.model.sample_actions(imgs, img_masks, lang, lang_mask, state, noise=n)
    d = int(policy.config.action_feature.shape[0])
    return out[0, :, :d].float().cpu().numpy()
