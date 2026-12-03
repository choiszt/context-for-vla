"""X-VLA construction for Context-for-VLA: the pinned upstream code
(2toINF/X-VLA 6bc2513f, models/: XVLA = Florence-2-large encoder + SoftPromptedTransformer, unmodified) and the
X-VLA-Pt weights (2toINF/X-VLA-Pt c1c4a64a, fp32; tensor-identical to lerobot/xvla-base cdb7964e), driven by a thin
wrapper (Wrapper below) that reuses every upstream module and changes only what these settings require (all recorded
in the checkpoint sidecar cvla_xvla.json):

  * text verbatim: X-VLA's BartTokenizerFast exactly as XVLAProcessor.encode_language calls it (<s> ... </s>, no
    cleaning), but never truncated: prompts longer than max_text_tokens (256, every env and condition) raise.
  * text window and padding: X-VLA-Pt was pretrained on 30 action + 50 image + 50 text + 2 x 50 aux-view tokens (text
    right-padded with <pad> to 50 and attended, no padding mask anywhere); only rows 0..229 of transformer.pos_emb are
    trained (the rest keep their init, as measured). Here the first 50 text slots are exactly that window
    (padded and attended as upstream), and only the text beyond it is new: it is appended after the pretrained layout,
    [actions | image | text[:50] | aux views | text[50:n]] (positions 230..), in both the Florence encoder input and the
    action transformer, and padding beyond the window is masked (attention mask in the encoder, key mask in the action
    transformer), so a prompt's representation never depends on the cap or on other prompts of the batch. A prompt of
    at most 50 tokens runs the upstream computation exactly (no overflow, no mask; tested).
  * domain: one fresh domain id per environment (soft prompt + domain-aware action encoder/decoder rows X-VLA-Pt never
    trained: rows 0-9 and 18-29 are at their init, 10-17 are its pretraining domains), fixed per embodiment, as the
    official adaptation introduces a new prompt per new hardware setup.
  * actions: the environment's native action space (LIBERO 7, RoboMME 8, RoboCasa 12) in per-position z-score units,
    zero-padded to X-VLA's 20 action channels; flow-matching noise only on the real channels (padded channels of x_t
    are 0 in training and inference); loss = upstream 'auto' action space (MSE on the real channels x 100).
  * proprioception: the checkpoint's 20 proprio channels kept (no shape change) and fed zeros.
  * chunk: X-VLA's native 30 actions (1.5 s at 20 Hz); the first 10 rows are pi0.5's targets.
  * inference: upstream Euler loop (generate_actions: x_t = t x1 + (1-t) a, 10 steps) with the paired initial noise x1
    passed in (no random draw inside); bf16 autocast as in training (fp32 weights).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

VERSION = 'xvla-model-v1'
SIDECAR = 'cvla_xvla.json'
STATS_NAME = 'cvla_action_stats.json'
WEIGHTS_FILE = 'model.safetensors'
TOKENIZER_FILES = ('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'preprocessor_config.json')
EVAL_FILES = ('config.json', WEIGHTS_FILE, SIDECAR, STATS_NAME) + TOKENIZER_FILES
WINDOW = 50                    # XVLAProcessor.language_max_length: X-VLA-Pt's pretraining text window
IMAGE_TOKENS = 50              # Florence-2 DaViT at 224: 1 spatial-avg + 7x7 temporal-avg tokens per view
NUM_VIEWS = 3                  # XVLAProcessor.num_views (missing views zero, masked)
MODEL_ACTION_DIM = 20          # X-VLA action/proprio channels (dim_action of every domain)
NUM_ACTIONS = 30               # X-VLA-Pt num_actions
MAX_TEXT_TOKENS = 256          # one cap for every env and condition (longest release prompt: 182 tokens)
LOSS_SCALE = 100.0             # upstream AutoActionSpace.JOINTS_SCALE
DOMAIN_IDS = {'libero': 20, 'robomme': 21, 'robocasa': 22}  # untrained rows of X-VLA-Pt (0-9 and 18-29 are)
TIED_ALIAS = 'vlm.language_model.model.encoder.embed_tokens.weight'   # tied to ...model.shared.weight (not saved)
UNTRAINED_DOMAINS = tuple(range(0, 10)) + tuple(range(18, 30))
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def ensure_xvla_importable(repo=None):
    repo = repo or os.environ.get('XVLA_REPO')
    if repo and repo not in sys.path:
        sys.path.insert(0, repo)
    import models.modeling_xvla  # noqa: F401
    return Path(sys.modules['models.modeling_xvla'].__file__).resolve().parent.parent


def load_tokenizer(base_dir):
    from transformers import BartTokenizerFast
    return BartTokenizerFast.from_pretrained(str(base_dir))


def tokenize(tokenizer, texts, max_tokens=MAX_TEXT_TOKENS):
    """XVLAProcessor.encode_language without truncation: ([<s> ids </s>] right-padded with <pad> to max_tokens, true
    lengths incl. <s>/</s>); raises if any prompt is longer than max_tokens."""
    ids, lengths = [], []
    pad = tokenizer.pad_token_id
    for t in texts:
        seq = tokenizer(t)['input_ids']
        if len(seq) > max_tokens:
            raise ValueError('prompt is %d X-VLA tokens > max %d (never truncated): %r' % (len(seq), max_tokens, t[:120]))
        ids.append(seq + [pad] * (max_tokens - len(seq)))
        lengths.append(len(seq))
    return ids, lengths


def text_tokens(tokenizer, text):
    return len(tokenizer(text)['input_ids'])


def batch_text(input_ids, lengths):
    """(B, cap) ids + lengths -> ids cut to max(50, longest prompt of the batch): the 50-slot window (as upstream)
    plus the overflow actually used by some prompt."""
    import torch
    lengths = torch.as_tensor(lengths, device=input_ids.device)
    keep = max(WINDOW, int(lengths.max().item()))
    return input_ids[:, :keep], lengths


# ------------------------------------------------------------------------------------------------- model


def make_config(base_dir, tiny=False):
    ensure_xvla_importable()
    from models.configuration_xvla import XVLAConfig
    cfg = XVLAConfig.from_pretrained(str(base_dir))
    if int(cfg.num_actions) != NUM_ACTIONS:
        raise ValueError('unexpected X-VLA config: num_actions %s' % cfg.num_actions)
    if tiny:  # CPU tests: small geometry, random weights (still 50 image tokens per view)
        cfg.hidden_size, cfg.depth, cfg.num_heads = 64, 2, 4
        fc = cfg.florence_config
        tc, vc = fc.text_config, fc.vision_config
        tc.d_model, tc.encoder_layers, tc.decoder_layers = 64, 1, 1
        tc.encoder_attention_heads = tc.decoder_attention_heads = 4
        tc.encoder_ffn_dim = tc.decoder_ffn_dim = 128
        vc.dim_embed, vc.num_heads, vc.num_groups, vc.depths = [16, 32, 64, 128], [2, 2, 4, 4], [2, 2, 4, 4], [1, 1, 1, 1]
        vc.projection_dim = fc.projection_dim = 64
    return cfg


def _wrapper_class():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def block_forward(block, x, key_mask):
        """models/transformer.TransformerBlock.forward (pre-LN, Attention with fused SDPA) with an optional key mask."""
        if key_mask is None:
            return block(x)
        a = block.attn
        h = block.norm1(x)
        B, T, C = h.shape
        q, k, v = a.qkv(h).reshape(B, T, 3, a.num_heads, a.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = a.q_norm(q), a.k_norm(k)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask[:, None, None, :],
                                           dropout_p=a.attn_drop.p if a.training else 0.0)
        x = x + a.proj_drop(a.proj(o.transpose(1, 2).reshape(B, T, C)))
        return x + block.mlp(block.norm2(x))

    class Wrapper(nn.Module):
        def __init__(self, xvla, env, action_dim, max_text_tokens, domain_id):
            super().__init__()
            self.xvla = xvla
            self.env, self.action_dim = env, int(action_dim)
            self.max_text_tokens, self.domain_id = int(max_text_tokens), int(domain_id)
            self.horizon = int(xvla.num_actions)
            self.loss_scale = LOSS_SCALE
            self.checkpoint_blocks = False  # set by apply_speed_options (activation checkpointing, numerics unchanged)

        def overflow_mask(self, input_ids, lengths):
            """(B, L-50) bool: overflow slots holding a real token (None if there is no overflow or no padding in it)."""
            L = input_ids.shape[1]
            if L <= WINDOW:
                return None
            pos = torch.arange(WINDOW, L, device=input_ids.device)
            m = pos[None, :] < lengths.to(input_ids.device)[:, None]
            return None if bool(m.all()) else m

        def encode(self, input_ids, lengths, image_input, image_mask):
            """XVLA.forward_vlm with the overflow padding masked in the Florence encoder. Returns (vlm_features,
            aux_visual_inputs, overflow mask)."""
            x = self.xvla
            B, V = image_input.shape[:2]
            flat_mask = image_mask.reshape(-1).to(torch.bool)
            valid = image_input.flatten(0, 1)[flat_mask]
            feats = x.vlm._encode_image(valid)
            N, D = feats.shape[1:]
            image_features = feats.new_zeros((B * V, N, D))
            image_features[flat_mask] = feats
            image_features = image_features.view(B, V, N, D)
            embeds = x.vlm.get_input_embeddings()(input_ids)
            merged = torch.cat([image_features[:, 0], embeds], dim=1)
            omask = self.overflow_mask(input_ids, lengths)
            attn = torch.ones(merged.shape[:2], device=merged.device)
            if omask is not None:
                attn[:, N + WINDOW:] = omask.to(attn.dtype)
            enc = x.vlm.language_model.model.encoder(attention_mask=attn, inputs_embeds=merged)[0]
            return enc, image_features[:, 1:].reshape(B, -1, D), omask

        def transformer_forward(self, domain_id, vlm_features, aux_visual_inputs, action_with_noise, proprio, t, omask):
            """SoftPromptedTransformer.forward (same modules and ops) with the token order
            [actions | image | text window | aux views | text overflow] and the overflow padding masked as keys."""
            from models.transformer import timestep_embedding
            tr = self.xvla.transformer
            B, num_actions = action_with_noise.shape[:2]
            time_emb = timestep_embedding(t, tr.dim_time)
            time_tokens = time_emb.unsqueeze(1).expand(B, num_actions, tr.dim_time)
            proprio_tokens = proprio.unsqueeze(1).expand(B, num_actions, proprio.shape[-1])
            x = tr.action_encoder(torch.cat([action_with_noise, proprio_tokens, time_tokens], dim=-1), domain_id)
            if tr.use_hetero_proj:
                vlm, aux = tr.vlm_proj(vlm_features, domain_id), tr.aux_visual_proj(aux_visual_inputs, domain_id)
            else:
                vlm, aux = tr.vlm_proj(vlm_features), tr.aux_visual_proj(aux_visual_inputs)
            head = IMAGE_TOKENS + WINDOW
            x = torch.cat([x, vlm[:, :head], aux, vlm[:, head:]], dim=1)
            seq_len = x.shape[1]
            if seq_len > tr.pos_emb.shape[1]:
                raise ValueError('Sequence length %d exceeds max_len_seq=%d' % (seq_len, tr.pos_emb.shape[1]))
            x = x + tr.pos_emb[:, :seq_len, :]
            if tr.len_soft_prompts > 0:
                x = torch.cat([x, tr.soft_prompt_hub(domain_id).view(B, tr.len_soft_prompts, tr.hidden_size)], dim=1)
            key_mask = None
            if omask is not None:
                key_mask = torch.ones((B, x.shape[1]), dtype=torch.bool, device=x.device)
                start = num_actions + head + aux.shape[1]
                key_mask[:, start:start + omask.shape[1]] = omask
            for block in tr.blocks:
                if self.checkpoint_blocks and torch.is_grad_enabled():
                    from torch.utils.checkpoint import checkpoint
                    x = checkpoint(block_forward, block, x, key_mask, use_reentrant=False)
                else:
                    x = block_forward(block, x, key_mask)
            return tr.action_decoder(tr.norm(x[:, :num_actions]), domain_id)

        def pad_actions(self, a):
            if a.shape[-1] == MODEL_ACTION_DIM:
                return a
            return torch.cat([a, a.new_zeros(a.shape[:-1] + (MODEL_ACTION_DIM - a.shape[-1],))], dim=-1)

        def forward(self, input_ids, lengths, image_input, image_mask, action):
            """Training loss (upstream XVLA.forward with the settings above). action: (B, H, D) normalized."""
            enc, aux, omask = self.encode(input_ids, lengths, image_input, image_mask)
            B = input_ids.shape[0]
            t = (torch.rand(1, device=input_ids.device) + torch.arange(B, device=input_ids.device) / B) % (1 - 1e-5)
            noisy = torch.randn_like(action) * t.view(-1, 1, 1) + action * (1 - t).view(-1, 1, 1)
            domain = torch.full((B,), self.domain_id, dtype=torch.long, device=input_ids.device)
            proprio = action.new_zeros((B, MODEL_ACTION_DIM))
            pred = self.transformer_forward(domain, enc, aux, self.pad_actions(noisy), proprio, t, omask)
            loss = F.mse_loss(pred[:, :, :self.action_dim].float(), action.float()) * self.loss_scale
            return {'loss': loss}

        @torch.no_grad()
        def sample(self, input_ids, lengths, image_input, image_mask, noise, steps=10):
            """Upstream XVLA.generate_actions with the initial noise x1 given (B, H, D): Euler from t=1 to 1/steps, the
            model predicting the clean chunk each step; padded channels kept at 0. Returns (B, H, D)."""
            enc, aux, omask = self.encode(input_ids, lengths, image_input, image_mask)
            B = input_ids.shape[0]
            x1 = self.pad_actions(noise.float())
            action = torch.zeros_like(x1)
            domain = torch.full((B,), self.domain_id, dtype=torch.long, device=input_ids.device)
            proprio = x1.new_zeros((B, MODEL_ACTION_DIM))
            steps = max(1, int(steps))
            for i in range(steps, 0, -1):
                t = torch.full((B,), i / steps, device=x1.device, dtype=x1.dtype)
                x_t = x1 * t.view(-1, 1, 1) + action * (1 - t).view(-1, 1, 1)
                out = self.transformer_forward(domain, enc, aux, x_t, proprio, t, omask)
                action = self.pad_actions(out[:, :, :self.action_dim].to(x1.dtype))
            return action[:, :, :self.action_dim]

    return Wrapper


def build_policy(base_dir, env, action_dim, max_text_tokens=MAX_TEXT_TOKENS, tiny=False, weights=None, domain_id=None):
    """Training model: X-VLA-Pt (or `weights`, a published checkpoint file) in the Context-for-VLA wrapper (fp32)."""
    ensure_xvla_importable()
    import torch
    from models.modeling_xvla import XVLA
    cfg = make_config(base_dir, tiny=tiny)
    positions = int(cfg.num_actions) + IMAGE_TOKENS + int(max_text_tokens) + (NUM_VIEWS - 1) * IMAGE_TOKENS
    if positions > int(cfg.max_len_seq):
        raise ValueError('max_text_tokens %d needs %d positions > max_len_seq %d' % (max_text_tokens, positions,
                                                                                   cfg.max_len_seq))
    xvla = XVLA(cfg)
    if tiny and weights is None:
        # CPU tests: Florence-2 allocates image_projection with torch.empty and leaves it to the checkpoint; give every
        # such tensor a deterministic finite init so tiny random models are reproducible
        with torch.no_grad():
            torch.nn.init.trunc_normal_(xvla.vlm.image_projection, std=0.02)
            for p in xvla.parameters():
                if not torch.isfinite(p).all():
                    torch.nn.init.normal_(p, std=0.02)
        report = {'tiny_random': True}
    else:
        report = strict_load(xvla, weights or Path(base_dir) / WEIGHTS_FILE)
    domain = DOMAIN_IDS[env] if domain_id is None else int(domain_id)
    policy = _wrapper_class()(xvla, env, action_dim, max_text_tokens, domain)
    policy.tokenizer = load_tokenizer(base_dir)
    policy.to(torch.float32)
    report.update(domain_id=domain, max_positions=positions, florence_encoder_attention=type(
        xvla.vlm.language_model.model.encoder.layers[0].self_attn).__name__)
    return policy, report


def apply_speed_options(policy, recipe):
    """Recipe switch activation_checkpointing (default off): non-reentrant activation checkpointing of every DaViT
    stage, Florence-2 encoder layer and action-transformer block while gradients are enabled. The RNG state is
    preserved for the recomputation (dropout / drop-path masks identical), so loss and gradients are unchanged; only
    memory is traded for compute. Returns what was applied."""
    if not recipe.get('activation_checkpointing'):
        return {}
    import functools
    import torch
    from torch.utils.checkpoint import checkpoint
    xv = policy.xvla
    stages = xv.vlm.vision_tower.blocks
    for blk in stages:
        if getattr(blk, '_cvla_checkpointed', False):
            continue
        orig = blk.forward

        def forward(*args, _orig=orig, **kwargs):
            if torch.is_grad_enabled():
                return checkpoint(_orig, *args, use_reentrant=False, **kwargs)
            return _orig(*args, **kwargs)
        blk.forward = forward
        blk._cvla_checkpointed = True
    enc = xv.vlm.language_model.model.encoder
    enc.gradient_checkpointing = True
    enc._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=False)
    policy.checkpoint_blocks = True
    return {'davit_stages': len(stages), 'florence_encoder_layers': len(enc.layers),
            'action_transformer_blocks': len(xv.transformer.blocks)}


def strict_load(xvla, weights_file):
    """Every checkpoint tensor into the model, nothing left at its random init: the only model key the file may lack is
    the tied encoder-embedding alias (it is the shared embedding)."""
    import safetensors.torch as st
    from safetensors import safe_open
    missing, unexpected = st.load_model(xvla, str(weights_file), strict=False)
    missing = [k for k in missing if k != TIED_ALIAS]
    if missing or unexpected:
        raise RuntimeError('weights do not match the model: missing %s, unexpected %s' % (missing[:10], unexpected[:10]))
    emb = xvla.vlm.language_model.model
    if emb.encoder.embed_tokens.weight.data_ptr() != emb.shared.weight.data_ptr():
        raise RuntimeError('encoder.embed_tokens is not tied to shared after loading')
    with safe_open(str(weights_file), 'pt') as f:
        n_file = len(list(f.keys()))
    n_params = len(xvla.state_dict())
    return {'file_tensors': n_file, 'model_tensors': n_params, 'missing': [], 'unexpected': [],
            'tied_alias_from_shared': TIED_ALIAS, 'reinitialized': []}


def weights_for_save(xvla):
    """X-VLA-Pt's key set (everything except the tied encoder-embedding alias), fp32 contiguous CPU tensors."""
    sd = xvla.state_dict()
    if TIED_ALIAS in sd and sd[TIED_ALIAS].data_ptr() != sd['vlm.language_model.model.shared.weight'].data_ptr():
        raise RuntimeError('tied embedding diverged')
    return {k: v.detach().to('cpu').float().contiguous() for k, v in sd.items() if k != TIED_ALIAS}


def sidecar_record(run, env, action_dim, max_text_tokens, domain_id, stats_sha256, step=None, extra=None):
    import cvla_xvla_data as cd
    rec = {'version': VERSION, 'data_version': cd.VERSION, 'env': env, 'run_id': run.get('run_id'),
           'condition': run.get('condition'), 'subset': run.get('subset'), 'seed': run.get('seed'), 'step': step,
           'model_family': run.get('model_family'), 'action_dim': int(action_dim), 'horizon': NUM_ACTIONS,
           'model_action_dim': MODEL_ACTION_DIM, 'domain_id': int(domain_id), 'max_text_tokens': int(max_text_tokens),
           'text_window': WINDOW, 'text_layout': 'actions|image|text[:50]|aux views|text[50:n], overflow padding masked',
           'cameras': list(cd.ENV_SPEC[env]['cameras']), 'num_views': NUM_VIEWS, 'image_size': cd.IMAGE_SIZE,
           'state_input': 'zeros (20 proprio channels kept, no proprioception, as pi0.5)',
           'delta_dims': cd.ENV_SPEC[env]['delta'], 'action_stats_file': STATS_NAME, 'action_stats_sha256': stats_sha256,
           'loss': 'MSE on the real channels x 100 (upstream auto)', 'normalization': 'per-position z-score',
           'text': 'verbatim, <s> ... </s>, never truncated', 'upstream_commit': os.environ.get('XVLA_COMMIT'),
           'denoise_steps': 10}
    rec.update(extra or {})
    return rec


def save_checkpoint(policy, out_dir, base_dir, sidecar, stats):
    """Eval checkpoint: X-VLA-Pt's config.json + tokenizer files byte-identical, model.safetensors in X-VLA-Pt's key
    set (fp32, loadable by upstream XVLA too), action statistics, sidecar written last."""
    import safetensors.torch as st
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = policy.module if hasattr(policy, 'module') else policy
    tensors = weights_for_save(model.xvla)
    st.save_file(tensors, str(out_dir / WEIGHTS_FILE), metadata={'format': 'pt'})
    del tensors
    for name in ('config.json',) + TOKENIZER_FILES:
        src = Path(base_dir) / name
        if src.is_file():
            shutil.copyfile(src, out_dir / name)
    (out_dir / STATS_NAME).write_text(json.dumps(stats, indent=1) + '\n')
    (out_dir / SIDECAR).write_text(json.dumps(sidecar, indent=1) + '\n')


def load_published(step_dir, device='cuda'):
    """A published checkpoint for serving: config + sidecar + strict weights; returns (policy, sidecar, stats)."""
    step_dir = Path(step_dir)
    side = json.loads((step_dir / SIDECAR).read_text())
    stats = json.loads((step_dir / STATS_NAME).read_text())
    policy, _ = build_policy(step_dir, side['env'], side['action_dim'], side['max_text_tokens'],
                             tiny=bool(side.get('tiny')), weights=step_dir / WEIGHTS_FILE, domain_id=side['domain_id'])
    return policy.to(device).eval(), side, stats


def normalize_images(uint8_bvhwc, mask, device=None):
    """uint8 (B, V, 224, 224, 3) + bool (B, V) -> ImageNet-normalized float (B, V, 3, 224, 224) (XVLAProcessor's
    CLIPImageProcessor with do_resize a no-op at 224: rescale 1/255, normalize), missing views zeroed."""
    import torch
    x = uint8_bvhwc
    if device is not None:
        x, mask = x.to(device, non_blocking=True), mask.to(device, non_blocking=True)
    x = x.permute(0, 1, 4, 2, 3).float().div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 1, 3, 1, 1)
    x = (x - mean) / std
    return x * mask.view(mask.shape[0], mask.shape[1], 1, 1, 1).to(x.dtype), mask


def views_to_input(views, device=None):
    """[[uint8 224x224x3 per camera, main first], ...] -> normalize_images inputs."""
    import numpy as np
    import torch
    B = len(views)
    arr = np.zeros((B, NUM_VIEWS, 224, 224, 3), np.uint8)
    mask = np.zeros((B, NUM_VIEWS), bool)
    for i, vs in enumerate(views):
        for j, v in enumerate(vs):
            arr[i, j], mask[i, j] = v, True
    return normalize_images(torch.from_numpy(arr), torch.from_numpy(mask), device)


def sample_chunk(policy, views, prompt, noise, steps=10, autocast=True):
    """One inference: views = [uint8 224x224x3 per camera, main first]; noise (H, D) numpy (the paired initial noise).
    Returns the normalized (H, D) chunk (float32 numpy). Deterministic given the noise."""
    import numpy as np
    import torch
    device = next(policy.parameters()).device
    ids, lengths = tokenize(policy.tokenizer, [prompt], policy.max_text_tokens)
    ids, lengths = batch_text(torch.tensor(ids, dtype=torch.long, device=device), lengths)
    image_input, image_mask = views_to_input([views], device)
    n = torch.as_tensor(np.asarray(noise, np.float32)[None], device=device)
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                         enabled=bool(autocast) and device.type == 'cuda'):
        out = policy.sample(ids, lengths, image_input, image_mask, n, steps=steps)
    return out[0].float().cpu().numpy()


def lr_groups(policy):
    """Upstream train.build_optimizer groups: vlm (all of Florence-2), soft_prompts, action_heads (domain-aware action
    encoder/decoder), transformer_core (the rest: blocks, projections, pos_emb, norm)."""
    xv = policy.xvla
    vlm = list(xv.vlm.parameters())
    soft = list(xv.transformer.soft_prompt_hub.parameters())
    heads = list(xv.transformer.action_decoder.parameters()) + list(xv.transformer.action_encoder.parameters())
    taken = set(map(id, vlm + soft + heads))
    core = [p for p in policy.parameters() if id(p) not in taken]
    return {'vlm': vlm, 'transformer_core': core, 'soft_prompts': soft, 'action_heads': heads}


def group_lrs(step, recipe):
    """Upstream two-step adaptation (paper App. H; train.py update_group_lrs): before freeze_steps only the soft prompts
    (lr x coef) and the action heads (lr) move; then every group warms up linearly from 0 over warmup_steps to its base
    (vlm and soft prompts lr x coef, core and heads lr) and stays constant (upstream default: no cosine)."""
    lr, coef = float(recipe['learning_rate']), float(recipe['learning_coef'])
    base = {'vlm': lr * coef, 'transformer_core': lr, 'soft_prompts': lr * coef, 'action_heads': lr}
    freeze, warm = int(recipe['freeze_steps']), int(recipe['warmup_steps'])
    if step < freeze:
        return {'vlm': 0.0, 'transformer_core': 0.0, 'soft_prompts': base['soft_prompts'], 'action_heads': base['action_heads']}
    scale = min(1.0, (step - freeze) / max(1, warm))
    return {k: v * scale for k, v in base.items()}
