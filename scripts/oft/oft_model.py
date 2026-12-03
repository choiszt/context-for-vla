"""OpenVLA-OFT for Context-for-VLA.

Pinned upstream:
  code         moojink/openvla-oft @ e4287e94541f459edc4feabc4e181f537cd569a8 (+ a small constants patch: one
                constant set per environment, chosen by CVLA_OFT_PLATFORM; the patch is under scripts/oft/patches/)
  transformers moojink/transformers-openvla-oft @ bc339d9ad707454c0c115970db43c260067c61ab (v4.40.1 + bidirectional
               attention in LlamaSdpaAttention = OFT's parallel decoding)
  base         openvla/openvla-7b @ 47a0ec7fc4ec123775a391911046cf33cf9ed83f (OpenVLA robot-pretrained base)

Imported from upstream unchanged: OpenVLAForActionPrediction / OpenVLAConfig / PrismaticImageProcessor
(prismatic.extern.hf), L1RegressionActionHead, ActionTokenizer, PurePromptBuilder, get_current/next_action_mask and the
action-token constants. The packages are imported as bare namespaces (import_oft) so that prismatic/__init__.py and
prismatic/vla/__init__.py -- which pull in the RLDS/TensorFlow pipeline we do not use -- never run.

Ours: building the model from the base model directory without trust_remote_code (the classes above, attn 'sdpa' so the
fork's bidirectional path is the one used), the LoRA + action-head assembly of vla-scripts/finetune.py (r 32, alpha
min(r, 16) = 16, dropout 0, all-linear, gaussian init; L1RegressionActionHead(4096, 4096, D) in bf16; no FiLM, no
proprio), the L1 forward of finetune.run_forward_pass (l1_forward, copied), the prompt/input construction shared by
training and serving (verbatim text in the upstream template, no lower-casing), checkpoint I/O.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import types
from pathlib import Path

import numpy as np

VERSION = 'oft-model-v1'
OFT_COMMIT = 'e4287e94541f459edc4feabc4e181f537cd569a8'
TRANSFORMERS_FORK_COMMIT = 'bc339d9ad707454c0c115970db43c260067c61ab'
BASE_REPO = 'openvla/openvla-7b'
BASE_REVISION = '47a0ec7fc4ec123775a391911046cf33cf9ed83f'
PLATFORMS = {'libero': 'CVLA_LIBERO', 'robomme': 'CVLA_ROBOMME', 'robocasa': 'CVLA_ROBOCASA'}
# what the patched constants.py must give for each platform (checked in every module that bound them at import)
EXPECTED = {'libero': (10, 7, 'bounds_q99'), 'robomme': (10, 8, 'bounds_q99'), 'robocasa': (10, 12, 'bounds')}
NUM_IMAGES = {'libero': 2, 'robomme': 2, 'robocasa': 3}
LORA = {'r': 32, 'lora_alpha': 16, 'lora_dropout': 0.0, 'target_modules': 'all-linear', 'init_lora_weights': 'gaussian'}
# upstream human turn (prismatic/vla/datasets/datasets.py RLDSBatchTransform) WITHOUT its .lower(): the condition text
# goes in verbatim; PurePromptBuilder wraps it as "In: {msg}\nOut: "
HUMAN_TEMPLATE = 'What action should the robot take to {}?'
EMPTY_TOKEN = 29871   # '▁' after "Out:" (upstream predict_action appends it when the prompt lacks it)
SIDECAR = 'cvla_oft.json'
STATS_NAME = 'cvla_action_stats.json'
HEAD_FILE = 'action_head.safetensors'
ADAPTER_DIR = 'lora_adapter'
BASE_SUBDIR = 'base'

_U = None


def _bare_package(name, path):
    mod = types.ModuleType(name)
    mod.__path__ = [str(path)]
    mod.__package__ = name
    sys.modules[name] = mod


def import_oft(env, repo=None):
    """Import the upstream modules for one environment (CVLA_OFT_PLATFORM set before constants.py is imported) and
    check that every module that bound the constants at import time sees this environment's set."""
    global _U
    platform = PLATFORMS[env]
    if os.environ.get('CVLA_OFT_PLATFORM', platform) != platform:
        raise RuntimeError('CVLA_OFT_PLATFORM=%s but env %s needs %s (one environment per process)'
                           % (os.environ['CVLA_OFT_PLATFORM'], env, platform))
    os.environ['CVLA_OFT_PLATFORM'] = platform
    if _U is not None:
        if _U.env != env:
            raise RuntimeError('OFT modules already imported for %s' % _U.env)
        return _U
    repo = Path(repo or os.environ.get('OFT_REPO') or '/tmp/context-vla-oft-20261006/openvla-oft')
    if not (repo / 'prismatic/vla/constants.py').is_file():
        raise FileNotFoundError('openvla-oft checkout not found at %s' % repo)
    if 'prismatic' in sys.modules and getattr(sys.modules['prismatic'], '__file__', None):
        raise RuntimeError('prismatic was imported as a full package before import_oft')
    for name, rel in (('prismatic', 'prismatic'), ('prismatic.vla', 'prismatic/vla'),
                      ('prismatic.training', 'prismatic/training'), ('prismatic.models', 'prismatic/models'),
                      ('prismatic.models.backbones', 'prismatic/models/backbones'),
                      ('prismatic.models.backbones.llm', 'prismatic/models/backbones/llm'),
                      ('prismatic.extern', 'prismatic/extern'), ('prismatic.extern.hf', 'prismatic/extern/hf')):
        _bare_package(name, repo / rel)
    import importlib
    U = types.SimpleNamespace(env=env, repo=repo)
    U.constants = importlib.import_module('prismatic.vla.constants')
    U.train_utils = importlib.import_module('prismatic.training.train_utils')
    U.configuration = importlib.import_module('prismatic.extern.hf.configuration_prismatic')
    U.modeling = importlib.import_module('prismatic.extern.hf.modeling_prismatic')
    U.processing = importlib.import_module('prismatic.extern.hf.processing_prismatic')
    U.action_heads = importlib.import_module('prismatic.models.action_heads')
    U.action_tokenizer = importlib.import_module('prismatic.vla.action_tokenizer')
    U.prompting = importlib.import_module('prismatic.models.backbones.llm.prompting.base_prompter')
    h, d, norm = EXPECTED[env]
    seen = {'constants': (U.constants.NUM_ACTIONS_CHUNK, U.constants.ACTION_DIM,
                          U.constants.ACTION_PROPRIO_NORMALIZATION_TYPE.value),
            'modeling': (U.modeling.NUM_ACTIONS_CHUNK, U.modeling.ACTION_DIM, U.modeling.ACTION_PROPRIO_NORMALIZATION_TYPE.value),
            'action_heads': (U.action_heads.NUM_ACTIONS_CHUNK, U.action_heads.ACTION_DIM, norm),
            'train_utils': (h, U.train_utils.ACTION_DIM, norm)}
    bad = {k: v for k, v in seen.items() if v != (h, d, norm)}
    if bad or U.constants.ROBOT_PLATFORM != platform:
        raise RuntimeError('OFT constants for %s are not %s: %s (platform %s)' % (env, (h, d, norm), bad,
                                                                               U.constants.ROBOT_PLATFORM))
    if 'tensorflow' in sys.modules:
        raise RuntimeError('tensorflow was imported (the RLDS pipeline must stay out of this process)')
    U.H, U.D, U.norm = h, d, norm
    U.IGNORE_INDEX = U.constants.IGNORE_INDEX
    U.STOP_INDEX = U.constants.STOP_INDEX
    U.ACTION_TOKEN_BEGIN_IDX = U.constants.ACTION_TOKEN_BEGIN_IDX
    U.files_sha256 = {rel: hashlib.sha256((repo / rel).read_bytes()).hexdigest()[:16] for rel in (
        'prismatic/vla/constants.py', 'prismatic/extern/hf/modeling_prismatic.py', 'prismatic/models/action_heads.py',
        'prismatic/training/train_utils.py', 'prismatic/vla/action_tokenizer.py')}
    _U = U
    return U


# --------------------------------------------------------------------------------------------- text and tokens


def human_message(text):
    if '<image>' in text:
        raise ValueError('prompt contains "<image>", which the upstream prompt builder would delete')
    return HUMAN_TEMPLATE.format(text)


def prompt_string(U, text):
    """The upstream human turn exactly as PurePromptBuilder('openvla').add_turn wraps it: "In: <msg>\nOut: " (training
    appends the action characters and "</s>"; get_prompt() of the human turn alone is this string rstripped, which is
    the serving prompt "In: <msg>\nOut:")."""
    pb = U.prompting.PurePromptBuilder('openvla')
    msg = human_message(text)
    wrapped = pb.add_turn('human', msg)
    if wrapped != 'In: %s\nOut: ' % msg or pb.get_prompt() != wrapped.rstrip():  # nothing stripped or edited
        raise ValueError('prompt builder changed the message: %r' % wrapped[:200])
    return wrapped


def prompt_ids(U, tokenizer, text):
    """Token ids of BOS + "In: <msg>\nOut:" + '▁' (29871): the serving prefix (upstream get_vla_action tokenizes the
    prompt ending in "Out:" and predict_action appends 29871) and, as the tests check, the training prefix before the
    action tokens."""
    full = prompt_string(U, text)
    return tokenizer(full.rstrip(' '), add_special_tokens=True).input_ids + [EMPTY_TOKEN]


def action_token_ids(action_tokenizer, normalized):
    """Upstream ActionTokenizer binning (clip to [-1, 1], np.digitize over 256 bins, id = vocab_size - bin), row-major:
    chunk position major, action dim minor (= current_action_string + future_actions_string)."""
    a = np.clip(np.asarray(normalized, np.float64).reshape(-1), action_tokenizer.min_action, action_tokenizer.max_action)
    return (action_tokenizer.tokenizer.vocab_size - np.digitize(a, action_tokenizer.bins)).astype(np.int64)


def training_ids(U, tokenizer, action_tokenizer, text, normalized):
    """(input_ids, labels) of one training sample, as RLDSBatchTransform builds them: labels IGNORE except the H*D
    action tokens and the stop token."""
    p = prompt_ids(U, tokenizer, text)
    a = action_token_ids(action_tokenizer, normalized)
    ids = np.concatenate([np.asarray(p, np.int64), a, [U.STOP_INDEX]])
    labels = ids.copy()
    labels[:len(p)] = U.IGNORE_INDEX
    return ids, labels


def upstream_training_ids(U, tokenizer, action_tokenizer, text, normalized):
    """The same sample through upstream's own string route (action chars decoded and re-tokenized, "</s>" appended,
    labels[:-(len(action string)+1)] = IGNORE) -- used by the tests to prove training_ids() is identical."""
    normalized = np.asarray(normalized)
    current = action_tokenizer(normalized[0])
    future = ''.join(action_tokenizer(normalized[1:]))
    chunk = current + future
    pb = U.prompting.PurePromptBuilder('openvla')
    pb.add_turn('human', human_message(text))
    pb.add_turn('gpt', chunk)
    ids = tokenizer(pb.get_prompt(), add_special_tokens=True).input_ids
    labels = list(ids)
    labels = np.asarray(labels)
    labels[: -(len(chunk) + 1)] = U.IGNORE_INDEX
    return np.asarray(ids), labels


# --------------------------------------------------------------------------------------------- model


def load_tokenizer(base_dir):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(base_dir))


def load_image_processor(U, base_dir):
    return U.processing.PrismaticImageProcessor.from_pretrained(str(base_dir))


def attention_classes(vla):
    return sorted({type(m).__name__ for n, m in vla.named_modules() if n.endswith('self_attn')})


def load_base(U, base_dir, device='cpu', dtype=None, tiny=None):
    """OpenVLAForActionPrediction from the base model directory (no remote code), SDPA attention, bf16."""
    import torch
    dtype = dtype or torch.bfloat16
    if tiny:
        return tiny_model(U, base_dir, tiny, dtype).to(device)
    cfg = U.configuration.OpenVLAConfig.from_pretrained(str(base_dir))
    vla = U.modeling.OpenVLAForActionPrediction.from_pretrained(str(base_dir), config=cfg, torch_dtype=dtype,
                                                                 low_cpu_mem_usage=True, attn_implementation='sdpa')
    vla.vision_backbone.set_num_images_in_input(NUM_IMAGES[U.env])
    attn = attention_classes(vla)
    if attn != ['LlamaSdpaAttention']:
        raise RuntimeError('expected the fork\'s LlamaSdpaAttention (bidirectional), got %s' % attn)
    return vla.to(device)


def tiny_model(U, base_dir, tiny, dtype):
    """Random tiny OpenVLA with the real config/tokenizer geometry for CPU tests: small timm ViTs, a 2-layer Llama."""
    import torch
    from transformers import LlamaConfig
    cfg = U.configuration.OpenVLAConfig.from_pretrained(str(base_dir))
    cfg.timm_model_ids = [tiny.get('vit', 'vit_tiny_patch16_224'), tiny.get('vit', 'vit_tiny_patch16_224')]
    cfg.timm_override_act_layers = [None, None]
    tc = cfg.text_config.to_dict()
    tc.update(hidden_size=tiny.get('hidden', 64), intermediate_size=tiny.get('intermediate', 128),
              num_hidden_layers=tiny.get('layers', 2), num_attention_heads=4, num_key_value_heads=4)
    cfg.text_config = LlamaConfig(**{k: v for k, v in tc.items() if k not in ('model_type', 'architectures')})
    cfg._attn_implementation = 'sdpa'
    cfg.text_config._attn_implementation = 'sdpa'
    torch.manual_seed(int(tiny.get('seed', 0)))
    vla = U.modeling.OpenVLAForActionPrediction(cfg).to(dtype)
    vla.vision_backbone.set_num_images_in_input(NUM_IMAGES[U.env])
    if attention_classes(vla) != ['LlamaSdpaAttention']:
        raise RuntimeError('tiny model attention %s' % attention_classes(vla))
    return vla


def add_lora(vla, seed):
    """vla-scripts/finetune.py LoRA setup (r 32, alpha min(r, 16), dropout 0, all-linear, gaussian init)."""
    import torch
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(int(seed))
    cfg = LoraConfig(r=LORA['r'], lora_alpha=min(LORA['r'], 16), lora_dropout=LORA['lora_dropout'],
                     target_modules=LORA['target_modules'], init_lora_weights=LORA['init_lora_weights'])
    return get_peft_model(vla, cfg)


def enable_grad_checkpointing(vla):
    """Activation checkpointing of the Llama decoder layers (use_reentrant False): recomputes activations in the
    backward, numerically the same function and gradients; a speed/memory option only (recipe grad_checkpointing)."""
    model = getattr(vla, 'module', vla)
    lm = model.base_model.model.language_model if hasattr(model, 'base_model') else model.language_model
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    lm.config.use_cache = False
    return True


def make_action_head(U, llm_dim, seed, dtype=None):
    """finetune.py: L1RegressionActionHead(input_dim=llm_dim, hidden_dim=llm_dim, action_dim=ACTION_DIM), bf16.

    forward is bound to predict_action so that calling the DDP wrapper runs DDP's forward and the head's gradients are
    all-reduced like the backbone's. Upstream calls action_head.module.predict_action(...), which bypasses DDP's forward:
    its reducer hooks stay inactive, so upstream never all-reduces the action-head gradients -- every GPU trains its own
    head on its local micro-batches and rank 0's head is saved (checked with a DDP probe). Here
    the head sees the global batch (recipe sync_action_head_grads, a recorded deviation)."""
    import torch
    torch.manual_seed(int(seed) + 1)
    head = U.action_heads.L1RegressionActionHead(input_dim=llm_dim, hidden_dim=llm_dim, action_dim=U.D)
    head.forward = head.predict_action
    return head.to(dtype or torch.bfloat16)


def num_patches(vla):
    vb = vla.vision_backbone
    return vb.get_num_patches() * vb.get_num_images_in_input()


def l1_forward(U, vla, action_head, batch, device, n_patches, autocast=True):
    """vla-scripts/finetune.py run_forward_pass, L1-regression branch (use_proprio False, use_film False, no diffusion),
    copied: the VLA forward under bf16 autocast with output_hidden_states, the hidden states of the positions preceding
    each action token (labels[:, 1:] masks over last_hidden[:, num_patches:-1]) -> L1RegressionActionHead -> L1 loss
    against the normalized action chunk. One change: the head is called through its (DDP) wrapper so its gradients are
    all-reduced (make_action_head). Returns (loss, metrics, predicted)."""
    import torch
    head = getattr(action_head, 'module', action_head)
    gt = batch['actions'].to(device).to(torch.bfloat16)
    labels = batch['labels'].to(device)
    dev_type = 'cuda' if str(device).startswith('cuda') else 'cpu'
    import contextlib
    with torch.autocast(dev_type, dtype=torch.bfloat16) if autocast else contextlib.nullcontext():
        output = vla(input_ids=batch['input_ids'].to(device), attention_mask=batch['attention_mask'].to(device),
                     pixel_values=batch['pixel_values'].to(torch.bfloat16).to(device), labels=labels,
                     output_hidden_states=True, proprio=None, proprio_projector=None, noisy_actions=None,
                     noisy_action_projector=None, diffusion_timestep_embeddings=None, use_film=False)
    gt_token_ids = labels[:, 1:]
    current = U.train_utils.get_current_action_mask(gt_token_ids)
    future = U.train_utils.get_next_actions_mask(gt_token_ids)
    last = output.hidden_states[-1]
    text_hidden = last[:, n_patches:-1]
    b = batch['input_ids'].shape[0]
    hidden = text_hidden[current | future].reshape(b, U.H * U.D, -1).to(torch.bfloat16)
    # through the (DDP) module call, not head.predict_action: see make_action_head
    predicted = action_head(hidden) if callable(getattr(head, 'forward', None)) and head.forward == head.predict_action \
        else head.predict_action(hidden)
    loss = torch.nn.L1Loss()(gt, predicted)
    metrics = {'loss': float(loss.detach().float()),
               'curr_action_l1': float(torch.nn.L1Loss()(gt[:, 0], predicted[:, 0]).detach().float()),
               'next_actions_l1': float(torch.nn.L1Loss()(gt[:, 1:], predicted[:, 1:]).detach().float())}
    return loss, metrics, predicted


def trainable_report(vla, head):
    """Trainable modules and parameter counts (LoRA by module group, the action head, anything else)."""
    groups = {}
    for n, p in list(vla.named_parameters()) + [('action_head.' + n, p) for n, p in head.named_parameters()]:
        if not p.requires_grad:
            continue
        if n.startswith('action_head.'):
            g = 'action_head (full)'
        elif 'lora_' in n:
            if '.vision_backbone.featurizer.' in n:
                g = 'lora: vision featurizer (DINOv2)'
            elif '.vision_backbone.fused_featurizer.' in n:
                g = 'lora: vision fused_featurizer (SigLIP)'
            elif '.projector.' in n:
                g = 'lora: projector'
            elif '.language_model.' in n:
                g = 'lora: language model (Llama-2)'
            else:
                g = 'lora: other'
        else:
            g = 'other trainable (unexpected)'
        groups[g] = groups.get(g, 0) + p.numel()
    total = sum(p.numel() for p in vla.parameters()) + sum(p.numel() for p in head.parameters())
    return {'groups': groups, 'trainable': sum(groups.values()), 'total': total}


def grad_report(vla, head):
    """Which trainable parameters received a nonzero gradient (after a backward): per group counts."""
    out = {}
    for n, p in list(vla.named_parameters()) + [('action_head.' + n, p) for n, p in head.named_parameters()]:
        if not p.requires_grad:
            continue
        key = n.split('.lora_')[0].replace('base_model.model.', '')
        g = 'action_head' if n.startswith('action_head.') else (
            'vision' if '.vision_backbone.' in n else 'projector' if '.projector.' in n else
            'language_model' if '.language_model.' in n else 'other')
        if '.lora_A.' in n:
            g += ' lora_A'
        elif '.lora_B.' in n:
            g += ' lora_B'
        nz = p.grad is not None and bool(p.grad.detach().abs().sum().item() > 0)
        rec = out.setdefault(g, {'tensors': 0, 'with_grad': 0, 'params': 0, 'params_with_grad': 0, 'no_grad_examples': []})
        rec['tensors'] += 1
        rec['params'] += p.numel()
        if nz:
            rec['with_grad'] += 1
            rec['params_with_grad'] += p.numel()
        elif len(rec['no_grad_examples']) < 6:
            rec['no_grad_examples'].append(key)
    return out


# --------------------------------------------------------------------------------------------- checkpoints


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''):
            h.update(b)
    return h.hexdigest()


def head_state(head):
    head = getattr(head, 'module', head)
    return {k: v.detach().to('cpu').contiguous() for k, v in head.state_dict().items()}


def save_eval_checkpoint(out_dir, vla, head, sidecar, stats):
    """<out>/lora_adapter/ (PEFT save_pretrained), action_head.safetensors, cvla_oft.json, cvla_action_stats.json.
    The base weights are not written here (the base weights are stored separately)."""
    from safetensors.torch import save_file
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = getattr(vla, 'module', vla)
    model.save_pretrained(str(out_dir / ADAPTER_DIR))
    save_file(head_state(head), str(out_dir / HEAD_FILE), metadata={'format': 'pt', 'cvla': VERSION})
    (out_dir / STATS_NAME).write_text(json.dumps(stats, indent=1) + '\n')
    (out_dir / SIDECAR).write_text(json.dumps(sidecar, indent=1, default=str) + '\n')


def load_trained(vla, head, ckpt_dir):
    """Resume: LoRA weights into the PEFT model and the action head, both strict."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    ckpt_dir = Path(ckpt_dir)
    model = getattr(vla, 'module', vla)
    import torch
    sd = load_file(str(ckpt_dir / ADAPTER_DIR / 'adapter_model.safetensors'))
    lora_names = {n for n, _ in model.named_parameters() if 'lora_' in n}
    lora_saved = [k for k in sd if 'lora_' in k]
    # PEFT 0.11.1 also saves the frozen output embedding when lm_head is among the targets ("all-linear" keeps lm_head
    # because its exclusion compares the full name with base names): such extras must equal the model's own tensors
    extras = {k: v for k, v in sd.items() if 'lora_' not in k}
    current = dict(model.named_parameters())
    bad_extra = []
    for k, v in extras.items():
        name = next((n for n in current if n.endswith(k.replace('base_model.model.', '', 1)) or n == k), None)
        if name is None or not ('lm_head' in k or 'embed_tokens' in k) or not torch.equal(current[name].detach().cpu(), v):
            bad_extra.append(k)
    res = set_peft_model_state_dict(model, sd)
    missing_lora = sorted(k for k in res.missing_keys if 'lora_' in k)
    if res.unexpected_keys or missing_lora or len(lora_saved) != len(lora_names) or bad_extra:
        raise RuntimeError('LoRA state mismatch: unexpected %s, missing %s, %d saved vs %d model, bad extras %s'
                           % (res.unexpected_keys[:5], missing_lora[:5], len(lora_saved), len(lora_names), bad_extra[:3]))
    hs = load_file(str(ckpt_dir / HEAD_FILE))
    getattr(head, 'module', head).load_state_dict(hs, strict=True)
    return {'lora_tensors': len(lora_saved), 'frozen_extras_equal_to_base': sorted(extras), 'head_tensors': len(hs)}


def sidecar_record(run, env, U, stats_sha, step, extra=None):
    rec = {'version': VERSION, 'env': env, 'platform': PLATFORMS[env], 'run_id': run.get('run_id'),
           'condition': run.get('condition'), 'seed': run.get('seed'), 'subset': run.get('subset'), 'step': int(step),
           'horizon': U.H, 'action_dim': U.D, 'normalization': U.norm, 'num_images': NUM_IMAGES[env],
           'state_input': 'none (use_proprio False; RoboMME state only re-absolutizes the relative arm actions)',
           'delta_dims': [0, 7] if env == 'robomme' else None, 'prompt_template': 'In: ' + HUMAN_TEMPLATE + '\\nOut:',
           'text_rule': 'verbatim (upstream .lower() removed); never truncated', 'lora': dict(LORA),
           'action_head': 'L1RegressionActionHead(4096, 4096, %d), MLPResNet 2 blocks, bf16' % U.D,
           'use_film': False, 'use_proprio': False, 'center_crop_eval': True, 'stats_sha256': stats_sha,
           'max_prompt_tokens': (run.get('oft') or {}).get('max_prompt_tokens'),
           'base': {'repo': BASE_REPO, 'revision': BASE_REVISION}, 'oft_commit': OFT_COMMIT,
           'transformers_fork_commit': TRANSFORMERS_FORK_COMMIT, 'upstream_files_sha256': U.files_sha256}
    if extra:
        rec.update(extra)
    return rec
