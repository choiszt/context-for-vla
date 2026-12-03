"""Freeze switch of the frozen-backbone pi0.5 runs (Context-for-VLA; training factor +frozen): the pi0.5 RoboMME W1 recipe with the PaliGemma backbone frozen and only the action expert trained.

run.json 'freeze' = {'spec': 'paligemma', 'version': VERSION, 'expected_split': param_split() summary,
'reference': fingerprint of the frozen leaves of bfloat16(pi05_base)}. The only spec:
  paligemma  frozen: PaliGemma/img (SigLIP So400m/14: patch and position embeddings, 27 encoder blocks, encoder norm and
             the projection head to the LLM width) and PaliGemma/llm without the action expert (Gemma-2B token embedding,
             the 18 layers' q / kv / attn_vec einsums and MLP, the pre-attention / pre-FFW RMSNorm scales, final_norm).
             Trainable: the action expert (PaliGemma/llm modules with the expert suffix _1: q / kv / attn_vec einsums,
             mlp_1, the adaRMS Dense of pre_attention_norm_1 / pre_ffw_norm_1 / final_norm_1), action_in_proj /
             action_out_proj, time_mlp_in / time_mlp_out.
The filter is OpenPI's own mechanism, TrainConfig.freeze_filter = nnx.All(PathRegex('PaliGemma/.*'),
nnx.Not(PathRegex('.*llm.*_1.*'))) (the second regex is pi0_config.Pi0Config.get_freeze_filter's action-expert filter).
The unchanged native train.py of the pin then:
  * casts the frozen params to bfloat16 at init (state_map(params, freeze_filter, astype bfloat16), after the weight loader
    cast pi05_base's float32 values with numpy astype); trainable params stay float32;
  * differentiates and updates only TrainConfig.trainable_filter = All(Param, Not(freeze_filter)) (nnx.DiffState): AdamW
    mu / nu exist only for those params; global-norm clipping (1.0) and the logged grad_norm see only their gradients;
    weight decay (1e-10, no mask) only reaches them; the LR schedule is untouched;
  * keeps EMA (0.999) over all params: for a frozen bfloat16 leaf 0.999 rounds to 1.0 and x + 0.001 x rounds back to x,
    so its EMA stays bit-identical; the eval params (EMA) carry the frozen leaves in bfloat16 (eval restores every param
    as bfloat16 anyway).
part_of() classifies every parameter by its module names, independently of the regexes; param_split() requires both to
agree. fingerprint: per frozen leaf (sum, sum of squares) of its bfloat16 bit patterns mod 2**32 -- exact integer
arithmetic, so a sharded device reduction in any order and a numpy computation of the same bits give the same numbers.
"""
import hashlib
import json

VERSION = 'w1frz-freeze-v1'
SPEC = 'paligemma'
FROZEN_PARTS = ('vision', 'llm_embedding', 'llm')
TRAINABLE_PARTS = ('action_expert', 'action_proj', 'time_mlp')
BACKBONE_REGEX = 'PaliGemma/.*'
ACTION_EXPERT_REGEX = '.*llm.*_1.*'  # = openpi pi0_config.get_freeze_filter action_expert_params_filter
FILTER_TEXT = "nnx.All(PathRegex(%r), nnx.Not(PathRegex(%r)))" % (BACKBONE_REGEX, ACTION_EXPERT_REGEX)
EXPERT_MODULES = ('q_einsum_1', 'kv_einsum_1', 'qkv_einsum_1', 'attn_vec_einsum_1', 'mlp_1', 'pre_attention_norm_1',
                  'pre_ffw_norm_1', 'final_norm_1')
HEADS = {'action_in_proj': 'action_proj', 'action_out_proj': 'action_proj', 'time_mlp_in': 'time_mlp',
         'time_mlp_out': 'time_mlp'}
# The W1 RoboMME recipe as every W1 pi0.5 run recorded it in its training config:
# pi05_libero with batch 256, AdamW, warmup 10k -> 5e-5 then constant, EMA 0.999.
W1_LR_SCHEDULE = {'warmup_steps': 10000, 'peak_lr': 5e-05, 'decay_steps': 1000000, 'decay_lr': 5e-05}
W1_OPTIMIZER = {'b1': 0.9, 'b2': 0.95, 'eps': 1e-08, 'weight_decay': 1e-10, 'clip_gradient_norm': 1.0}
W1_EMA = 0.999
W1_MODEL = {'pi05': True, 'action_horizon': 10, 'action_dim': 32, 'discrete_state_input': False,
            'paligemma_variant': 'gemma_2b', 'action_expert_variant': 'gemma_300m', 'dtype': 'bfloat16'}
W1_TRAIN = {'batch_size': 256, 'fsdp_devices': 4, 'num_train_steps': 30000, 'save_interval': 5000, 'seed': 0}


def freeze_filter(spec=SPEC):
    import flax.nnx as nnx
    import openpi.shared.nnx_utils as nnx_utils
    if spec != SPEC:
        raise ValueError('unknown freeze spec %r (have %r)' % (spec, SPEC))
    return nnx.All(nnx_utils.PathRegex(BACKBONE_REGEX), nnx.Not(nnx_utils.PathRegex(ACTION_EXPERT_REGEX)))


def path_str(path):
    return '/'.join(str(p) for p in path)


def part_of(path):
    """Model part of one parameter path, from its module names only (not from the filter regexes)."""
    path = tuple(str(p) for p in path)
    if path[:2] == ('PaliGemma', 'img'):
        return 'vision'
    if path[:2] == ('PaliGemma', 'llm'):
        if any(p in EXPERT_MODULES for p in path[2:-1]):
            return 'action_expert'
        if path[2] == 'embedder':
            return 'llm_embedding'
        return 'llm'
    if path[0] in HEADS:
        return HEADS[path[0]]
    raise ValueError('unclassified parameter %s' % path_str(path))


def flat(state):
    """{path tuple: VariableState} of an nnx.State (flax 0.10: flat_state() is that dict)."""
    fs = state.flat_state()
    return dict(fs.items()) if hasattr(fs, 'items') else dict(fs)


def split_of(state, filt):
    """(frozen paths, trainable paths, every param path) as the native train.py sees them: frozen = what
    state_map(params, freeze_filter, ...) casts, trainable = TrainConfig.trainable_filter."""
    import flax.nnx as nnx
    every = flat(state.filter(nnx.Param))
    frozen = set(flat(state.filter(filt)))
    trainable = set(flat(state.filter(nnx.All(nnx.Param, nnx.Not(filt)))))
    return frozen, trainable, every


def param_split(model_config, filt):
    """Frozen / trainable parameter split of a model config (abstract: nnx.eval_shape, no memory), by part and by path
    prefix, with the problems found (filter vs part_of disagreement, non-Param state, overlap / gaps)."""
    import flax.nnx as nnx
    import jax
    import numpy as np
    model = nnx.eval_shape(model_config.create, jax.random.key(0))
    state = nnx.state(model)
    frozen, trainable, every = split_of(state, filt)
    problems = []
    others = sorted(path_str(p) for p in flat(state) if p not in every)
    if others:
        problems.append('non-Param state %s' % others[:3])
    if frozen & trainable or (frozen | trainable) != set(every):
        problems.append('frozen and trainable sets overlap or miss parameters')
    parts, prefixes = {}, {}
    for path, var in sorted(every.items()):
        n = int(np.prod(var.value.shape))
        part = part_of(path)
        want_frozen = part in FROZEN_PARTS
        if (path in frozen) != want_frozen:
            problems.append('%s (%s) is %s by the filter' % (path_str(path), part, 'frozen' if path in frozen else 'trainable'))
        side = 'frozen' if path in frozen else 'trainable'
        prefix = ('/'.join(path[:3]) if path[1] == 'img' else '/'.join(path[:-1])) if path[0] == 'PaliGemma' else path[0]
        for table, key in ((parts, part), (prefixes, prefix)):
            rec = table.setdefault(key, {'side': side, 'arrays': 0, 'params': 0})
            if rec['side'] != side:
                rec['side'] = 'mixed'
            rec['arrays'] += 1
            rec['params'] += n
    totals = {s: {'arrays': sum(1 for p in every if (p in frozen) == (s == 'frozen')),
                  'params': sum(int(np.prod(v.value.shape)) for p, v in every.items() if (p in frozen) == (s == 'frozen'))}
              for s in ('frozen', 'trainable')}
    frozen_paths = sorted(path_str(p) for p in frozen)
    out = {'spec': SPEC, 'filter': FILTER_TEXT, 'version': VERSION, 'params': sum(t['params'] for t in totals.values()),
           'arrays': len(every), **totals, 'parts': parts, 'prefixes': prefixes,
           'frozen_paths_sha256': hashlib.sha256('\n'.join(frozen_paths).encode()).hexdigest(),
           'trainable_paths': sorted(path_str(p) for p in trainable), 'problems': problems}
    out['frozen_fraction'] = round(totals['frozen']['params'] / out['params'], 6)
    return out


def split_summary(split):
    """The run.json expected_split: what a run must reproduce exactly."""
    return {k: split[k] for k in ('spec', 'filter', 'version', 'params', 'arrays', 'frozen', 'trainable', 'parts',
                                  'frozen_paths_sha256', 'trainable_paths')}


def check_split(split, expected):
    problems = list(split['problems'])
    for key, want in expected.items():
        if split.get(key) != want:
            problems.append('split %s differs from run.json: %s != %s' % (key, json.dumps(split.get(key))[:200],
                                                                          json.dumps(want)[:200]))
    return problems


def validate(block):
    """The run.json 'freeze' block, or raise: a w1frz run never trains without its prepared freeze record."""
    if not isinstance(block, dict) or block.get('spec') != SPEC or block.get('version') != VERSION:
        raise ValueError('run.json freeze block missing or not %s/%s: %r' % (SPEC, VERSION, str(block)[:200]))
    for key in ('expected_split', 'reference'):
        if not block.get(key):
            raise ValueError('run.json freeze block lacks %s' % key)
    return block


def check_recipe(cfg, max_token_len=None):
    """train_w1.make_train_config's TrainConfig must be the W1 recipe before the freeze filter is added (anything else
    -- another schedule, optimizer, EMA, model variant, an existing freeze filter -- is refused)."""
    import dataclasses
    import flax.nnx as nnx
    problems = []
    if dataclasses.asdict(cfg.lr_schedule) != W1_LR_SCHEDULE or type(cfg.lr_schedule).__name__ != 'CosineDecaySchedule':
        problems.append('lr_schedule %r' % (cfg.lr_schedule,))
    if dataclasses.asdict(cfg.optimizer) != W1_OPTIMIZER or type(cfg.optimizer).__name__ != 'AdamW':
        problems.append('optimizer %r' % (cfg.optimizer,))
    if cfg.ema_decay != W1_EMA:
        problems.append('ema_decay %r' % cfg.ema_decay)
    for key, want in W1_MODEL.items():
        if getattr(cfg.model, key) != want:
            problems.append('model.%s %r' % (key, getattr(cfg.model, key)))
    if max_token_len is not None and cfg.model.max_token_len != max_token_len:
        problems.append('model.max_token_len %r != %r' % (cfg.model.max_token_len, max_token_len))
    for key, want in W1_TRAIN.items():
        if getattr(cfg, key) != want:
            problems.append('%s %r' % (key, getattr(cfg, key)))
    nothing = nnx.Nothing if isinstance(nnx.Nothing, type) else type(nnx.Nothing)
    if not (cfg.freeze_filter is nnx.Nothing or isinstance(cfg.freeze_filter, nothing)):
        problems.append('freeze_filter already set: %r' % (cfg.freeze_filter,))
    return problems


# --------------------------------------------------------------------------------------------- fingerprints


def fingerprint_state(params, filt):
    """{path: [sum, sum of squares] of the leaf's bfloat16 bit patterns mod 2**32} for the frozen leaves of an nnx.State
    of (possibly sharded) jax arrays, plus the paths whose dtype is not bfloat16 (a frozen leaf always is)."""
    import jax
    import jax.numpy as jnp
    leaves = flat(params.filter(filt))
    paths = sorted(leaves)
    arrays = [leaves[p].value for p in paths]
    not_bf16 = [path_str(p) for p, x in zip(paths, arrays) if x.dtype != jnp.bfloat16]
    if not_bf16:
        return None, not_bf16

    def sums(xs):
        out = []
        for x in xs:
            u = jax.lax.bitcast_convert_type(x, jnp.uint16).astype(jnp.uint32)
            out.append(jnp.stack([jnp.sum(u, dtype=jnp.uint32), jnp.sum(u * u, dtype=jnp.uint32)]))
        return jnp.stack(out)

    values = jax.device_get(jax.jit(sums)(arrays))
    return {path_str(p): [int(v[0]), int(v[1])] for p, v in zip(paths, values)}, []


def fingerprint_numpy(array_bf16, block=1 << 26):
    """[sum, sum of squares] mod 2**32 of a numpy bfloat16 array's bit patterns (chunked: <= 0.5 GiB temporaries)."""
    import numpy as np
    bits = np.ascontiguousarray(array_bf16).view(np.uint16).reshape(-1)
    s = q = 0
    for i in range(0, bits.size, block):
        c = bits[i:i + block].astype(np.uint64)
        s += int(c.sum())
        q += int((c * c).sum())
    return [s % 2 ** 32, q % 2 ** 32]


def digest(fp):
    return hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()


def base_reference(params_dir, frozen_paths):
    """Fingerprints of the frozen leaves exactly as a fresh run initializes them: each leaf restored from the init
    checkpoint as a numpy array in its stored dtype (orbax, as weight_loaders.CheckpointWeightLoader ->
    model.restore_params(restore_type=np.ndarray)), cast with numpy astype(bfloat16) (as weight_loaders._merge_params
    casts to the frozen leaf's dtype); one leaf at a time (orbax partial restore)."""
    import jax.numpy as jnp
    import numpy as np
    import orbax.checkpoint as ocp
    out, stored = {}, {}
    with ocp.PyTreeCheckpointer() as ckptr:
        meta = ckptr.metadata(str(params_dir))['params']
        for path in frozen_paths:
            keys = path.split('/')
            node = meta
            for k in keys:
                node = node[k]
            item, args = node, ocp.ArrayRestoreArgs(restore_type=np.ndarray)
            for k in reversed(keys):
                item, args = {k: item}, {k: args}
            got = ckptr.restore(str(params_dir), ocp.args.PyTreeRestore(item={'params': item}, restore_args={'params': args},
                                                                        transforms={}))['params']
            for k in keys:
                got = got[k]
            stored[path] = str(got.dtype)
            out[path] = fingerprint_numpy(np.asarray(got).astype(jnp.bfloat16))
            del got
    return out, stored


def compare(fp, reference, first=None):
    """Problems of one fingerprint against the prepared reference and the run's first record."""
    problems = []
    if reference is not None and fp != reference:
        bad = sorted(k for k in set(fp) | set(reference) if fp.get(k) != reference.get(k))
        problems.append('frozen leaves differ from the bfloat16 pi05_base reference: %s' % bad[:4])
    if first is not None and fp != first:
        bad = sorted(k for k in set(fp) | set(first) if fp.get(k) != first.get(k))
        problems.append('frozen leaves changed since the run\'s first record: %s' % bad[:4])
    return problems
