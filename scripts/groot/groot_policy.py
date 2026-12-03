"""GR00T N1.6 behind the existing Context-for-VLA evaluation protocols.

One server instance serves one fine-tuned GR00T N1.6 checkpoint for one environment and speaks exactly the wire
protocol of the pi0.5 server the unchanged runners already talk to:
  robomme   robomme-eval-v1        as the pi0.5 W1 server       (runner scripts/w1/robomme_eval_w1.py)
  robocasa  robocasa-eval-v1       as the pi0.5 W1 server       (the W1 RoboCasa runner)
  libero    context-vla-libero-v1  as the pi0.5 ladder server   (runner scripts/run_ladder_eval.py)
Same control block ('_context_vla': reset / infer / end, episode keys, chunk indices), same refusals (plain requests,
out-of-order chunks, prompt template, over-budget prompt), same context_audit fields, same reset replies, same
wrong-context Donor (scripts/w1/w1_policy.Donor, imported, not copied), same served chunk shape (10 x 8 | 12 | 7)
of which the runners execute the first 5. Only the policy behind the adapter changes:

  request -> validate (shapes/dtypes as the pi0.5 server) -> [RoboMME: release JPEG q95 round trip, as W1]
          -> GR00T observation {video: {key: (1,1,H,W,3) uint8}, state: {key: (1,1,d) float32},
                                language: {key: [[prompt verbatim]]}}         (IOSpec: runner field <-> GR00T key)
          -> Gr00tPolicy.get_action (checkpoint's own processor: eval image transform, its statistics.json
             normalization, formalize_language must be False, relative->absolute with the request state)
             with the flow-matching initial noise injected explicitly (see ExplicitNoise / noise_for)
          -> {key: (1, H_model, d)} -> runner action vector (IOSpec slices) -> first 10 steps.

Noise (condition-independent, so conditions stay paired; one draw of shape (config.action_horizon,
config.max_action_dim) per chunk, injected in place of the action head's single torch.randn):
  robomme   reset{seed} -> per-episode numpy stream default_rng(seed), one draw per consecutive chunk_index
  robocasa  default_rng(control.noise_seed)          (robocasa_obs.noise_seed of base seed/task/split/episode/chunk)
  libero    default_rng(stable_seed(experiment_seed, task_id, init_id, chunk_index))  (as the pi0.5 LIBERO server)
Prompt budget: max_token_len is the protocol's PaliGemma text budget of the matching pi0.5 runs (RoboMME 120,
RoboCasa/joint 152, LIBERO ladder 200; run.json max_token_len). The RoboCasa runner fits its prompts to it; this
server refuses prompts over it exactly as the pi0.5 servers do when sentencepiece is importable
(identity prompt_budget_enforced). GR00T itself never truncates: tokens_before_truncation counts GR00T's own
text tokens (stub: PaliGemma tokens, else words; audit token_source says which).
Importable without torch/gr00t (StubGroot), so the protocol is testable without a GPU.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import time

import numpy as np

VERSION = 'groot-policy-v1'
FAMILY = 'groot-n1.6'
CONTROL_KEY = '_context_vla'
PROTOCOLS = {'robomme': 'robomme-eval-v1', 'robocasa': 'robocasa-eval-v1', 'libero': 'context-vla-libero-v1'}
ENVS = tuple(PROTOCOLS)
SERVED_HORIZON = 10      # rows served per chunk (the pi0.5 W1/ladder chunk); runners execute the first 5
REPLAN_STEPS = 5
OUTPUT_DIM = {'robomme': 8, 'robocasa': 12, 'libero': 7}
STATE_DIM = {'robomme': 8, 'robocasa': 16, 'libero': 8}
REQUEST_IMAGES = {
    'robomme': {'observation/image': (256, 256, 3), 'observation/wrist_image': (256, 256, 3)},
    'robocasa': {k: (224, 224, 3) for k in ('observation/image', 'observation/wrist_image', 'observation/right_image')},
    'libero': {'observation/image': (224, 224, 3), 'observation/wrist_image': (224, 224, 3)},
}
# Protocol text budget (PaliGemma tokens) of the pi0.5 runs being compared (run.json max_token_len per mode).
PROMPT_BUDGET = {'robomme': 120, 'robocasa': 152, 'joint': 152, 'libero': 200}
MODES = {'robomme': ('robomme',), 'robocasa': ('robocasa',), 'joint': ('robomme', 'robocasa'), 'libero': ('libero',)}
JPEG_QUALITY = 95
LIBERO_CONFIG = 'groot_n16_ladder'   # identity 'config' the LIBERO runner wrapper expects

# Runner field layout <-> GR00T modality keys. state/action: GR00T key -> [start, end) in the runner's
# observation/state vector and in the runner's action vector. LIBERO / RoboMME: the GR00T datasets store
# observation.state / action in the release order, which is the runner order, so modality.json start/end are
# the runner slices. RoboCasa: matched by name (official RoboCasa365 modality.json is in the raw LeRobot order,
# the runner sends robocasa_obs policy order). Regenerated from a dataset's modality.json (see the io spec generation below).
DEFAULT_IO = {
    'libero': {
        'embodiment_tag': 'libero_panda',
        'video': {'image': 'observation/image', 'wrist_image': 'observation/wrist_image'},
        'state': {'x': [0, 1], 'y': [1, 2], 'z': [2, 3], 'roll': [3, 4], 'pitch': [4, 5], 'yaw': [5, 6],
                  'gripper': [6, 8]},
        'action': {'x': [0, 1], 'y': [1, 2], 'z': [2, 3], 'roll': [3, 4], 'pitch': [4, 5], 'yaw': [5, 6],
                   'gripper': [6, 7]},
        'jpeg_quality': 0,
        'source': 'scripts/groot/convert_libero_ladder.py modality_json (LIBERO_PANDA keys, release order)'},
    'robocasa': {
        'embodiment_tag': 'new_embodiment',
        'video': {'robot0_agentview_left': 'observation/image', 'robot0_eye_in_hand': 'observation/wrist_image',
                  'robot0_agentview_right': 'observation/right_image'},
        'state': {'end_effector_position_relative': [0, 3], 'end_effector_rotation_relative': [3, 7],
                  'base_position': [7, 10], 'base_rotation': [10, 14], 'gripper_qpos': [14, 16]},
        'action': {'end_effector_position': [0, 3], 'end_effector_rotation': [3, 6], 'gripper_close': [6, 7],
                   'base_motion': [7, 11], 'control_mode': [11, 12]},
        'jpeg_quality': 0,
        'source': 'scripts/groot/robocasa365_context_config.py (official RoboCasa365 keys), mapped by name onto the '
                  'robocasa_obs policy order the runner sends'},
    'robomme': {
        'embodiment_tag': 'new_embodiment',
        'video': {'front': 'observation/image', 'wrist': 'observation/wrist_image'},
        'state': {'arm': [0, 7], 'gripper': [7, 8]},
        'action': {'arm': [0, 7], 'gripper': [7, 8]},
        'jpeg_quality': JPEG_QUALITY,
        'source': 'scripts/groot/robomme_context_config.py + convert_robomme.py (state/action in release order; arm '
                  'actions RELATIVE to state.arm, gripper ABSOLUTE)'},
}
# LeRobot camera key -> runner image field, for io-spec generation from a dataset's modality.json.
CAMERA_SOURCES = {
    'libero': {'observation.images.image': 'observation/image', 'observation.images.wrist_image': 'observation/wrist_image'},
    'robocasa': {'observation.images.robot0_agentview_left': 'observation/image',
                 'observation.images.robot0_eye_in_hand': 'observation/wrist_image',
                 'observation.images.robot0_agentview_right': 'observation/right_image'},
    'robomme': {'observation.images.front': 'observation/image', 'observation.images.wrist': 'observation/wrist_image'},
}
ROBOCASA_RUNNER_STATE = (('end_effector_position_relative', 3), ('end_effector_rotation_relative', 4),
                         ('base_position', 3), ('base_rotation', 4), ('gripper_qpos', 2))   # robocasa_obs.STATE_KEYS
ROBOCASA_RUNNER_ACTION = (('end_effector_position', 3), ('end_effector_rotation', 3), ('gripper_close', 1),
                          ('base_motion', 4), ('control_mode', 1))                          # robocasa_obs.ACTION_LAYOUT


FAMILIES = ('groot-n1.6', 'gr00t-n1.6')  # run.json model_family (this file) or model (the training preparation)


def run_family(run):
    return run.get('model_family') or run.get('model')


def is_groot(run):
    family = run_family(run)
    return family is None or str(family).lower() in FAMILIES


def run_mode(run, env=None):
    """'mode' (what the evaluation orchestrator reads) or the training preparation's 'env'."""
    return run.get('mode') or run.get('env') or ('libero' if env == 'libero' else None)


def run_condition(run):
    return run.get('condition') or run.get('level')


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(16 << 20), b''):
            h.update(block)
    return h.hexdigest()


def module_sha256(*paths):
    h = hashlib.sha256()
    for p in paths:
        p = pathlib.Path(p)
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


def stable_seed(*parts):
    """libero_conditions.stable_seed (the LIBERO runner verifies the returned noise_seed against it)."""
    payload = json.dumps(parts, separators=(',', ':'), ensure_ascii=True).encode('utf-8')
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], 'big')


def jsonable(obj):
    return json.loads(json.dumps(obj, default=str))


# ---------------------------------------------------------------------------------------------------- io spec


def _partition(slices, dim, what):
    cover = np.zeros(dim, dtype=int)
    for key, (a, b) in slices.items():
        if not (isinstance(a, int) and isinstance(b, int) and 0 <= a < b <= dim):
            raise ValueError('%s slice %s=%s outside [0, %d)' % (what, key, [a, b], dim))
        cover[a:b] += 1
    if not np.all(cover == 1):
        raise ValueError('%s slices %s do not partition [0, %d) exactly' % (what, slices, dim))


class IOSpec:
    """Mapping between the runner's request/response fields and the GR00T checkpoint's modality keys."""

    def __init__(self, env, data, path=None):
        if env not in ENVS:
            raise ValueError('unknown env %r' % env)
        self.env = env
        self.data = jsonable(data)
        self.path = str(path) if path else None
        self.embodiment_tag = str(self.data['embodiment_tag'])
        self.video = dict(self.data['video'])
        self.state = {k: tuple(v) for k, v in self.data['state'].items()}
        self.action = {k: tuple(v) for k, v in self.data['action'].items()}
        self.jpeg_quality = int(self.data.get('jpeg_quality', 0) or 0)
        self.language_key = self.data.get('language_key')
        if set(self.video.values()) != set(REQUEST_IMAGES[env]) or len(self.video) != len(REQUEST_IMAGES[env]):
            raise ValueError('%s io spec video %s must map one GR00T key to each request image %s'
                             % (env, self.video, sorted(REQUEST_IMAGES[env])))
        _partition(self.state, STATE_DIM[env], '%s state' % env)
        _partition(self.action, OUTPUT_DIM[env], '%s action' % env)
        if self.jpeg_quality and env != 'robomme':
            raise ValueError('the release JPEG round trip only exists for RoboMME frames')
        self.sha256 = sha_bytes(json.dumps(self.data, sort_keys=True).encode())

    @classmethod
    def load(cls, env, path=None):
        if path is None:
            return cls(env, DEFAULT_IO[env])
        data = json.loads(pathlib.Path(path).read_text())
        if data.get('env', env) != env:
            raise ValueError('io spec %s is for %s, not %s' % (path, data.get('env'), env))
        return cls(env, data, path)

    def describe(self):
        return {'io_spec': self.path or 'built-in default', 'io_spec_sha256': self.sha256,
                'embodiment_tag': self.embodiment_tag, 'video_map': self.video,
                'state_slices': {k: list(v) for k, v in self.state.items()},
                'action_slices': {k: list(v) for k, v in self.action.items()}, 'jpeg_roundtrip_quality': self.jpeg_quality or None}

    def check_modality(self, modality, statistics=None):
        """Problems (list of str) of this spec against the checkpoint's modality config for its embodiment
        ({'video'|'state'|'action'|'language': {'delta_indices', 'modality_keys', ...}}) and statistics.json."""
        problems = []
        for name, mine in (('video', set(self.video)), ('state', set(self.state)), ('action', set(self.action))):
            theirs = set((modality.get(name) or {}).get('modality_keys') or [])
            if mine != theirs:
                problems.append('%s keys %s != checkpoint %s' % (name, sorted(mine), sorted(theirs)))
        for name in ('video', 'state', 'language'):
            delta = (modality.get(name) or {}).get('delta_indices')
            if delta != [0]:
                problems.append('%s delta_indices %s: the runners send only the current frame/state/prompt' % (name, delta))
        action_delta = (modality.get('action') or {}).get('delta_indices') or []
        if len(action_delta) < SERVED_HORIZON or list(action_delta[:SERVED_HORIZON]) != list(range(SERVED_HORIZON)):
            problems.append('action delta_indices %s: need 0..%d (served chunk)' % (action_delta, SERVED_HORIZON - 1))
        languages = (modality.get('language') or {}).get('modality_keys') or []
        if len(languages) != 1 or (self.language_key and languages != [self.language_key]):
            problems.append('language keys %s (expected exactly one%s)' % (
                languages, ', %s' % self.language_key if self.language_key else ''))
        if statistics is not None:
            for name, slices in (('state', self.state), ('action', self.action)):
                stats = statistics.get(name) or {}
                for key, (a, b) in slices.items():
                    entry = stats.get(key) or {}
                    dim = len(entry.get('min') or entry.get('mean') or [])
                    if dim != b - a:
                        problems.append('%s %s: statistics dim %d != io slice %d' % (name, key, dim, b - a))
        return problems

    def groot_observation(self, request, state, prompt, language_key, jpeg=None):
        """Request -> Gr00tPolicy nested observation (batch 1, one time step)."""
        video = {}
        for key, field in self.video.items():
            image = np.asarray(request[field])
            if jpeg is not None:
                image = jpeg(image)
            video[key] = np.array(image, dtype=np.uint8, copy=True)[None, None]
        states = {key: np.asarray(state[a:b], dtype=np.float32).reshape(1, 1, b - a) for key, (a, b) in self.state.items()}
        return {'video': video, 'state': states, 'language': {language_key: [[prompt]]}}

    def runner_actions(self, actions, horizon=SERVED_HORIZON):
        """{key: (1, H, d)} unnormalized GR00T actions -> (horizon, OUTPUT_DIM) runner vector."""
        out = None
        for key, (a, b) in self.action.items():
            value = np.asarray(actions[key], dtype=np.float32)
            if value.ndim == 3:
                value = value[0]
            if value.ndim != 2 or value.shape[1] != b - a or value.shape[0] < horizon:
                raise ValueError('GR00T action %s has shape %s, expected (>=%d, %d)' % (key, value.shape, horizon, b - a))
            if out is None:
                out = np.zeros((horizon, OUTPUT_DIM[self.env]), np.float32)
            out[:, a:b] = value[:horizon]
        return out


def io_spec_from_modality(env, modality_json, embodiment_tag, language_key=None, jpeg_quality=None):
    """io spec from a converted dataset's meta/modality.json (see DEFAULT_IO for the conventions)."""
    m = json.loads(pathlib.Path(modality_json).read_text()) if not isinstance(modality_json, dict) else modality_json
    video = {}
    for key, entry in m['video'].items():
        original = entry.get('original_key', 'observation.images.' + key)
        field = CAMERA_SOURCES[env].get(original)
        if field is None:
            raise ValueError('cannot map %s camera %s (%s) to a runner image' % (env, key, original))
        video[key] = field
    if env == 'robocasa':
        def by_name(layout, keys, what):
            out, offset = {}, 0
            for name, dim in layout:
                out[name] = [offset, offset + dim]
                offset += dim
            if set(out) != set(keys):
                raise ValueError('%s keys %s are not the runner layout %s' % (what, sorted(keys), sorted(out)))
            return out
        state = by_name(ROBOCASA_RUNNER_STATE, m['state'], 'state')
        action = by_name(ROBOCASA_RUNNER_ACTION, m['action'], 'action')
    else:
        state = {k: [int(v['start']), int(v['end'])] for k, v in m['state'].items()}
        action = {k: [int(v['start']), int(v['end'])] for k, v in m['action'].items()}
    data = {'env': env, 'embodiment_tag': embodiment_tag, 'video': video, 'state': state, 'action': action,
            'jpeg_quality': DEFAULT_IO[env]['jpeg_quality'] if jpeg_quality is None else jpeg_quality,
            'source': str(modality_json) if not isinstance(modality_json, dict) else 'modality dict'}
    if language_key:
        data['language_key'] = language_key
    return IOSpec(env, data)


# ---------------------------------------------------------------------------------------------- checkpoints


def read_checkpoint(checkpoint):
    """Small JSON files of a published GR00T step directory (no weights are read)."""
    ck = pathlib.Path(checkpoint)
    out = {'path': str(ck)}
    for name in ('config.json', 'processor_config.json', 'statistics.json', 'embodiment_id.json',
                 'model.safetensors.index.json', 'transfer-manifest.json'):
        p = ck / name
        out[name] = json.loads(p.read_text()) if p.is_file() else None
    return out


def checkpoint_fingerprint(checkpoint):
    ck = pathlib.Path(checkpoint)
    out = {'checkpoint': str(ck)}
    for key, name in (('config_sha256', 'config.json'), ('processor_config_sha256', 'processor_config.json'),
                      ('statistics_sha256', 'statistics.json'), ('weights_index_sha256', 'model.safetensors.index.json'),
                      ('transfer_manifest_sha256', 'transfer-manifest.json'), ('embodiment_id_sha256', 'embodiment_id.json')):
        p = ck / name
        out[key] = sha_file(p) if p.is_file() else None
    return out


def processor_settings(processor_config):
    kw = (processor_config or {}).get('processor_kwargs') or {}
    keys = ('formalize_language', 'use_percentiles', 'clip_outliers', 'apply_sincos_state_encoding', 'use_relative_action',
            'use_albumentations', 'shortest_image_edge', 'crop_fraction', 'image_target_size', 'image_crop_size',
            'letter_box_transform', 'max_state_dim', 'max_action_dim', 'max_action_horizon', 'model_name')
    return {k: kw.get(k) for k in keys}


def checkpoint_problems(info, io, step=None, allow_formalize=False):
    """Structural checks of a GR00T step directory against an io spec (used by the server and the policy check)."""
    problems = []
    for name in ('config.json', 'processor_config.json', 'statistics.json'):
        if info.get(name) is None:
            problems.append('missing ' + name)
    if problems:
        return problems
    cfg, proc = info['config.json'], info['processor_config.json']
    if cfg.get('model_type') != 'Gr00tN1d6':
        problems.append('config model_type %r is not Gr00tN1d6' % cfg.get('model_type'))
    kw = proc.get('processor_kwargs') or {}
    if kw.get('formalize_language') is not False and not allow_formalize:
        problems.append('processor formalize_language=%r: prompts must reach GR00T verbatim' % kw.get('formalize_language'))
    modality = (kw.get('modality_configs') or {}).get(io.embodiment_tag)
    if modality is None:
        problems.append('processor has no modality config for embodiment %s (has %s)'
                        % (io.embodiment_tag, sorted(kw.get('modality_configs') or {})))
    else:
        stats = (info['statistics.json'] or {}).get(io.embodiment_tag)
        if stats is None:
            problems.append('statistics.json has no entry for %s' % io.embodiment_tag)
        problems += io.check_modality(modality, stats)
        horizon = len((modality.get('action') or {}).get('delta_indices') or [])
        if int(cfg.get('action_horizon', 0)) < horizon:
            problems.append('model action_horizon %s < modality action horizon %d' % (cfg.get('action_horizon'), horizon))
    index = info.get('model.safetensors.index.json')
    if index is not None:
        shards = sorted(set((index.get('weight_map') or {}).values()))
        missing = [s for s in shards if not (pathlib.Path(info['path']) / s).is_file()]
        if missing:
            problems.append('weight shards missing: %s' % missing)
    elif not (pathlib.Path(info['path']) / 'model.safetensors').is_file():
        problems.append('no model.safetensors(.index.json)')
    return problems


def model_shapes(info, io):
    """(noise shape, model action horizon of the embodiment) from config.json + processor modality config."""
    cfg = info.get('config.json') or {}
    kw = (info.get('processor_config.json') or {}).get('processor_kwargs') or {}
    modality = (kw.get('modality_configs') or {}).get(io.embodiment_tag) or {}
    horizon = len((modality.get('action') or {}).get('delta_indices') or []) or 16
    return (int(cfg.get('action_horizon', 50)), int(cfg.get('max_action_dim', 128))), horizon


def stub_for(info, io, mode):
    """StubGroot shaped like the checkpoint (noise shape, horizon, language key) when its JSON files exist."""
    kw = (info.get('processor_config.json') or {}).get('processor_kwargs') or {}
    modality = (kw.get('modality_configs') or {}).get(io.embodiment_tag)
    noise_shape, horizon = model_shapes(info, io)
    language = ((modality or {}).get('language') or {}).get('modality_keys') or [None]
    stub = StubGroot(io, mode, noise_shape=noise_shape, horizon=horizon, language_key=language[0], modality=modality)
    stub.formalize_language = bool(kw.get('formalize_language', False))
    return stub


# ---------------------------------------------------------------------------------------------------- tokens


class PaligemmaCounter:
    """Exact token count of openpi's PaligemmaTokenizer (pi0.5, no discrete state) = w1_data.token_count."""

    def __init__(self, model_path):
        import sentencepiece
        self.path = str(model_path)
        self.sp = sentencepiece.SentencePieceProcessor(model_file=self.path)
        self.sha256 = sha_file(self.path)

    def __call__(self, text):
        cleaned = text.strip().replace('_', ' ').replace('\n', ' ')
        return len(self.sp.encode(cleaned, add_bos=True)) + len(self.sp.encode('\n'))


def try_paligemma(model_path):
    if not model_path or not pathlib.Path(model_path).is_file():
        return None, 'no tokenizer file'
    try:
        return PaligemmaCounter(model_path), None
    except Exception as exc:  # noqa: BLE001  (sentencepiece missing in the GR00T runtime)
        return None, repr(exc)[:200]


# ---------------------------------------------------------------------------------------------------- models


class ExplicitNoise:
    """Within the block, the action head's torch.randn returns the given initial noise (exactly one call, of the
    expected shape); any other torch.randn call raises, so unexpected randomness can never go unnoticed."""

    def __init__(self, torch, noise, shape):
        self.torch, self.noise, self.shape = torch, noise, tuple(shape)
        self.used = 0

    def __enter__(self):
        self.orig = self.torch.randn
        torch = self.torch

        def randn(*args, size=None, dtype=None, device=None, **kwargs):
            shape = size if size is not None else (args[0] if len(args) == 1 and not isinstance(args[0], int) else args)
            shape = tuple(int(s) for s in shape)
            if self.used or shape != self.shape or kwargs.get('generator') is not None:
                raise RuntimeError('unexpected torch.randn%s during GR00T sampling (expected one %s)' % (shape, self.shape))
            self.used += 1
            return torch.as_tensor(self.noise.reshape(shape), dtype=dtype or torch.float32, device=device)

        self.torch.randn = randn
        return self

    def __exit__(self, *exc):
        self.torch.randn = self.orig
        return False


class NoiseHook:
    """Wraps an action head's get_action_with_features so its single torch.randn (the flow-matching initial actions)
    returns self.noise (shape (1, action_horizon, max_action_dim)); counts consumptions. GR00T N1.6 at n1d6 9b37aa1:
    Gr00tN1d6ActionHead.get_action -> get_action_with_features -> torch.randn(size=(B, H, D), dtype, device), then
    num_inference_timesteps deterministic Euler steps; nothing else in inference draws random numbers."""

    def __init__(self, torch, head, noise_shape):
        self.torch, self.shape = torch, (1,) + tuple(int(x) for x in noise_shape)
        self.noise, self.used = None, 0
        original = head.get_action_with_features

        def with_noise(*args, **kwargs):
            if self.noise is None:
                raise RuntimeError('no explicit noise set for this request')
            with ExplicitNoise(torch, self.noise, self.shape) as ctx:
                out = original(*args, **kwargs)
            self.used += ctx.used
            return out

        head.get_action_with_features = with_noise


class GrootModel:
    """Gr00tPolicy (checkpoint's own processor + statistics) with explicit initial noise."""

    kind = 'model'

    def __init__(self, checkpoint, io, device='cuda'):
        import torch
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy
        self.torch = torch
        self.policy = Gr00tPolicy(EmbodimentTag(io.embodiment_tag), str(checkpoint), device=device, strict=True)
        cfg = self.policy.model.config
        self.noise_shape = (int(cfg.action_horizon), int(cfg.max_action_dim))
        mc = self.policy.modality_configs
        self.horizon = len(mc['action'].delta_indices)
        self.language_key = self.policy.language_key
        self.modality = {name: {'delta_indices': list(c.delta_indices), 'modality_keys': list(c.modality_keys)}
                         for name, c in mc.items()}
        proc = self.policy.processor
        self.formalize_language = bool(proc.formalize_language)
        self.tokenizer = getattr(getattr(proc, 'processor', None), 'tokenizer', None)
        self.hook = NoiseHook(torch, self.policy.model.action_head, self.noise_shape)
        self.device = str(device)

    def text_tokens(self, text):
        if self.tokenizer is None:
            return None
        return len(self.tokenizer(text, add_special_tokens=False)['input_ids'])

    def sample(self, observation, noise):
        torch = self.torch
        self.hook.noise = np.asarray(noise, dtype=np.float32).reshape(self.noise_shape)
        before = self.hook.used
        started = time.perf_counter()
        try:
            actions, _ = self.policy.get_action(observation)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        finally:
            self.hook.noise = None
        if self.hook.used != before + 1:
            raise RuntimeError('explicit noise was not consumed exactly once (%d)' % (self.hook.used - before))
        return actions, (time.perf_counter() - started) * 1000


class StubGroot:
    """No-weights stand-in with the I/O of GrootModel (CPU checks only; identity says stub_model=true).
    zeros: all-zero actions; noise: the injected noise's first columns (so pairing is visible in the actions);
    fixture: self.fixture(observation, noise) -> {key: (1, H, d)}."""

    kind = 'stub'

    def __init__(self, io, mode, noise_shape=(50, 128), horizon=16, language_key=None, modality=None):
        self.io, self.mode = io, mode
        self.noise_shape, self.horizon = tuple(noise_shape), int(horizon)
        self.language_key = language_key or 'annotation.human.action.task_description'
        self.modality = modality
        self.formalize_language = False
        self.fixture = None
        self.calls = []

    def text_tokens(self, text):
        return None

    def sample(self, observation, noise):
        started = time.perf_counter()
        noise = np.asarray(noise, dtype=np.float32).reshape(self.noise_shape)
        self.calls.append(observation)
        if self.mode == 'fixture':
            actions = self.fixture(observation, noise)
        else:
            actions, col = {}, 0
            for key, (a, b) in sorted(self.io.action.items(), key=lambda kv: kv[1][0]):
                d = b - a
                value = noise[:self.horizon, col:col + d] if self.mode == 'noise' else np.zeros((self.horizon, d), np.float32)
                actions[key] = np.asarray(value, np.float32)[None]
                col += d
        return actions, (time.perf_counter() - started) * 1000


# ---------------------------------------------------------------------------------------------------- adapter


def robocasa_split_key(key, control):
    parts = str(key).split('|')
    if len(parts) != 3:
        raise ValueError('robocasa episode_key %r is not task|split|name' % key)
    return parts[0], parts[2], int(control.get('chunk_index', 0)) * int(control.get('replan_steps', REPLAN_STEPS))


class GrootAdapter:
    """Websocket adapter for one environment: control protocol, audits, noise, probes (W1Adapter / ConditionPolicy)."""

    def __init__(self, env, io, model, condition, budget, counter=None, probe=None, donor=None, allow_truncation=False,
                 w1_policy=None):
        if env not in ENVS:
            raise ValueError('unknown env ' + str(env))
        self.env, self.io, self.model = env, io, model
        self.counter, self.budget = counter, int(budget)
        self.allow_truncation = allow_truncation
        self.protocol = PROTOCOLS[env]
        self.wp = w1_policy  # scripts/w1/w1_policy module (template audit, Donor): robomme / robocasa
        if env != 'libero':
            if w1_policy is None:
                raise ValueError('robomme/robocasa need scripts/w1/w1_policy.py (template audit, Donor)')
            condition = w1_policy.wd.canonical_condition(condition)
        self.condition = condition
        self.probe, self.donor = probe, donor
        if probe == 'wrong' and (donor is None or env == 'libero'):
            raise ValueError('probe wrong needs a donor release (robomme/robocasa only)')
        self.jpeg = None
        if io.jpeg_quality:
            q = io.jpeg_quality
            self.jpeg = lambda image: w1_policy.jpeg_roundtrip(image, q)
        self.episodes = {}          # robomme: key -> {rng, chunks, seed};  libero: key -> True
        self.requests = self.resets = 0
        self.audit_log = None
        self._served = {}
        self.last_observation = None

    # -- audits
    def tokens(self, text):
        """(GR00T-or-fallback token count, its source, PaliGemma count or None)."""
        pali = self.counter(text) if self.counter is not None else None
        groot = self.model.text_tokens(text)
        if groot is not None:
            return groot, 'groot', pali
        if pali is not None:
            return pali, 'paligemma', pali
        return len(text.split()), 'words', pali

    def audit_template(self, prompt):
        wp, wd = self.wp, self.wp.wd
        parsed = (wp.split_prompt_w2(prompt, self.env, wp.SUBGOAL_LINE_W2.get((self.env, self.condition), 'subgoal'))
                  if self.condition in wd.W2_TEXT_CONDITIONS else wd.split_prompt(prompt))
        want = wp.expected_fields(self.condition)
        problems = []
        if parsed['order'] != want or parsed['extra']:
            problems.append('prompt fields %s (+%d extra lines), served condition %s expects %s'
                            % (parsed['order'], len(parsed['extra']), self.condition, want))
        if not parsed['instruction'].strip():
            problems.append('empty instruction line')
        return problems

    def budget_audit(self, prompt):
        tokens, source, pali = self.tokens(prompt)
        truncated = pali is not None and pali > self.budget
        return {'tokens': tokens, 'token_source': source, 'paligemma_tokens': pali, 'max_token_len': self.budget,
                'prompt_budget_enforced': self.counter is not None, 'truncated': truncated,
                'tokens_before_truncation': tokens}

    # -- request handling
    def validate(self, obs):
        missing = (set(REQUEST_IMAGES[self.env]) | {'observation/state', 'prompt'}) - set(obs)
        if missing:
            raise ValueError('request lacks %s' % sorted(missing))
        for k, shape in REQUEST_IMAGES[self.env].items():
            image = np.asarray(obs[k])
            if image.shape != shape or image.dtype != np.uint8:
                raise ValueError('%s is %s %s, expected %s uint8' % (k, image.shape, image.dtype, shape))
        state = np.asarray(obs['observation/state'], dtype=np.float32)
        if state.shape != (STATE_DIM[self.env],) or not np.all(np.isfinite(state)):
            raise ValueError('observation/state shape %s (expected %d finite values)' % (state.shape, STATE_DIM[self.env]))
        prompt = obs['prompt'] if isinstance(obs['prompt'], str) else np.asarray(obs['prompt']).item()
        if not isinstance(prompt, str):
            raise ValueError('prompt must be a string')
        if self.env != 'libero' and not prompt.strip():  # LIBERO L0 is the empty string (ladder server accepts it)
            raise ValueError('prompt must be a non-empty string')
        return prompt, state

    def noise_for(self, control, key):
        shape = self.model.noise_shape
        if self.env == 'robomme':
            state = self.episodes.get(key)
            if state is None:
                raise ValueError('Episode %s was not reset on this server' % key)
            chunk = int(control['chunk_index'])
            if chunk != state['chunks']:
                raise ValueError('chunk_index %d out of order (expected %d)' % (chunk, state['chunks']))
            state['chunks'] += 1
            noise = state['rng'].standard_normal(shape).astype(np.float32)
            return noise, {'seed': state['seed'], 'chunk_index': chunk}
        if self.env == 'robocasa':
            if control.get('noise_seed') is None:
                raise ValueError('robocasa infer without noise_seed (runner must use --noise seeded)')
            seed = int(control['noise_seed'])
            return (np.random.default_rng(seed).standard_normal(shape).astype(np.float32),
                    {'noise_seed': seed, 'chunk_index': control.get('chunk_index')})
        seed = stable_seed(int(control['experiment_seed']), int(control['task_id']), int(control['init_id']),
                           int(control['chunk_index']))
        return np.random.default_rng(seed).standard_normal(shape).astype(np.float32), {'noise_seed': seed}

    def infer(self, incoming):
        obs = dict(incoming)
        control = obs.pop(CONTROL_KEY, None)
        if not isinstance(control, dict) or control.get('protocol') != self.protocol:
            if self.env == 'libero':
                raise ValueError('Experiment protocol required; use run_libero_condition_pilot.py')
            raise ValueError('GR00T %s server needs the %s control block (unpaired plain requests are refused)'
                             % (self.env, self.protocol))
        command, key = control.get('command'), str(control.get('episode_key'))
        if command == 'reset':
            return self._reset(control, key)
        if command == 'end' and self.env == 'robomme':
            self.episodes.pop(key, None)
            return {'end_ok': True, 'episode_key': key}
        if command != 'infer':
            raise ValueError('Unknown command %r' % command)
        if self.env == 'libero':
            return self._infer_libero(obs, control, key)
        return self._infer_w1(obs, control, key)

    def _reset(self, control, key):
        self.resets += 1
        if self.env == 'robomme':
            seed = int(control.get('seed', 42))
            self.episodes[key] = {'rng': np.random.default_rng(seed), 'chunks': 0, 'seed': seed}
            while len(self.episodes) > 4096:
                self.episodes.pop(next(iter(self.episodes)))
            return {'reset_ok': True, 'episode_key': key, 'seed': seed, 'protocol': self.protocol,
                    'context_audit': {'reset': True, 'episode_key': key}}
        if self.env == 'robocasa':
            return {'context_audit': {'reset': True, 'episode_key': key, 'protocol': self.protocol, 'resets': self.resets}}
        self.episodes[key] = True
        while len(self.episodes) > 65536:
            self.episodes.pop(next(iter(self.episodes)))
        return {'context_audit': {'reset': True, 'episode_key': key, 'reset_count': self.resets, 'protocol': self.protocol,
                                  'pairing': 'explicit condition-independent noise per task/init/chunk'}}

    def _sample(self, obs, prompt, state, noise):
        language = self.io.language_key or self.model.language_key
        observation = self.io.groot_observation(obs, state, prompt, language, jpeg=self.jpeg)
        self.last_observation = observation
        actions, model_ms = self.model.sample(observation, noise)
        served = self.io.runner_actions(actions)
        if served.shape != (SERVED_HORIZON, OUTPUT_DIM[self.env]) or not np.all(np.isfinite(served)):
            raise ValueError('unexpected action chunk %s' % (served.shape,))
        return served, model_ms

    def _infer_w1(self, obs, control, key):
        started = time.perf_counter()
        prompt, state = self.validate(obs)
        audit = {'condition': self.condition, 'template_problems': self.audit_template(prompt),
                 **self.budget_audit(prompt), 'episode_key': key, 'chunk_index': control.get('chunk_index'),
                 'probe': self.probe, 'model_family': FAMILY}
        if audit['template_problems']:
            return {'error': 'prompt_template', 'context_audit': audit}
        if self.probe == 'wrong':
            if self.env == 'robomme':
                task, episode, step = str(control.get('task')), str(control.get('episode')), int(control.get('step', 0))
            else:
                task, episode, step = robocasa_split_key(key, control)
            prompt, info = self.donor.apply(prompt, task, episode, step)
            audit['wrong_context'] = dict(info, received_sha256=sha_bytes(obs['prompt'].encode()
                                                                           if isinstance(obs['prompt'], str) else b''),
                                          served_prompt=prompt)
            audit.update(self.budget_audit(prompt))
            if self.audit_log is not None:
                digest = sha_bytes(prompt.encode())[:16]
                if self._served.get(key) != digest:
                    self._served[key] = digest
                    while len(self._served) > 4096:
                        self._served.pop(next(iter(self._served)))
                    self.audit_log.write(json.dumps({'t': round(time.time(), 3), 'episode_key': key, 'task': task,
                                                     'episode': episode, 'step': step,
                                                     'chunk_index': control.get('chunk_index'), **info,
                                                     'served_prompt': prompt}) + '\n')
                    self.audit_log.flush()
        if audit['truncated'] and not self.allow_truncation:
            return {'error': 'prompt_truncated', 'context_audit': audit}
        noise, noise_info = self.noise_for(control, key)
        audit.update(noise_info, noise_sha256=sha_bytes(np.ascontiguousarray(noise).tobytes())[:16],
                     noise_shape=list(noise.shape), served_text_sha256=sha_bytes(prompt.encode())[:16])
        actions, model_ms = self._sample(obs, prompt, state, noise)
        self.requests += 1
        return {'actions': actions, 'state': state, 'server_timing': {'infer_ms': (time.perf_counter() - started) * 1000},
                'policy_timing': {'infer_ms': model_ms}, 'context_audit': audit}

    def _infer_libero(self, obs, control, key):
        if key not in self.episodes:
            raise ValueError('Missing episode reset for this server instance')
        started = time.perf_counter()
        prompt, state = self.validate(obs)
        audit = {'prompt': prompt, **self.budget_audit(prompt), 'tokens_after_truncation': None,
                 'episode_key': key, 'chunk_index': int(control['chunk_index']), 'protocol': self.protocol,
                 'model_family': FAMILY}
        audit['tokens_after_truncation'] = audit['tokens']
        if audit['truncated'] and not self.allow_truncation:
            return {'error': 'prompt_truncated', 'context_audit': audit}
        noise, noise_info = self.noise_for(control, key)
        audit.update(noise_info, noise_sha256=hashlib.sha256(noise.tobytes()).hexdigest(), noise_shape=list(noise.shape))
        actions, model_ms = self._sample(obs, prompt, state, noise)
        self.requests += 1
        return {'actions': actions, 'state': state, 'server_timing': {'infer_ms': (time.perf_counter() - started) * 1000},
                'policy_timing': {'infer_ms': model_ms}, 'context_audit': audit}


# --------------------------------------------------------------------------------------------------- identity


def noise_description(env, shape):
    shape = '(%d, %d)' % tuple(shape)
    return {'robomme': 'per-episode numpy default_rng(reset seed), one standard_normal%s draw per consecutive chunk' % shape,
            'robocasa': 'numpy default_rng(control.noise_seed).standard_normal%s' % shape,
            'libero': 'numpy default_rng(stable_seed(seed, task, init, chunk)).standard_normal%s; condition and '
                      'checkpoint excluded' % shape}[env]


def describe(env, run, step, checkpoint, adapter, model, io, settings, budget_source):
    """Server identity (websocket metadata 'context_vla'). Field names follow the pi0.5 servers so the unchanged
    runners' identity checks apply; openpi-specific flags carry their literal meaning for a GR00T server
    (no discrete state tokens, no openpi quantile Normalize) and the GR00T settings are listed beside them."""
    stub = model.kind == 'stub'
    ident = {
        'protocol': PROTOCOLS[env], 'model_family': FAMILY, 'variant': 'groot-n16', 'version': VERSION, 'env': env,
        'run_id': run.get('run_id'), 'mode': run_mode(run, env), 'train_condition': run_condition(run),
        'seed': run.get('seed'), 'subset': run.get('subset'), 'step': int(step), 'eval_condition': adapter.condition,
        'probe': adapter.probe, **checkpoint_fingerprint(checkpoint),
        'action_horizon': SERVED_HORIZON, 'model_action_horizon': model.horizon, 'noise_shape': list(model.noise_shape),
        'output_action_dim': OUTPUT_DIM[env], 'replan_steps_expected': REPLAN_STEPS,
        'max_token_len': adapter.budget, 'max_token_len_unit': 'PaliGemma tokens (protocol text budget of the '
                                                                'matching pi0.5 runs; GR00T never truncates)',
        'max_token_len_source': budget_source, 'prompt_budget_enforced': adapter.counter is not None,
        'paligemma_tokenizer_sha256': getattr(adapter.counter, 'sha256', None),
        'discrete_state_input': False, 'state_input': 'groot state encoder (per-key, checkpoint statistics)',
        'use_quantile_norm': False, 'normalization': 'groot statistics.json (%s)' % (
            'q01/q99 percentiles' if settings.get('use_percentiles') else 'min/max') + ' -> [-1, 1]',
        'groot_processor': settings, 'formalize_language': model.formalize_language,
        'language_key': io.language_key or model.language_key, 'prompt': 'verbatim to the GR00T processor',
        'weights_frozen': True, 'stub_model': stub, 'stub_mode': getattr(model, 'mode', None),
        'noise': noise_description(env, model.noise_shape), **io.describe(),
        'image_preprocessing': ('release JPEG q%d round trip, then the checkpoint processor eval transform'
                                % io.jpeg_quality if io.jpeg_quality else
                                'runner frames as sent (224 resize_with_pad), then the checkpoint processor eval transform'),
        'openpi_flags_note': 'use_quantile_norm/discrete_state_input are openpi flags: literally false for GR00T; '
                             'GR00T normalization is in normalization/groot_processor'}
    if env == 'robocasa':
        ident.update(w1=True, w1_flag_note='W1 robocasa-eval-v1 framing (10-step served chunk, max_token_len budget); '
                                           'the model family is GR00T N1.6')
    if env == 'libero':
        ident.update(config=LIBERO_CONFIG, pairing='numpy.PCG64 float32 noise from SHA256(seed, task, init, chunk); '
                                                   'condition and checkpoint excluded', action_dim=OUTPUT_DIM[env],
                     norm_stats_sha256=ident['statistics_sha256'])
    return jsonable(ident)
