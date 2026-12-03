"""X-VLA behind the existing Context-for-VLA evaluation protocols (2026-10-06; scripts/xvla/EVAL_DESIGN.md). A copy of
scripts/hyvla/hyvla_policy.py (itself after scripts/starvla/starvla_policy.py and scripts/groot/groot_policy.py) with the
model swapped and Hy's history buffer removed (X-VLA sees the current frame only).

One server instance serves one published X-VLA checkpoint for one environment and speaks exactly the wire protocol
of the pi0.5 server the unchanged runners already talk to:
  robomme   robomme-eval-v1        (runner scripts/w1/robomme_eval_w1.py)
  robocasa  robocasa-eval-v1       (runner scripts/w1/robocasa_eval.py, W1 mode: action_horizon 10 at the handshake)
  libero    context-vla-libero-v1  (runner scripts/run_ladder_eval.py via run_ladder_eval_xvla.py)
Same control block ('_context_vla': reset / infer / end), refusals, context_audit fields, reset replies, Donor; served
chunk 10 x D (RoboMME: max(10, E) x 8) of which the runner executes E (the bundle/plan setting `exec_steps`; default 5
everywhere = 0.25 s at 20 Hz; RoboMME may be raised to the whole 30-step chunk = 1.5 s after the paired diagnostic).

  request -> validate -> [template/budget audits, wrong-probe Donor] -> [RoboMME: release JPEG q95 round trip, as W1]
          -> resize_with_pad 224 (no-op for the 224 LIBERO/RoboCasa runner frames, 256->224 bilinear for RoboMME: the
             training resize) -> X-VLA (views main first, third view zero/masked when absent; verbatim prompt; zero
             proprio; the paired initial noise (H, D) passed explicitly as x1 of the Euler loop)
          -> normalized (H, D) -> z-score inverse with the checkpoint's statistics -> RoboMME: arm + current joints
          -> first `served` rows.
Noise (condition-independent; one draw of shape (H, D) = (30, action dim) per chunk):
  robomme   reset{seed} -> per-episode numpy default_rng(seed), one draw per consecutive chunk_index
  robocasa  default_rng(control.noise_seed)
  libero    default_rng(stable_seed(experiment_seed, task_id, init_id, chunk_index))
Importable without torch (StubXVLA), so the protocol is testable on the dev host.

+blind (2026-11-05; a project note; this file = scripts/xvla/xvla_policy.py sha256
1cd477cb... plus the lines marked '+blind', shipped as scripts/xvla/xvla_policy.py of the eval bundle
xvlad-eval-bundle-v1-u1-v5-dyn1-blind1 together with cvla_xvla_blind.py): the adapter is blind when the served model's
checkpoint sidecar carries the +blind record (cvla_xvla_blind.sidecar_spec: recipe "blind" + data_version
'...+xvla-blind-v1', written by the blind trainer). model_images() then replaces every runner image by the constant
cvla_xvla_blind.blank() (uint8 224 x 224 x 3 zeros) after the JPEG step and before resize_with_pad, i.e. at the point
where training replaces the raw camera frame; the view list, prompt, noise, audits and protocol are unchanged.
describe() refuses a server whose run.json and checkpoint sidecar disagree on +blind (a stub model has no sidecar and
is never blind). A checkpoint without the record is served exactly as by scripts/xvla/xvla_policy.py.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import time

import numpy as np

import cvla_xvla_blind as xblind  # +blind (2026-11-05): numpy-only module next to this file

VERSION = 'xvla-policy-v1'
FAMILIES = ('x-vla',)
CONTROL_KEY = '_context_vla'
PROTOCOLS = {'robomme': 'robomme-eval-v1', 'robocasa': 'robocasa-eval-v1', 'libero': 'context-vla-libero-v1'}
ENVS = tuple(PROTOCOLS)
SERVED_HORIZON = 10  # runner handshake (LIBERO, RoboCasa W1); RoboMME may serve up to the model horizon
EXEC_STEPS = {'libero': 5, 'robocasa': 5, 'robomme': 5}
CONTROL_HZ = 20
OUTPUT_DIM = {'robomme': 8, 'robocasa': 12, 'libero': 7}
STATE_DIM = {'robomme': 8, 'robocasa': 16, 'libero': 8}
REQUEST_IMAGES = {
    'robomme': {'observation/image': (256, 256, 3), 'observation/wrist_image': (256, 256, 3)},
    'robocasa': {k: (224, 224, 3) for k in ('observation/image', 'observation/wrist_image', 'observation/right_image')},
    'libero': {'observation/image': (224, 224, 3), 'observation/wrist_image': (224, 224, 3)},
}
PROMPT_BUDGET = {'robomme': 120, 'robocasa': 152, 'joint': 152, 'libero': 200}
MODES = {'robomme': ('robomme',), 'robocasa': ('robocasa',), 'joint': ('robomme', 'robocasa'), 'libero': ('libero',)}
JPEG_QUALITY = 95
IMAGE_SIZE = 224
LIBERO_CONFIG = 'xvla_ladder'
# runner image fields in the training camera order (cvla_xvla_data.ENV_SPEC cameras = pi0.5's base / left wrist /
# right wrist order; the first one is X-VLA's main view) and the runner state slices added back to relative action dims
IO = {
    'libero': {'images': ['observation/image', 'observation/wrist_image'], 'relative': {}, 'jpeg_quality': 0},
    'robomme': {'images': ['observation/image', 'observation/wrist_image'], 'relative': {'arm': [0, 7]},
                'jpeg_quality': JPEG_QUALITY},
    'robocasa': {'images': ['observation/image', 'observation/wrist_image', 'observation/right_image'], 'relative': {},
                 'jpeg_quality': 0},
}
CAMERAS = {'libero': ('image', 'wrist_image'), 'robomme': ('front', 'wrist'),
           'robocasa': ('agentview_left', 'eye_in_hand', 'agentview_right')}


def run_family(run):
    return run.get('model_family') or run.get('model')


def is_xvla(run):
    family = run_family(run)
    return family is not None and str(family).lower() in FAMILIES


def run_mode(run, env=None):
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


def resize_with_pad(image, height=IMAGE_SIZE, width=IMAGE_SIZE):
    """= cvla_xvla_data.resize_with_pad (openpi_client.image_tools.resize_with_pad, PIL bilinear)."""
    from PIL import Image
    image = np.asarray(image)
    if image.shape[:2] == (height, width):
        return image
    pil = Image.fromarray(image)
    cur_width, cur_height = pil.size
    ratio = max(cur_width / width, cur_height / height)
    rh, rw = int(cur_height / ratio), int(cur_width / ratio)
    resized = pil.resize((rw, rh), resample=Image.BILINEAR)
    zero = Image.new(resized.mode, (width, height), 0)
    zero.paste(resized, (max(0, int((width - rw) / 2)), max(0, int((height - rh) / 2))))
    return np.asarray(zero)


# ---------------------------------------------------------------------------------------------- checkpoints


SIDECAR = 'cvla_xvla.json'
STATS_NAME = 'cvla_action_stats.json'
REQUIRED = ('config.json', 'model.safetensors', SIDECAR, STATS_NAME, 'tokenizer.json')


def read_checkpoint(step_dir):
    """Small files of a published X-VLA step directory (no weights read)."""
    step_dir = pathlib.Path(step_dir)
    out = {'path': str(step_dir), 'files': {n: (step_dir / n).is_file() for n in REQUIRED}, 'manifest': None}
    for key, name in (('sidecar', SIDECAR), ('stats', STATS_NAME), ('config', 'config.json')):
        p = step_dir / name
        out[key] = json.loads(p.read_text()) if p.is_file() else None
    if out['config']:
        out['config'] = {k: v for k, v in out['config'].items() if k != 'florence_config'}
    p = step_dir / 'transfer-manifest.json'
    if p.is_file():
        out['manifest'] = json.loads(p.read_text())
    return out


def checkpoint_fingerprint(step_dir):
    step_dir = pathlib.Path(step_dir)
    out = {'checkpoint': str(step_dir)}
    for key, name in (('config_sha256', 'config.json'), ('sidecar_sha256', SIDECAR), ('statistics_sha256', STATS_NAME),
                      ('transfer_manifest_sha256', 'transfer-manifest.json')):
        p = step_dir / name
        out[key] = sha_file(p) if p.is_file() else None
    manifest = step_dir / 'transfer-manifest.json'
    if manifest.is_file():
        files = json.loads(manifest.read_text())['files']
        out['weights_sha256'] = next((f['sha256'] for f in files if f['path'] == 'model.safetensors'), None)
    return out


def checkpoint_problems(info, env, exec_steps=None):
    """Structural checks of a published X-VLA step directory for env (and the serving E)."""
    problems = ['missing ' + n for n, ok in info['files'].items() if not ok]
    if problems:
        return problems
    side, cfg, stats = info['sidecar'], info['config'], info['stats']
    if side.get('env') != env:
        problems.append('checkpoint trained on %r, served for %s' % (side.get('env'), env))
    if int(side.get('action_dim', 0)) != OUTPUT_DIM[env]:
        problems.append('action_dim %s != %d' % (side.get('action_dim'), OUTPUT_DIM[env]))
    if int(side.get('horizon', 0)) < SERVED_HORIZON or int(cfg.get('num_actions', 0)) != int(side.get('horizon', -1)):
        problems.append('horizon %s / num_actions %s (served %d)' % (side.get('horizon'), cfg.get('num_actions'),
                                                                    SERVED_HORIZON))
    if side.get('state_input', '').split(' ')[0] != 'zeros':
        problems.append('state input %r (these runs take none)' % side.get('state_input'))
    if list(side.get('cameras') or []) != list(CAMERAS[env]):
        problems.append('cameras %s, expected %s' % (side.get('cameras'), CAMERAS[env]))
    want_delta = IO[env]['relative'].get('arm')
    if (side.get('delta_dims') or None) != (want_delta or None):
        problems.append('delta dims %s, expected %s' % (side.get('delta_dims'), want_delta))
    if stats is None or np.asarray(stats.get('mean')).shape != (int(side.get('horizon', 0)), OUTPUT_DIM[env]):
        problems.append('action statistics shape %s' % (None if stats is None else np.asarray(stats.get('mean')).shape,))
    if exec_steps is not None:
        e = int(exec_steps)
        served = max(SERVED_HORIZON, e) if env == 'robomme' else SERVED_HORIZON
        if e < 1 or e > served or e > int(side.get('horizon', 0)):
            problems.append('exec steps %d incompatible with served %d / horizon %s' % (e, served, side.get('horizon')))
    return problems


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
    except Exception as exc:  # noqa: BLE001
        return None, repr(exc)[:200]


# ---------------------------------------------------------------------------------------------------- models


class XVLAModel:
    """A published X-VLA checkpoint (xvla_model.load_published) with explicit initial noise."""

    kind = 'model'

    def __init__(self, step_dir, env, device='cuda', autocast=True):
        import torch
        import xvla_model as xm
        self.torch, self.xm = torch, xm
        self.policy, self.sidecar, self.stats = xm.load_published(step_dir, device=device)
        self.horizon = int(self.sidecar['horizon'])
        self.action_dim = int(self.sidecar['action_dim'])
        self.noise_shape = (self.horizon, self.action_dim)
        self.tokenizer = self.policy.tokenizer
        self.max_text_tokens = int(self.sidecar['max_text_tokens'])
        self.device = str(device)
        self.num_steps = int(self.sidecar.get('denoise_steps', 10))
        self.autocast = bool(autocast)

    def text_tokens(self, text):
        return self.xm.text_tokens(self.tokenizer, text)

    def sample(self, views, prompt, noise):
        """views: [uint8 (224, 224, 3) per camera, main first]; returns normalized (H, D) and the model milliseconds."""
        torch = self.torch
        started = time.perf_counter()
        normalized = self.xm.sample_chunk(self.policy, views, prompt, np.asarray(noise, np.float32).reshape(self.noise_shape),
                                          steps=self.num_steps, autocast=self.autocast)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return normalized, (time.perf_counter() - started) * 1000

    def unnormalize(self, normalized):
        h = normalized.shape[0]
        mean = np.asarray(self.stats['mean'], np.float64)[:h]
        std = np.asarray(self.stats['std'], np.float64)[:h]
        return (np.asarray(normalized, np.float64) * (std + 1e-8) + mean).astype(np.float32)


class StubXVLA:
    """No-weights stand-in with the I/O of XVLAModel (CPU checks; identity stub_model=true). zeros: zero actions; noise:
    the injected noise itself (clipped) as normalized actions; fixture: self.fixture(views, prompt, noise)."""

    kind = 'stub'

    def __init__(self, env, mode, horizon=30, statistics=None):
        self.env, self.mode = env, mode
        self.horizon = int(horizon)
        self.action_dim = OUTPUT_DIM[env]
        self.noise_shape = (self.horizon, self.action_dim)
        self.stats = statistics
        self.fixture = None
        self.calls = []
        self.max_text_tokens = 256
        self.num_steps = 0
        self.autocast = False
        self.sidecar = {'horizon': horizon, 'stub': True}

    def text_tokens(self, text):
        return None

    def sample(self, views, prompt, noise):
        started = time.perf_counter()
        noise = np.asarray(noise, np.float32).reshape(self.noise_shape)
        self.calls.append({'views': views, 'prompt': prompt, 'noise': noise})
        if self.mode == 'fixture':
            actions = self.fixture(views, prompt, noise)
        elif self.mode == 'noise':
            actions = np.clip(noise, -1, 1)
        else:
            actions = np.zeros((self.horizon, self.action_dim), np.float32)
        return np.asarray(actions, np.float32), (time.perf_counter() - started) * 1000

    def unnormalize(self, normalized):
        if not self.stats:
            return np.asarray(normalized, np.float32)
        h = normalized.shape[0]
        return (np.asarray(normalized, np.float64) * (np.asarray(self.stats['std'])[:h] + 1e-8)
                + np.asarray(self.stats['mean'])[:h]).astype(np.float32)


# ---------------------------------------------------------------------------------------------------- adapter


def robocasa_split_key(key, control):
    parts = str(key).split('|')
    if len(parts) != 3:
        raise ValueError('robocasa episode_key %r is not task|split|name' % key)
    return parts[0], parts[2], int(control.get('chunk_index', 0)) * int(control.get('replan_steps', EXEC_STEPS['robocasa']))


class XVLAAdapter:
    """Websocket adapter for one environment: control protocol, audits, noise, probes, per-episode bookkeeping."""

    def __init__(self, env, model, condition, budget, exec_steps, counter=None, probe=None, donor=None,
                 allow_truncation=False, w1_policy=None, served_horizon=None):
        if env not in ENVS:
            raise ValueError('unknown env ' + str(env))
        self.env, self.model = env, model
        self.io = IO[env]
        self.counter, self.budget = counter, int(budget)
        self.allow_truncation = allow_truncation
        self.protocol = PROTOCOLS[env]
        self.exec_steps = int(exec_steps)
        # served rows: 10 (the LIBERO and RoboCasa W1 handshakes require it); RoboMME (no handshake check, the runner
        # executes exec_horizon rows of whatever is served) serves max(10, E) so E up to the model horizon (30) works
        self.served = int(served_horizon or (max(SERVED_HORIZON, self.exec_steps) if env == 'robomme' else SERVED_HORIZON))
        if env != 'robomme' and self.served != SERVED_HORIZON:
            raise ValueError('%s runners require a %d-row chunk' % (env, SERVED_HORIZON))
        if not (1 <= self.exec_steps <= self.served <= int(model.horizon)):
            raise ValueError('exec steps %d / served %d incompatible with model horizon %d'
                             % (self.exec_steps, self.served, model.horizon))
        self.wp = w1_policy
        if env != 'libero':
            if w1_policy is None:
                raise ValueError('robomme/robocasa need scripts/w1/w1_policy.py (template audit, Donor)')
            condition = w1_policy.wd.canonical_condition(condition)
        self.condition = condition
        self.probe, self.donor = probe, donor
        if probe == 'wrong' and (donor is None or env == 'libero'):
            raise ValueError('probe wrong needs a donor release (robomme/robocasa only)')
        self.jpeg = None
        if self.io['jpeg_quality']:
            q = self.io['jpeg_quality']
            self.jpeg = lambda image: w1_policy.jpeg_roundtrip(image, q)
        self.episodes = {}
        self.requests = self.resets = 0
        self.audit_log = None
        self._served = {}
        self.last_input = None
        self.blind = xblind.sidecar_spec(getattr(model, 'sidecar', None))  # +blind: None unless the checkpoint is +blind

    # -- audits
    def tokens(self, text):
        pali = self.counter(text) if self.counter is not None else None
        own = self.model.text_tokens(text)
        if own is not None:
            return own, 'x-vla', pali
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
        over_own = source == 'x-vla' and tokens > self.model.max_text_tokens
        truncated = (pali is not None and pali > self.budget) or over_own
        return {'tokens': tokens, 'token_source': source, 'paligemma_tokens': pali, 'max_token_len': self.budget,
                'xvla_max_text_tokens': self.model.max_text_tokens, 'prompt_budget_enforced': self.counter is not None,
                'truncated': truncated, 'tokens_before_truncation': tokens}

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
        if self.env != 'libero' and not prompt.strip():
            raise ValueError('prompt must be a non-empty string')
        return prompt, state

    # -- episodes, noise
    def _new_episode(self, key, **extra):
        self.episodes[key] = dict(requests=0, **extra)
        while len(self.episodes) > 4096:
            self.episodes.pop(next(iter(self.episodes)))

    def _episode_for(self, control, key):
        """Per-episode bookkeeping: RoboMME requests must be consecutive chunks E env steps apart (its noise is one
        draw per consecutive chunk of the per-episode stream, and E is what the bundle declares); RoboCasa runs E per
        chunk (replan_steps); LIBERO needs a reset before the first request."""
        ep = self.episodes.get(key)
        if ep is None:
            if self.env == 'robocasa' and int(control.get('chunk_index', -1)) == 0:
                self._new_episode(key)  # the RoboCasa runner may not reset this server per episode: chunk 0 starts one
                ep = self.episodes[key]
            else:
                raise ValueError('Episode %s was not reset on this server' % key)
        chunk = int(control['chunk_index'])
        if self.env == 'robocasa' and chunk == 0 and ep['requests']:
            self._new_episode(key)
            ep = self.episodes[key]
        if self.env == 'robomme' and chunk != ep['requests']:
            raise ValueError('chunk_index %d out of order (expected %d): the per-episode noise stream needs every chunk'
                             % (chunk, ep['requests']))
        if self.env == 'robocasa' and int(control.get('replan_steps', -1)) != self.exec_steps:
            raise ValueError('replan_steps %s != exec steps %d of this server' % (control.get('replan_steps'), self.exec_steps))
        if self.env == 'robomme' and 'step' in control:
            step = int(control['step'])
            if chunk == 0:
                ep['step0'] = step
            elif step - ep['step0'] != self.exec_steps * chunk:
                raise ValueError('step %d at chunk %d: the runner does not execute %d steps per chunk'
                                 % (step, chunk, self.exec_steps))
        return ep, chunk

    def noise_for(self, control, key, ep):
        shape = self.model.noise_shape
        if self.env == 'robomme':
            noise = ep['rng'].standard_normal(shape).astype(np.float32)
            return noise, {'seed': ep['seed'], 'chunk_index': int(control['chunk_index'])}
        if self.env == 'robocasa':
            if control.get('noise_seed') is None:
                raise ValueError('robocasa infer without noise_seed (runner must use --noise seeded)')
            seed = int(control['noise_seed'])
            return (np.random.default_rng(seed).standard_normal(shape).astype(np.float32),
                    {'noise_seed': seed, 'chunk_index': control.get('chunk_index')})
        seed = stable_seed(int(control['experiment_seed']), int(control['task_id']), int(control['init_id']),
                           int(control['chunk_index']))
        return np.random.default_rng(seed).standard_normal(shape).astype(np.float32), {'noise_seed': seed}

    def model_images(self, obs):
        out = []
        for field in self.io['images']:
            image = np.asarray(obs[field])
            if self.jpeg is not None:
                image = self.jpeg(image)
            if self.blind is not None:  # +blind: the constant image replaces the frame (training: the raw camera frame)
                image = xblind.blank()
            out.append(np.array(resize_with_pad(image), dtype=np.uint8, copy=True))
        return out

    # -- protocol
    def infer(self, incoming):
        obs = dict(incoming)
        control = obs.pop(CONTROL_KEY, None)
        if not isinstance(control, dict) or control.get('protocol') != self.protocol:
            if self.env == 'libero':
                raise ValueError('Experiment protocol required; use run_libero_condition_pilot.py')
            raise ValueError('X-VLA %s server needs the %s control block (unpaired plain requests are refused)'
                             % (self.env, self.protocol))
        command, key = control.get('command'), str(control.get('episode_key'))
        if command == 'reset':
            return self._reset(control, key)
        if command == 'end':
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
            self._new_episode(key, rng=np.random.default_rng(seed), seed=seed)
            return {'reset_ok': True, 'episode_key': key, 'seed': seed, 'protocol': self.protocol,
                    'context_audit': {'reset': True, 'episode_key': key}}
        self._new_episode(key)
        if self.env == 'robocasa':
            return {'context_audit': {'reset': True, 'episode_key': key, 'protocol': self.protocol, 'resets': self.resets}}
        return {'context_audit': {'reset': True, 'episode_key': key, 'reset_count': self.resets, 'protocol': self.protocol,
                                  'pairing': 'explicit condition-independent noise per task/init/chunk'}}

    def _sample(self, obs, prompt, state, noise, ep):
        views = self.model_images(obs)
        ep['requests'] += 1
        self.last_input = {'views': views, 'prompt': prompt}
        normalized, model_ms = self.model.sample(views, prompt, noise)
        if normalized.shape[0] < self.served or normalized.shape[1] != OUTPUT_DIM[self.env]:
            raise ValueError('unexpected normalized chunk %s' % (normalized.shape,))
        actions = self.model.unnormalize(normalized[:self.served])
        for _, (a, b) in self.io['relative'].items():  # training: arm action - current joints
            actions[:, a:b] = actions[:, a:b] + state[a:b][None]
        if actions.shape != (self.served, OUTPUT_DIM[self.env]) or not np.all(np.isfinite(actions)):
            raise ValueError('unexpected action chunk %s' % (actions.shape,))
        return actions.astype(np.float32), model_ms

    def _infer_w1(self, obs, control, key):
        started = time.perf_counter()
        prompt, state = self.validate(obs)
        audit = {'condition': self.condition, 'template_problems': self.audit_template(prompt),
                 **self.budget_audit(prompt), 'episode_key': key, 'chunk_index': control.get('chunk_index'),
                 'probe': self.probe, 'model_family': 'x-vla'}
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
        ep, _ = self._episode_for(control, key)
        noise, noise_info = self.noise_for(control, key, ep)
        audit.update(noise_info, noise_sha256=sha_bytes(np.ascontiguousarray(noise).tobytes())[:16],
                     noise_shape=list(noise.shape), served_text_sha256=sha_bytes(prompt.encode())[:16])
        actions, model_ms = self._sample(obs, prompt, state, noise, ep)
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
                 'model_family': 'x-vla'}
        audit['tokens_after_truncation'] = audit['tokens']
        if audit['truncated'] and not self.allow_truncation:
            return {'error': 'prompt_truncated', 'context_audit': audit}
        ep, _ = self._episode_for(control, key)
        noise, noise_info = self.noise_for(control, key, ep)
        audit.update(noise_info, noise_sha256=hashlib.sha256(noise.tobytes()).hexdigest(), noise_shape=list(noise.shape))
        actions, model_ms = self._sample(obs, prompt, state, noise, ep)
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


def describe(env, run, step, step_dir, adapter, model, budget_source, info=None):
    """Server identity (websocket metadata 'context_vla'): the pi0.5/GR00T/starVLA/Hy field names, so the unchanged
    runners' identity checks apply; the X-VLA specifics beside them."""
    stub = model.kind == 'stub'
    side = (info or {}).get('sidecar') or getattr(model, 'sidecar', {}) or {}
    side_blind, run_blind = xblind.sidecar_spec(side), xblind.run_spec(run)  # +blind: all three agree (stub: no model)
    if (side_blind is None) != (run_blind is None) or (not stub and (adapter.blind is None) != (side_blind is None)):
        raise ValueError('+blind mismatch: run.json %s, checkpoint sidecar %s, adapter %s'
                         % (run_blind is not None, side_blind is not None, adapter.blind is not None))
    ident = {
        'protocol': PROTOCOLS[env], 'model_family': run_family(run) or 'x-vla', 'variant': 'x-vla-0.9b-pt-finetune',
        'version': VERSION, 'env': env, 'run_id': run.get('run_id'), 'mode': run_mode(run, env),
        'train_condition': run_condition(run), 'seed': run.get('seed'), 'subset': run.get('subset'), 'step': int(step),
        'eval_condition': adapter.condition, 'probe': adapter.probe, **checkpoint_fingerprint(step_dir),
        'action_horizon': adapter.served, 'model_action_horizon': model.horizon, 'noise_shape': list(model.noise_shape),
        'output_action_dim': OUTPUT_DIM[env], 'replan_steps_expected': adapter.exec_steps,
        'exec_steps': adapter.exec_steps, 'exec_seconds': adapter.exec_steps / float(CONTROL_HZ),
        'max_token_len': adapter.budget, 'max_token_len_unit': 'PaliGemma tokens (protocol text budget of the matching '
                                                                'pi0.5 runs); X-VLA never truncates (xvla_max_text_tokens)',
        'xvla_max_text_tokens': model.max_text_tokens, 'domain_id': side.get('domain_id'),
        'max_token_len_source': budget_source, 'prompt_budget_enforced': adapter.counter is not None,
        'paligemma_tokenizer_sha256': getattr(adapter.counter, 'sha256', None),
        'discrete_state_input': False, 'state_input': 'none (zero proprio; RoboMME state only re-absolutizes the '
                                                      'relative arm actions)',
        'use_quantile_norm': False, 'normalization': 'per-position z-score (cvla_action_stats.json, training subset)',
        'action_mode': 'rel on %s' % sorted(adapter.io['relative']) if adapter.io['relative'] else 'abs',
        'num_flow_steps': model.num_steps, 'autocast_bf16': bool(getattr(model, 'autocast', False)),
        'prompt': 'verbatim, <s> ... </s> (X-VLA BartTokenizerFast), 50-slot window + overflow (padding masked)',
        'weights_frozen': True, 'stub_model': stub, 'stub_mode': getattr(model, 'mode', None),
        'noise': noise_description(env, model.noise_shape), 'camera_order': adapter.io['images'],
        'image_preprocessing': ('release JPEG q%d round trip, then resize_with_pad to 224 (PIL bilinear, as training)'
                                % adapter.io['jpeg_quality'] if adapter.io['jpeg_quality'] else
                                'runner frames as sent (224 resize_with_pad = the training resize)'),
        'sidecar': {k: side.get(k) for k in ('run_id', 'condition', 'seed', 'step', 'horizon', 'max_text_tokens',
                                             'domain_id', 'upstream_commit')},
        'openpi_flags_note': 'use_quantile_norm/discrete_state_input are openpi flags: literally false for X-VLA'}
    ident['blind'] = adapter.blind  # +blind
    if adapter.blind is not None:
        ident['image_preprocessing'] = ('+blind (%s): every runner image replaced by one constant all-zero 224x224 image '
                                        'before resize_with_pad, as in training' % xblind.VERSION)
    if env == 'robocasa':
        ident.update(w1=True, w1_flag_note='W1 robocasa-eval-v1 framing (10-step served chunk, max_token_len budget); '
                                           'the model family is X-VLA')
    if env == 'libero':
        ident.update(config=LIBERO_CONFIG, pairing='numpy.PCG64 float32 noise from SHA256(seed, task, init, chunk); '
                                                   'condition and checkpoint excluded', action_dim=OUTPUT_DIM[env],
                     norm_stats_sha256=ident.get('statistics_sha256'))
    return jsonable(ident)
