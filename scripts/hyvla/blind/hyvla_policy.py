"""Hy-Embodied-0.5-VLA behind the existing Context-for-VLA evaluation protocols (2026-10-04; scripts/hyvla/EVAL_DESIGN.md).
Structure and wire protocol copied from scripts/starvla/starvla_policy.py (itself after scripts/groot/groot_policy.py);
what differs is the model and the server-side history buffer.

One server instance serves one published Hy-VLA checkpoint for one environment and speaks exactly the wire protocol
of the pi0.5 server the unchanged runners already talk to:
  robomme   robomme-eval-v1        (runner scripts/w1/robomme_eval_w1.py)
  robocasa  robocasa-eval-v1       (runner scripts/w1/robocasa_eval.py, W1 mode: action_horizon 10 at the handshake)
  libero    context-vla-libero-v1  (runner scripts/run_ladder_eval.py via run_ladder_eval_hyvla.py)
Same control block ('_context_vla': reset / infer / end), refusals, context_audit fields, reset replies, Donor; served
chunk 10 x D of which the runner executes E (LIBERO 5, RoboCasa 5, RoboMME 10: the bundle/plan setting `exec_steps`).

History (the memory encoder's K frames): the runners send one observation per chunk, i.e. every E env steps. The
server keeps, per episode (reset), the frames of every request in order; request i sees buffer slots
i - (K-1-k)*(S/E), k = 0..K-1 (S = the training spacing in env steps, from the checkpoint sidecar), a slot before the
first request is a black frame (training: before the episode start). Exactly the training sampling of rows
t, t-S, ..., t-(K-1)S when request i is at env step i*E of the episode -- which the server checks: chunk_index must equal
the number of buffered requests (RoboMME also: step - step0 = E*chunk_index; RoboCasa: replan_steps == E), and S % E == 0
is required at start.

  request -> validate -> [template/budget audits, wrong-probe Donor] -> [RoboMME: release JPEG q95 round trip, as W1]
          -> resize_with_pad 224 (no-op for the 224 LIBERO/RoboCasa runner frames, 256->224 bilinear for RoboMME: the
             training resize) -> append to the episode buffer -> K-frame stacks -> Hy sample_actions with the paired
             initial noise (H, 32) passed explicitly (its own noise sampler is disabled during serving)
          -> normalized (H, D) -> z-score inverse with the checkpoint's statistics -> RoboMME: arm + current joints
          -> first 10 rows.
Noise (condition-independent; one draw of shape (H, 32) per chunk):
  robomme   reset{seed} -> per-episode numpy default_rng(seed), one draw per consecutive chunk_index
  robocasa  default_rng(control.noise_seed)
  libero    default_rng(stable_seed(experiment_seed, task_id, init_id, chunk_index))
Importable without torch (StubHy), so the protocol is testable on the dev host.

2026-11-05 +blind (scripts/hyvla/blind/; a project note). This file is
scripts/hyvla/hyvla_policy.py (sha256 1e3d042b..., the server of every hylad / w1 Hy bundle) plus the +blind switch;
new eval bundles stage it as scripts/hyvla/hyvla_policy.py (scripts/hyvla/blind/build_hy_blind_eval_bundles.py).
Without the switch every request is served exactly as before.
  switch    the served checkpoint's sidecar recipe "blind" (cvla_hyvla.json; the trainer copies the run.json recipe into
            every checkpoint): HyModel.blind. HyAdapter(blind=None) takes the model's flag; an explicit blind= that
            differs from it raises (a blind checkpoint is never served sighted, nor a sighted one blind), and describe()
            raises when the run.json the server was started with says otherwise (run.json "blind").
  blanking  HyAdapter.model_images: after validate() (shape / dtype as before), each runner camera frame is replaced by
            the constant frame (all zeros, BLIND_VALUE, the frame's own shape) and then resized with resize_with_pad as
            a real frame (no-op at 224): exactly the training data's blind frame (cvla_hyvla_data.blind_images). The
            per-episode buffer then holds only constant frames and slots before the first request are black, so all K
            history slots of every camera are the same constant, as in training. No JPEG round trip of the constant
            (training never JPEG-decodes a blind frame; LIBERO has none anyway). LIBERO only (BLIND_ENVS).
  identity  context_vla gains blind (bool) and blind_value; image_preprocessing says so; version hyvla-policy-v1-blind1.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import time

import numpy as np

VERSION = 'hyvla-policy-v1-blind1'  # v1 + the +blind switch (sighted serving unchanged)
BLIND_VALUE = 0
BLIND_ENVS = ('libero',)
FAMILIES = ('hy-vla', 'hy-vla-k1')
CONTROL_KEY = '_context_vla'
PROTOCOLS = {'robomme': 'robomme-eval-v1', 'robocasa': 'robocasa-eval-v1', 'libero': 'context-vla-libero-v1'}
ENVS = tuple(PROTOCOLS)
SERVED_HORIZON = 10  # runner handshake (LIBERO, RoboCasa W1); RoboMME may serve up to the model horizon
EXEC_STEPS = {'libero': 5, 'robocasa': 5, 'robomme': 10}
OUTPUT_DIM = {'robomme': 8, 'robocasa': 12, 'libero': 7}
STATE_DIM = {'robomme': 8, 'robocasa': 16, 'libero': 8}
MAX_DIM = 32
REQUEST_IMAGES = {
    'robomme': {'observation/image': (256, 256, 3), 'observation/wrist_image': (256, 256, 3)},
    'robocasa': {k: (224, 224, 3) for k in ('observation/image', 'observation/wrist_image', 'observation/right_image')},
    'libero': {'observation/image': (224, 224, 3), 'observation/wrist_image': (224, 224, 3)},
}
PROMPT_BUDGET = {'robomme': 120, 'robocasa': 152, 'joint': 152, 'libero': 200}
MODES = {'robomme': ('robomme',), 'robocasa': ('robocasa',), 'joint': ('robomme', 'robocasa'), 'libero': ('libero',)}
JPEG_QUALITY = 95
IMAGE_SIZE = 224
LIBERO_CONFIG = 'hyvla_ladder'
HY_KEYS = ('observation.images.top_head', 'observation.images.hand_left', 'observation.images.hand_right')
# runner image fields in the training camera order (cvla_hyvla_data.ENV_SPEC cameras = pi0.5's base / left wrist /
# right wrist order) and the runner state slices added back to relative action dims
IO = {
    'libero': {'images': ['observation/image', 'observation/wrist_image'], 'relative': {}, 'jpeg_quality': 0},
    'robomme': {'images': ['observation/image', 'observation/wrist_image'], 'relative': {'arm': [0, 7]},
                'jpeg_quality': JPEG_QUALITY},
    'robocasa': {'images': ['observation/image', 'observation/wrist_image', 'observation/right_image'], 'relative': {},
                 'jpeg_quality': 0},
}


def run_family(run):
    return run.get('model_family') or run.get('model')


def is_hyvla(run):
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
    """= cvla_hyvla_data.resize_with_pad (openpi_client.image_tools.resize_with_pad, PIL bilinear)."""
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


SIDECAR = 'cvla_hyvla.json'
STATS_NAME = 'cvla_action_stats.json'
REQUIRED = ('config.json', 'model.safetensors', SIDECAR, STATS_NAME, 'tokenizer.json')


def read_checkpoint(step_dir):
    """Small files of a published Hy-VLA step directory (no weights read)."""
    step_dir = pathlib.Path(step_dir)
    out = {'path': str(step_dir), 'files': {n: (step_dir / n).is_file() for n in REQUIRED}, 'manifest': None}
    for key, name in (('sidecar', SIDECAR), ('stats', STATS_NAME), ('config', 'config.json')):
        p = step_dir / name
        out[key] = json.loads(p.read_text()) if p.is_file() else None
    if out['config']:
        out['config'] = {k: v for k, v in out['config'].items() if k != 'vlm_config_dict'}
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


def sidecar_blind(sidecar):
    """+blind of a checkpoint: its sidecar recipe 'blind' (True / False / absent = False); any other value raises."""
    value = ((sidecar or {}).get('recipe') or {}).get('blind', False)
    if not isinstance(value, bool):
        raise ValueError('checkpoint sidecar recipe blind %r is not a bool' % (value,))
    return value


def checkpoint_problems(info, env, exec_steps=None):
    """Structural checks of a published Hy-VLA step directory for env (and the serving E)."""
    problems = ['missing ' + n for n, ok in info['files'].items() if not ok]
    if problems:
        return problems
    side, cfg, stats = info['sidecar'], info['config'], info['stats']
    if side.get('env') != env:
        problems.append('checkpoint trained on %r, served for %s' % (side.get('env'), env))
    if int(side.get('action_dim', 0)) != OUTPUT_DIM[env]:
        problems.append('action_dim %s != %d' % (side.get('action_dim'), OUTPUT_DIM[env]))
    if int(side.get('horizon', 0)) < SERVED_HORIZON or int(cfg.get('n_action_steps', 0)) != int(side.get('horizon', -1)):
        problems.append('horizon %s / n_action_steps %s (served %d)' % (side.get('horizon'), cfg.get('n_action_steps'),
                                                                       SERVED_HORIZON))
    if not cfg.get('use_video_encoder'):
        problems.append('use_video_encoder false (memory encoder off)')
    if side.get('state_input', '').split(' ')[0] != 'zeros':
        problems.append('state input %r (these runs take none)' % side.get('state_input'))
    if list(side.get('image_keys') or []) != list(HY_KEYS[:len(IO[env]['images'])]):
        problems.append('image keys %s' % side.get('image_keys'))
    want_delta = IO[env]['relative'].get('arm')
    if (side.get('delta_dims') or None) != (want_delta or None):
        problems.append('delta dims %s, expected %s' % (side.get('delta_dims'), want_delta))
    if stats is None or np.asarray(stats.get('mean')).shape != (int(side.get('horizon', 0)), OUTPUT_DIM[env]):
        problems.append('action statistics shape %s' % (None if stats is None else np.asarray(stats.get('mean')).shape,))
    if exec_steps is not None:
        e, s = int(exec_steps), int(side.get('spacing', 0))
        served = max(SERVED_HORIZON, e) if env == 'robomme' else SERVED_HORIZON
        if e < 1 or e > served or e > int(side.get('horizon', 0)) or s % e:
            problems.append('exec steps %d incompatible with served %d / horizon %s / history spacing %d'
                            % (e, served, side.get('horizon'), s))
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


class HyModel:
    """A published Hy-VLA checkpoint (hyvla_model.load_published) with explicit initial noise."""

    kind = 'model'

    def __init__(self, step_dir, env, device='cuda', cpu_shim=False):
        import torch
        import hyvla_model as hm
        self.torch, self.hm = torch, hm
        self.policy, self.sidecar, self.stats = hm.load_published(step_dir, device=device, cpu_shim=cpu_shim)
        self.horizon = int(self.sidecar['horizon'])
        self.history = int(self.sidecar['history'])
        self.spacing = int(self.sidecar['spacing'])
        self.action_dim = int(self.sidecar['action_dim'])
        self.noise_shape = (self.horizon, MAX_DIM)
        self.tokenizer = self.policy.language_tokenizer
        self.max_text_tokens = int(self.sidecar['max_text_tokens'])
        self.device = str(device)
        self.num_steps = int(self.policy.config.num_steps)
        self.blind = sidecar_blind(self.sidecar)  # 2026-11-05 +blind: the checkpoint's own recipe flag

    def text_tokens(self, text):
        return len(self.tokenizer(text + self.hm.TAG, add_special_tokens=False)['input_ids'])

    def sample(self, stacks, prompt, noise):
        """stacks: {hy_key: uint8 (K, 224, 224, 3)}; returns normalized (H, D) and the model milliseconds."""
        torch = self.torch
        started = time.perf_counter()
        images = {k: torch.from_numpy(np.ascontiguousarray(v)).permute(0, 3, 1, 2)[None].float().div(255.0)
                  for k, v in stacks.items()}
        normalized = self.hm.sample_chunk(self.policy, images, prompt, np.asarray(noise, np.float32).reshape(self.noise_shape))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return normalized, (time.perf_counter() - started) * 1000

    def unnormalize(self, normalized):
        h = normalized.shape[0]
        mean = np.asarray(self.stats['mean'], np.float64)[:h]
        std = np.asarray(self.stats['std'], np.float64)[:h]
        return (np.asarray(normalized, np.float64) * (std + 1e-8) + mean).astype(np.float32)


class StubHy:
    """No-weights stand-in with the I/O of HyModel (CPU checks; identity stub_model=true). zeros: zero actions; noise:
    the injected noise itself (first D dims, clipped) as normalized actions; fixture: self.fixture(stacks, prompt, noise)."""

    kind = 'stub'

    def __init__(self, env, mode, horizon=20, history=6, spacing=20, statistics=None, blind=False):
        self.blind = bool(blind)  # 2026-11-05 +blind (tests)
        self.env, self.mode = env, mode
        self.horizon, self.history, self.spacing = int(horizon), int(history), int(spacing)
        self.action_dim = OUTPUT_DIM[env]
        self.noise_shape = (self.horizon, MAX_DIM)
        self.stats = statistics
        self.fixture = None
        self.calls = []
        self.max_text_tokens = 128
        self.num_steps = 0
        self.sidecar = {'history': history, 'spacing': spacing, 'horizon': horizon, 'stub': True}

    def text_tokens(self, text):
        return None

    def sample(self, stacks, prompt, noise):
        started = time.perf_counter()
        noise = np.asarray(noise, np.float32).reshape(self.noise_shape)
        self.calls.append({'stacks': stacks, 'prompt': prompt})
        if self.mode == 'fixture':
            actions = self.fixture(stacks, prompt, noise)
        elif self.mode == 'noise':
            actions = np.clip(noise[:, :self.action_dim], -1, 1)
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


class HyAdapter:
    """Websocket adapter for one environment: control protocol, audits, noise, probes, the per-episode frame buffer."""

    def __init__(self, env, model, condition, budget, exec_steps, counter=None, probe=None, donor=None,
                 allow_truncation=False, w1_policy=None, served_horizon=None, blind=None):
        if env not in ENVS:
            raise ValueError('unknown env ' + str(env))
        # 2026-11-05 +blind: the model's (checkpoint's) flag; an explicit different flag is refused
        model_blind = bool(getattr(model, 'blind', False))
        if blind is not None and bool(blind) != model_blind:
            raise ValueError('blind=%s requested but the checkpoint is %s' % (blind, 'blind' if model_blind else 'sighted'))
        self.blind = model_blind
        if self.blind and env not in BLIND_ENVS:
            raise ValueError('+blind serving is verified for %s only, not %s' % (BLIND_ENVS, env))
        self.env, self.model = env, model
        self.io = IO[env]
        self.counter, self.budget = counter, int(budget)
        self.allow_truncation = allow_truncation
        self.protocol = PROTOCOLS[env]
        self.exec_steps = int(exec_steps)
        self.history, self.spacing = int(model.history), int(model.spacing)
        # served rows: 10 (the LIBERO and RoboCasa W1 handshakes require it); RoboMME (no handshake check, the runner
        # executes exec_horizon rows of whatever is served) serves max(10, E) so E up to the model horizon works
        self.served = int(served_horizon or (max(SERVED_HORIZON, self.exec_steps) if env == 'robomme' else SERVED_HORIZON))
        if env != 'robomme' and self.served != SERVED_HORIZON:
            raise ValueError('%s runners require a %d-row chunk' % (env, SERVED_HORIZON))
        if not (1 <= self.exec_steps <= self.served <= int(model.horizon)) or self.spacing % self.exec_steps:
            raise ValueError('exec steps %d / served %d incompatible with model horizon %d, history spacing %d'
                             % (self.exec_steps, self.served, model.horizon, self.spacing))
        self.interval = self.spacing // self.exec_steps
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

    # -- audits
    def tokens(self, text):
        pali = self.counter(text) if self.counter is not None else None
        own = self.model.text_tokens(text)
        if own is not None:
            return own, 'hy-embodied', pali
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
        over_hy = source == 'hy-embodied' and tokens > self.model.max_text_tokens
        truncated = (pali is not None and pali > self.budget) or over_hy
        return {'tokens': tokens, 'token_source': source, 'paligemma_tokens': pali, 'max_token_len': self.budget,
                'hy_max_text_tokens': self.model.max_text_tokens, 'prompt_budget_enforced': self.counter is not None,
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

    # -- episodes, history, noise
    def _new_episode(self, key, **extra):
        self.episodes[key] = dict(frames=[], **extra)
        while len(self.episodes) > 4096:
            self.episodes.pop(next(iter(self.episodes)))

    def _episode_for(self, control, key):
        ep = self.episodes.get(key)
        if ep is None:
            if self.env == 'robocasa' and int(control.get('chunk_index', -1)) == 0:
                self._new_episode(key)  # the RoboCasa runner may not reset this server per episode: chunk 0 starts one
                ep = self.episodes[key]
            else:
                raise ValueError('Episode %s was not reset on this server' % key)
        chunk = int(control['chunk_index'])
        if self.env == 'robocasa' and chunk == 0 and ep['frames']:
            self._new_episode(key)
            ep = self.episodes[key]
        if chunk != len(ep['frames']):
            raise ValueError('chunk_index %d out of order (expected %d): the history buffer needs every chunk'
                             % (chunk, len(ep['frames'])))
        if self.env == 'robocasa' and int(control.get('replan_steps', -1)) != self.exec_steps:
            raise ValueError('replan_steps %s != exec steps %d of this server (history spacing %d)'
                             % (control.get('replan_steps'), self.exec_steps, self.spacing))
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

    def history_slots(self, n):
        """Buffer indices of the K slots for request n (0-based), oldest first; None = before the first request."""
        out = []
        for k in range(self.history):
            i = n - (self.history - 1 - k) * self.interval
            out.append(i if i >= 0 else None)
        return out

    def stacks(self, ep):
        n = len(ep['frames']) - 1
        slots = self.history_slots(n)
        out = {}
        for c, key in enumerate(HY_KEYS[:len(self.io['images'])]):
            stack = np.zeros((self.history, IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
            for k, i in enumerate(slots):
                if i is not None:
                    stack[k] = ep['frames'][i][c]
            out[key] = stack
        return out, slots

    def model_images(self, obs):
        out = []
        for field in self.io['images']:
            image = np.asarray(obs[field])
            if self.blind:  # 2026-11-05 +blind: the raw frame becomes the constant frame, then the training resize
                out.append(np.array(resize_with_pad(np.full(image.shape, BLIND_VALUE, np.uint8)), dtype=np.uint8, copy=True))
                continue
            if self.jpeg is not None:
                image = self.jpeg(image)
            out.append(np.array(resize_with_pad(image), dtype=np.uint8, copy=True))
        return out

    # -- protocol
    def infer(self, incoming):
        obs = dict(incoming)
        control = obs.pop(CONTROL_KEY, None)
        if not isinstance(control, dict) or control.get('protocol') != self.protocol:
            if self.env == 'libero':
                raise ValueError('Experiment protocol required; use run_libero_condition_pilot.py')
            raise ValueError('Hy-VLA %s server needs the %s control block (unpaired plain requests are refused)'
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
        ep['frames'].append(self.model_images(obs))
        stacks, slots = self.stacks(ep)
        self.last_input = {'stacks': stacks, 'prompt': prompt, 'slots': slots}
        normalized, model_ms = self.model.sample(stacks, prompt, noise)
        if normalized.shape[0] < self.served or normalized.shape[1] != OUTPUT_DIM[self.env]:
            raise ValueError('unexpected normalized chunk %s' % (normalized.shape,))
        actions = self.model.unnormalize(normalized[:self.served])
        for _, (a, b) in self.io['relative'].items():  # training: arm action - current joints
            actions[:, a:b] = actions[:, a:b] + state[a:b][None]
        if actions.shape != (self.served, OUTPUT_DIM[self.env]) or not np.all(np.isfinite(actions)):
            raise ValueError('unexpected action chunk %s' % (actions.shape,))
        return actions.astype(np.float32), model_ms, slots

    def _infer_w1(self, obs, control, key):
        started = time.perf_counter()
        prompt, state = self.validate(obs)
        audit = {'condition': self.condition, 'template_problems': self.audit_template(prompt),
                 **self.budget_audit(prompt), 'episode_key': key, 'chunk_index': control.get('chunk_index'),
                 'probe': self.probe, 'model_family': 'hy-vla'}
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
        actions, model_ms, slots = self._sample(obs, prompt, state, noise, ep)
        audit['history_slots'] = slots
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
                 'model_family': 'hy-vla'}
        audit['tokens_after_truncation'] = audit['tokens']
        if audit['truncated'] and not self.allow_truncation:
            return {'error': 'prompt_truncated', 'context_audit': audit}
        ep, _ = self._episode_for(control, key)
        noise, noise_info = self.noise_for(control, key, ep)
        audit.update(noise_info, noise_sha256=hashlib.sha256(noise.tobytes()).hexdigest(), noise_shape=list(noise.shape))
        actions, model_ms, slots = self._sample(obs, prompt, state, noise, ep)
        audit['history_slots'] = slots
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
    """Server identity (websocket metadata 'context_vla'): the pi0.5/GR00T/starVLA field names, so the unchanged
    runners' identity checks apply; the Hy specifics beside them."""
    stub = model.kind == 'stub'
    side = (info or {}).get('sidecar') or getattr(model, 'sidecar', {}) or {}
    run_blind = run.get('blind', False)  # 2026-11-05 +blind: the run.json the server was started with must agree
    if not isinstance(run_blind, bool) or run_blind != adapter.blind:
        raise ValueError('run.json blind %r but the served checkpoint is %s' % (run_blind, 'blind' if adapter.blind
                                                                                  else 'sighted'))
    ident = {
        'protocol': PROTOCOLS[env], 'model_family': run_family(run) or 'hy-vla', 'variant': 'hy-embodied-0.5-vla-umi-sft',
        'version': VERSION, 'env': env, 'run_id': run.get('run_id'), 'mode': run_mode(run, env),
        'train_condition': run_condition(run), 'seed': run.get('seed'), 'subset': run.get('subset'), 'step': int(step),
        'eval_condition': adapter.condition, 'probe': adapter.probe, **checkpoint_fingerprint(step_dir),
        'action_horizon': adapter.served, 'model_action_horizon': model.horizon, 'noise_shape': list(model.noise_shape),
        'output_action_dim': OUTPUT_DIM[env], 'replan_steps_expected': adapter.exec_steps,
        'exec_steps': adapter.exec_steps, 'history_frames': adapter.history, 'history_spacing_steps': adapter.spacing,
        'history_buffer': 'per episode, one frame per request; slot k = request n-(K-1-k)*%d, black before the first'
                          % adapter.interval,
        'max_token_len': adapter.budget, 'max_token_len_unit': 'PaliGemma tokens (protocol text budget of the matching '
                                                                'pi0.5 runs); Hy never truncates (hy_max_text_tokens)',
        'hy_max_text_tokens': model.max_text_tokens,
        'max_token_len_source': budget_source, 'prompt_budget_enforced': adapter.counter is not None,
        'paligemma_tokenizer_sha256': getattr(adapter.counter, 'sha256', None),
        'discrete_state_input': False, 'state_input': 'none (zero state token; RoboMME state only re-absolutizes the '
                                                      'relative arm actions)',
        'use_quantile_norm': False, 'normalization': 'Hy per-position z-score (cvla_action_stats.json, training subset)',
        'action_mode': 'rel on %s' % sorted(adapter.io['relative']) if adapter.io['relative'] else 'abs',
        'num_flow_steps': model.num_steps, 'prompt': 'verbatim + <｜hy_Assistant｜> (upstream text cleaning disabled)',
        'weights_frozen': True, 'stub_model': stub, 'stub_mode': getattr(model, 'mode', None),
        'noise': noise_description(env, model.noise_shape), 'camera_order': adapter.io['images'],
        'image_preprocessing': ('+blind: every runner frame replaced by the constant all-%d frame, then resize_with_pad '
                                'to 224 (all K history slots constant, as training)' % BLIND_VALUE if adapter.blind else
                                'release JPEG q%d round trip, then resize_with_pad to 224 (PIL bilinear, as training)'
                                % adapter.io['jpeg_quality'] if adapter.io['jpeg_quality'] else
                                'runner frames as sent (224 resize_with_pad = the training resize)'),
        'blind': adapter.blind, 'blind_value': BLIND_VALUE if adapter.blind else None,
        'sidecar': {k: side.get(k) for k in ('run_id', 'condition', 'seed', 'step', 'history', 'spacing', 'horizon',
                                             'max_text_tokens', 'upstream_commit')},
        'openpi_flags_note': 'use_quantile_norm/discrete_state_input are openpi flags: literally false for Hy-VLA'}
    if env == 'robocasa':
        ident.update(w1=True, w1_flag_note='W1 robocasa-eval-v1 framing (10-step served chunk, max_token_len budget); '
                                           'the model family is Hy-VLA')
    if env == 'libero':
        ident.update(config=LIBERO_CONFIG, pairing='numpy.PCG64 float32 noise from SHA256(seed, task, init, chunk); '
                                                   'condition and checkpoint excluded', action_dim=OUTPUT_DIM[env],
                     norm_stats_sha256=ident.get('statistics_sha256'))
    return jsonable(ident)
