"""OpenVLA-OFT behind the existing Context-for-VLA evaluation protocols (2026-10-06; project notes).
Structure and wire protocol copied from scripts/hyvla/hyvla_policy.py (itself after starVLA / GR00T); what differs is the
model (no history buffer, no sampling noise).

One server instance serves one published OFT checkpoint for one environment and speaks exactly the wire protocol of the
pi0.5 server the unchanged runners already talk to:
  robomme   robomme-eval-v1        (runner scripts/w1/robomme_eval_w1.py)
  robocasa  robocasa-eval-v1       (runner scripts/w1/robocasa_eval.py, W1 mode: action_horizon 10 at the handshake)
  libero    context-vla-libero-v1  (runner scripts/run_ladder_eval.py via run_ladder_eval_oft.py)
Same control block ('_context_vla': reset / infer / end), refusals, context_audit fields, reset replies, Donor; served
chunk 10 x D (the model's whole H=10 chunk) of which the runner executes E (plan/bundle `exec_steps`: LIBERO 5, RoboCasa
5, RoboMME 5 by default; E steps = E / 20 s at 20 Hz). The server checks the runner's E per request (RoboMME step
spacing, RoboCasa replan_steps) so a bundle/runner mismatch is refused instead of silently mislabelled.

  request -> validate -> [template/budget audits, wrong-probe Donor] -> [RoboMME: release JPEG q95 round trip, as W1]
          -> resize_with_pad 224 (no-op for the 224 LIBERO/RoboCasa runner frames, 256->224 for RoboMME: the training
             resize) -> OFT evaluation center crop (90 % area, resized back; training used random 90 % crops)
          -> base PrismaticImageProcessor -> prompt "In: What action should the robot take to {text}?\\nOut:" + '▁'
             (text verbatim) -> upstream OpenVLAForActionPrediction.predict_action with the L1 action head (one parallel
             forward pass, deterministic) and its unnormalization (BOUNDS_Q99 q01/q99, RoboCasa BOUNDS min/max, the
             checkpoint's cvla_action_stats.json) -> RoboMME: arm + current joints -> the 10 rows.
Noise: none. The LIBERO runner verifies noise_seed = stable_seed(seed, task, init, chunk) in every reply, so the server
echoes that value (and RoboCasa's noise_seed) with noise_used false; nothing random enters the model.
Importable without torch (StubOft), so the protocol is testable on the dev host.

+blind version (2026-11-05, a project note; scripts/oft/blind/): scripts/oft/oft_policy.py
(v1, sha256 6ce14...) plus OftAdapter(blind=True), set by serve_oft_policy.py from the run (run_blind: run.json "blind",
which must equal the checkpoint sidecar's "blind"). Every runner frame is replaced at the raw-frame level -- as received,
before the JPEG round trip / resize_with_pad / center crop -- by the constant all-zero image of the same shape and dtype
(blank_like), exactly as the +blind training data blanks the decoded frame before its resize (scripts/oft/blind/
cvla_oft_data.py); the rest of the pipeline is unchanged, so the model sees the same blank input as in training. The
server identity carries "blind". blind=False: v1 exactly.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import time

import numpy as np

VERSION = 'oft-policy-v1-blind1'
FAMILIES = ('openvla-oft',)
BLIND_FILL = 0  # = scripts/oft/blind/cvla_oft_data.BLIND['fill']
CONTROL_KEY = '_context_vla'
PROTOCOLS = {'robomme': 'robomme-eval-v1', 'robocasa': 'robocasa-eval-v1', 'libero': 'context-vla-libero-v1'}
ENVS = tuple(PROTOCOLS)
SERVED_HORIZON = 10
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
LIBERO_CONFIG = 'oft_ladder'
# runner image fields in the training camera order (cvla_oft_data.ENV_SPEC cameras = pi0.5's base / left wrist /
# right wrist order; primary first as OFT) and the runner state slices added back to relative action dims
IO = {
    'libero': {'images': ['observation/image', 'observation/wrist_image'], 'relative': {}, 'jpeg_quality': 0},
    'robomme': {'images': ['observation/image', 'observation/wrist_image'], 'relative': {'arm': [0, 7]},
                'jpeg_quality': JPEG_QUALITY},
    'robocasa': {'images': ['observation/image', 'observation/wrist_image', 'observation/right_image'], 'relative': {},
                 'jpeg_quality': 0},
}
SIDECAR = 'cvla_oft.json'
STATS_NAME = 'cvla_action_stats.json'
REQUIRED = (SIDECAR, STATS_NAME, 'action_head.safetensors', 'lora_adapter/adapter_config.json',
            'lora_adapter/adapter_model.safetensors', 'base/config.json', 'base/tokenizer.json',
            'base/preprocessor_config.json', 'base/MANIFEST.json')


def run_family(run):
    return run.get('model_family') or run.get('model')


def is_oft(run):
    family = run_family(run)
    return family is not None and str(family).lower() in FAMILIES


def run_mode(run, env=None):
    return run.get('mode') or run.get('env') or ('libero' if env == 'libero' else None)


def run_condition(run):
    return run.get('condition') or run.get('level')


def blank_like(frame):
    """+blind: the constant image that replaces a runner frame (all zero, same shape and dtype; = the training data's)."""
    frame = np.asarray(frame)
    return np.full(frame.shape, BLIND_FILL, dtype=frame.dtype)


def run_blind(run, sidecar=None):
    """+blind switch of a served run: run.json "blind" (absent = false). Refused when the checkpoint sidecar (cvla_oft.json,
    written by the +blind trainer) says otherwise; a sidecar without the key (v1 trainer) must belong to a non-blind run."""
    blind = bool(run.get('blind'))
    if sidecar is not None and not sidecar.get('stub'):
        trained = bool(sidecar.get('blind'))
        if trained != blind:
            raise ValueError('run.json blind=%s but the checkpoint was trained with blind=%s (sidecar)' % (blind, trained))
    return blind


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


def read_checkpoint(step_dir):
    """Small files of a published OFT step directory (no weights read)."""
    step_dir = pathlib.Path(step_dir)
    out = {'path': str(step_dir), 'files': {n: (step_dir / n).is_file() for n in REQUIRED}, 'manifest': None}
    for key, name in (('sidecar', SIDECAR), ('stats', STATS_NAME), ('adapter', 'lora_adapter/adapter_config.json'),
                      ('base_manifest', 'base/MANIFEST.json')):
        p = step_dir / name
        out[key] = json.loads(p.read_text()) if p.is_file() else None
    p = step_dir / 'transfer-manifest.json'
    if p.is_file():
        out['manifest'] = json.loads(p.read_text())
    return out


def checkpoint_fingerprint(step_dir):
    step_dir = pathlib.Path(step_dir)
    out = {'checkpoint': str(step_dir)}
    for key, name in (('sidecar_sha256', SIDECAR), ('statistics_sha256', STATS_NAME),
                      ('transfer_manifest_sha256', 'transfer-manifest.json'),
                      ('adapter_config_sha256', 'lora_adapter/adapter_config.json')):
        p = step_dir / name
        out[key] = sha_file(p) if p.is_file() else None
    manifest = step_dir / 'transfer-manifest.json'
    if manifest.is_file():
        files = {f['path']: f['sha256'] for f in json.loads(manifest.read_text())['files']}
        out['adapter_sha256'] = files.get('lora_adapter/adapter_model.safetensors')
        out['action_head_sha256'] = files.get('action_head.safetensors')
        out['base_weights_sha256'] = {k[5:]: v for k, v in files.items() if k.startswith('base/model-')}
    base = step_dir / 'base/MANIFEST.json'
    if base.is_file():
        bm = json.loads(base.read_text())
        out['base'] = {'repo_id': bm.get('repo_id'), 'revision': bm.get('revision')}
    return out


def checkpoint_problems(info, env, exec_steps=None):
    """Structural checks of a published OFT step directory for env (and the serving E)."""
    problems = ['missing ' + n for n, ok in info['files'].items() if not ok]
    if problems:
        return problems
    side, stats, adapter = info['sidecar'], info['stats'], info['adapter']
    if side.get('env') != env:
        problems.append('checkpoint trained on %r, served for %s' % (side.get('env'), env))
    if int(side.get('action_dim', 0)) != OUTPUT_DIM[env]:
        problems.append('action_dim %s != %d' % (side.get('action_dim'), OUTPUT_DIM[env]))
    if int(side.get('horizon', 0)) != SERVED_HORIZON:
        problems.append('horizon %s (served %d)' % (side.get('horizon'), SERVED_HORIZON))
    if side.get('use_film') or side.get('use_proprio'):
        problems.append('FiLM/proprio enabled in the sidecar')
    if not str(side.get('state_input', '')).startswith('none'):
        problems.append('state input %r (these runs take none)' % side.get('state_input'))
    want_delta = IO[env]['relative'].get('arm')
    if (side.get('delta_dims') or None) != (want_delta or None):
        problems.append('delta dims %s, expected %s' % (side.get('delta_dims'), want_delta))
    if int(side.get('num_images', 0)) != len(IO[env]['images']):
        problems.append('num_images %s != %d' % (side.get('num_images'), len(IO[env]['images'])))
    if stats is None or len(stats.get('min', [])) != OUTPUT_DIM[env]:
        problems.append('action statistics shape')
    if adapter is None or int(adapter.get('r', 0)) != 32 or int(adapter.get('lora_alpha', 0)) != 16:
        problems.append('LoRA adapter config %s' % ({k: (adapter or {}).get(k) for k in ('r', 'lora_alpha')},))
    if exec_steps is not None and not 1 <= int(exec_steps) <= SERVED_HORIZON:
        problems.append('exec steps %s outside 1..%d' % (exec_steps, SERVED_HORIZON))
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


class OftModel:
    """A published OFT checkpoint: the base (step_dir/base, or --base-dir) + the LoRA adapter (merged into the base on
    the serving GPU by default, as upstream evaluates merged checkpoints) + the L1 action head, upstream predict_action."""

    kind = 'model'

    def __init__(self, step_dir, env, device='cuda', merge=True, base_dir=None):
        import torch
        import oft_model as om
        import cvla_oft_data as cd
        from peft import PeftModel
        from safetensors.torch import load_file
        self.torch, self.om, self.cd = torch, om, cd
        step_dir = pathlib.Path(step_dir)
        self.U = U = om.import_oft(env)
        self.sidecar = json.loads((step_dir / SIDECAR).read_text())
        self.stats = json.loads((step_dir / STATS_NAME).read_text())
        base = pathlib.Path(base_dir) if base_dir else step_dir / 'base'
        self.tokenizer = om.load_tokenizer(base)
        self.image_transform = om.load_image_processor(U, base).apply_transform
        vla = om.load_base(U, base, device=device, tiny=self.sidecar.get('tiny'))
        vla = PeftModel.from_pretrained(vla, str(step_dir / om.ADAPTER_DIR))
        self.merged = bool(merge)
        vla = vla.merge_and_unload() if merge else vla.base_model.model
        head = U.action_heads.L1RegressionActionHead(input_dim=vla.llm_dim, hidden_dim=vla.llm_dim, action_dim=U.D)
        head.load_state_dict(load_file(str(step_dir / om.HEAD_FILE)), strict=True)
        self.head = head.to(torch.bfloat16).to(device).eval()
        low, high = cd.bounds(self.stats, U.norm)
        vla.norm_stats = {'cvla': {'action': {'q01': self.stats['q01'], 'q99': self.stats['q99'], 'min': self.stats['min'],
                                              'max': self.stats['max'], 'mask': [True] * U.D}}}
        self.vla = vla.eval()
        self.device = str(device)
        self.horizon, self.action_dim = U.H, U.D
        self.max_prompt_tokens = int(self.sidecar.get('max_prompt_tokens') or 256)
        self.attention = om.attention_classes(vla)

    def text_tokens(self, text):
        return len(self.om.prompt_ids(self.U, self.tokenizer, text))

    def predict(self, images, prompt):
        """images: [uint8 224x224x3 after the serving preprocessing, primary first]; -> (H, D) actions in the training
        action space (RoboMME arm still relative) and the model milliseconds."""
        torch = self.torch
        started = time.perf_counter()
        pv = self.cd.pixel_values(self.image_transform, images)[None].to(self.device, torch.bfloat16)
        ids = torch.tensor([self.om.prompt_ids(self.U, self.tokenizer, prompt)], device=self.device)
        with torch.inference_mode():
            actions, _ = self.vla.predict_action(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=pv,
                                                 unnorm_key='cvla', proprio=None, proprio_projector=None,
                                                 action_head=self.head, noisy_action_projector=None, use_film=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return np.asarray(actions, np.float32), (time.perf_counter() - started) * 1000


class StubOft:
    """No-weights stand-in with the I/O of OftModel (CPU checks; identity stub_model=true). zeros: zero normalized
    actions; fixture: self.fixture(images, prompt) normalized actions. Unnormalized with the checkpoint statistics by
    the same upstream rule (cvla_oft_data.unnormalize)."""

    kind = 'stub'

    def __init__(self, env, mode, statistics=None, norm=None):
        self.env, self.mode = env, mode
        self.horizon, self.action_dim = SERVED_HORIZON, OUTPUT_DIM[env]
        self.stats, self.norm = statistics, norm or {'robocasa': 'bounds'}.get(env, 'bounds_q99')
        self.fixture = None
        self.calls = []
        self.max_prompt_tokens = 256
        self.merged = None
        self.attention = None
        self.sidecar = {'stub': True}

    def text_tokens(self, text):
        return None

    def normalized(self, images, prompt):
        if self.mode == 'fixture':
            return np.asarray(self.fixture(images, prompt), np.float32)
        return np.zeros((self.horizon, self.action_dim), np.float32)

    def predict(self, images, prompt):
        started = time.perf_counter()
        self.calls.append({'images': images, 'prompt': prompt})
        n = self.normalized(images, prompt)
        if self.stats:
            import cvla_oft_data as cd
            n = cd.unnormalize(n, self.stats, self.norm)
        return np.asarray(n, np.float32), (time.perf_counter() - started) * 1000


# ---------------------------------------------------------------------------------------------------- adapter


def robocasa_split_key(key, control):
    parts = str(key).split('|')
    if len(parts) != 3:
        raise ValueError('robocasa episode_key %r is not task|split|name' % key)
    return parts[0], parts[2], int(control.get('chunk_index', 0)) * int(control.get('replan_steps', EXEC_STEPS['robocasa']))


class OftAdapter:
    """Websocket adapter for one environment: control protocol, audits, probes, the serving image pipeline."""

    def __init__(self, env, model, condition, budget, exec_steps, counter=None, probe=None, donor=None,
                 allow_truncation=False, w1_policy=None, center_crop=True, blind=False):
        if env not in ENVS:
            raise ValueError('unknown env ' + str(env))
        self.env, self.model = env, model
        self.blind = bool(blind)
        self.io = IO[env]
        self.counter, self.budget = counter, int(budget)
        self.allow_truncation = allow_truncation
        self.protocol = PROTOCOLS[env]
        self.exec_steps = int(exec_steps)
        self.served = SERVED_HORIZON
        if not 1 <= self.exec_steps <= self.served:
            raise ValueError('exec steps %d outside 1..%d' % (self.exec_steps, self.served))
        self.center_crop = bool(center_crop)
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
            return own, 'openvla', pali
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
        over_own = source == 'openvla' and tokens > self.model.max_prompt_tokens
        truncated = (pali is not None and pali > self.budget) or over_own
        return {'tokens': tokens, 'token_source': source, 'paligemma_tokens': pali, 'max_token_len': self.budget,
                'openvla_max_prompt_tokens': self.model.max_prompt_tokens, 'prompt_budget_enforced': self.counter is not None,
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

    # -- episodes
    def _new_episode(self, key, **extra):
        self.episodes[key] = dict(chunks=0, **extra)
        while len(self.episodes) > 4096:
            self.episodes.pop(next(iter(self.episodes)))

    def _episode_for(self, control, key):
        """Episode bookkeeping and the runner's executed steps (no model state: OFT sees one frame per request)."""
        ep = self.episodes.get(key)
        if ep is None:
            if self.env == 'robocasa':
                self._new_episode(key)  # the RoboCasa runner may not reset this server per episode
                ep = self.episodes[key]
            else:
                raise ValueError('Episode %s was not reset on this server' % key)
        chunk = int(control.get('chunk_index', 0))
        if self.env == 'robocasa' and int(control.get('replan_steps', -1)) != self.exec_steps:
            raise ValueError('replan_steps %s != exec steps %d of this server' % (control.get('replan_steps'), self.exec_steps))
        if self.env == 'robomme' and 'step' in control:
            step = int(control['step'])
            if chunk == 0:
                ep['step0'] = step
            elif 'step0' in ep and step - ep['step0'] != self.exec_steps * chunk:
                raise ValueError('step %d at chunk %d: the runner does not execute %d steps per chunk'
                                 % (step, chunk, self.exec_steps))
        ep['chunks'] += 1
        return ep, chunk

    def noise_info(self, control):
        """Nothing random enters OFT; the pairing fields the runners check are echoed (noise_used false)."""
        if self.env == 'libero':
            return {'noise_seed': stable_seed(int(control['experiment_seed']), int(control['task_id']),
                                              int(control['init_id']), int(control['chunk_index'])),
                    'noise_used': False}
        if self.env == 'robocasa':
            return {'noise_seed': control.get('noise_seed'), 'noise_used': False}
        return {'noise_used': False}

    def model_images(self, obs):
        import cvla_oft_data as cd
        out = []
        for field in self.io['images']:
            image = np.asarray(obs[field])
            if self.blind:  # +blind: the raw frame -> the constant all-zero image, before any preprocessing
                image = blank_like(image)
            if self.jpeg is not None:
                image = self.jpeg(image)
            image = np.array(resize_with_pad(image), dtype=np.uint8, copy=True)
            if self.center_crop:
                image = cd.center_crop(image)
            out.append(image)
        return out

    # -- protocol
    def infer(self, incoming):
        obs = dict(incoming)
        control = obs.pop(CONTROL_KEY, None)
        if not isinstance(control, dict) or control.get('protocol') != self.protocol:
            if self.env == 'libero':
                raise ValueError('Experiment protocol required; use run_libero_condition_pilot.py')
            raise ValueError('OFT %s server needs the %s control block (unpaired plain requests are refused)'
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
            self._new_episode(key, seed=seed)
            return {'reset_ok': True, 'episode_key': key, 'seed': seed, 'protocol': self.protocol,
                    'context_audit': {'reset': True, 'episode_key': key}}
        self._new_episode(key)
        if self.env == 'robocasa':
            return {'context_audit': {'reset': True, 'episode_key': key, 'protocol': self.protocol, 'resets': self.resets}}
        return {'context_audit': {'reset': True, 'episode_key': key, 'reset_count': self.resets, 'protocol': self.protocol,
                                  'pairing': 'deterministic policy: no noise; per-task/init/chunk seeds echoed only'}}

    def _sample(self, obs, prompt, state):
        images = self.model_images(obs)
        self.last_input = {'images': images, 'prompt': prompt}
        actions, model_ms = self.model.predict(images, prompt)
        if actions.shape[0] < self.served or actions.shape[1] != OUTPUT_DIM[self.env]:
            raise ValueError('unexpected chunk %s' % (actions.shape,))
        actions = np.array(actions[:self.served], np.float32, copy=True)
        for _, (a, b) in self.io['relative'].items():  # training: arm action - current joints
            actions[:, a:b] = actions[:, a:b] + state[a:b][None]
        if actions.shape != (self.served, OUTPUT_DIM[self.env]) or not np.all(np.isfinite(actions)):
            raise ValueError('unexpected action chunk %s' % (actions.shape,))
        return actions, model_ms

    def _infer_w1(self, obs, control, key):
        started = time.perf_counter()
        prompt, state = self.validate(obs)
        audit = {'condition': self.condition, 'template_problems': self.audit_template(prompt),
                 **self.budget_audit(prompt), 'episode_key': key, 'chunk_index': control.get('chunk_index'),
                 'probe': self.probe, 'model_family': 'openvla-oft'}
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
        self._episode_for(control, key)
        audit.update(self.noise_info(control), served_text_sha256=sha_bytes(prompt.encode())[:16])
        actions, model_ms = self._sample(obs, prompt, state)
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
                 'model_family': 'openvla-oft'}
        audit['tokens_after_truncation'] = audit['tokens']
        if audit['truncated'] and not self.allow_truncation:
            return {'error': 'prompt_truncated', 'context_audit': audit}
        self._episode_for(control, key)
        audit.update(self.noise_info(control))
        actions, model_ms = self._sample(obs, prompt, state)
        self.requests += 1
        return {'actions': actions, 'state': state, 'server_timing': {'infer_ms': (time.perf_counter() - started) * 1000},
                'policy_timing': {'infer_ms': model_ms}, 'context_audit': audit}


# --------------------------------------------------------------------------------------------------- identity


def describe(env, run, step, step_dir, adapter, model, budget_source, info=None):
    """Server identity (websocket metadata 'context_vla'): the pi0.5/GR00T/Hy field names, so the unchanged runners'
    identity checks apply; the OFT specifics beside them."""
    stub = model.kind == 'stub'
    side = (info or {}).get('sidecar') or getattr(model, 'sidecar', {}) or {}
    ident = {
        'protocol': PROTOCOLS[env], 'model_family': run_family(run) or 'openvla-oft',
        'variant': 'openvla-7b + OFT (LoRA r32 + L1 action head, parallel decoding)', 'version': VERSION, 'env': env,
        'run_id': run.get('run_id'), 'mode': run_mode(run, env), 'train_condition': run_condition(run),
        'seed': run.get('seed'), 'subset': run.get('subset'), 'step': int(step), 'eval_condition': adapter.condition,
        'probe': adapter.probe, **checkpoint_fingerprint(step_dir),
        'action_horizon': adapter.served, 'model_action_horizon': SERVED_HORIZON, 'output_action_dim': OUTPUT_DIM[env],
        'replan_steps_expected': adapter.exec_steps, 'exec_steps': adapter.exec_steps,
        'exec_seconds': adapter.exec_steps / float(CONTROL_HZ), 'control_hz': CONTROL_HZ,
        'max_token_len': adapter.budget, 'max_token_len_unit': 'PaliGemma tokens (protocol text budget of the matching '
                                                                'pi0.5 runs); OFT never truncates',
        'openvla_max_prompt_tokens': model.max_prompt_tokens, 'max_token_len_source': budget_source,
        'prompt_budget_enforced': adapter.counter is not None,
        'paligemma_tokenizer_sha256': getattr(adapter.counter, 'sha256', None),
        'discrete_state_input': False, 'state_input': 'none (use_proprio False; RoboMME state only re-absolutizes the '
                                                      'relative arm actions)',
        'use_quantile_norm': False, 'normalization': 'OFT %s (cvla_action_stats.json, training subset)'
                                                     % ('BOUNDS min/max' if env == 'robocasa' else 'BOUNDS_Q99 q01/q99'),
        'action_mode': 'rel on %s' % sorted(adapter.io['relative']) if adapter.io['relative'] else 'abs',
        'prompt': 'In: What action should the robot take to {text verbatim}?\\nOut: (upstream template, no lower-casing)',
        'weights_frozen': True, 'lora_merged': getattr(model, 'merged', None), 'attention': getattr(model, 'attention', None),
        'stub_model': stub, 'stub_mode': getattr(model, 'mode', None),
        'noise': 'none: deterministic L1 regression (noise pairing not applicable; runner seeds echoed only)',
        'camera_order': adapter.io['images'],
        'image_preprocessing': ('%s%sresize_with_pad to 224 (PIL bilinear, as training), then the OFT 90 %%-area center crop'
                                % ('+blind: every frame replaced by the all-zero image of its shape, then '
                                   if adapter.blind else '',
                                   'release JPEG q%d round trip, then ' % adapter.io['jpeg_quality']
                                   if adapter.io['jpeg_quality'] else '') if adapter.center_crop else 'no center crop'),
        'blind': adapter.blind, 'blind_fill': BLIND_FILL if adapter.blind else None,
        'sidecar_blind': side.get('blind'),
        'sidecar': {k: side.get(k) for k in ('run_id', 'condition', 'seed', 'step', 'horizon', 'action_dim', 'normalization',
                                             'oft_commit', 'base')},
        'openpi_flags_note': 'use_quantile_norm/discrete_state_input are openpi flags: literally false for OFT'}
    if env == 'robocasa':
        ident.update(w1=True, w1_flag_note='W1 robocasa-eval-v1 framing (10-step served chunk, max_token_len budget); '
                                           'the model family is OpenVLA-OFT')
    if env == 'libero':
        ident.update(config=LIBERO_CONFIG, pairing='deterministic policy; noise_seed = SHA256(seed, task, init, chunk) '
                                                   'echoed for the runner check only', action_dim=OUTPUT_DIM[env],
                     norm_stats_sha256=ident.get('statistics_sha256'))
    return jsonable(ident)
