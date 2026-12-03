"""Policy serving (Context-for-VLA): one published checkpoint, one environment per server.

Checkpoint: runs/<run>/checkpoints/<step>/{params/, assets/w1-<subset>/norm_stats.json with keys
'<env>/state' and '<env>/actions', _CHECKPOINT_METADATA, transfer-manifest.json}, plus the run's run.json.

The served pipeline is the training pipeline, applied to one request:
  request -> raw sample {env, images, state, prompt}
          -> w1_data.W1Inputs (camera mapping + masks, RoboMME 7-joint deltas, per-env normalization: RoboMME
             quantile, RoboCasa z-score) -> native pi0.5 model transforms (ResizeImages 224, TokenizePrompt with
             PaligemmaTokenizer(256) and no state, PadStatesAndActions 32) -> pi0.5 sample_actions (horizon 10)
          -> w1_data.W1Outputs (un-normalize with the environment's stats; RoboMME deltas + the request's joints)
          -> actions [10, 8] (RoboMME absolute joints + gripper) or [10, 12] (RoboCasa policy order).
Image preprocessing as in training: RoboMME frames get the release's JPEG q95 round trip (cv2.imencode of the
RGB->BGR frame at quality 95, decoded with PIL = w1_data.decode_jpeg) before W1Inputs; RoboCasa frames arrive
client-resized to 224 by the runner with openpi_client resize_with_pad, exactly what ResizeImages did to the
256x256 decoded training frames, so ResizeImages is the identity there. Training frames of RoboCasa were h264
video frames; the eval renders are not re-compressed (cannot be reproduced; recorded in the identity).

Wire protocols of the earlier runners (formats unchanged; the identity differs, see describe()):
  robomme-eval-v1  reset {episode_key, seed} -> rng = key(seed); infer needs consecutive chunk_index; noise =
                   normal(split(rng), (1, 10, 32)); end. Same per-episode stream for every condition.
  robocasa-eval-v1 reset -> context_audit.reset; infer carries noise_seed -> noise = default_rng(seed)
                   .standard_normal((10, 32)) (robocasa_obs.noise_array with horizon 10).
Requests without the control block are refused (their noise would not be paired).
Every infer is audited: prompt template of the served condition, tokens <= 256 (refused above; counted on the
pin's path and compared with the transformed mask), state normalization. Probe 'wrong' (wrong context): the field
lines are replaced by those of a training demo of the same task at the same step (release prompt tables; donor
chosen by hash of (task, episode)), keeping the episode's own instruction line.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
import time

import numpy as np

import w1_data as wd

PROTOCOLS = {'robomme': 'robomme-eval-v1', 'robocasa': 'robocasa-eval-v1'}
CONTROL_KEY = '_context_vla'
OUTPUT_DIM = {'robomme': 8, 'robocasa': 12}
ROBOCASA_RESIZE = 224
JPEG_QUALITY = 95
FIELDS = {'I': [], 'I+P': ['progress'], 'I+M': ['memory'], 'I+PM': ['progress', 'memory'], 'N': ['progress', 'memory']}
# Additional text conditions: field templates of the 7 new conditions,
# env-independent (both envs use the same field NAMES -- see robomme_context.py and robocasa_context.py
# -- only the on-wire separator differs, see split_prompt_w2 below). Additive: the 5 original FIELDS
# entries, and every earlier request's audit_prompt()/expected_fields() path, are unchanged.
FIELDS.update({c: ['progress', 'memory'] for c in ('D0', 'D25', 'D50', 'D100', 'I+PM-KV')})
FIELDS.update({'C': ['subgoal'], 'C+PM': ['subgoal', 'progress', 'memory']})
# RoboCasa C/C+PM: robocasa_context.render_subtask writes the
# subgoal line as 'subtask: <text>' where robomme_context writes 'subgoal: <text>' -- the same field under RoboCasa's
# own on-wire name. Consulted only when a RoboCasa server serves C or C+PM (audit_prompt); every other (env,
# condition) pair, RoboMME's C/C+PM included, keeps the default 'subgoal' and parses byte for byte as before.
SUBGOAL_LINE_W2 = {('robocasa', 'C'): 'subtask', ('robocasa', 'C+PM'): 'subtask'}
VERSION = 'w1-policy-v1'


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def module_sha256(*paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(pathlib.Path(p).read_bytes())
    return h.hexdigest()


def model_config(max_token_len=None):
    """The pi0.5 config: pi05_libero model (horizon 10, no discrete state) with the run's max_token_len (per mode,
    run.json; 256 for earlier runs)."""
    import openpi.training.config as config
    model = dataclasses.replace(config.get_config('pi05_libero').model, max_token_len=int(max_token_len or wd.MAX_TOKEN_LEN))
    assert model.pi05 and model.action_horizon == wd.HORIZON and not model.discrete_state_input
    return model


def load_checkpoint_norm(checkpoint, run, env):
    """Per-environment norm stats of a checkpoint, checked against the normalization type."""
    if env not in wd.MODES[run['mode']]:
        raise ValueError('Run %s (%s) was not trained on %s' % (run['run_id'], run['mode'], env))
    assets = pathlib.Path(checkpoint) / 'assets' / ('w1-%s' % run['subset'])
    norm = wd.load_checkpoint_env_norm_stats(assets, env)
    has_q = all(s.q01 is not None and s.q99 is not None for s in norm.values())
    if has_q != (wd.NORM_TYPES[env] == 'quantile'):
        raise ValueError('%s stats in %s do not match its %s normalization' % (env, assets, wd.NORM_TYPES[env]))
    return norm, {'path': str(assets / 'norm_stats.json'),
                  'sha256': sha_bytes((assets / 'norm_stats.json').read_bytes())}


def checkpoint_fingerprint(checkpoint):
    checkpoint = pathlib.Path(checkpoint)
    out = {'checkpoint': str(checkpoint)}
    for name, rel in (('params_metadata_sha256', 'params/_METADATA'), ('transfer_manifest_sha256', 'transfer-manifest.json'),
                      ('checkpoint_metadata_sha256', '_CHECKPOINT_METADATA')):
        path = checkpoint / rel
        out[name] = sha_bytes(path.read_bytes()) if path.is_file() else None
    return out


def jpeg_roundtrip(rgb, quality=JPEG_QUALITY):
    """The RoboMME release encoder followed by the training decoder (PIL)."""
    import cv2
    ok, buf = cv2.imencode('.jpg', cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError('JPEG encoding failed')
    return wd.decode_jpeg(buf.tobytes())


def robocasa_noise(seed, horizon=wd.HORIZON, dim=wd.MODEL_ACTION_DIM):
    """robocasa_obs.noise_array semantics with the policy horizon."""
    return np.random.default_rng(int(seed)).standard_normal((horizon, dim)).astype(np.float32)


def expected_fields(condition):
    return FIELDS[wd.canonical_condition(condition)]


def split_prompt_w2(text, env, subgoal_line='subgoal'):
    """wd.split_prompt, extended for the 7 additional text conditions: recognizes
    a 'subgoal: ' line (robomme_context.subgoal_prompt/subgoal_pm_prompt, C/C+PM) and, RoboMME only, the I+PM-KV
    'field=value' separator (robomme_context.kv_prompt) -- RoboCasa's I+PM-KV (robocasa_context.render_prompt_kv)
    keeps 'field: value' like I+PM, so it already parses with either separator tried here. Same return shape as
    wd.split_prompt (instruction/progress/memory/extra/order), plus 'subgoal'. Only ever called for a condition in
    wd.W2_TEXT_CONDITIONS (see audit_prompt below); every original request still goes through wd.split_prompt, byte
    for byte as before this function existed. subgoal_line: the on-wire name of the subgoal line --
    'subgoal' (the default, i.e. every call before this parameter existed) or RoboCasa's 'subtask'
    (SUBGOAL_LINE_W2); the parsed field is 'subgoal' either way, so expected_fields() and the order / extra-line /
    instruction checks in audit_prompt are the same, and with the default nothing about the parse changes."""
    lines = text.split('\n')
    out = {'instruction': lines[0], 'progress': None, 'memory': None, 'subgoal': None, 'extra': [], 'order': []}
    seps = (': ', '=') if env == 'robomme' else (': ',)
    for line in lines[1:]:
        matched = False
        for field in ('subgoal', 'progress', 'memory'):
            if out[field] is not None:
                continue
            name = subgoal_line if field == 'subgoal' else field
            for sep in seps:
                if line.startswith(name + sep):
                    out[field] = line[len(name) + len(sep):]
                    out['order'].append(field)
                    matched = True
                    break
            if matched:
                break
        if not matched:
            out['extra'].append(line)
    return out


class W1Pipeline:
    """Training-identical input/output transforms for one environment."""

    def __init__(self, env, norm, model_cfg, jpeg_quality=JPEG_QUALITY):
        self.model_cfg = model_cfg
        import openpi.training.config as C
        import openpi.transforms as T
        self.env = env
        self.norm = {env: norm}
        self.norm_types = {env: wd.NORM_TYPES[env]}
        self.jpeg_quality = jpeg_quality if env == 'robomme' and jpeg_quality else None
        self.model_cfg = model_cfg
        self._inputs = T.compose([wd.W1Inputs(self.norm, self.norm_types), *C.ModelTransformFactory()(model_cfg).inputs])
        self._outputs = wd.W1Outputs(env, self.norm, wd.NORM_TYPES[env])

    def validate(self, obs):
        if self.env == 'robomme':
            keys = {'observation/image', 'observation/wrist_image', 'observation/state', 'prompt'}
            shapes = {'observation/image': (256, 256, 3), 'observation/wrist_image': (256, 256, 3)}
            state_dim = 8
        else:
            keys = {'observation/image', 'observation/wrist_image', 'observation/right_image', 'observation/state', 'prompt'}
            shapes = {k: (ROBOCASA_RESIZE, ROBOCASA_RESIZE, 3) for k in keys if k.endswith('image')}
            state_dim = 16
        missing = keys - set(obs)
        if missing:
            raise ValueError('request lacks %s' % sorted(missing))
        for k, shape in shapes.items():
            image = np.asarray(obs[k])
            if image.shape != shape or image.dtype != np.uint8:
                raise ValueError('%s is %s %s, expected %s uint8' % (k, image.shape, image.dtype, shape))
        state = np.asarray(obs['observation/state'], dtype=np.float32)
        if state.shape != (state_dim,) or not np.all(np.isfinite(state)):
            raise ValueError('observation/state shape %s (expected %d finite values)' % (state.shape, state_dim))
        prompt = obs['prompt'] if isinstance(obs['prompt'], str) else np.asarray(obs['prompt']).item()
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('prompt must be a non-empty string')
        return prompt, state

    def raw_sample(self, obs, prompt, state):
        if self.env == 'robomme':
            front, wrist = np.asarray(obs['observation/image']), np.asarray(obs['observation/wrist_image'])
            if self.jpeg_quality:
                front, wrist = jpeg_roundtrip(front, self.jpeg_quality), jpeg_roundtrip(wrist, self.jpeg_quality)
            images = {'front': np.ascontiguousarray(front), 'wrist': np.ascontiguousarray(wrist)}
        else:
            images = {'agentview_left': np.asarray(obs['observation/image']),
                      'eye_in_hand': np.asarray(obs['observation/wrist_image']),
                      'agentview_right': np.asarray(obs['observation/right_image'])}
        return {'env': self.env, 'images': images, 'state': state, 'prompt': prompt}

    def inputs(self, raw):
        return self._inputs(dict(raw))

    def outputs(self, normalized_actions, raw_state):
        return self._outputs({'actions': normalized_actions, 'state': raw_state})['actions']


class W1Model:
    """pi0.5 sample_actions with explicit noise (native model, or a no-weights stand-in for CPU checks)."""

    def __init__(self, model_cfg, params_dir=None, stub=None):
        import jax
        self.kind = 'stub' if stub else 'model'
        self.stub = stub
        self.fixture = None  # stub 'fixture': a callable returning the normalized actions to emit
        self._rng = jax.random.key(0)
        if stub is None:
            import jax.numpy as jnp
            from openpi.models import model as _model
            from openpi.shared import nnx_utils
            model = model_cfg.load(_model.restore_params(pathlib.Path(params_dir), dtype=jnp.bfloat16))
            self._sample = nnx_utils.module_jit(model.sample_actions)
        self.horizon, self.dim = model_cfg.action_horizon, model_cfg.action_dim

    def sample(self, inputs, noise):
        import jax
        import jax.numpy as jnp
        from openpi.models import model as _model
        batch = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        observation = _model.Observation.from_dict(batch)
        noise = np.asarray(noise, dtype=np.float32).reshape(1, self.horizon, self.dim)
        started = time.monotonic()
        if self.stub is None:
            self._rng, rng = jax.random.split(self._rng)
            actions = np.asarray(self._sample(rng, observation, noise=jnp.asarray(noise))[0])
        elif self.stub == 'fixture':
            actions = np.asarray(self.fixture(), dtype=np.float32)
        elif self.stub == 'noise':
            actions = noise[0]
        else:
            actions = np.zeros((self.horizon, self.dim), np.float32)
        return actions, (time.monotonic() - started) * 1000


class Donor:
    """Wrong-context probe: field lines of a training demo of the same task at the same step."""

    def __init__(self, release_dir, condition):
        release_dir = pathlib.Path(release_dir)
        self.condition = wd.canonical_condition(condition)
        if not expected_fields(self.condition) or self.condition == 'N':
            raise ValueError('The wrong-context probe needs a condition with informative fields, not ' + self.condition)
        episodes = json.loads((release_dir / 'episodes.json').read_text())
        self.by_task = {}
        for e in sorted(episodes, key=lambda e: e['start']):
            if e['role'] == 'train':
                self.by_task.setdefault(e['task'], []).append(e)
        name = self.condition
        if not (release_dir / ('prompts-%s.json' % name)).is_file():
            name = wd.SLUGS[self.condition]
        self.strings = json.loads((release_dir / ('prompts-%s.json' % name)).read_text())
        self.index = np.load(release_dir / ('prompts-%s.npy' % name), mmap_mode='r')
        self.release = json.loads((release_dir / 'manifest.json').read_text()).get('release')

    def pick(self, task, episode):
        episodes = self.by_task.get(task)
        if not episodes:
            raise ValueError('No training demos of task %r in the donor release' % task)
        return episodes[wd.stable_int('w1-wrong-context', task, episode) % len(episodes)]

    def apply(self, prompt, task, episode, step):
        donor = self.pick(task, episode)
        frame = min(max(int(step), 0), donor['frames'] - 1)
        text = self.strings[int(self.index[donor['start'] + frame])]
        mine, theirs = wd.split_prompt(prompt), wd.split_prompt(text)
        lines = [mine['instruction']] + ['%s: %s' % (f, theirs[f]) for f in expected_fields(self.condition)]
        return '\n'.join(lines), {'donor_episode': donor['episode_id'], 'donor_frame': frame,
                                  'donor_release': self.release}


class W1Adapter:
    """Websocket adapter for one environment: control protocol, audits, noise, probes."""

    def __init__(self, env, pipeline, model, tokenizer_sp, condition, probe=None, donor=None, allow_truncation=False):
        self.env, self.pipeline, self.model, self.sp = env, pipeline, model, tokenizer_sp
        self.condition = wd.canonical_condition(condition)
        self.probe = probe
        self.donor = donor
        if probe == 'wrong' and donor is None:
            raise ValueError('probe wrong needs a donor release')
        self.allow_truncation = allow_truncation
        self.protocol = PROTOCOLS[env]
        self.max_token_len = int(pipeline.model_cfg.max_token_len)
        self.episodes = {}
        self.requests = self.resets = 0
        self.audit_log = None     # probe runs: file object for served-prompt changes (serve_w1_policy --audit-log)
        self._served = {}         # episode_key -> sha of the last logged served prompt

    # -- helpers
    def _task_episode_step(self, control):
        if self.env == 'robomme':
            return str(control.get('task')), str(control.get('episode')), int(control.get('step', 0))
        key = str(control.get('episode_key', ''))
        parts = key.split('|')
        if len(parts) != 3:
            raise ValueError('robocasa episode_key %r is not task|split|name' % key)
        return parts[0], parts[2], int(control.get('chunk_index', 0)) * int(control.get('replan_steps', 5))

    def audit_prompt(self, prompt):
        # Additional text conditions: the 7 new conditions need split_prompt_w2 (subgoal / robomme's I+PM-KV '='
        # separator); every original condition is untouched, still wd.split_prompt exactly as before. RoboCasa C/C+PM
        # name the subgoal line 'subtask' (SUBGOAL_LINE_W2); any other pair passes the default 'subgoal'.
        parsed = (split_prompt_w2(prompt, self.env, SUBGOAL_LINE_W2.get((self.env, self.condition), 'subgoal'))
                  if self.condition in wd.W2_TEXT_CONDITIONS else wd.split_prompt(prompt))
        want = expected_fields(self.condition)
        problems = []
        if parsed['order'] != want or parsed['extra']:
            problems.append('prompt fields %s (+%d extra lines), served condition %s expects %s'
                            % (parsed['order'], len(parsed['extra']), self.condition, want))
        if not parsed['instruction'].strip():
            problems.append('empty instruction line')
        tokens = wd.token_count(self.sp, prompt)
        return {'condition': self.condition, 'tokens': tokens, 'max_token_len': self.max_token_len,
                'truncated': tokens > self.max_token_len, 'template_problems': problems}

    def _noise(self, control, key):
        if self.env == 'robomme':
            import jax
            state = self.episodes.get(key)
            if state is None:
                raise ValueError('Episode %s was not reset on this server' % key)
            chunk = int(control['chunk_index'])
            if chunk != state['chunks']:
                raise ValueError('chunk_index %d out of order (expected %d)' % (chunk, state['chunks']))
            state['rng'], sample_rng = jax.random.split(state['rng'])
            state['chunks'] += 1
            noise = np.asarray(jax.random.normal(sample_rng, (1, wd.HORIZON, wd.MODEL_ACTION_DIM)), dtype=np.float32)
            return noise[0], {'seed': state['seed'], 'chunk_index': chunk}
        if control.get('noise_seed') is None:
            raise ValueError('robocasa infer without noise_seed (runner must use --noise seeded)')
        seed = int(control['noise_seed'])
        return robocasa_noise(seed), {'noise_seed': seed, 'chunk_index': control.get('chunk_index')}

    # -- served entry point
    def infer(self, incoming):
        obs = dict(incoming)
        control = obs.pop(CONTROL_KEY, None)
        if not isinstance(control, dict) or control.get('protocol') != self.protocol:
            raise ValueError('W1 %s server needs the %s control block (unpaired plain requests are refused)'
                             % (self.env, self.protocol))
        command, key = control.get('command'), str(control.get('episode_key'))
        if command == 'reset':
            self.resets += 1
            if self.env == 'robomme':
                import jax
                seed = int(control.get('seed', 42))
                self.episodes[key] = {'rng': jax.random.key(seed), 'chunks': 0, 'seed': seed}
                while len(self.episodes) > 4096:
                    self.episodes.pop(next(iter(self.episodes)))
                return {'reset_ok': True, 'episode_key': key, 'seed': seed, 'protocol': self.protocol,
                        'context_audit': {'reset': True, 'episode_key': key}}
            return {'context_audit': {'reset': True, 'episode_key': key, 'protocol': self.protocol, 'resets': self.resets}}
        if command == 'end':
            self.episodes.pop(key, None)
            return {'end_ok': True, 'episode_key': key}
        if command != 'infer':
            raise ValueError('Unknown command %r' % command)
        started = time.perf_counter()
        prompt, state = self.pipeline.validate(obs)
        audit = self.audit_prompt(prompt)
        audit.update(episode_key=key, chunk_index=control.get('chunk_index'), probe=self.probe)
        if audit['template_problems']:
            return {'error': 'prompt_template', 'context_audit': audit}
        if self.probe == 'wrong':
            task, episode, step = self._task_episode_step(control)
            prompt, info = self.donor.apply(prompt, task, episode, step)
            audit['wrong_context'] = dict(info, received_sha256=sha_bytes(obs['prompt'].encode()
                                                                           if isinstance(obs['prompt'], str) else b''),
                                          served_prompt=prompt)
            audit['tokens'] = wd.token_count(self.sp, prompt)
            audit['truncated'] = audit['tokens'] > self.max_token_len
            if self.audit_log is not None:  # one line per change of the served text within an episode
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
        noise, noise_info = self._noise(control, key)
        audit.update(noise_info, noise_sha256=sha_bytes(np.ascontiguousarray(noise).tobytes())[:16])
        raw = self.pipeline.raw_sample(obs, prompt, state)
        inputs = self.pipeline.inputs(raw)
        valid = int(np.asarray(inputs['tokenized_prompt_mask']).sum())
        if valid != min(audit['tokens'], self.max_token_len):
            raise ValueError('served token count %d differs from the audit count %d' % (valid, audit['tokens']))
        normalized, model_ms = self.model.sample(inputs, noise)
        actions = self.pipeline.outputs(normalized, state)
        if actions.shape != (wd.HORIZON, OUTPUT_DIM[self.env]) or not np.all(np.isfinite(actions)):
            raise ValueError('unexpected action chunk %s' % (actions.shape,))
        self.requests += 1
        server_ms = (time.perf_counter() - started) * 1000
        audit.update(tokens_before_truncation=audit['tokens'], state_normalized_absmax=float(np.abs(inputs['state']).max()))
        return {'actions': actions, 'state': state, 'server_timing': {'infer_ms': server_ms},
                'policy_timing': {'infer_ms': model_ms}, 'context_audit': audit}


def describe(env, run, step, checkpoint, model_cfg, norm_info, adapter, pipeline, stub):
    """Server identity published in the websocket metadata (context_vla)."""
    return {'protocol': PROTOCOLS[env], 'w1': True, 'variant': 'w1', 'version': VERSION, 'env': env,
            'run_id': run['run_id'], 'mode': run['mode'], 'train_condition': run['condition'], 'seed': run['seed'],
            'step': int(step), 'eval_condition': adapter.condition, 'probe': adapter.probe,
            'stream_fingerprint': run.get('expected_stream_fingerprint'),
            **checkpoint_fingerprint(checkpoint), 'norm_stats_sha256': norm_info['sha256'],
            'action_horizon': model_cfg.action_horizon, 'action_dim': model_cfg.action_dim,
            'output_action_dim': OUTPUT_DIM[env], 'max_token_len': model_cfg.max_token_len,
            'discrete_state_input': bool(model_cfg.discrete_state_input), 'state_input': 'none',
            'normalization': wd.NORM_TYPES[env], 'use_quantile_norm': wd.NORM_TYPES[env] == 'quantile',
            'weights_frozen': True, 'stub_model': stub is not None, 'stub_mode': stub,
            'jpeg_roundtrip_quality': pipeline.jpeg_quality,
            'image_preprocessing': ('JPEG q95 round trip (release encoder) then ResizeImages 224' if env == 'robomme'
                                    else 'client resize_with_pad 224 (identity ResizeImages); training frames were h264'),
            'replan_steps_expected': 5,
            'noise': ('per-episode rng = key(seed), split per chunk, normal(1,10,32)' if env == 'robomme'
                      else 'default_rng(control.noise_seed).standard_normal((10, 32))')}
