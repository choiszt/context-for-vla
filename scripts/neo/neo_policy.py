"""NEO-VLA policy adapter for the Context-for-VLA evaluation protocol.

The frozen LIBERO runners -- the LIBERO ladder evaluation runner with the 16-step execution patch
(LADDER_EXEC_STEPS=16) and scripts/liberomem/lmem_eval_runner.py -- talk the openpi
websocket protocol: per request two 224x224 frames (the raw buffer turned 180 degrees, then resize_with_pad: the
training frames), the 8-value policy state [robot0_eef_pos (world), quat2axisangle(robot0_eef_quat),
robot0_gripper_qpos (2)] and the condition text, with the control block {protocol, episode_key, command
reset|infer|end, experiment_seed, task_id, init_id, chunk_index}.

One request -> one VLAKit Predictor request (neo_vla.serve.predictor), built as the authors' LIBERO client
(neo_vla.bench.client / bench.libero) and our training adapter (scripts/neo/cvla_neo_data.py) build theirs:
  images      the two frames as sent, slot 2 empty; +blind checkpoints: all-zero frames (blind value 0);
  state       one 29-value record (None = unknown): position = eef_pos - the scene's base offset, 6D = columns 0 and 1 of
              R_base<-ee = Rodrigues(state[3:6]), aperture = (qpos0 - raw_open) / (raw_closed - raw_open) clipped to
              [0, 1]; joints and hand unknown (our corpus has none, stage_libero's eval.json: joints false);
  geometry    intrinsics of stage_libero/eval.json (256 grid, as training); poses R_base<-cam in OpenCV axes as
              [R[:,2], -R[:,1]]: the task's scene camera (from the NEO geometry tables, key suite/index or
              libero_mem/<task>), the wrist R_base<-ee . C (C: the table's wrist mount);
  history     the previous request of the episode (frames, record, poses) with gap = the rows executed since (16);
  prompt      head + the runner's text + tail, the head and tail of render_prompt(libero_franka_sim, camera:1, 20 Hz):
              training's splice (CvlaNeoDataset._prompt), byte for byte;
  directory   the run's training directory of the suite (dim_valid from its record), or none + explicit columns
              (stage_libero: eval.json model_columns 7..13);
  noise       noise_seed = libero_conditions.stable_seed(seed, task, init, chunk): the runner's pairing seed.
Decoding (the authors' BenchPolicy.decode): the chunk is in the wrist camera's frame (frame_ref camera:1): dpos and drot
@ R^T, R = the wrist pose of the request rebuilt from its 6 numbers, divided by the suite's unit factors (eval.json
units; LIBERO-Mem: 1.2371 cm per unit, translation only: drot is not emitted and is sent as 0), gripper +1 when the
canonical value >= 0.5 else -1. The first `served` rows go back; the runner executes LADDER_EXEC_STEPS of them.
Batching: request threads build and check their Observation; one batcher thread owns the GPU and predicts every waiting
Observation in one Predictor call (rows do not interact; each request draws its noise from its own seed).
"""
from __future__ import annotations

import hashlib
import json
import math
import queue
import threading
import time
from pathlib import Path

import numpy as np

VERSION = 'neo-policy-v1'
FAMILY = 'neo-vla'
CONTROL_KEY = '_context_vla'
PROTOCOL = 'context-vla-libero-v1'
CONFIG = {'libero': 'neo_ladder', 'liberomem': 'neo_lmem'}
KEY = 'libero_franka_sim'
FRAME_REF = 'camera:1'
CONTROL_HZ = 20.0
SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
IMAGE_FIELDS = ('observation/image', 'observation/wrist_image')
IMAGE_SHAPE = (224, 224, 3)
STATE_DIM = 8
PROTOCOL_TOKEN_BUDGET = 200   # the runners' identity check (pi0.5's PaliGemma budget); NEO's own cap: max_text_tokens
# scripts/neo/cvla_neo_data.py LIBERO_MEM_UNITS / libero_directories (the directory names training wrote)
LIBERO_MEM_UNITS = {'translation_cm_per_unit': [1.2371, 1.2371, 1.2371], 'rotation_rad_per_unit': 0.1025}
DIRECTORIES = {'libero': {s: 'libero_cvla_%s_lerobot' % s.replace('libero_', '') for s in SUITES},
               'liberomem': {'libero_mem': 'libero_cvla_mem_lerobot'}}
TRANSLATION_ONLY = {'libero': False, 'liberomem': True}
DPOS, DROT, GRIP = slice(7, 10), slice(10, 13), 13
MARKER = '\u0000TASK\u0000'


def rodrigues(v):
    v = np.asarray(v, dtype=np.float64)
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def extrinsics_6(R):
    """R_base<-camera (OpenCV axes) -> [forward, up] as float32-rounded floats (neo_vla.bench.client.extrinsics_6)."""
    R = np.asarray(R, dtype=np.float64)
    return [float(x) for x in np.concatenate([R[:, 2], -R[:, 1]]).astype(np.float32)]


def rotation_from_extrinsics_6(six):
    """neo_vla.bench.client.rotation_from_extrinsics_6: the rotation the authors' client decodes with."""
    v = np.asarray(six, dtype=np.float64).reshape(6)
    forward, up = v[:3], v[3:]
    return np.column_stack([np.cross(-up, forward), -up, forward])


def prompt_parts(render_prompt, key=KEY, frame_ref=FRAME_REF, control_hz=CONTROL_HZ):
    """(head, tail) around the task text, as CvlaNeoDataset._cvla_head splits render_prompt at a marker."""
    text = render_prompt(key, frame_ref, control_hz, MARKER)
    head, tail = text.split(MARKER)
    return head, tail


class Geometry:
    """What a request does not carry: scene-camera poses and base offsets per task, the wrist mount C, intrinsics, the
    gripper's raw values, the unit factors."""

    def __init__(self, env, geometry_dir, eval_json):
        self.env = env
        name = 'liberomem.json' if env == 'liberomem' else 'libero.json'
        path = Path(geometry_dir) / name
        table = json.loads(path.read_text())
        self.tasks = {t['key']: t for t in table['tasks']}
        self.C = np.asarray(table['wrist_mount']['C'], dtype=np.float64)
        spec = json.loads(Path(eval_json).read_text())
        cams = {c['slot']: c for c in spec['cameras']}
        self.intrinsics = [[float(x) for x in cams[s]['intrinsics']] for s in (0, 1)]
        grip = spec['arms'][0]['gripper']
        self.raw_open, self.raw_closed = float(grip['raw_open']), float(grip['raw_closed'])
        self.model_columns = spec['arms'][0].get('model_columns')
        self.units = dict(spec['units'])
        self.sha = {'geometry': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'eval_json': hashlib.sha256(Path(eval_json).read_bytes()).hexdigest()}
        want = (['libero_mem/%d' % i for i in range(10)] if env == 'liberomem'
                else ['%s/%d' % (s, i) for s in SUITES for i in range(10)])
        missing = [k for k in want if k not in self.tasks]
        if missing:
            raise ValueError('%s lacks tasks %s' % (path, missing[:5]))

    def task(self, task_id):
        """(geometry record, suite, units) of the runner's task id: SUITES.index(suite) * 10 + index (LIBERO), the
        0-based task (LIBERO-Mem)."""
        task_id = int(task_id)
        if self.env == 'liberomem':
            if not 0 <= task_id < 10:
                raise ValueError('LIBERO-Mem task id %d' % task_id)
            return self.tasks['libero_mem/%d' % task_id], 'libero_mem', LIBERO_MEM_UNITS
        if not 0 <= task_id < 40:
            raise ValueError('LIBERO task id %d' % task_id)
        suite = SUITES[task_id // 10]
        return self.tasks['%s/%d' % (suite, task_id % 10)], suite, self.units[suite]

    def record(self, state, base_offset):
        """(29-value record as a list, None where unknown; R_base<-ee) of one 8-value policy state."""
        state = np.asarray(state, dtype=np.float64)
        R = rodrigues(state[3:6])
        rec = [None] * 29
        rec[7:10] = [float(x) for x in state[0:3] - np.asarray(base_offset, dtype=np.float64)]
        rec[10:16] = [float(x) for x in np.concatenate([R[:, 0], R[:, 1]])]
        travelled = (float(state[6]) - self.raw_open) / (self.raw_closed - self.raw_open)
        rec[16] = min(max(travelled, 0.0), 1.0)
        return [None if x is None else float(np.float32(x)) for x in rec], R


class Batcher:
    """One thread owns the GPU: it takes every waiting Observation and predicts them together."""

    def __init__(self, model, max_batch=32):
        self.model, self.max_batch = model, int(max_batch)
        self.queue = queue.Queue()
        self.lock = threading.Lock()
        self.stats = self.fresh()
        self.thread = threading.Thread(target=self.loop, name='neo-batcher', daemon=True)

    @staticmethod
    def fresh():
        return {'requests': 0, 'batches': 0, 'model_ms': 0.0, 'by_size': {}}

    def start(self):
        self.thread.start()

    def submit(self, observation):
        item = {'obs': observation, 'event': threading.Event(), 'queued': time.perf_counter()}
        self.queue.put(item)
        item['event'].wait()
        if 'error' in item:
            raise RuntimeError('batched NEO prediction failed: %s' % item['error'])
        return item['chunk'], item['batch'], item['model_ms']

    def run(self, items):
        t0 = time.perf_counter()
        chunks = self.model.predict([it['obs'] for it in items])
        ms = (time.perf_counter() - t0) * 1000
        for it, chunk in zip(items, chunks):
            it.update(chunk=chunk, batch=len(items), model_ms=ms)
        with self.lock:
            s = self.stats
            s['requests'] += len(items)
            s['batches'] += 1
            s['model_ms'] += ms
            b = s['by_size'].setdefault(str(len(items)), {'batches': 0, 'model_ms': 0.0})
            b['batches'] += 1
            b['model_ms'] += ms
        return ms

    def loop(self):
        import traceback
        while True:
            items = [self.queue.get()]
            while len(items) < self.max_batch:
                try:
                    items.append(self.queue.get_nowait())
                except queue.Empty:
                    break
            try:
                self.run(items)
            except Exception:  # noqa: BLE001  (every waiter gets the error)
                message = traceback.format_exc()[-3000:]
                for it in items:
                    it['error'] = message
            for it in items:
                it['event'].set()


class NeoModel:
    """A served step: neo_vla.serve.loader.load_policy + Predictor (arm slot 0, the step's min_gap)."""

    kind = 'neo'

    def __init__(self, step_dir, *, config_path=None, device='cuda', weights='auto', mmap=True):
        import torch
        from neo_vla.serve.loader import load_policy
        from neo_vla.serve.predictor import Predictor
        self.torch = torch
        original = torch.load

        def load(*args, **kwargs):  # the 12.6 GB state.pt mapped instead of read into anonymous memory
            if mmap and 'mmap' not in kwargs:
                try:
                    return original(*args, mmap=True, **kwargs)
                except (RuntimeError, ValueError, TypeError):
                    pass
            return original(*args, **kwargs)

        torch.load = load
        try:
            self.policy, self.report = load_policy(step_dir, config_path=config_path, device=device, weights=weights)
        finally:
            torch.load = original
        meta = self.report.meta or {}
        self.min_gap = int((meta.get('history') or {}).get('min_gap', 8))
        self.predictor = Predictor(self.policy, arm_slots=(0,), min_gap=self.min_gap, device=device)
        self.max_text_tokens = int(self.policy.encoder.max_text_tokens)
        self.chunk = int(self.policy.decoder.chunk)
        self.embodiments = self.policy.embodiments
        self.tokenize_lock = threading.Lock()

    def has_directory(self, name):
        return name in self.embodiments.datasets

    def tokens(self, text):
        with self.tokenize_lock:
            return len(self.policy.encoder.text_ids(text))

    def observation(self, payload):
        with self.tokenize_lock:   # a fast tokenizer is not safe to share between threads
            return self.predictor.observation(payload)

    def predict(self, observations):
        return self.predictor(observations)   # torch.inference_mode inside

    def decode(self, observation, chunk):
        out = self.predictor.decode(observation, chunk)
        return out['actions'], out['clips']


class StubModel:
    """No torch, no weights: zero motion, open gripper (protocol tests on a CPU host)."""

    kind = 'stub'
    max_text_tokens = 256
    chunk = 30
    min_gap = 8
    report = None

    def has_directory(self, name):
        return True

    def tokens(self, text):
        return len(text.split())

    def observation(self, payload):
        if payload['history'] is not None and payload['history']['gap'] < self.min_gap:
            raise ValueError('history gap %d < %d' % (payload['history']['gap'], self.min_gap))
        return payload

    def predict(self, observations):
        return [None for _ in observations]

    def decode(self, observation, chunk):
        out = np.full((1, 30, 26), np.nan, dtype=np.float32)
        out[:, :, 7:13] = 0.0
        out[:, :, 13] = 0.0
        return out, {}


class NeoAdapter:
    """Websocket adapter for the LIBERO protocol: control commands, per-episode history, geometry, decoding."""

    def __init__(self, env, model, batcher, geometry, parts, *, exec_steps=16, served=16, blind=False,
                 directories=None, dim_valid=None):
        if env not in CONFIG:
            raise ValueError('NEO adapter serves %s, not %s' % (sorted(CONFIG), env))
        self.env, self.model, self.batcher, self.geo = env, model, batcher, geometry
        self.head, self.tail = parts
        self.exec_steps, self.served = int(exec_steps), int(served)
        if not model.min_gap <= self.exec_steps <= self.served <= int(model.chunk):
            raise ValueError('exec %d / served %d / chunk %d / min_gap %d' % (self.exec_steps, self.served, model.chunk,
                                                                             model.min_gap))
        self.blind = bool(blind)
        self.directories = dict(directories or {})
        self.dim_valid = dim_valid
        self.translation_only = TRANSLATION_ONLY[env]
        self.protocol = PROTOCOL
        self.episodes = {}
        self.lock = threading.Lock()
        self.requests = self.resets = 0
        self.clips = {}

    def text(self, prompt):
        return self.head + prompt + self.tail

    # -- protocol
    def infer(self, incoming):
        obs = dict(incoming)
        control = obs.pop(CONTROL_KEY, None)
        if not isinstance(control, dict) or control.get('protocol') != self.protocol:
            raise ValueError('NEO %s server needs the %s control block' % (self.env, self.protocol))
        command, key = control.get('command'), str(control.get('episode_key'))
        if command == 'reset':
            with self.lock:
                self.resets += 1
                self.episodes[key] = {'prev': None, 'requests': 0}
                while len(self.episodes) > 4096:
                    self.episodes.pop(next(iter(self.episodes)))
                count = self.resets
            return {'context_audit': {'reset': True, 'episode_key': key, 'reset_count': count,
                                      'protocol': self.protocol, 'pairing': 'stable_seed(seed, task, init, chunk)'}}
        if command == 'end':
            with self.lock:
                self.episodes.pop(key, None)
            return {'end_ok': True, 'episode_key': key}
        if command != 'infer':
            raise ValueError('Unknown command %r' % command)
        return self._infer(obs, control, key)

    def validate(self, obs):
        missing = (set(IMAGE_FIELDS) | {'observation/state', 'prompt'}) - set(obs)
        if missing:
            raise ValueError('request lacks %s' % sorted(missing))
        images = []
        for k in IMAGE_FIELDS:
            image = np.asarray(obs[k])
            if image.shape != IMAGE_SHAPE or image.dtype != np.uint8:
                raise ValueError('%s is %s %s, expected %s uint8' % (k, image.shape, image.dtype, IMAGE_SHAPE))
            images.append(np.ascontiguousarray(image))
        state = np.asarray(obs['observation/state'], dtype=np.float64)
        if state.shape != (STATE_DIM,) or not np.all(np.isfinite(state)):
            raise ValueError('observation/state %s (expected %d finite values)' % (state.shape, STATE_DIM))
        prompt = obs['prompt'] if isinstance(obs['prompt'], str) else np.asarray(obs['prompt']).item()
        if not isinstance(prompt, str):
            raise ValueError('prompt must be a string')
        return images, state, prompt

    def _infer(self, obs, control, key):
        from libero_conditions import stable_seed
        started = time.perf_counter()
        with self.lock:
            ep = self.episodes.get(key)
        if ep is None:
            raise ValueError('Missing episode reset for this server instance')
        images, state, prompt = self.validate(obs)
        chunk_index = int(control['chunk_index'])
        task_id = int(control['task_id'])
        seed = stable_seed(int(control['experiment_seed']), task_id, int(control['init_id']), chunk_index)
        geo, suite, units = self.geo.task(task_id)
        record, R_ee = self.geo.record(state, geo['base_offset_m'])
        pose_wrist = extrinsics_6(R_ee @ self.geo.C)
        poses = [extrinsics_6(geo['scene_camera']['R_base_from_cam_opencv']), pose_wrist, None]
        if self.blind:
            images = [np.zeros_like(im) for im in images]
        frames = [images[0], images[1], None]
        text = self.text(prompt)
        tokens = self.model.tokens(text)
        audit = {'protocol': self.protocol, 'episode_key': key, 'chunk_index': chunk_index, 'prompt': prompt,
                 'tokens_before_truncation': tokens, 'tokens_after_truncation': tokens, 'truncated': False,
                 'max_text_tokens': self.model.max_text_tokens, 'noise_seed': seed, 'model_family': FAMILY,
                 'suite': suite, 'blind': self.blind}
        if tokens > self.model.max_text_tokens:
            audit['truncated'] = True
            return {'error': 'prompt_truncated', 'context_audit': audit}
        prev = ep['prev']
        history = None if prev is None else {'images': prev['frames'], 'state': [prev['record']], 'body': None,
                                             'camera_extrinsics': prev['poses'], 'gap': self.exec_steps}
        payload = {'embodiment': KEY, 'directory': self.directories.get(suite), 'prompt': text, 'images': frames,
                   'arm_slots': [0], 'state': [record], 'body': None,
                   'intrinsics': [self.geo.intrinsics[0], self.geo.intrinsics[1], None], 'camera_extrinsics': poses,
                   'frame_ref': FRAME_REF, 'dim_valid': self.dim_valid, 'body_dim_valid': None, 'history': history,
                   'noise_seed': seed}
        observation = self.model.observation(payload)
        chunk, batch, model_ms = self.batcher.submit(observation)
        values, clips = self.model.decode(observation, chunk)
        v = np.asarray(values, dtype=np.float64)[0]
        R = rotation_from_extrinsics_6(pose_wrist)
        dpos = v[:, DPOS] @ R.T
        drot = np.zeros_like(dpos) if self.translation_only else v[:, DROT] @ R.T
        grip = v[:, GRIP]
        if not (np.all(np.isfinite(dpos)) and np.all(np.isfinite(drot)) and np.all(np.isfinite(grip))):
            raise ValueError('the step emitted no %s for %s' % (
                [n for n, b in (('dpos', dpos), ('drot', drot), ('gripper', grip)) if not np.all(np.isfinite(b))],
                self.directories.get(suite)))
        out = np.concatenate([dpos / np.asarray(units['translation_cm_per_unit'], dtype=np.float64),
                              drot / float(units['rotation_rad_per_unit']),
                              np.where(grip >= 0.5, 1.0, -1.0)[:, None]], axis=1)[:self.served].astype(np.float32)
        with self.lock:
            ep['prev'] = {'frames': frames, 'record': record, 'poses': poses}
            ep['requests'] += 1
            self.requests += 1
            for k, n in (clips or {}).items():
                self.clips[k] = self.clips.get(k, 0) + int(n)
        audit.update(batch=batch, gap=None if prev is None else self.exec_steps,
                     noise_sha256=hashlib.sha256(str(seed).encode()).hexdigest()[:16])
        return {'actions': out, 'state': state.astype(np.float32), 'context_audit': audit,
                'policy_timing': {'infer_ms': model_ms, 'batch': batch},
                'adapter_timing': {'total_ms': (time.perf_counter() - started) * 1000}}


def describe(env, run_id, step, step_dir, adapter, model, extra=None):
    """Server identity (websocket metadata 'context_vla'), with the fields the ladder runners check."""
    ident = {'protocol': PROTOCOL, 'config': CONFIG[env], 'model_family': FAMILY, 'version': VERSION, 'env': env,
             'run_id': run_id, 'step': int(step), 'weights_frozen': True, 'discrete_state_input': False,
             'action_horizon': adapter.served, 'exec_steps': adapter.exec_steps, 'model_action_horizon': model.chunk,
             'history_min_gap': model.min_gap,
             'max_token_len': PROTOCOL_TOKEN_BUDGET, 'neo_max_text_tokens': model.max_text_tokens,
             'max_token_len_note': "max_token_len is the runners' protocol constant (pi0.5 PaliGemma budget); NEO "
                                   'refuses a prompt over neo_max_text_tokens (prompt_truncated) and never truncates',
             'embodiment': KEY, 'frame_ref': FRAME_REF, 'blind': adapter.blind, 'stub_model': model.kind == 'stub',
             'directories': adapter.directories, 'dim_valid': None if adapter.dim_valid is None else
             [[i for i, f in enumerate(arm) if f] for arm in adapter.dim_valid],
             'translation_only': adapter.translation_only, 'geometry_sha256': adapter.geo.sha,
             'prompt_head_sha256': hashlib.sha256(adapter.head.encode()).hexdigest(),
             'prompt_tail_sha256': hashlib.sha256(adapter.tail.encode()).hexdigest(),
             'image_preprocessing': 'runner frames as sent (raw buffer turned 180 degrees, resize_with_pad 224 = the '
                                    'training frames); Predictor snap_grid / place_views',
             'state_input': '29-value record: eef - base offset, 6D of Rodrigues(axis-angle), canonical aperture; '
                            'joints and hand unknown',
             'history': 'previous request of the episode, gap = exec steps', 'step_dir': str(step_dir)}
    ident.update(extra or {})
    return json.loads(json.dumps(ident, default=str))
