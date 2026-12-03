"""NEO-VLA behind the W1 evaluation protocols: RoboMME (robomme-eval-v1) and RoboCasa365 (robocasa-eval-v1).

The frozen W1 runners (robomme_eval_w1.py, robocasa_eval.py) talk the openpi websocket protocol with the W1 control
block. This adapter stands where the pi0.5 W1 serving policy and oft_policy.py stand. Every request is built the way
NEO's training read the W1 releases (scripts/neo/cvla_neo_data.py build_w1, scripts/neo/cvla_neo_reader.py, and the
VLAKit code the NEO runs trained with):

RoboMME (key robomme_panda_sim, frame_ref robot, 20 Hz, directory robomme_cvla):
  images   slot 0 = observation/image (front), slot 1 = observation/wrist_image, slot 2 empty: the runner's 256x256 frame
           through the release's JPEG q95 round trip (training decoded the release JPEGs at 256). PIL encodes it here: on
           96 release frames PIL 13 q95 + PIL decode gave the pixels of the release's cv2 q95 + PIL decode exactly
           (0 differing pixels); the NEO runtime has no OpenCV. No intrinsics or poses
           (training stated none).
  state    the 29-value record: joints 0-6 = state[0:7] (rad), aperture 16 = (state[7] - 0.04) / (0 - 0.04) in [0, 1];
           everything else unknown (None).
  decode   joints 0-6 are absolute pd_joint_pos targets (rad; VLAKit actions: joints are absolute joint-space targets),
           gripper 13 (canonical aperture) >= 0.5 -> -1 (close) else +1 (open): the release's raw values.
RoboCasa365 (key robocasa_panda_omron_sim, frame_ref camera:1, 20 Hz, directory robocasa365_cvla):
  images   slot 0 = observation/image (agentview_left), 1 = observation/wrist_image (eye_in_hand), 2 =
           observation/right_image (agentview_right): the runner's 224 frames (resize_with_pad of the upright render,
           training's frames); intrinsics [fx, fy, 127.5, 127.5, 256, 256] (geometry intrinsics_256, training's), poses
           R_base<-cam: the scene cameras constant (geometry), the wrist R_base<-ee . C (C: the geometry's wrist mount).
  state    position 7-9 = state[0:3] (m, base frame mobilebase0_center), 6D 10-15 = columns 0 and 1 of R(quat xyzw
           state[3:7]), aperture 16 = (state[14] - 0.04) / -0.04 in [0, 1]; body: null, now and in the history (no body
           state: the Predictor codes it STATE_UNKNOWN, as training codes the reader's all-NaN body records -- VLAKit
           conditioning.check_records; a list of 8 nulls is refused).
  decode   dpos 7-9 and drot 10-12 are in the wrist camera's frame: @ R^T (R = the request's wrist pose), divided by
           1.1316 cm and 0.0958 rad per unit; gripper >= 0.5 -> +1 (close) else -1; base x, y, yaw = body 0-2 (cm, cm,
           rad per step) / (2.85496, 2.98335, 0.06028) (cvla_neo_reader.ROBOCASA_BASE_PER_UNIT); torso 0; control mode
           +1 iff max |base| >= 0.05 else -1 (NEO does not output it; the demonstrations' rule, 99.7 % agreement). Policy order [dpos 3, drot 3, gripper, base 3, torso, mode].
Both: prompt = head + the runner's text + tail, (head, tail) = render_prompt(key, frame_ref, 20, marker) split
(CvlaNeoDataset._cvla_head: training's splice; the Predictor also refuses a head the step was not trained with); history =
the episode's previous request (frames, record, body, poses) with gap = the steps executed since (exec_steps; RoboMME checks
the runner's step counter); noise seed per (episode, chunk): RoboMME stable_int(seed, chunk_index), RoboCasa the runner's
noise_seed; dim_valid / body_dim_valid none (every trained column); the first exec_steps rows of the 30-row chunk are
served. Audits as the W1 servers: the template check is the pi0.5 W1 serving policy's own W1Adapter.audit_prompt run unchanged
(the checks of the W1 text formats, the w8 text and the S1j format; its PaliGemma count is not used), plus NEO's own token cap (prompt_truncated
above it, never truncated). Own condition only: no drop / wrong probes.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import threading
import time
from pathlib import Path

import numpy as np

import neo_policy as NP

VERSION = 'neo-w1-policy-v1'
FAMILY = NP.FAMILY
CONTROL_KEY = NP.CONTROL_KEY
ENVS = ('robomme', 'robocasa')
PROTOCOLS = {'robomme': 'robomme-eval-v1', 'robocasa': 'robocasa-eval-v1'}
KEY = {'robomme': 'robomme_panda_sim', 'robocasa': 'robocasa_panda_omron_sim'}
DIRECTORY = {'robomme': 'robomme_cvla', 'robocasa': 'robocasa365_cvla'}
FRAME_REF = {'robomme': 'robot', 'robocasa': 'camera:1'}
CONTROL_HZ = 20.0
IMAGE_FIELDS = {'robomme': ('observation/image', 'observation/wrist_image'),
                'robocasa': ('observation/image', 'observation/wrist_image', 'observation/right_image')}
IMAGE_SHAPE = {'robomme': (256, 256, 3), 'robocasa': (224, 224, 3)}
STATE_DIM = {'robomme': 8, 'robocasa': 16}
OUTPUT_DIM = {'robomme': 8, 'robocasa': 12}
JPEG_QUALITY = {'robomme': 95, 'robocasa': 0}
STATE_GRIPPER = {'robomme': (7, 0.04, 0.0), 'robocasa': (14, 0.04, 0.0)}     # column, raw open, raw closed
ACTION_GRIPPER = {'robomme': (1.0, -1.0), 'robocasa': (-1.0, 1.0)}          # raw open, raw closed
ROBOCASA_UNITS = {'translation_cm_per_unit': (1.1316, 1.1316, 1.1316), 'rotation_rad_per_unit': 0.0958}
ROBOCASA_BASE_PER_UNIT = (2.85496, 2.98335, 0.06028)
BASE_MODE_THRESHOLD = 0.05
GEOMETRY_CAMERAS = ('robot0_agentview_left', 'robot0_eye_in_hand', 'robot0_agentview_right')
PIXEL_CENTRE = 127.5
# the PaliGemma text budget the matching pi0.5 W1 servers report (the RoboCasa runner's length guard reads it)
PROMPT_BUDGET = {'robomme': 120, 'robocasa': 152}
JOINTS, DPOS, DROT, GRIP = slice(0, 7), slice(7, 10), slice(10, 13), 13
SEED_MOD = 1 << 62


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


class _WordPieces:
    """Stands in for the PaliGemma sentencepiece model in the pi0.5 W1 adapter's audit: the token count there is pi0.5's text
    budget, not NEO's, and is not used (NEO counts its own tokens)."""

    @staticmethod
    def encode(text, add_bos=False):
        return [0] * (len(str(text).split()) + int(bool(add_bos)))


class _AuditView:
    """What the pi0.5 W1 serving policy's W1Adapter.audit_prompt reads (env, condition, sp, max_token_len), so its own
    template check runs unchanged: the W1 text formats, and the w8 / S1j format checks (w8: w8_text.split_lines; S1j: robomme_s1j.decode)."""

    def __init__(self, env, condition, budget):
        self.env, self.condition, self.max_token_len, self.sp = env, condition, budget, _WordPieces()


def jpeg_roundtrip(rgb, quality):
    """The release's JPEG q95 round trip with PIL (equal pixels to cv2 q95 + PIL decode on the release frames)."""
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, 'JPEG', quality=int(quality))
    return np.array(Image.open(io.BytesIO(buf.getvalue())).convert('RGB'), dtype=np.uint8)


def quat_xyzw_matrix(q):
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-8:
        raise ValueError('degenerate end-effector quaternion %s' % list(q))
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], dtype=np.float64)


class W1Geometry:
    """What a RoboCasa request does not carry (scene-camera poses, the wrist mount, intrinsics); RoboMME has none."""

    def __init__(self, env, geometry_dir=None):
        self.env = env
        self.sha = None
        self.C = None
        self.intrinsics = [None, None, None]
        self.scene = {}
        if env != 'robocasa':
            return
        path = Path(geometry_dir) / 'robocasa.json'
        table = json.loads(path.read_text())
        self.sha = sha_bytes(path.read_bytes())
        self.C = np.asarray(table['wrist_mount']['C'], dtype=np.float64)
        cams = table['cameras']
        self.intrinsics = []
        for name in GEOMETRY_CAMERAS:
            fx, fy, _, _, w, h = cams[name]['intrinsics_256']
            self.intrinsics.append([float(fx), float(fy), PIXEL_CENTRE, PIXEL_CENTRE, float(w), float(h)])
        for slot, name in ((0, 'robot0_agentview_left'), (2, 'robot0_agentview_right')):
            six = NP.extrinsics_6(cams[name]['R_base_from_cam_opencv'])
            stated = cams[name].get('extrinsics_6')
            if stated is not None and max(abs(a - b) for a, b in zip(six, stated)) > 1e-5:
                raise ValueError('%s: extrinsics_6 %s differs from R_base_from_cam_opencv %s' % (name, stated, six))
            self.scene[slot] = six


def state_record(env, state):
    """(29-value record, None where unknown; R_base<-ee or None) of one W1 policy state."""
    state = np.asarray(state, dtype=np.float64)
    rec = [None] * 29
    col, raw_open, raw_closed = STATE_GRIPPER[env]
    travelled = (float(state[col]) - raw_open) / (raw_closed - raw_open)
    rec[16] = min(max(travelled, 0.0), 1.0)
    R = None
    if env == 'robomme':
        rec[0:7] = [float(x) for x in state[0:7]]
    else:
        R = quat_xyzw_matrix(state[3:7])
        rec[7:10] = [float(x) for x in state[0:3]]
        rec[10:16] = [float(x) for x in np.concatenate([R[:, 0], R[:, 1]])]
    return [None if x is None else float(np.float32(x)) for x in rec], R


class NeoW1Adapter:
    """Websocket adapter for one W1 environment: control commands, audits, per-episode history, decoding."""

    def __init__(self, env, model, batcher, geometry, parts, condition, w1_policy, *, exec_steps=16, budget=None):
        if env not in ENVS:
            raise ValueError('NEO W1 adapter serves %s, not %s' % (ENVS, env))
        self.env, self.model, self.batcher, self.geo = env, model, batcher, geometry
        self.head, self.tail = parts
        self.wp = w1_policy
        self.condition = w1_policy.wd.canonical_condition(condition)
        self.exec_steps = self.served = int(exec_steps)
        if not model.min_gap <= self.exec_steps <= int(model.chunk):
            raise ValueError('exec %d outside [min_gap %d, chunk %d]' % (self.exec_steps, model.min_gap, model.chunk))
        self.budget = int(budget or PROMPT_BUDGET[env])
        self._audit_view = _AuditView(env, self.condition, self.budget)
        self._audit_fn = getattr(getattr(w1_policy, 'W1Adapter', None), 'audit_prompt', None)
        self.protocol = PROTOCOLS[env]
        self.key, self.directory, self.frame_ref = KEY[env], DIRECTORY[env], FRAME_REF[env]
        if not model.has_directory(self.directory):
            raise ValueError('the step has no datasets record %s' % self.directory)
        self.episodes = {}
        self.lock = threading.Lock()
        self.requests = self.resets = 0
        self.clips = {}
        self.last_observation = None

    def text(self, prompt):
        return self.head + prompt + self.tail

    # -- audits: the pi0.5 W1 serving policy's own W1Adapter.audit_prompt (its template problems only), else oft_policy's copy of it
    def audit_template(self, prompt):
        if self._audit_fn is not None:
            return list(self._audit_fn(self._audit_view, prompt).get('template_problems') or [])
        wp, wd = self.wp, self.wp.wd
        subgoal = getattr(wp, 'SUBGOAL_LINE_W2', {}).get((self.env, self.condition), 'subgoal')
        parsed = (wp.split_prompt_w2(prompt, self.env, subgoal)
                  if self.condition in getattr(wd, 'W2_TEXT_CONDITIONS', ()) else wd.split_prompt(prompt))
        want = wp.expected_fields(self.condition)
        problems = []
        if parsed['order'] != want or parsed['extra']:
            problems.append('prompt fields %s (+%d extra lines), served condition %s expects %s'
                            % (parsed['order'], len(parsed['extra']), self.condition, want))
        if not parsed['instruction'].strip():
            problems.append('empty instruction line')
        return problems

    def validate(self, obs):
        missing = (set(IMAGE_FIELDS[self.env]) | {'observation/state', 'prompt'}) - set(obs)
        if missing:
            raise ValueError('request lacks %s' % sorted(missing))
        images = []
        for k in IMAGE_FIELDS[self.env]:
            image = np.asarray(obs[k])
            if image.shape != IMAGE_SHAPE[self.env] or image.dtype != np.uint8:
                raise ValueError('%s is %s %s, expected %s uint8' % (k, image.shape, image.dtype, IMAGE_SHAPE[self.env]))
            images.append(np.ascontiguousarray(image))
        state = np.asarray(obs['observation/state'], dtype=np.float64)
        if state.shape != (STATE_DIM[self.env],) or not np.all(np.isfinite(state)):
            raise ValueError('observation/state %s (expected %d finite values)' % (state.shape, STATE_DIM[self.env]))
        prompt = obs['prompt'] if isinstance(obs['prompt'], str) else np.asarray(obs['prompt']).item()
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('prompt must be a non-empty string')
        return images, state, prompt

    # -- protocol
    def infer(self, incoming):
        obs = dict(incoming)
        control = obs.pop(CONTROL_KEY, None)
        if not isinstance(control, dict) or control.get('protocol') != self.protocol:
            raise ValueError('NEO %s server needs the %s control block (unpaired plain requests are refused)'
                             % (self.env, self.protocol))
        command, key = control.get('command'), str(control.get('episode_key'))
        if command == 'reset':
            return self._reset(control, key)
        if command == 'end':
            with self.lock:
                self.episodes.pop(key, None)
            return {'end_ok': True, 'episode_key': key}
        if command != 'infer':
            raise ValueError('Unknown command %r' % command)
        return self._infer(obs, control, key)

    def _new_episode(self, key, **extra):
        self.episodes[key] = dict(prev=None, chunks=0, next_chunk=0, **extra)
        while len(self.episodes) > 4096:
            self.episodes.pop(next(iter(self.episodes)))

    def _reset(self, control, key):
        with self.lock:
            self.resets += 1
            if self.env == 'robomme':
                seed = int(control.get('seed', 42))
                self._new_episode(key, seed=seed)
                return {'reset_ok': True, 'episode_key': key, 'seed': seed, 'protocol': self.protocol,
                        'context_audit': {'reset': True, 'episode_key': key}}
            self._new_episode(key)
            return {'context_audit': {'reset': True, 'episode_key': key, 'protocol': self.protocol,
                                      'resets': self.resets}}

    def _episode_for(self, control, key):
        """(episode, chunk index, noise seed): the runner's executed steps and the per-chunk seed."""
        chunk = int(control.get('chunk_index', 0))
        with self.lock:
            ep = self.episodes.get(key)
            if ep is None:
                if self.env != 'robocasa':
                    raise ValueError('Episode %s was not reset on this server' % key)
                self._new_episode(key)   # the RoboCasa runner may not reset this server per episode
                ep = self.episodes[key]
        if self.env == 'robocasa':
            if int(control.get('replan_steps', -1)) != self.exec_steps:
                raise ValueError('replan_steps %s != exec steps %d of this server'
                                 % (control.get('replan_steps'), self.exec_steps))
            if chunk == 0 or chunk != ep['next_chunk']:
                ep['prev'] = None    # a new episode under the same key, or a skipped chunk: no history across it
            seed = int(control['noise_seed']) % SEED_MOD
        else:
            if chunk != ep['next_chunk']:
                raise ValueError('chunk_index %d, expected %d (consecutive chunks)' % (chunk, ep['next_chunk']))
            if 'step' in control:
                step = int(control['step'])
                if chunk == 0:
                    ep['step0'] = step
                elif 'step0' in ep and step - ep['step0'] != self.exec_steps * chunk:
                    raise ValueError('step %d at chunk %d: the runner does not execute %d steps per chunk'
                                     % (step, chunk, self.exec_steps))
            seed = self.wp.wd.stable_int('neo-w1', self.env, int(ep['seed']), chunk) % SEED_MOD
        return ep, chunk, seed

    def frames(self, images):
        if self.env == 'robomme':
            q = JPEG_QUALITY['robomme']
            return [jpeg_roundtrip(images[0], q), jpeg_roundtrip(images[1], q), None]
        return [images[0], images[1], images[2]]

    def decode(self, observation, chunk):
        """(arm values [30, 26], body values [30, 8] or None, clips) in physical units."""
        if self.model.kind == 'stub':   # protocol tests: hold the joints (RoboMME) / no motion (RoboCasa), gripper open
            arm, _ = self.model.decode(observation, chunk)
            arm = np.array(np.asarray(arm, dtype=np.float64)[0])
            body = None
            if self.env == 'robomme':
                arm[:, JOINTS] = np.asarray(observation['state'][0][0:7], dtype=np.float64)[None]
            else:
                body = np.zeros((arm.shape[0], 8))
            return arm, body, {}
        out = self.model.predictor.decode(observation, chunk)
        arm = np.asarray(out['actions'], dtype=np.float64)[0]
        body = None if out.get('body_actions') is None else np.asarray(out['body_actions'], dtype=np.float64)
        return arm, body, out.get('clips') or {}

    def actions(self, arm, body, pose_wrist):
        """[served, 8 | 12] in the runner's action layout."""
        raw_open, raw_closed = ACTION_GRIPPER[self.env]
        grip = arm[:, GRIP]
        if self.env == 'robomme':
            joints = arm[:, JOINTS]
            bad = [n for n, b in (('joints', joints), ('gripper', grip)) if not np.all(np.isfinite(b))]
            if bad:
                raise ValueError('the step emitted no %s for %s' % (bad, self.directory))
            out = np.concatenate([joints, np.where(grip >= 0.5, raw_closed, raw_open)[:, None]], axis=1)
        else:
            R = NP.rotation_from_extrinsics_6(pose_wrist)
            dpos = arm[:, DPOS] @ R.T / np.asarray(ROBOCASA_UNITS['translation_cm_per_unit'], dtype=np.float64)
            drot = arm[:, DROT] @ R.T / float(ROBOCASA_UNITS['rotation_rad_per_unit'])
            base = None if body is None else body[:, 0:3] / np.asarray(ROBOCASA_BASE_PER_UNIT, dtype=np.float64)
            bad = [n for n, b in (('dpos', dpos), ('drot', drot), ('gripper', grip), ('base', base))
                   if b is None or not np.all(np.isfinite(b))]
            if bad:
                raise ValueError('the step emitted no %s for %s' % (bad, self.directory))
            mode = np.where(np.abs(base).max(axis=1) >= BASE_MODE_THRESHOLD, 1.0, -1.0)
            out = np.concatenate([dpos, drot, np.where(grip >= 0.5, raw_closed, raw_open)[:, None], base,
                                  np.zeros((len(base), 1)), mode[:, None]], axis=1)
        out = out[:self.served].astype(np.float32)
        if out.shape != (self.served, OUTPUT_DIM[self.env]) or not np.all(np.isfinite(out)):
            raise ValueError('unexpected action chunk %s' % (out.shape,))
        return out

    def _infer(self, obs, control, key):
        started = time.perf_counter()
        images, state, prompt = self.validate(obs)
        text = self.text(prompt)
        tokens = self.model.tokens(text)
        audit = {'condition': self.condition, 'template_problems': self.audit_template(prompt), 'episode_key': key,
                 'chunk_index': control.get('chunk_index'), 'probe': None, 'model_family': FAMILY,
                 'tokens': tokens, 'token_source': 'neo', 'tokens_before_truncation': tokens,
                 'neo_max_text_tokens': self.model.max_text_tokens, 'max_token_len': self.budget,
                 'truncated': tokens > self.model.max_text_tokens}
        if audit['template_problems']:
            return {'error': 'prompt_template', 'context_audit': audit}
        if audit['truncated']:
            return {'error': 'prompt_truncated', 'context_audit': audit}
        ep, chunk, seed = self._episode_for(control, key)
        record, R_ee = state_record(self.env, state)
        frames = self.frames(images)
        if self.env == 'robocasa':
            pose_wrist = NP.extrinsics_6(R_ee @ self.geo.C)
            poses = [self.geo.scene[0], pose_wrist, self.geo.scene[2]]
            body = None   # nothing read (STATE_UNKNOWN), not a list of nulls (the Predictor refuses that)
        else:
            pose_wrist, poses, body = None, [None, None, None], None
        prev = ep['prev']
        history = None if prev is None else {'images': prev['frames'], 'state': [prev['record']], 'body': prev['body'],
                                             'camera_extrinsics': prev['poses'], 'gap': self.exec_steps}
        payload = {'embodiment': self.key, 'directory': self.directory, 'prompt': text, 'images': frames,
                   'arm_slots': [0], 'state': [record], 'body': body, 'intrinsics': list(self.geo.intrinsics),
                   'camera_extrinsics': poses, 'frame_ref': self.frame_ref, 'dim_valid': None,
                   'body_dim_valid': None, 'history': history, 'noise_seed': seed}
        observation = self.model.observation(payload)
        self.last_observation = observation
        chunk_values, batch, model_ms = self.batcher.submit(observation)
        arm, body_values, clips = self.decode(observation, chunk_values)
        out = self.actions(arm, body_values, pose_wrist)
        with self.lock:
            ep['prev'] = {'frames': frames, 'record': record, 'body': body, 'poses': poses}
            ep['chunks'] += 1
            ep['next_chunk'] = chunk + 1
            self.requests += 1
            for k, n in (clips or {}).items():
                self.clips[k] = self.clips.get(k, 0) + int(n)
        audit.update(noise_seed=seed, noise_used=True, batch=batch, gap=None if prev is None else self.exec_steps,
                     served_text_sha256=sha_bytes(text.encode())[:16])
        return {'actions': out, 'state': state.astype(np.float32), 'context_audit': audit,
                'policy_timing': {'infer_ms': model_ms, 'batch': batch},
                'adapter_timing': {'total_ms': (time.perf_counter() - started) * 1000}}


def describe(env, run, step, step_dir, adapter, model, extra=None):
    """Server identity (websocket metadata 'context_vla'): the W1 servers' field names, so the unchanged runners' identity
    checks apply (RoboCasa: w1, max_token_len, discrete_state_input false, use_quantile_norm false, weights_frozen,
    eval_condition; action_horizon >= replan_steps with the 16-row runner patch); the NEO specifics beside them."""
    ident = {
        'protocol': PROTOCOLS[env], 'model_family': FAMILY, 'version': VERSION, 'env': env,
        'variant': 'NEO-VLA stage2 full fine-tune (30k steps, batch 128, action loss only)',
        'run_id': run.get('run_id'), 'mode': env, 'train_condition': run.get('condition'), 'seed': run.get('seed'),
        'subset': run.get('subset'), 'step': int(step), 'eval_condition': adapter.condition, 'probe': None,
        'action_horizon': adapter.served, 'model_action_horizon': int(model.chunk), 'output_action_dim': OUTPUT_DIM[env],
        'replan_steps_expected': adapter.exec_steps, 'exec_steps': adapter.exec_steps,
        'exec_seconds': adapter.exec_steps / CONTROL_HZ, 'control_hz': CONTROL_HZ,
        'max_token_len': adapter.budget,
        'max_token_len_unit': 'PaliGemma tokens: the text budget of the matching pi0.5 W1 server (the RoboCasa runner '
                              "guard reads it); NEO refuses a prompt over neo_max_text_tokens and never truncates",
        'neo_max_text_tokens': int(model.max_text_tokens), 'history_min_gap': int(model.min_gap),
        'discrete_state_input': False, 'use_quantile_norm': False, 'weights_frozen': True,
        'stub_model': model.kind == 'stub', 'w1': True,
        'embodiment': KEY[env], 'directory': DIRECTORY[env], 'frame_ref': FRAME_REF[env],
        'camera_order': list(IMAGE_FIELDS[env]),
        'image_preprocessing': ('256x256 runner frames, release JPEG q95 round trip (PIL), NEO snap_grid'
                                if env == 'robomme' else '224 runner frames as sent (resize_with_pad of the upright '
                                                         'render), NEO snap_grid'),
        'state_input': ('29-value record: joints 0-6 (rad), canonical aperture' if env == 'robomme' else
                        '29-value record: base-frame position (m), 6D of R(quat xyzw), canonical aperture; body '
                        'unknown'),
        'decode': ('absolute joint targets + gripper +1 open / -1 close' if env == 'robomme' else
                   'wrist-camera dpos/drot -> base frame / units, gripper -1 open / +1 close, base / per-unit, torso '
                   '0, mode +1 iff max|base| >= %.2f' % BASE_MODE_THRESHOLD),
        'noise': 'NEO flow matching; seed per (episode, chunk): %s' % (
            'stable_int(neo-w1, env, reset seed, chunk_index)' if env == 'robomme' else "the runner's noise_seed"),
        'history': 'previous request of the episode, gap = exec steps', 'geometry_sha256': adapter.geo.sha,
        'prompt_head_sha256': sha_bytes(adapter.head.encode()), 'prompt_tail_sha256': sha_bytes(adapter.tail.encode()),
        'step_dir': str(step_dir)}
    ident.update(extra or {})
    return json.loads(json.dumps(ident, default=str))
