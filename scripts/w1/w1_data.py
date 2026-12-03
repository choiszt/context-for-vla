"""Training data for pi0.5 (Context-for-VLA): RoboMME and RoboCasa365 releases.

Runs in the policy runtime (/tmp/context-vla-runtime-20260918/policy, JAX 0.5.3) next to the unmodified
OpenPI pin (third_party/openpi @215abfb). Numpy-only at import; openpi, h5py, PIL and av load lazily.

Release contract, one directory per environment:
  manifest.json          env, conditions, subsets, subset_counts, token_audit, consistency_audit, h5_image_keys
  episodes.json          [{episode_id, task, instruction, role, subsets, start, end, frames, <data location>}]
                         RoboMME location: "h5" (relative to the RoboMME data root);
                         RoboCasa location: "videos" {agentview_left, agentview_right, eye_in_hand} (relative
                         to the RoboCasa data root; official LeRobot v2.1 mp4, frame k = row start + k)
  state.npy, actions.npy float32, row-aligned with episodes: RoboMME state 8 = 7 joints + first finger,
                         actions 8 = absolute joints + gripper (+-1); RoboCasa state 16 / actions 12 in the
                         official policy order (robocasa_obs.py), i.e. the order the eval harness sends
  prompts-<cond>.json/.npy   unique strings + int32 per-frame index; cond in I, I+M, I+P, I+PM, N
  files.json             [{path, bytes, sha256}] of every data file below the data root
    alignment-sample.json  replayed-online spot checks (see the release checks)

Sample stream (identical rule for every condition, as in the LIBERO ladder): the (environment, row) of a
sample index depends only on (mode, subset, seed, stream version); the condition selects nothing but the
prompt string of that row. Within one environment the training tasks are balanced: positions cycle through
the tasks (one draw per task per cycle, order permuted per cycle); within a task, frames come from a
per-(seed, task, epoch) permutation of the task's training frames. The joint mode interleaves the two
environment streams 1:1 inside every batch (even slots RoboMME, odd slots RoboCasa), so joint step 2s has
consumed exactly the samples single-environment step s consumed, in the same order.
"""
from __future__ import annotations

from collections import OrderedDict
import dataclasses
import hashlib
import json
import math
from pathlib import Path

import numpy as np

CONDITIONS = ('I', 'I+M', 'I+P', 'I+PM', 'N')
SLUGS = {'I': 'I', 'I+M': 'IM', 'I+P': 'IP', 'I+PM': 'IPM', 'N': 'N'}
# Additional text conditions: the 7 new conditions of the text-extension releases.
# Additive only: CONDITIONS (the 5 training conditions) and every
# existing SLUGS entry are unchanged, so canonical_condition() and EnvRelease.prompt_paths() keep resolving the
# original 5 exactly as before; they now also resolve these 7 (file names on disk already use the raw condition
# string, e.g. prompts-C+PM.json, so no slug is needed for file lookup -- only for path-safe run/group ids).
W2_TEXT_CONDITIONS = ('D0', 'D25', 'D50', 'D100', 'C', 'C+PM', 'I+PM-KV')
SLUGS.update({'D0': 'D0', 'D25': 'D25', 'D50': 'D50', 'D100': 'D100', 'C': 'C', 'C+PM': 'CPM', 'I+PM-KV': 'IPMKV'})
ENVS = ('robomme', 'robocasa')
MODES = {'robomme': ('robomme',), 'robocasa': ('robocasa',), 'joint': ('robomme', 'robocasa')}
# RoboMME data ladder: d050 and d010 exist only in releases that declare them
# (derived from the full release by a subset-derivation script:
# the same per-task train order, first max(1, round(n * f)) episodes, so d010 c d025 c d050 c d100). Every existing
# release declares d100/d025 only; their selections, norm stats and streams are unchanged.
SUBSETS = ('d100', 'd025', 'd050', 'd010')
HORIZON = 10
MAX_TOKEN_LEN = 256  # ceiling only; each mode trains with max_token_len_for() of its releases (run.json max_token_len)
TOKEN_MARGIN = 8     # evaluation prompts are generated online: keep this many tokens above the release's longest prompt


def max_token_len_for(manifests):
    """Per-mode max_token_len (the train step ran out of memory at 256 tokens on 4 x H100):
    the smallest multiple of 8 that is >= the longest prompt over all five conditions of the releases' token audits
    plus TOKEN_MARGIN. Joint mode passes both manifests. Never truncates (the prechecks recount every string)."""
    longest = 0
    for m in manifests:
        audit = m.get('token_audit') or {}
        missing = [c for c in CONDITIONS if 'max_tokens' not in audit.get(c, {})]
        if missing:
            raise ValueError('release %s has no token audit for %s' % (m.get('release'), missing))
        longest = max([longest] + [int(audit[c]['max_tokens']) for c in CONDITIONS])
    value = -(-(longest + TOKEN_MARGIN) // 8) * 8
    if value > MAX_TOKEN_LEN:
        raise ValueError('prompts need %d tokens > %d' % (value, MAX_TOKEN_LEN))
    return value
MODEL_ACTION_DIM = 32
STREAM_VERSION = 'w1-stream-v1'
NORM_VERSION = 'w1-norm-v2'
STREAM_POSITION_VERSION = 'w1-stream-position-v1'
# Official RoboCasa camera keys (LeRobot) -> short names used here.
ROBOCASA_CAMERAS = {'agentview_left': 'observation.images.robot0_agentview_left',
                    'agentview_right': 'observation.images.robot0_agentview_right',
                    'eye_in_hand': 'observation.images.robot0_eye_in_hand'}

ENV_SPEC = {
    # RoboMME: official MME-VLA RoboMMEInputs (front -> base, wrist -> left wrist, third image masked);
    # DeltaActions on the 7 joints relative to the current state, gripper stays absolute; quantile
    # normalization (pi0.5 default, as the official MME-VLA training).
    'robomme': {'code': 1, 'state_dim': 8, 'action_dim': 8, 'delta_mask': (True,) * 7 + (False,),
                'norm': 'quantile', 'cameras': ('front', 'wrist'),
                'image_map': (('base_0_rgb', 'front'), ('left_wrist_0_rgb', 'wrist'), ('right_wrist_0_rgb', None))},
    # RoboCasa: official fork RobocasaInputs (left view -> base, eye-in-hand -> left wrist, right view -> right
    # wrist, all unmasked); actions are already OSC deltas / base velocities, no delta transform; z-score
    # normalization (as the official RoboCasa pi05 training).
    'robocasa': {'code': 2, 'state_dim': 16, 'action_dim': 12, 'delta_mask': None, 'norm': 'zscore',
                 'cameras': ('agentview_left', 'eye_in_hand', 'agentview_right'),
                 'image_map': (('base_0_rgb', 'agentview_left'), ('left_wrist_0_rgb', 'eye_in_hand'),
                               ('right_wrist_0_rgb', 'agentview_right'))},
}
NORM_TYPES = {env: spec['norm'] for env, spec in ENV_SPEC.items()}


def canonical_condition(name):
    """'I+PM' or its path-safe slug 'IPM' -> 'I+PM'."""
    for cond, slug in SLUGS.items():
        if name in (cond, slug):
            return cond
    raise ValueError('Unknown condition: %r' % (name,))


def stable_int(*parts):
    """Process- and platform-independent 63-bit integer (Python's hash() is salted per process)."""
    digest = hashlib.sha256('|'.join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], 'little') >> 1


def sha_file(path, block=16 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(block), b''):
            digest.update(chunk)
    return digest.hexdigest()


def split_prompt(text):
    """'<instruction>[\\nprogress: x][\\nmemory: y]' -> dict; unknown lines are kept in 'extra'."""
    lines = text.split('\n')
    out = {'instruction': lines[0], 'progress': None, 'memory': None, 'extra': [], 'order': []}
    for line in lines[1:]:
        for field in ('progress', 'memory'):
            if line.startswith(field + ': ') and out[field] is None:
                out[field] = line[len(field) + 2:]
                out['order'].append(field)
                break
        else:
            out['extra'].append(line)
    return out


def token_count(sp, text):
    """Exact token count of openpi PaligemmaTokenizer.tokenize(text) for pi0.5 without discrete state."""
    cleaned = text.strip().replace('_', ' ').replace('\n', ' ')
    return len(sp.encode(cleaned, add_bos=True)) + len(sp.encode('\n'))


# --------------------------------------------------------------------------------------------- releases


class EnvRelease:
    """Read-only view of one environment's release plus the local data root holding its image files."""

    def __init__(self, release_dir, env, data_root=None, max_open_files=64):
        if env not in ENVS:
            raise ValueError('Unknown environment: ' + str(env))
        self.dir = Path(release_dir)
        self.env = env
        self.data_root = Path(data_root) if data_root is not None else None
        self.max_open_files = max_open_files
        self.manifest = json.loads((self.dir / 'manifest.json').read_text())
        if self.manifest.get('env') != env:
            raise ValueError('Release %s declares env %r, expected %r' % (self.dir, self.manifest.get('env'), env))
        self.episodes = json.loads((self.dir / 'episodes.json').read_text())
        self.episodes.sort(key=lambda e: e['start'])
        self.starts = np.asarray([e['start'] for e in self.episodes], dtype=np.int64)
        self.ends = np.asarray([e['end'] for e in self.episodes], dtype=np.int64)
        self.frames = int(self.ends[-1]) if len(self.ends) else 0
        spec = ENV_SPEC[env]
        self.h5_keys = dict(self.manifest.get('h5_image_keys') or {'front': 'front_jpeg', 'wrist': 'wrist_jpeg'})
        self.h5_encoding = self.manifest.get('h5_image_encoding', 'jpeg')
        if env == 'robomme' and set(self.h5_keys) != set(spec['cameras']):
            raise ValueError('h5_image_keys must name exactly %s' % (spec['cameras'],))
        self._arrays = None
        self._prompts = {}
        self._handles = None

    def __getstate__(self):
        state = dict(self.__dict__)
        state['_arrays'] = None
        state['_prompts'] = {}
        state['_handles'] = None
        return state

    # -- structure
    def validate_layout(self):
        """Contiguous rows, frames == end - start, roles/subsets well formed; returns a summary."""
        problems = []
        previous_end = 0
        # declared subsets from small to large fraction; each must nest in the next (d025 c d100 for every release
        # that declares only those two, exactly the check this replaced; d010 c d025 c d050 c d100 for the ladder)
        fractions = self.manifest.get('subsets') or {'d025': 0.25, 'd100': 1.0}
        chain = sorted(fractions, key=lambda s: fractions[s])
        for e in self.episodes:
            if e['start'] != previous_end:
                problems.append('non-contiguous rows at episode %s' % e.get('episode_id'))
            if e['end'] - e['start'] != e['frames'] or e['frames'] <= 0:
                problems.append('frame count mismatch at episode %s' % e.get('episode_id'))
            if e['role'] not in ('train', 'validation'):
                problems.append('bad role at episode %s' % e.get('episode_id'))
            if e['role'] == 'validation' and e['subsets']:
                problems.append('validation episode %s is in a training subset' % e.get('episode_id'))
            if e['role'] == 'train':
                for small, large in zip(chain, chain[1:]):
                    if small in e['subsets'] and large not in e['subsets']:
                        problems.append('%s not nested in %s at episode %s' % (small, large, e.get('episode_id')))
                unknown = set(e['subsets']) - set(fractions)
                if unknown:
                    problems.append('undeclared subsets %s at episode %s' % (sorted(unknown), e.get('episode_id')))
            for key in ('episode_id', 'task', 'instruction'):
                if key not in e:
                    problems.append('episode without %s at row %s' % (key, e['start']))
            if self.env == 'robomme' and 'h5' not in e:
                problems.append('RoboMME episode %s without h5' % e.get('episode_id'))
            if self.env == 'robocasa':
                videos = e.get('videos') or {}
                if set(normalize_camera(k) for k in videos) != set(ENV_SPEC['robocasa']['cameras']):
                    problems.append('RoboCasa episode %s without the three videos' % e.get('episode_id'))
            previous_end = e['end']
        ids = [e['episode_id'] for e in self.episodes]
        if len(set(map(str, ids))) != len(ids):
            problems.append('duplicate episode ids')
        if problems:
            raise ValueError('%s layout: %d problems, e.g. %s' % (self.env, len(problems), problems[:3]))
        return {'episodes': len(self.episodes), 'frames': self.frames}

    def selection(self, role='train', subset='d100'):
        if role == 'train':
            return [e for e in self.episodes if e['role'] == 'train' and subset in e['subsets']]
        if role == 'validation':
            return [e for e in self.episodes if e['role'] == 'validation']
        raise ValueError('Unknown role: ' + role)

    def episode_index_of_row(self, row):
        return int(np.searchsorted(self.starts, row, side='right') - 1)

    # -- arrays and prompts
    def arrays(self):
        if self._arrays is None:
            self._arrays = {'state': np.load(self.dir / 'state.npy', mmap_mode='r'),
                            'actions': np.load(self.dir / 'actions.npy', mmap_mode='r')}
        return self._arrays

    def prompt_paths(self, condition):
        condition = canonical_condition(condition)
        for name in (condition, SLUGS[condition]):
            strings, index = self.dir / ('prompts-%s.json' % name), self.dir / ('prompts-%s.npy' % name)
            if strings.is_file() and index.is_file():
                return strings, index
        raise FileNotFoundError('No prompt table for %s in %s' % (condition, self.dir))

    def prompts(self, condition):
        condition = canonical_condition(condition)
        if condition not in self._prompts:
            strings, index = self.prompt_paths(condition)
            self._prompts[condition] = (json.loads(strings.read_text()), np.load(index, mmap_mode='r'))
        return self._prompts[condition]

    def prompt(self, condition, row):
        strings, index = self.prompts(condition)
        return strings[int(index[row])]

    def sample_arrays(self, row):
        """State at row and the HORIZON-step action window (final action repeated at the episode end)."""
        arrays = self.arrays()
        end = int(self.ends[self.episode_index_of_row(row)])
        window = np.minimum(np.arange(row, row + HORIZON), end - 1)
        return (np.asarray(arrays['state'][row], dtype=np.float32),
                np.asarray(arrays['actions'][window], dtype=np.float32))

    # -- images
    def data_paths(self, episode):
        if self.env == 'robomme':
            return [episode['h5']]
        return [episode['videos'][k] for k in sorted(episode['videos'])]

    def images(self, row):
        episode = self.episodes[self.episode_index_of_row(row)]
        local = int(row - episode['start'])
        if self.env == 'robomme':
            return self._robomme_images(episode, local)
        offset = int(episode.get('video_frame_offset', 0))
        videos = {normalize_camera(k): v for k, v in episode['videos'].items()}
        return {cam: decode_video_frame(self.data_root / videos[cam], local + offset)
                for cam in ENV_SPEC['robocasa']['cameras']}

    def _robomme_images(self, episode, local):
        import h5py
        if self._handles is None:
            self._handles = {}
        handle = self._handles.get(episode['h5'])
        if handle is None:
            if len(self._handles) >= self.max_open_files:
                self._handles.pop(next(iter(self._handles))).close()
            handle = h5py.File(self.data_root / episode['h5'], 'r')
            self._handles[episode['h5']] = handle
        out = {}
        for cam in ENV_SPEC['robomme']['cameras']:
            value = handle[self.h5_keys[cam]][local]
            out[cam] = decode_jpeg(value) if self.h5_encoding == 'jpeg' else np.ascontiguousarray(value)
        return out


def normalize_camera(key):
    for short, full in ROBOCASA_CAMERAS.items():
        if key in (short, full, full.replace('observation.images.', '')):
            return short
    return key


def decode_jpeg(value):
    """JPEG bytes (h5py vlen uint8 or bytes) -> RGB uint8. PIL decodes YCbCr JPEG to RGB (== cv2 + BGR flip)."""
    import io
    from PIL import Image
    raw = value.tobytes() if isinstance(value, np.ndarray) else bytes(value)
    with Image.open(io.BytesIO(raw)) as image:
        return np.asarray(image.convert('RGB'))


def decode_video_frame(path, index):
    """Frame `index` of an mp4 as RGB uint8, frame-exact by presentation timestamp (PyAV, one thread).

    The official RoboCasa videos are h264 with B-frames and a 250-frame GOP: the cost is a seek to the
    preceding keyframe plus decoding on average ~125 frames. A frame whose pts is not exactly the target
    raises instead of returning a neighbour.
    """
    import av
    container = av.open(str(path))
    try:
        stream = container.streams.video[0]
        stream.thread_type = 'NONE'
        step = round(1.0 / (float(stream.average_rate) * float(stream.time_base)))
        target = int(stream.start_time or 0) + int(index) * step
        container.seek(target, stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            if frame.pts == target:
                return frame.to_ndarray(format='rgb24')
            if frame.pts is not None and frame.pts > target:
                break
    finally:
        container.close()
    raise ValueError('Frame %d (pts %d) not found in %s' % (index, target, path))


def video_frame_count(path):
    import av
    with av.open(str(path)) as container:
        return int(container.streams.video[0].frames)


# ---------------------------------------------------------------------------------------------- streams


class EnvStream:
    """Deterministic, task-balanced infinite stream of release rows for one environment."""

    def __init__(self, release, subset, seed, role='train'):
        self.env = release.env
        self.subset = subset
        self.seed = int(seed)
        self.role = role
        chosen = release.selection(role, subset)
        if not chosen:
            raise ValueError('Empty %s selection for %s/%s' % (role, self.env, subset))
        tasks = sorted({e['task'] for e in chosen})
        self.tasks = tasks
        self._starts, self._cum = [], []
        for task in tasks:
            eps = [e for e in chosen if e['task'] == task]
            self._starts.append(np.asarray([e['start'] for e in eps], dtype=np.int64))
            self._cum.append(np.cumsum([e['end'] - e['start'] for e in eps]).astype(np.int64))
        self.task_frames = [int(c[-1]) for c in self._cum]
        self.env_code = ENV_SPEC[self.env]['code']
        self.task_codes = [stable_int('w1-task', self.env, t) for t in tasks]
        self.role_code = 0 if role == 'train' else 1
        self._caches = None

    def __getstate__(self):
        state = dict(self.__dict__)
        state['_caches'] = None
        return state

    def _cached(self, kind, key, make, limit):
        # Per-instance LRU (a class-level functools cache would be shared by every stream in the process).
        if self._caches is None:
            self._caches = {'cycle': OrderedDict(), 'epoch': OrderedDict()}
        cache = self._caches[kind]
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        value = cache[key] = make()
        if len(cache) > limit:
            cache.popitem(last=False)
        return value

    def _cycle_order(self, cycle):
        def make():
            seq = np.random.SeedSequence([self.seed, self.env_code, self.role_code, 11, int(cycle)])
            return np.random.default_rng(seq).permutation(len(self.tasks))
        return self._cached('cycle', int(cycle), make, 16)

    def _task_epoch(self, task_index, epoch):
        def make():
            seq = np.random.SeedSequence([self.seed, self.env_code, self.role_code, 13,
                                          self.task_codes[task_index], int(epoch)])
            # int32: the largest task has < 1e6 training frames; one permutation per active (task, epoch).
            return np.random.default_rng(seq).permutation(self.task_frames[task_index]).astype(np.int32)
        return self._cached('epoch', (task_index, int(epoch)), make, 2 * len(self.tasks) + 4)

    def locate(self, position):
        """position -> (task index, release row)."""
        count = len(self.tasks)
        cycle, slot = divmod(int(position), count)
        task = int(self._cycle_order(cycle)[slot])
        epoch, offset = divmod(cycle, self.task_frames[task])
        local = int(self._task_epoch(task, epoch)[offset])
        cum = self._cum[task]
        episode = int(np.searchsorted(cum, local, side='right'))
        before = int(cum[episode - 1]) if episode else 0
        return task, int(self._starts[task][episode] + (local - before))


class W1Dataset:
    """OpenPI random-access dataset over one or two environment streams (mode robomme | robocasa | joint).

    Items are raw samples {env, images, state, actions, prompt}; W1Inputs turns them into model inputs.
    """

    def __init__(self, releases, mode, condition, subset, seed, sample_count, batch_size=256, start_sample=0,
                 role='train'):
        if mode not in MODES:
            raise ValueError('Unknown mode: ' + str(mode))
        self.mode = mode
        self.envs = MODES[mode]
        self.condition = canonical_condition(condition)
        self.subset = subset
        self.seed = int(seed)
        self.sample_count = int(sample_count)
        self.batch_size = int(batch_size)
        self.start_sample = int(start_sample)
        self.role = role
        if len(self.envs) == 2 and self.batch_size % 2:
            raise ValueError('Joint batches must split evenly between the two environments')
        self.releases = {env: releases[env] for env in self.envs}
        self.streams = {env: EnvStream(self.releases[env], subset, seed, role) for env in self.envs}

    def __len__(self):
        return self.sample_count

    def locate(self, index):
        """Dataset index -> (env, stream position). Condition-independent by construction."""
        position = self.start_sample + int(index)
        if len(self.envs) == 1:
            return self.envs[0], position
        batch, slot = divmod(position, self.batch_size)
        half = self.batch_size // 2
        return self.envs[slot % 2], batch * half + slot // 2

    def identity(self, index):
        env, position = self.locate(index)
        task, row = self.streams[env].locate(position)
        return env, row

    def __getitem__(self, index):
        env, row = self.identity(index)
        release = self.releases[env]
        state, actions = release.sample_arrays(row)
        return {'env': env, 'images': release.images(row), 'state': state, 'actions': actions,
                'prompt': release.prompt(self.condition, row)}


def stream_positions(sample_count, head=4096, spread=512):
    """Indices hashed into a stream fingerprint: the first `head` samples plus `spread` spread over the run."""
    head = min(head, sample_count)
    tail = np.unique(np.linspace(0, sample_count - 1, num=min(spread, sample_count)).astype(np.int64))
    return sorted(set(range(head)) | set(int(i) for i in tail))


def stream_fingerprint(dataset, positions=None):
    positions = stream_positions(len(dataset)) if positions is None else positions
    digest = hashlib.sha256(('%s|%s|%s|%d|%d|%d' % (STREAM_VERSION, dataset.mode, dataset.subset, dataset.seed,
                                                   dataset.batch_size, len(dataset))).encode())
    for index in positions:
        env, row = dataset.identity(index)
        digest.update(b'%d:%d;' % (ENV_SPEC[env]['code'], row))
    return digest.hexdigest()


def batch_identity_sha(dataset, local_batch):
    """SHA256 of the (environment, row) identities of one batch, keyed by its GLOBAL batch index (a resumed
    dataset starts at start_sample = k * batch_size, so its local batch 0 is global batch k)."""
    b = dataset.batch_size
    if dataset.start_sample % b:
        raise ValueError('start_sample must be a whole number of batches')
    global_batch = dataset.start_sample // b + local_batch
    digest = hashlib.sha256(('%s|%d|' % (STREAM_VERSION, global_batch)).encode())
    for i in range(local_batch * b, (local_batch + 1) * b):
        env, row = dataset.identity(i)
        digest.update(b'%d:%d;' % (ENV_SPEC[env]['code'], row))
    return digest.hexdigest()


def stream_position(full_dataset, saved_step):
    """Stream state after the native loop saved at loop step `saved_step`. OpenPI saves the TrainState after
    its update, so TrainState.step == saved_step + 1 and the resumed loop's first batch must be global batch
    saved_step + 1 of the full-run stream (the native loop fetches batch k before training step k)."""
    if full_dataset.start_sample != 0:
        raise ValueError('stream_position needs the full-run dataset (start_sample 0)')
    b = full_dataset.batch_size
    next_batch = saved_step + 1
    per_env = {}
    for env in full_dataset.envs:
        position = next_batch * (b // len(full_dataset.envs))
        stream = full_dataset.streams[env]
        cycle = position // len(stream.tasks)
        per_env[env] = {'next_position': position, 'cycle': cycle,
                        'task_epochs': {t: cycle // n for t, n in zip(stream.tasks, stream.task_frames)}}
    return {'version': STREAM_POSITION_VERSION, 'stream_version': STREAM_VERSION, 'mode': full_dataset.mode,
            'subset': full_dataset.subset, 'seed': full_dataset.seed, 'batch_size': b,
            'saved_loop_step': int(saved_step), 'train_state_step': int(saved_step) + 1,
            'next_batch_index': next_batch, 'next_sample_index': next_batch * b,
            'next_batch_identities_sha256': batch_identity_sha(full_dataset, next_batch)
            if (next_batch + 1) * b <= len(full_dataset) else None,
            'per_env': per_env}


# ---------------------------------------------------------------------------------------- normalization


def compute_norm_stats(release, subset, quantile_rows=400_000, chunk=200_000):
    """Training-only statistics of one environment/subset, computed through the training transforms.

    Actions are taken over HORIZON-step windows repeating the final action (as the LIBERO ladder) and, for
    RoboMME, after the 7-joint delta conversion. mean/std use every training row; q01/q99 use a
    deterministic stride subsample of at most `quantile_rows` rows. Degenerate quantile ranges (q99 - q01 <
    1e-4 on a dimension that is not constant, e.g. RoboCasa base-motion dims that are zero in >98% of frames)
    fall back to [min, max]: plain quantile normalization would map the rare non-zero values to ~1e6.
    """
    spec = ENV_SPEC[release.env]
    episodes = release.selection('train', subset)
    rows = np.concatenate([np.arange(e['start'], e['end'], dtype=np.int64) for e in episodes])
    ends = np.concatenate([np.full(e['end'] - e['start'], e['end'], dtype=np.int64) for e in episodes])
    arrays = release.arrays()

    def windows(sel_rows, sel_ends):
        state = np.asarray(arrays['state'][sel_rows], dtype=np.float64)
        index = np.minimum(sel_rows[:, None] + np.arange(HORIZON), (sel_ends - 1)[:, None])
        action = np.asarray(arrays['actions'][index.reshape(-1)], dtype=np.float64).reshape(len(sel_rows), HORIZON, -1)
        if spec['delta_mask'] is not None:
            mask = np.asarray(spec['delta_mask'])
            action[:, :, :len(mask)] -= np.where(mask, state[:, :len(mask)], 0.0)[:, None, :]
        return state, action.reshape(-1, action.shape[-1])

    acc = {k: {'n': 0, 's': 0.0, 'ss': 0.0, 'min': None, 'max': None} for k in ('state', 'actions')}
    for begin in range(0, len(rows), chunk):
        values = dict(zip(('state', 'actions'), windows(rows[begin:begin + chunk], ends[begin:begin + chunk])))
        for key, v in values.items():
            a = acc[key]
            a['n'] += len(v)
            a['s'] = a['s'] + v.sum(0)
            a['ss'] = a['ss'] + (v * v).sum(0)
            a['min'] = v.min(0) if a['min'] is None else np.minimum(a['min'], v.min(0))
            a['max'] = v.max(0) if a['max'] is None else np.maximum(a['max'], v.max(0))
    stride = max(1, math.ceil(len(rows) / quantile_rows))
    q_state, q_action = windows(rows[::stride], ends[::stride])
    out, guarded = {}, {}
    for key, sample in (('state', q_state), ('actions', q_action)):
        a = acc[key]
        mean = a['s'] / a['n']
        std = np.sqrt(np.maximum(a['ss'] / a['n'] - mean * mean, 0.0))
        q01, q99 = np.quantile(sample, 0.01, axis=0), np.quantile(sample, 0.99, axis=0)
        low, high = a['min'], a['max']
        bad = [int(d) for d in np.nonzero((q99 - q01 < 1e-4) & (high - low > 1e-4))[0]]
        for d in bad:
            q01[d], q99[d] = low[d], high[d]
        guarded[key] = bad
        out[key] = {'mean': mean.tolist(), 'std': std.tolist(), 'q01': q01.tolist(), 'q99': q99.tolist()}
        for field, vec in out[key].items():
            if not all(math.isfinite(x) for x in vec):
                raise ValueError('Non-finite %s.%s for %s/%s' % (key, field, release.env, subset))
    if len(out['state']['mean']) != spec['state_dim'] or len(out['actions']['mean']) != spec['action_dim']:
        raise ValueError('Unexpected state/action dims for %s' % release.env)
    info = {'version': NORM_VERSION, 'env': release.env, 'subset': subset, 'train_rows': int(len(rows)),
            'quantile_stride': stride, 'quantile_rows': int(len(q_state)), 'horizon': HORIZON,
            'delta_mask': spec['delta_mask'], 'guarded_dims': guarded,
            'min': {k: acc[k]['min'].tolist() for k in acc}, 'max': {k: acc[k]['max'].tolist() for k in acc},
            'release': release.manifest.get('release'),
            'release_manifest_sha256': sha_file(release.dir / 'manifest.json')}
    return out, info


def write_norm_stats(directory, stats, info, norm_type):
    """Write openpi-format stats for one environment. For z-score environments q01/q99 are left out of
    norm_stats.json (so no consumer can quantile-normalize by mistake; the guarded quantiles stay in
    norm_info.json for reference)."""
    if norm_type not in ('quantile', 'zscore'):
        raise ValueError('Unknown normalization: ' + str(norm_type))
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    written = {k: ({f: v for f, v in s.items() if f in ('mean', 'std')} if norm_type == 'zscore' else s)
               for k, s in stats.items()}
    info = dict(info, normalization=norm_type, quantiles_in_norm_stats=norm_type == 'quantile',
                unused_quantiles=({k: {f: s[f] for f in ('q01', 'q99')} for k, s in stats.items()}
                                  if norm_type == 'zscore' else None))
    (directory / 'norm_stats.json').write_text(json.dumps({'norm_stats': written}, indent=2) + '\n')
    (directory / 'norm_info.json').write_text(json.dumps(info, indent=2) + '\n')


def norm_dir_name(env, subset):
    return '%s-%s' % (env, subset)


def load_env_norm_stats(norm_root, env, subset):
    """{'state': NormStats, 'actions': NormStats} for one environment (openpi format on disk)."""
    from openpi.shared import normalize
    stats = normalize.load(Path(norm_root) / norm_dir_name(env, subset))
    if set(stats) != {'state', 'actions'}:
        raise ValueError('Unexpected norm stats keys for %s: %s' % (env, sorted(stats)))
    return stats


def load_checkpoint_env_norm_stats(assets_dir, env):
    """Per-environment stats back from a checkpoint's assets/<asset_id> (keys '<env>/state', ...).
    The normalization type is NORM_TYPES[env]; z-score environments carry no q01/q99."""
    from openpi.shared import normalize
    flat = normalize.load(Path(assets_dir))
    return {'state': flat[env + '/state'], 'actions': flat[env + '/actions']}


def normalize_array(x, stats, norm_type):
    if norm_type == 'quantile':
        if stats.q01 is None or stats.q99 is None:
            raise ValueError('Quantile normalization needs q01/q99')
        q01, q99 = np.asarray(stats.q01, np.float32), np.asarray(stats.q99, np.float32)
        return ((x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0).astype(np.float32)
    if norm_type == 'zscore':
        mean, std = np.asarray(stats.mean, np.float32), np.asarray(stats.std, np.float32)
        return ((x - mean) / (std + 1e-6)).astype(np.float32)
    raise ValueError('Unknown normalization: ' + str(norm_type))


def unnormalize_array(x, stats, norm_type):
    if norm_type == 'quantile':
        q01, q99 = np.asarray(stats.q01, np.float32), np.asarray(stats.q99, np.float32)
        return ((x + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01).astype(np.float32)
    if norm_type == 'zscore':
        return (x * (np.asarray(stats.std, np.float32) + 1e-6) + np.asarray(stats.mean, np.float32)).astype(np.float32)
    raise ValueError('Unknown normalization: ' + str(norm_type))


# ------------------------------------------------------------------------------------------- transforms


@dataclasses.dataclass(frozen=True)
class W1Inputs:
    """Raw sample-> OpenPI model inputs, per environment.

    Cameras: RoboMME front/wrist (+ masked zero third image, as the official MME-VLA inputs); RoboCasa left
    view / eye-in-hand / right view (official fork mapping, all unmasked). Actions: RoboMME 7-joint deltas
    relative to the current state (gripper absolute). State and actions are normalized with the sample's
    own environment statistics and normalization type (NORM_TYPES: RoboMME quantile, RoboCasa z-score), so
    the shared OpenPI Normalize step that follows is a no-op. State is never tokenized (pi0.5 with
    discrete_state_input=False does not read it).
    """

    norm: dict
    norm_types: dict = dataclasses.field(default_factory=lambda: dict(NORM_TYPES))

    def __call__(self, data):
        env = data['env']
        spec = ENV_SPEC[env]
        stats, kind = self.norm[env], self.norm_types[env]
        state = np.asarray(data['state'], dtype=np.float32)
        if state.shape != (spec['state_dim'],):
            raise ValueError('%s state shape %s' % (env, state.shape))
        images, masks = {}, {}
        for key, cam in spec['image_map']:
            if cam is None:
                images[key] = np.zeros_like(data['images'][spec['cameras'][0]])
                masks[key] = np.False_
            else:
                images[key] = data['images'][cam]
                masks[key] = np.True_
        out = {'image': images, 'image_mask': masks, 'state': normalize_array(state, stats['state'], kind),
               'prompt': data['prompt']}
        if 'actions' in data:
            actions = np.array(data['actions'], dtype=np.float32)
            if actions.shape != (HORIZON, spec['action_dim']):
                raise ValueError('%s action shape %s' % (env, actions.shape))
            if spec['delta_mask'] is not None:
                mask = np.asarray(spec['delta_mask'])
                actions[:, :len(mask)] -= np.where(mask, state[:len(mask)], 0.0)[None, :]
            out['actions'] = normalize_array(actions, stats['actions'], kind)
        return out


@dataclasses.dataclass(frozen=True)
class W1Outputs:
    """Inverse of W1Inputs for serving one environment: model actions (normalized, padded, RoboMME joints as
    deltas) -> native actions [horizon, 8 | 12] in the release layout (RoboMME absolute joints + gripper,
    RoboCasa policy order). `data['state']` must be the raw (unnormalized) state of the request."""

    env: str
    norm: dict
    norm_type: str = ''

    def __call__(self, data):
        spec = ENV_SPEC[self.env]
        kind = self.norm_type or NORM_TYPES[self.env]
        x = np.asarray(data['actions'], dtype=np.float32)[:, :spec['action_dim']]
        actions = unnormalize_array(x, self.norm[self.env]['actions'], kind)
        if spec['delta_mask'] is not None:
            mask = np.asarray(spec['delta_mask'])
            state = np.asarray(data['state'], dtype=np.float32)
            actions[:, :len(mask)] += np.where(mask, state[:len(mask)], 0.0)[None, :]
        return {'actions': actions}


def make_data_config_factory():
    """Define the OpenPI DataConfigFactory lazily (openpi must be importable)."""
    import openpi.training.config as _config
    import openpi.transforms as _transforms

    @dataclasses.dataclass(frozen=True)
    class W1DataConfig(_config.DataConfigFactory):
        """Per-environment inputs+ native pi0.5 model transforms (resize 224, tokenize, pad to 32).

        norm_stats holds the flattened per-environment statistics ('<env>/state', '<env>/actions'), so the
        native checkpoint saver writes them to assets/<asset_id>/norm_stats.json; their keys match no data
        key, so the native Normalize between data and model transforms leaves the batch unchanged
        (use_quantile_norm=False only keeps that no-op step from demanding quantiles for z-score stats).
        """
        envs: tuple = ('robomme',)
        norm_root: str = ''
        subset: str = 'd100'

        def create(self, assets_dirs, model_config):
            per_env = {env: load_env_norm_stats(self.norm_root, env, self.subset) for env in self.envs}
            for env, stats in per_env.items():
                has_q = all(s.q01 is not None and s.q99 is not None for s in stats.values())
                if has_q != (NORM_TYPES[env] == 'quantile'):
                    raise ValueError('%s norm stats do not match its %s normalization' % (env, NORM_TYPES[env]))
            flat = {'%s/%s' % (env, key): value for env, stats in per_env.items() for key, value in stats.items()}
            return _config.DataConfig(
                repo_id='context-vla/w1', asset_id='w1-%s' % self.subset, norm_stats=flat,
                repack_transforms=_transforms.Group(),
                data_transforms=_transforms.Group(inputs=[W1Inputs(per_env, {e: NORM_TYPES[e] for e in self.envs})]),
                model_transforms=_config.ModelTransformFactory()(model_config),
                use_quantile_norm=False)

    return W1DataConfig
