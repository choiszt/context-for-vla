#!/usr/bin/env python3
"""Convert the W1 RoboMME release into one GR00T-LeRobot dataset for GR00T N1.6 (Context-for-VLA, 2026-10-03).

Sources (read-only):
  datasets/w1-robomme-20260929          manifest.json, episodes.json (1,564 rows: 1,484 train d100 + 80 validation),
                                        state.npy / actions.npy [462,892, 8] float32, prompts-<C>.json/.npy for
                                        C in I, I+P, I+M, I+PM, N, episodes/<Task>/epNNN.h5 (front_jpeg, wrist_jpeg:
                                        JPEG q95 of the recorded 256x256 RGB, execution frames only)
  datasets/w3-robomme-subsets-20261002  the same rows with the extra subset tags d050 / d010

Output (LeRobot v2.1 layout + GR00T meta/modality.json), built in a local staging directory (--out) and published
as one uncompressed tar (stage `archive`) that is also unpacked to datasets/groot-robomme-20261003 (stage `publish`):
  meta/info.json, episodes.jsonl, tasks.jsonl, modality.json, stats.json, splits.json
  data/chunk-XXX/episode_XXXXXX.parquet
        observation.state [8] (7 joints + first finger position), action [8] (7 absolute joint targets + gripper +-1),
        timestamp (= frame_index / 20), frame_index, episode_index, index (= release row), task_index (= native
        instruction, condition I), annotation.human.cond_{I,IP,IM,IPM,N}: int64 index into meta/tasks.jsonl whose
        string is exactly the release prompt of that frame, stored verbatim (newlines, '<', '>', ',', ':' ...).
  videos/chunk-XXX/observation.images.{front,wrist}/episode_XXXXXX.mp4
        h264 (libx264 veryfast CRF 10, yuv420p, BT.601 limited range, tagged), 256x256, 20 fps (the RoboMME control rate:
        ManiSkill SimConfig control_freq 20, not overridden by RoboMME), one frame per parquet row, no B-frames.
        Pixels: release JPEG decoded with PIL (= w1_data.decode_jpeg), no flip/resize; the eval runner sends the
        raw env front_rgb_list / wrist_rgb_list arrays, which have the same orientation.
  views/{train-d100,train-d050,train-d025,train-d010,validation}/
        complete GR00T datasets for one episode selection: own meta/{info.json, episodes.jsonl, stats.json,
        splits.json}, meta/{tasks.jsonl, modality.json} and every data/video file hard links to the root files.
        GR00T N1.6 trains on every episode of meta/episodes.jsonl and computes stats.json over every parquet file
        under data/, so episode subsets need their own dataset directory; the hard links keep both exact.
  conversion.json   provenance, settings, per-file sha256      validation.json (validate_robomme.py)

Episode order = release row order (episodes.json sorted by start): episode_index i is the i-th release episode and
`index` equals the release row of state.npy / actions.npy / prompts-<C>.npy. Pairing is the release's: row k holds
the state of frame k and actions[k], the recorded action that produced frame k; GR00T's chunk of frame k
(action delta_indices 0..H-1) is actions[k..k+H-1], i.e. the official MME-VLA pairing used by the pi0.5 runs.

Stages: plan | episodes | meta | stats | views | finalize | archive | publish (or `all` = plan..finalize).
Runs in /tmp/groot-conv-venv (python3.11 + numpy, pandas, pyarrow, h5py, av, pillow). Writes only to --out,
--work, and (archive / publish) datasets/groot-robomme-20261003{,.tar,.tar.sha256}.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import concurrent.futures as cf
import datetime
import hashlib
import io
import json
import multiprocessing as mp
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import time
import traceback
from fractions import Fraction

import numpy as np

ROOT = pathlib.Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RELEASE = ROOT / 'datasets/w1-robomme-20260929'
SUBSET_RELEASE = ROOT / 'datasets/w3-robomme-subsets-20261002'
NAME = 'groot-robomme-20261003'
VERSION = 'groot-robomme-v1'
NAS_DIR = ROOT / 'datasets' / NAME
NAS_TAR = ROOT / 'datasets' / (NAME + '.tar')
DEFAULT_OUT = pathlib.Path('/tmp') / NAME
DEFAULT_WORK = pathlib.Path('/tmp') / (NAME + '.work')

FPS = 20
CHUNKS_SIZE = 1000
WIDTH = HEIGHT = 256
CONDITIONS = (('I', 'cond_I'), ('I+P', 'cond_IP'), ('I+M', 'cond_IM'), ('I+PM', 'cond_IPM'), ('N', 'cond_N'))
COLUMN = {c: 'annotation.human.' + slug for c, slug in CONDITIONS}
CAMERAS = (('front', 'front_jpeg'), ('wrist', 'wrist_jpeg'))  # (GR00T video key, release HDF5 dataset)
VIDEO_KEY = {cam: 'observation.images.' + cam for cam, _ in CAMERAS}
SUBSETS = ('d100', 'd050', 'd025', 'd010')  # nested, largest first
VIEWS = (('train-d100', 'train', 'd100'), ('train-d050', 'train', 'd050'), ('train-d025', 'train', 'd025'),
         ('train-d010', 'train', 'd010'), ('validation', 'validation', None))
VIDEO = {'codec': 'libx264', 'pix_fmt': 'yuv420p', 'crf': 10, 'preset': 'veryfast', 'bf': 0, 'g': 40, 'threads': 1,
         'rgb_to_yuv': 'swscale area + accurate_rnd, BT.601 matrix, limited (tv) range (one reused VideoReformatter)',
         'tags': {'colorspace': 'smpte170m', 'color_primaries': 'smpte170m', 'color_trc': 'smpte170m',
                  'color_range': 'tv'},
         'movflags': '+faststart'}
STATE_NAMES = ['joint_%d' % i for i in range(1, 8)] + ['finger_1_pos']
ACTION_NAMES = ['joint_%d_target' % i for i in range(1, 8)] + ['gripper_cmd']
STATS_FEATURES = ('observation.state', 'action', 'timestamp')  # the info.json features with a float dtype
DATA_PATH = 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet'
VIDEO_PATH = 'videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4'


# ------------------------------------------------------------------------------------------------------------ helpers
def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(path, block=16 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(block), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_write(path, data):
    """New directory entry via temp file + rename (never writes through an existing hard link)."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.%s.tmp%d' % (path.name, os.getpid()))
    with open(tmp, 'wb') as f:
        f.write(data if isinstance(data, bytes) else data.encode())
    os.replace(tmp, path)


def dumps(obj, indent=None):
    return json.dumps(obj, indent=indent, ensure_ascii=False) + '\n'


def jsonl(rows):
    return ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)


def log(event, **kw):
    print(json.dumps(dict(event=event, at=utc_now(), **kw), default=str), flush=True)


def data_rel(i):
    return DATA_PATH.format(episode_chunk=i // CHUNKS_SIZE, episode_index=i)


def video_rel(i, cam):
    return VIDEO_PATH.format(episode_chunk=i // CHUNKS_SIZE, video_key=VIDEO_KEY[cam], episode_index=i)


def in_view(e, role, subset):
    return e['role'] == role and (subset is None or subset in e['subsets'])


# --------------------------------------------------------------------------------------------------------------- plan
def build_plan():
    """Release -> episode list (release row order, subset tags from the w3 release), task table, per-frame indices."""
    manifest = json.loads((RELEASE / 'manifest.json').read_text())
    w3_manifest = json.loads((SUBSET_RELEASE / 'manifest.json').read_text())
    if w3_manifest.get('derived_from', {}).get('release') != manifest['release']:
        raise ValueError('subset release is not derived from %s' % manifest['release'])
    episodes = sorted(json.loads((RELEASE / 'episodes.json').read_text()), key=lambda e: e['start'])
    w3 = {e['episode_id']: e for e in json.loads((SUBSET_RELEASE / 'episodes.json').read_text())}
    if len(w3) != len(episodes):
        raise ValueError('subset release has %d rows, release %d' % (len(w3), len(episodes)))
    files = {f['path']: f for f in json.loads((RELEASE / 'files.json').read_text())}
    previous_end = 0
    for i, e in enumerate(episodes):
        s = w3[e['episode_id']]
        for k, v in e.items():
            if k != 'subsets' and s.get(k) != v:
                raise ValueError('%s: field %s differs between the release and the subset release' % (e['episode_id'], k))
        for tag in ('d100', 'd025'):
            if (tag in e['subsets']) != (tag in s['subsets']):
                raise ValueError('%s: subset %s changed in the subset release' % (e['episode_id'], tag))
        e['subsets'] = [t for t in SUBSETS if t in s['subsets']]
        if set(s['subsets']) - set(SUBSETS):
            raise ValueError('%s: unknown subsets %s' % (e['episode_id'], s['subsets']))
        if e['start'] != previous_end or e['end'] - e['start'] != e['frames'] or e['frames'] <= 0:
            raise ValueError('non-contiguous release rows at %s' % e['episode_id'])
        if e['role'] == 'validation' and e['subsets']:
            raise ValueError('validation episode %s carries training subsets' % e['episode_id'])
        if e['role'] == 'train':
            chain = [t in e['subsets'] for t in SUBSETS]  # d100, d050, d025, d010: a nested chain of prefixes
            if not chain[0] or any(b and not a for a, b in zip(chain, chain[1:])):
                raise ValueError('train episode %s has non-nested subsets %s' % (e['episode_id'], e['subsets']))
        if e['h5'] not in files:
            raise ValueError('%s missing from files.json' % e['h5'])
        e['h5_sha256'], e['h5_bytes'] = files[e['h5']]['sha256'], files[e['h5']]['bytes']
        e['index'] = i
        previous_end = e['end']
    frames = previous_end
    # counts against both manifests
    counts = {'frames': frames, 'episodes': len(episodes)}
    expect = {('frames', None): manifest['frames'], ('validation', 'episodes'): manifest['validation']['episodes'],
              ('validation', 'frames'): manifest['validation']['frames']}
    for tag, c in w3_manifest['subset_counts'].items():
        expect[(tag, 'episodes')], expect[(tag, 'frames')] = c['episodes'], c['frames']
    for tag, c in manifest['subset_counts'].items():
        if w3_manifest['subset_counts'][tag] != c:
            raise ValueError('subset %s counts differ between the manifests' % tag)
    got = {('frames', None): frames}
    sel = {'validation': [e for e in episodes if e['role'] == 'validation']}
    for tag in SUBSETS:
        sel[tag] = [e for e in episodes if e['role'] == 'train' and tag in e['subsets']]
    for name, eps in sel.items():
        got[(name, 'episodes')], got[(name, 'frames')] = len(eps), sum(e['frames'] for e in eps)
        counts[name] = {'episodes': len(eps), 'frames': sum(e['frames'] for e in eps)}
    for key, value in expect.items():
        if got.get(key) != value:
            raise ValueError('count %s: release says %s, episodes give %s' % (key, value, got.get(key)))
    if len([e for e in episodes if e['role'] == 'train']) != counts['d100']['episodes']:
        raise ValueError('train episodes outside d100')

    # task table: condition I strings first (task_index = native instruction), then I+P, I+M, I+PM, N; first use
    strings, position, per_frame, unique = [], {}, {}, {}
    for c, _ in CONDITIONS:
        rel_strings = json.loads((RELEASE / ('prompts-%s.json' % c)).read_text())
        rel_index = np.load(RELEASE / ('prompts-%s.npy' % c))
        if rel_index.shape != (frames,) or rel_index.min() < 0 or rel_index.max() >= len(rel_strings):
            raise ValueError('prompts-%s.npy shape/range' % c)
        if len(set(rel_strings)) != len(rel_strings):
            raise ValueError('prompts-%s.json has duplicate strings' % c)
        ids, first = np.unique(rel_index, return_index=True)
        local_to_global = np.full(len(rel_strings), -1, dtype=np.int64)
        for rid in ids[np.argsort(first)].tolist():
            s = rel_strings[rid]
            if s not in position:
                position[s] = len(strings)
                strings.append(s)
            local_to_global[rid] = position[s]
        per_frame[c] = local_to_global[rel_index]
        if (per_frame[c] < 0).any():
            raise ValueError('unmapped prompt index in %s' % c)
        unique[c] = int(len(ids))
    instruction = np.empty(frames, dtype=object)
    for e in episodes:
        instruction[e['start']:e['end']] = e['instruction']
    if not np.array_equal(np.asarray(strings, dtype=object)[per_frame['I']], instruction):
        raise ValueError('condition I is not the episode instruction on every frame')
    state = np.load(RELEASE / 'state.npy')
    actions = np.load(RELEASE / 'actions.npy')
    if state.shape != (frames, 8) or actions.shape != (frames, 8) or state.dtype != np.float32 \
            or actions.dtype != np.float32:
        raise ValueError('state/actions shape or dtype')
    if not np.isfinite(state).all() or not np.isfinite(actions).all():
        raise ValueError('non-finite state/actions')
    return {'manifest': manifest, 'w3_manifest': w3_manifest, 'episodes': episodes, 'frames': frames,
            'counts': counts, 'strings': strings, 'per_frame': per_frame, 'unique': unique,
            'state': state, 'actions': actions}


# ----------------------------------------------------------------------------------------------------------- episodes
_PLAN = None
_OUT = None
_WORK = None


def decode_jpeg(blob):
    from PIL import Image
    with Image.open(io.BytesIO(blob.tobytes() if isinstance(blob, np.ndarray) else bytes(blob))) as im:
        rgb = np.asarray(im.convert('RGB'))
    if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
        raise ValueError('JPEG decodes to %s %s' % (rgb.shape, rgb.dtype))
    return rgb


_REFORMATTER = None


def encode_video(blobs, path):
    """JPEG blobs -> h264 mp4 at FPS, one video frame per blob; returns the number of frames written.
    One VideoReformatter per process: frame.reformat() builds a new swscale context per call (~5 ms per 256x256
    frame); the reused context gives bit-identical YUV at ~0.8 ms."""
    global _REFORMATTER
    import av
    from av.video.reformatter import ColorRange, Colorspace, Interpolation, VideoReformatter
    if _REFORMATTER is None:
        _REFORMATTER = VideoReformatter()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.%s.partial%d' % (path.name, os.getpid()))
    count = 0
    with av.open(str(tmp), mode='w', format='mp4', options={'movflags': VIDEO['movflags']}) as container:
        stream = container.add_stream(VIDEO['codec'], rate=FPS)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, VIDEO['pix_fmt']
        stream.time_base = Fraction(1, FPS)
        stream.thread_count = VIDEO['threads']
        stream.options = {k: str(VIDEO[k]) for k in ('crf', 'preset', 'bf', 'g')}
        cc = stream.codec_context
        cc.colorspace, cc.color_primaries, cc.color_trc, cc.color_range = 6, 6, 6, 1  # smpte170m, MPEG/tv range
        interp = Interpolation.AREA | Interpolation.ACCURATE_RND
        for k, blob in enumerate(blobs):
            frame = av.VideoFrame.from_ndarray(decode_jpeg(blob), format='rgb24')
            yuv = _REFORMATTER.reformat(frame, format=VIDEO['pix_fmt'], dst_colorspace=Colorspace.ITU601,
                                        dst_color_range=ColorRange.MPEG, interpolation=interp)
            yuv.pts, yuv.time_base = k, Fraction(1, FPS)
            for packet in stream.encode(yuv):
                container.mux(packet)
            count += 1
        for packet in stream.encode():
            container.mux(packet)
    os.replace(tmp, path)
    return count


def write_parquet(e, path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    i, n, start, end = e['index'], e['frames'], e['start'], e['end']

    def list_column(x):  # list<element: float>, the layout of GR00T's demo_data parquet
        x = np.ascontiguousarray(x, dtype=np.float32)
        offsets = pa.array(np.arange(0, (n + 1) * x.shape[1], x.shape[1], dtype=np.int32), type=pa.int32())
        return pa.ListArray.from_arrays(offsets, pa.array(x.reshape(-1), type=pa.float32()),
                                        type=pa.list_(pa.field('element', pa.float32())))

    frame = np.arange(n, dtype=np.int64)
    columns = {
        'observation.state': list_column(_PLAN['state'][start:end]),
        'action': list_column(_PLAN['actions'][start:end]),
        'timestamp': pa.array((frame / FPS).astype(np.float32), type=pa.float32()),
        'frame_index': pa.array(frame, type=pa.int64()),
        'episode_index': pa.array(np.full(n, i, dtype=np.int64), type=pa.int64()),
        'index': pa.array(np.arange(start, end, dtype=np.int64), type=pa.int64()),
        'task_index': pa.array(_PLAN['per_frame']['I'][start:end], type=pa.int64()),
    }
    for c, _ in CONDITIONS:
        columns[COLUMN[c]] = pa.array(_PLAN['per_frame'][c][start:end], type=pa.int64())
    table = pa.table(columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.%s.partial%d' % (path.name, os.getpid()))
    pq.write_table(table, tmp, compression='snappy')
    os.replace(tmp, path)


def convert_episode(i):
    import h5py
    e = _PLAN['episodes'][i]
    marker = _WORK / 'episodes' / ('%06d.json' % i)
    outputs = [data_rel(i)] + [video_rel(i, cam) for cam, _ in CAMERAS]
    if marker.exists():
        rec = json.loads(marker.read_text())
        if all((_OUT / p).is_file() and (_OUT / p).stat().st_size == rec['files'][p]['bytes'] for p in outputs):
            rec['resumed'] = True
            return rec
    t0 = time.monotonic()
    raw = (RELEASE / e['h5']).read_bytes()
    if len(raw) != e['h5_bytes'] or sha_bytes(raw) != e['h5_sha256']:
        raise ValueError('%s: bytes/sha256 differ from files.json' % e['h5'])
    t_read = time.monotonic() - t0
    start, end, n = e['start'], e['end'], e['frames']
    with h5py.File(io.BytesIO(raw), 'r') as h:
        attrs = dict(h.attrs)
        if int(attrs['frames']) != n or attrs['task'] != e['task'] or attrs['instruction'] != e['instruction'] \
                or int(attrs['episode']) != e['episode_index']:
            raise ValueError('%s: HDF5 attributes differ from episodes.json' % e['h5'])
        if not np.array_equal(h['state'][()], _PLAN['state'][start:end]) \
                or not np.array_equal(h['actions'][()], _PLAN['actions'][start:end]):
            raise ValueError('%s: HDF5 state/actions differ from state.npy/actions.npy' % e['h5'])
        blobs = {cam: h[key][()] for cam, key in CAMERAS}
    for cam, b in blobs.items():
        if len(b) != n:
            raise ValueError('%s: %d %s frames, expected %d' % (e['h5'], len(b), cam, n))
    del raw
    write_parquet(e, _OUT / data_rel(i))
    t1 = time.monotonic()
    encoded = {}
    for cam, _ in CAMERAS:
        encoded[cam] = encode_video(blobs[cam], _OUT / video_rel(i, cam))
        if encoded[cam] != n:
            raise ValueError('episode %d %s: encoded %d frames, expected %d' % (i, cam, encoded[cam], n))
    t_encode = time.monotonic() - t1
    rec = {'index': i, 'episode_id': e['episode_id'], 'frames': n, 'encoded': encoded,
           'files': {p: {'bytes': (_OUT / p).stat().st_size, 'sha256': sha_file(_OUT / p)} for p in outputs},
           'h5_sha256_verified': True, 'seconds': {'read': round(t_read, 2), 'encode': round(t_encode, 2),
                                                   'total': round(time.monotonic() - t0, 2)}}
    atomic_write(marker, dumps(rec))
    return rec


def _convert_one(i):
    try:
        return i, convert_episode(i), None
    except Exception as exc:  # noqa: BLE001 - reported and counted, the stage fails at the end
        return i, None, '%r\n%s' % (exc, traceback.format_exc()[-3000:])


def stage_episodes(a):
    todo = list(range(len(_PLAN['episodes']))) if a.episodes is None else a.episodes
    log('episodes_start', todo=len(todo), workers=a.workers)
    errors, done, frames, started = {}, 0, 0, time.monotonic()
    ctx = mp.get_context('fork')  # workers inherit the plan (arrays, task table) without pickling
    with cf.ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx) as pool:
        for i, rec, err in pool.map(_convert_one, todo, chunksize=1):
            if err:
                errors[i] = err
                log('episode_error', index=i, error=err[:1500])
                continue
            done += 1
            frames += rec['frames']
            if done % 50 == 0 or done == len(todo):
                el = time.monotonic() - started
                log('episodes_progress', done=done, of=len(todo), frames=frames, seconds=round(el, 1),
                    fps=round(frames / max(el, 1e-6), 1))
    log('episodes_finish', done=done, errors=sorted(errors))
    if errors:
        raise SystemExit('%d episodes failed' % len(errors))


# --------------------------------------------------------------------------------------------------------------- meta
def info_json(eps, total_tasks):
    video_info = {'video.height': HEIGHT, 'video.width': WIDTH, 'video.codec': 'h264', 'video.pix_fmt': VIDEO['pix_fmt'],
                  'video.is_depth_map': False, 'video.fps': FPS, 'video.channels': 3, 'has_audio': False}
    features = {
        'observation.state': {'dtype': 'float32', 'shape': [8], 'names': STATE_NAMES},
        'action': {'dtype': 'float32', 'shape': [8], 'names': ACTION_NAMES},
    }
    for cam, _ in CAMERAS:
        features[VIDEO_KEY[cam]] = {'dtype': 'video', 'shape': [HEIGHT, WIDTH, 3],
                                    'names': ['height', 'width', 'channels'], 'info': dict(video_info)}
    features['timestamp'] = {'dtype': 'float32', 'shape': [1], 'names': None}
    for k in ('frame_index', 'episode_index', 'index', 'task_index'):
        features[k] = {'dtype': 'int64', 'shape': [1], 'names': None}
    for c, _ in CONDITIONS:
        features[COLUMN[c]] = {'dtype': 'int64', 'shape': [1], 'names': None}
    return {'codebase_version': 'v2.1', 'robot_type': 'panda', 'total_episodes': len(eps),
            'total_frames': sum(e['frames'] for e in eps), 'total_tasks': total_tasks,
            'total_videos': len(eps) * len(CAMERAS), 'total_chunks': len({e['index'] // CHUNKS_SIZE for e in eps}),
            'chunks_size': CHUNKS_SIZE, 'fps': FPS, 'splits': {}, 'data_path': DATA_PATH, 'video_path': VIDEO_PATH,
            'features': features}


def episodes_jsonl(eps):
    return jsonl({'episode_index': e['index'], 'tasks': [e['instruction']], 'length': e['frames'],
                  'episode_id': e['episode_id'], 'task_name': e['task'], 'role': e['role'], 'subsets': e['subsets']}
                 for e in eps)


def modality_json():
    annotation = {'human.task_description': {'original_key': 'task_index'}}  # GR00T's default name -> condition I
    for c, _ in CONDITIONS:
        annotation[COLUMN[c][len('annotation.'):]] = {'original_key': COLUMN[c]}
    return {'state': {'arm': {'start': 0, 'end': 7}, 'gripper': {'start': 7, 'end': 8}},
            'action': {'arm': {'start': 0, 'end': 7}, 'gripper': {'start': 7, 'end': 8}},
            'video': {cam: {'original_key': VIDEO_KEY[cam]} for cam, _ in CAMERAS},
            'annotation': annotation}


def splits_json(view=None, view_eps=None):
    eps = _PLAN['episodes']
    out = {'version': VERSION, 'release': _PLAN['manifest']['release'],
           'subset_release': _PLAN['w3_manifest']['release'],
           'note': 'episode_index = position in release row order (episodes.json sorted by start); '
                   'episode_ids[i] = release episodes.json episode_id; subsets are nested d010 c d025 c d050 c d100',
           'train': [e['index'] for e in eps if e['role'] == 'train'],
           'validation': [e['index'] for e in eps if e['role'] == 'validation']}
    for tag in SUBSETS:
        out[tag] = [e['index'] for e in eps if e['role'] == 'train' and tag in e['subsets']]
    out['counts'] = _PLAN['counts']
    out['episode_ids'] = [e['episode_id'] for e in eps]
    if view is not None:
        out['view'] = view
        out['view_episodes'] = [e['index'] for e in view_eps]
    return out


def stage_meta(a):
    eps = _PLAN['episodes']
    meta = a.out / 'meta'
    tasks = jsonl({'task_index': i, 'task': s} for i, s in enumerate(_PLAN['strings']))
    atomic_write(meta / 'tasks.jsonl', tasks)
    atomic_write(meta / 'episodes.jsonl', episodes_jsonl(eps))
    atomic_write(meta / 'info.json', dumps(info_json(eps, len(_PLAN['strings'])), 4))
    atomic_write(meta / 'modality.json', dumps(modality_json(), 4))
    atomic_write(meta / 'splits.json', dumps(splits_json()))
    log('meta_written', tasks=len(_PLAN['strings']), episodes=len(eps), unique=_PLAN['unique'])


# -------------------------------------------------------------------------------------------------------------- stats
def gr00t_stats(x):
    """gr00t/data/stats.py calculate_dataset_statistics: float32 rows (N, D) in sorted-parquet (= episode) order."""
    return {'mean': np.mean(x, axis=0).tolist(), 'std': np.std(x, axis=0).tolist(), 'min': np.min(x, axis=0).tolist(),
            'max': np.max(x, axis=0).tolist(), 'q01': np.quantile(x, 0.01, axis=0).tolist(),
            'q99': np.quantile(x, 0.99, axis=0).tolist()}


def load_rows(out, eps):
    """Per-episode float32 rows of the stats features, read back from the written parquet the way GR00T reads them
    (pandas.read_parquet, np.asarray(x, dtype=np.float32) per row)."""
    import pandas as pd
    rows = {k: {} for k in STATS_FEATURES}
    for e in eps:
        df = pd.read_parquet(out / data_rel(e['index']))
        for k in STATS_FEATURES:
            rows[k][e['index']] = np.vstack([np.asarray(x, dtype=np.float32) for x in df[k]])
    return rows


def stats_for(rows, eps):
    order = sorted(eps, key=lambda e: data_rel(e['index']))  # GR00T: sorted(parquet paths)
    return {k: gr00t_stats(np.vstack([rows[k][e['index']] for e in order])) for k in STATS_FEATURES}


def stage_stats(a):
    eps = _PLAN['episodes']
    rows = load_rows(a.out, eps)
    atomic_write(a.out / 'meta' / 'stats.json', dumps(stats_for(rows, eps), 4))
    for view, role, subset in VIEWS:
        sel = [e for e in eps if in_view(e, role, subset)]
        atomic_write(a.work / 'stats' / ('%s.json' % view), dumps(stats_for(rows, sel), 4))
    log('stats_written', views=[v for v, _, _ in VIEWS])


# -------------------------------------------------------------------------------------------------------------- views
def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(dst):
        if os.path.samefile(src, dst):
            return
        os.unlink(dst)
    os.link(src, dst)


def stage_views(a):
    eps = _PLAN['episodes']
    for view, role, subset in VIEWS:
        sel = [e for e in eps if in_view(e, role, subset)]
        vdir = a.out / 'views' / view
        if vdir.exists():
            shutil.rmtree(vdir)
        meta = vdir / 'meta'
        for name in ('tasks.jsonl', 'modality.json'):
            link(a.out / 'meta' / name, meta / name)
        atomic_write(meta / 'info.json', dumps(info_json(sel, len(_PLAN['strings'])), 4))
        atomic_write(meta / 'episodes.jsonl', episodes_jsonl(sel))
        atomic_write(meta / 'splits.json', dumps(splits_json(view, sel)))
        shutil.copyfile(a.work / 'stats' / ('%s.json' % view), meta / 'stats.json')
        for e in sel:
            link(a.out / data_rel(e['index']), vdir / data_rel(e['index']))
            for cam, _ in CAMERAS:
                link(a.out / video_rel(e['index'], cam), vdir / video_rel(e['index'], cam))
        log('view_written', view=view, episodes=len(sel), frames=sum(e['frames'] for e in sel))


# ----------------------------------------------------------------------------------------------------------- finalize
def tool_versions():
    import av
    import h5py
    import pandas
    import PIL
    import pyarrow
    return {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pandas.__version__,
            'pyarrow': pyarrow.__version__, 'h5py': h5py.__version__, 'av': av.__version__,
            'ffmpeg_libavcodec': '.'.join(str(x) for x in av.library_versions.get('libavcodec', ())),
            'pillow': PIL.__version__}


def stage_finalize(a):
    eps = _PLAN['episodes']
    stray = [p for p in a.out.rglob('.*') if p.is_file() and ('.partial' in p.name or '.tmp' in p.name)]
    for p in stray:  # temp files of interrupted writes (ours only: '.<name>.partial<pid>' / '.<name>.tmp<pid>')
        p.unlink()
    unexpected = [str(p) for p in a.out.rglob('.*')]
    if unexpected:
        raise SystemExit('unexpected hidden paths in the staging tree: %s' % unexpected[:5])
    records = [json.loads((a.work / 'episodes' / ('%06d.json' % e['index'])).read_text()) for e in eps]
    files = {}
    for rec in records:
        files.update(rec['files'])
    for p in sorted((a.out / 'meta').iterdir()):
        files['meta/' + p.name] = {'bytes': p.stat().st_size, 'sha256': sha_file(p)}
    for view, _, _ in VIEWS:
        for p in sorted((a.out / 'views' / view / 'meta').iterdir()):
            rel = 'views/%s/meta/%s' % (view, p.name)
            files[rel] = {'bytes': p.stat().st_size, 'sha256': sha_file(p)}
    here = pathlib.Path(__file__).resolve()
    conversion = {
        'name': NAME, 'version': VERSION, 'created': utc_now(), 'host': platform.node(),
        'source': {'release': str(RELEASE), 'release_manifest_sha256': sha_file(RELEASE / 'manifest.json'),
                   'release_episodes_sha256': sha_file(RELEASE / 'episodes.json'),
                   'subset_release': str(SUBSET_RELEASE),
                   'subset_manifest_sha256': sha_file(SUBSET_RELEASE / 'manifest.json'),
                   'subset_episodes_sha256': sha_file(SUBSET_RELEASE / 'episodes.json'),
                   'state_sha256': sha_file(RELEASE / 'state.npy'), 'actions_sha256': sha_file(RELEASE / 'actions.npy'),
                   'prompts_sha256': {c: {'json': sha_file(RELEASE / ('prompts-%s.json' % c)),
                                          'npy': sha_file(RELEASE / ('prompts-%s.npy' % c))} for c, _ in CONDITIONS},
                   'h5_verified_against_files_json': len(records)},
        'code': {here.name: sha_file(here)},
        'tools': tool_versions(),
        'fps': FPS, 'fps_source': 'ManiSkill SimConfig control_freq=20 (sim_freq 100), not overridden by RoboMME envs '
                                  'or BenchmarkEnvBuilder; control_mode pd_joint_pos',
        'video': VIDEO, 'chunks_size': CHUNKS_SIZE,
        'conditions': {c: COLUMN[c] for c, _ in CONDITIONS},
        'default_language': 'task_index (modality.json human.task_description) = condition I = release instruction',
        'tasks_jsonl': {'strings': len(_PLAN['strings']), 'unique_per_condition': _PLAN['unique'],
                        'order': 'I, I+P, I+M, I+PM, N strings, each in first-use row order; no string is shared'},
        'state': {'names': STATE_NAMES, 'source': 'release state.npy (7 joints + gripper_state[0], official pack_state)'},
        'action': {'names': ACTION_NAMES, 'source': 'release actions.npy (recorded joint_action: absolute pd_joint_pos '
                                                    'targets + gripper -1/+1)'},
        'pairing': _PLAN['manifest']['pairing'],
        'counts': _PLAN['counts'],
        'views': {view: {'episodes': len(sel), 'frames': sum(e['frames'] for e in sel)}
                  for view, role, subset in VIEWS for sel in [[e for e in eps if in_view(e, role, subset)]]},
        'encode_seconds_total': round(sum(r['seconds']['encode'] for r in records), 1),
        'files': files,
    }
    atomic_write(a.out / 'conversion.json', dumps(conversion, 1))
    log('finalized', files=len(files))


# ------------------------------------------------------------------------------------------------------------ archive
def stage_archive(a):
    """Uncompressed GNU tar of the staging tree (top-level directory NAME, sorted, hard links kept) written straight
    to NAS, then hashed by reading it back from NAS."""
    out = a.out.resolve()
    if out.name != NAME:
        raise SystemExit('the staging directory must be named %s' % NAME)
    partial = NAS_TAR.with_name(NAS_TAR.name + '.partial')
    started = time.monotonic()
    if any(out.rglob('.*')):
        raise SystemExit('hidden temp files in the staging tree; run finalize first')
    cmd = ['tar', '--sort=name', '--format=gnu', '--owner=0', '--group=0', '--numeric-owner',
           '-cf', str(partial), '-C', str(out.parent), NAME]
    subprocess.run(cmd, check=True)
    t_write = time.monotonic() - started
    digest = sha_file(partial)
    size = partial.stat().st_size
    os.replace(partial, NAS_TAR)
    atomic_write(NAS_TAR.with_name(NAS_TAR.name + '.sha256'), '%s  %s\n' % (digest, NAS_TAR.name))
    listing = subprocess.run(['tar', '-tvf', str(NAS_TAR)], check=True, capture_output=True, text=True).stdout
    members = listing.splitlines()
    hardlinks = sum(1 for m in members if m.startswith('h'))
    regular = sum(1 for m in members if m.startswith('-'))
    rec = {'path': str(NAS_TAR), 'bytes': size, 'sha256': digest, 'members': len(members), 'regular_files': regular,
           'hard_links': hardlinks, 'write_seconds': round(t_write, 1), 'command': ' '.join(cmd)}
    atomic_write(a.work / 'archive.json', dumps(rec, 1))
    log('archived', **rec)


def stage_publish(a):
    """Unpack the NAS tar into datasets/ (creates datasets/groot-robomme-20261003) and compare every regular file
    with the staging tree by sha256."""
    rec = json.loads((a.work / 'archive.json').read_text())
    if NAS_DIR.exists():
        raise SystemExit('%s already exists; refusing to overwrite' % NAS_DIR)
    started = time.monotonic()
    subprocess.run(['tar', '-xf', str(NAS_TAR), '-C', str(NAS_DIR.parent)], check=True)
    t_extract = time.monotonic() - started
    conversion = json.loads((a.out / 'conversion.json').read_text())
    expected = dict(conversion['files'])
    for name in ('conversion.json', 'validation.json'):
        if (a.out / name).exists():
            expected[name] = {'bytes': (a.out / name).stat().st_size, 'sha256': sha_file(a.out / name)}
    bad = []
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        for rel, digest in zip(expected, pool.map(lambda r: sha_file(NAS_DIR / r), expected)):
            if digest != expected[rel]['sha256']:
                bad.append(rel)
    links_ok = all(os.path.samefile(NAS_DIR / data_rel(e['index']), NAS_DIR / 'views' / view / data_rel(e['index']))
                   for view, role, subset in VIEWS for e in _PLAN['episodes'] if in_view(e, role, subset))
    rec.update(published=str(NAS_DIR), extract_seconds=round(t_extract, 1), files_checked=len(expected),
               files_bad=bad, view_hard_links_ok=links_ok)
    atomic_write(a.work / 'publish.json', dumps(rec, 1))
    log('published', **{k: v for k, v in rec.items() if k != 'files_bad'}, files_bad=len(bad))
    if bad or not links_ok:
        raise SystemExit('published copy differs: %s' % bad[:5])


# --------------------------------------------------------------------------------------------------------------- main
def main():
    global _PLAN, _OUT, _WORK
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stages', nargs='+',
                   choices=['plan', 'episodes', 'meta', 'stats', 'views', 'finalize', 'archive', 'publish', 'all'])
    p.add_argument('--out', type=pathlib.Path, default=DEFAULT_OUT, help='local staging directory (named %s)' % NAME)
    p.add_argument('--work', type=pathlib.Path, default=DEFAULT_WORK, help='markers, per-view stats, receipts')
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--episodes', type=int, nargs='*', help='episode indices (episodes stage; tests)')
    a = p.parse_args()
    for d in (a.out, a.work):
        if not str(d.resolve()).startswith('/tmp/'):
            raise SystemExit('--out/--work must be below /tmp (publishing goes through the archive/publish stages)')
    stages = ['plan', 'episodes', 'meta', 'stats', 'views', 'finalize'] if 'all' in a.stages else a.stages
    t0 = time.monotonic()
    _PLAN = build_plan()
    _OUT, _WORK = a.out, a.work
    a.out.mkdir(parents=True, exist_ok=True)
    a.work.mkdir(parents=True, exist_ok=True)
    log('plan', episodes=len(_PLAN['episodes']), frames=_PLAN['frames'], counts=_PLAN['counts'],
        strings=len(_PLAN['strings']), unique=_PLAN['unique'], seconds=round(time.monotonic() - t0, 1))
    for stage in stages:
        if stage == 'plan':
            continue
        globals()['stage_' + stage](a)
    log('done', stages=stages, seconds=round(time.monotonic() - t0, 1))


if __name__ == '__main__':
    main()
