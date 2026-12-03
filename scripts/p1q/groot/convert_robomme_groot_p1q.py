#!/usr/bin/env python3
"""groot-robomme-20261026-p1q: the GR00T RoboMME dataset v2 plus the C[0,5,6,7]_F[P1·2x2] language column I+PM-g2
(annotation.human.cond_IPMg2; Context-for-VLA p1q, 2026-10-26; the experiment record; records
logs/p1q-20261026/). A copy of scripts/w7/groot/convert_robomme_groot_w7.py (not edited) with
only the text release, the new column and the names changed (the variable W7 below holds the p1q text release
datasets/p1q-robomme-pmg2-20261026, which extends w1-robomme-20260929 like the w7 release); same stages, checks and
layout -- the pattern of scripts/core1/groot/convert_robomme_groot_nc.py.

ORIGINAL w7 DOCSTRING (stages and checks unchanged):

groot-robomme-20261016-w7s: the GR00T RoboMME dataset v2 plus the wave-w7 language columns (Context-for-VLA, 2026-10-16;
project notes). A versioned adaptation of scripts/groot/convert_robomme_v2.py (not edited):
same stages, same checks, same layout, one level up.

v2 (datasets/groot-robomme-20261003-v2) carries twelve language columns (the five W1 ones of v1 and the seven W2-text
ones). This version adds, row for row, the five w7 conditions of the pi0.5 release datasets/w7-robomme-spatial-20261016
(which extends the same source release w1-robomme-20260929):

  I+PM-unk  annotation.human.cond_IPMunk   E4 explicit-unknown text
  I+M-ord   annotation.human.cond_IMord    SP-1 M2:ord  (memory spatial phrases as ordinals among the candidates)
  I+M-met   annotation.human.cond_IMmet    SP-1 M2:met  (... as robot-frame centimetres)
  I+M-g2    annotation.human.cond_IMg2     SP-1 M2:g2   (... as 2 x 2 image cells; lossy)
  G2        annotation.human.cond_G2       PL-1 (G2)    (the benchmark's grounded subgoal, slots = current pixels)
(column slugs = scripts/w1/w1_data.SLUGS + scripts/w7/w7_text.SLUGS). Nothing else changes:
  * frames, episode order, pairing, state/action, videos, statistics and the twelve v2 columns are v2's; the v2 part of
    meta/tasks.jsonl is byte-identical (the new strings are appended, so every v2 task_index keeps its string);
  * every parquet = v2's table (same arrays, same column order) + the five int64 columns appended;
  * videos are hard links to the v2 NAS files (themselves hard links to v1's); views hard-link the root files as in v2.

Sources (read-only):
  datasets/groot-robomme-20261003-v2       base dataset (parquet, meta, views, videos, conversion.json)
  datasets/w2-robomme-text-20260929        the twelve tables v2 was built from (checked against v2's conversion.json)
  datasets/w7-robomme-spatial-20261016     prompts-<C>.json/.npy of the five new conditions; its five W1 tables must be
                                           byte-identical to the W2 release's (= v2's sources)
  datasets/w1-robomme-20260929             the source release (manifest / episodes / state / actions provenance)
Outputs:
  /tmp/groot-robomme-20261016-w7s(.work)    staging: meta/, data/, views/*/meta + data links (no videos), receipts
  datasets/groot-robomme-20261016-w7s      (publish) NAS tree: staging files copied, videos hard-linked to v2
  datasets/groot-robomme-20261016-w7s.tar  (archive) uncompressed GNU tar of the NAS tree (+ .tar.sha256)

Stages: plan | data | meta | views | finalize | verify | publish | archive | verify-archive
  `all` = plan..finalize + verify (staging only). `verify --dataset D` re-checks any copy (staging or NAS).
Runs in /tmp/groot-conv-venv (python3.11 + numpy, pyarrow). Writes only below /tmp (staging/work) and, in
publish/archive, datasets/groot-robomme-20261016-w7s{,.partial,.tar,.tar.partial,.tar.sha256}.
Wrap in flock /tmp/context-vla-heavy.lock (archive: ~7 GB written and re-read on NAS).
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import concurrent.futures as cf
import datetime
import hashlib
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
BASE = ROOT / 'datasets/groot-robomme-20261003-v2'
W1 = ROOT / 'datasets/w1-robomme-20260929'
W2 = ROOT / 'datasets/w2-robomme-text-20260929'
W7 = ROOT / 'datasets/p1q-robomme-pmg2-20261026'  # the text release (p1q: I+PM-g2)
NAME = 'groot-robomme-20261026-p1q'
VERSION = 'groot-robomme-p1q'
NAS_DIR = ROOT / 'datasets' / NAME
NAS_TAR = ROOT / 'datasets' / (NAME + '.tar')
DEFAULT_OUT = pathlib.Path('/tmp') / NAME
DEFAULT_WORK = pathlib.Path('/tmp') / (NAME + '.work')

W1_OLD = (('I', 'cond_I'), ('I+P', 'cond_IP'), ('I+M', 'cond_IM'), ('I+PM', 'cond_IPM'), ('N', 'cond_N'))
OLD = W1_OLD + (('D0', 'cond_D0'), ('D25', 'cond_D25'), ('D50', 'cond_D50'), ('D100', 'cond_D100'), ('C', 'cond_C'),
                ('C+PM', 'cond_CPM'), ('I+PM-KV', 'cond_IPMKV'))           # v2's twelve columns (W2 release tables)
NEW = (('I+PM-g2', 'cond_IPMg2'),)                                       # the p1q column (p1q release table)
ALL = OLD + NEW
COLUMN = {c: 'annotation.human.' + slug for c, slug in ALL}
BASE_COLUMNS = ['observation.state', 'action', 'timestamp', 'frame_index', 'episode_index', 'index', 'task_index'] + \
    [COLUMN[c] for c, _ in OLD]
CAMERAS = ('observation.images.front', 'observation.images.wrist')
VIEWS = ('train-d100', 'train-d050', 'train-d025', 'train-d010', 'validation')
CHUNKS_SIZE = 1000
DATA_PATH = 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet'
VIDEO_PATH = 'videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4'
COPIED_META = ('episodes.jsonl', 'stats.json')           # byte-identical to v2 (root and every view)
COPIED_VIEW_META = ('relative_stats.json',)              # train views only, byte-identical to v2


# ------------------------------------------------------------------------------------------------------------ helpers
def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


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


def copy_new(src, dst):
    """Fresh copy (new inode) of src at dst."""
    dst = pathlib.Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name('.%s.tmp%d' % (dst.name, os.getpid()))
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def link(src, dst):
    dst = pathlib.Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(dst):
        if os.path.samefile(src, dst):
            return
        os.unlink(dst)
    os.link(src, dst)


def dumps(obj, indent=None):
    return json.dumps(obj, indent=indent, ensure_ascii=False) + '\n'


def jsonl_lines(rows):
    return ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)


def read_jsonl(path):
    return [json.loads(x) for x in pathlib.Path(path).read_text().splitlines() if x.strip()]


def read_jsonl_bytes(b):
    return [x for x in b.decode().splitlines() if x.strip()]


def log(event, **kw):
    print(json.dumps(dict(event=event, at=utc_now(), **kw), default=str), flush=True)


def data_rel(i):
    return DATA_PATH.format(episode_chunk=i // CHUNKS_SIZE, episode_index=i)


def video_rel(i, key):
    return VIDEO_PATH.format(episode_chunk=i // CHUNKS_SIZE, video_key=key, episode_index=i)


def new_features():
    return {COLUMN[c]: {'dtype': 'int64', 'shape': [1], 'names': None} for c, _ in NEW}


# --------------------------------------------------------------------------------------------------------------- plan
def load_table(release, c):
    strings = json.loads((release / ('prompts-%s.json' % c)).read_text())
    index = np.load(release / ('prompts-%s.npy' % c))
    return strings, index


def build_plan():
    """Provenance checks + the extended task table (v2 strings first, unchanged) + per-frame global indices."""
    bconv = json.loads((BASE / 'conversion.json').read_text())
    w7m = json.loads((W7 / 'manifest.json').read_text())
    checks = {}
    w1_manifest_sha = sha_file(W1 / 'manifest.json')
    # (1) the base v2 was built from the W2 release; the w7 release extends the same source release with the same rows
    checks['base_is_v2'] = bconv.get('version') == 'groot-robomme-v2' and bconv.get('name') == BASE.name
    checks['base_text_release_is_w2'] = (bconv['text_release']['release'] == W2.name
                                         and bconv['text_release']['manifest_sha256'] == sha_file(W2 / 'manifest.json'))
    for c, _ in OLD:  # the W2 tables are the very tables v2 was built from (byte for byte)
        want = bconv['text_release']['prompts_sha256'][c]
        checks['w2_prompts_%s_is_base_source' % c] = (sha_file(W2 / ('prompts-%s.json' % c)) == want['json']
                                                     and sha_file(W2 / ('prompts-%s.npy' % c)) == want['npy'])
    checks['w7_extends_w1'] = (w7m.get('extends', {}).get('release') == 'w1-robomme-20260929'
                               and w7m['extends'].get('manifest_sha256') == w1_manifest_sha)
    for name in ('episodes.json', 'state.npy', 'actions.npy'):
        checks['w7_%s_is_w1' % name] = sha_file(W7 / name) == sha_file(W1 / name) == sha_file(W2 / name)
    for c, _ in W1_OLD:
        checks['w7_prompts_%s_is_w2' % c] = all(sha_file(W7 / ('prompts-%s.%s' % (c, e))) == sha_file(W2 / ('prompts-%s.%s' % (c, e)))
                                               for e in ('json', 'npy'))
    checks['w7_conditions_new'] = sorted(w7m.get('conditions_new', [])) == sorted(c for c, _ in NEW)
    checks['base_tasks_jsonl_sha256'] = sha_file(BASE / 'meta/tasks.jsonl') == bconv['files']['meta/tasks.jsonl']['sha256']
    bad = [k for k, v in checks.items() if not v]
    if bad:
        raise SystemExit('provenance checks failed: %s' % bad)
    # (2) episodes: base order (= release row order) and base episodes.jsonl agree
    episodes = sorted(json.loads((W7 / 'episodes.json').read_text()), key=lambda e: e['start'])
    beps = read_jsonl(BASE / 'meta/episodes.jsonl')
    if len(beps) != len(episodes):
        raise SystemExit('base has %d episodes, release %d' % (len(beps), len(episodes)))
    previous_end = 0
    for i, (e, m) in enumerate(zip(episodes, beps)):
        if m['episode_index'] != i or m['episode_id'] != e['episode_id'] or m['length'] != e['frames'] \
                or e['start'] != previous_end or e['end'] - e['start'] != e['frames']:
            raise SystemExit('episode %d: base episodes.jsonl / release rows disagree (%s)' % (i, e['episode_id']))
        e['index'] = i
        previous_end = e['end']
    frames = previous_end
    if frames != w7m['frames'] or frames != bconv['counts']['frames']:
        raise SystemExit('frame counts differ: release %d, w7 manifest %s, base %s' % (frames, w7m['frames'],
                                                                                     bconv['counts']['frames']))
    # (3) task table: v2's strings keep their indices; new strings appended per condition in first-use row order
    b_tasks = read_jsonl(BASE / 'meta/tasks.jsonl')
    if [t['task_index'] for t in b_tasks] != list(range(len(b_tasks))):
        raise SystemExit('base tasks.jsonl task_index is not 0..n-1')
    strings = [t['task'] for t in b_tasks]
    position = {}
    for k, s in enumerate(strings):
        position.setdefault(s, k)
    n_base = len(strings)
    per_frame, unique, reused, appended, tables = {}, {}, {}, {}, {}
    old_names = {c for c, _ in OLD}
    for c, _slug in ALL:
        rel_strings, rel_index = tables[c] = load_table(W2 if c in old_names else W7, c)
        if rel_index.shape != (frames,) or rel_index.min() < 0 or rel_index.max() >= len(rel_strings):
            raise SystemExit('prompts-%s.npy shape/range' % c)
        if len(set(rel_strings)) != len(rel_strings):
            raise SystemExit('prompts-%s.json has duplicate strings' % c)
        ids, first = np.unique(rel_index, return_index=True)
        local_to_global = np.full(len(rel_strings), -1, dtype=np.int64)
        n_reused = n_new = 0
        for rid in ids[np.argsort(first)].tolist():
            s = rel_strings[rid]
            if s in position:
                n_reused += 1
            else:
                if c in old_names:
                    raise SystemExit('condition %s string missing from the base tasks.jsonl: %r' % (c, s[:120]))
                position[s] = len(strings)
                strings.append(s)
                n_new += 1
            local_to_global[rid] = position[s]
        per_frame[c] = local_to_global[rel_index]
        if (per_frame[c] < 0).any():
            raise SystemExit('unmapped prompt index in %s' % c)
        unique[c], reused[c], appended[c] = int(len(ids)), n_reused, n_new
    instruction = np.empty(frames, dtype=object)
    for e in episodes:
        instruction[e['start']:e['end']] = e['instruction']
    if not np.array_equal(np.asarray(strings, dtype=object)[per_frame['I']], instruction):
        raise SystemExit('condition I is not the episode instruction on every frame')
    views = {}
    for v in VIEWS:
        views[v] = [m['episode_index'] for m in read_jsonl(BASE / 'views' / v / 'meta/episodes.jsonl')]
    return {'bconv': bconv, 'w7_manifest': w7m, 'checks': checks, 'episodes': episodes, 'frames': frames,
            'strings': strings, 'n_base_strings': n_base, 'per_frame': per_frame, 'unique': unique, 'reused': reused,
            'appended': appended, 'views': views, 'tables': tables,
            'state': np.load(W7 / 'state.npy'), 'actions': np.load(W7 / 'actions.npy')}


# --------------------------------------------------------------------------------------------------------------- data
def convert_episode(P, out, i):
    import pyarrow as pa
    import pyarrow.parquet as pq
    e = P['episodes'][i]
    start, end, n = e['start'], e['end'], e['frames']
    table = pq.read_table(BASE / data_rel(i))
    if table.column_names != BASE_COLUMNS or table.num_rows != n:
        raise ValueError('episode %d: base parquet columns %s rows %d' % (i, table.column_names, table.num_rows))
    col = {k: table.column(k).to_numpy() for k in ('frame_index', 'episode_index', 'index', 'task_index')}
    if not (np.array_equal(col['index'], np.arange(start, end)) and np.array_equal(col['frame_index'], np.arange(n))
            and np.all(col['episode_index'] == i) and np.array_equal(col['task_index'], P['per_frame']['I'][start:end])):
        raise ValueError('episode %d: base index/frame_index/episode_index/task_index' % i)
    for c, _ in OLD:  # the base columns are the global indices of the W2 strings of these rows
        if not np.array_equal(table.column(COLUMN[c]).to_numpy(), P['per_frame'][c][start:end]):
            raise ValueError('episode %d: base column %s differs from the release table' % (i, COLUMN[c]))
    for c, _ in NEW:
        table = table.append_column(pa.field(COLUMN[c], pa.int64()),
                                    pa.array(P['per_frame'][c][start:end], type=pa.int64()))
    path = out / data_rel(i)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.%s.partial%d' % (path.name, os.getpid()))
    pq.write_table(table, tmp, compression='snappy')
    os.replace(tmp, path)
    return {'index': i, 'rows': n, 'bytes': path.stat().st_size, 'sha256': sha_file(path)}


def stage_data(P, a):
    started = time.monotonic()
    recs = {}
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for rec in pool.map(lambda i: convert_episode(P, a.out, i), range(len(P['episodes']))):
            recs[data_rel(rec['index'])] = {'bytes': rec['bytes'], 'sha256': rec['sha256']}
            if len(recs) % 200 == 0:
                log('data_progress', done=len(recs), seconds=round(time.monotonic() - started, 1))
    atomic_write(a.work / 'data.json', dumps(recs, 1))
    log('data_written', files=len(recs), seconds=round(time.monotonic() - started, 1))


# --------------------------------------------------------------------------------------------------------------- meta
def new_info(base_info, total_tasks):
    info = json.loads(json.dumps(base_info))
    if info.get('data_path') != DATA_PATH or info.get('video_path') != VIDEO_PATH:
        raise SystemExit('base info.json paths changed: %s %s' % (info.get('data_path'), info.get('video_path')))
    if any(COLUMN[c] in info['features'] for c, _ in NEW):
        raise SystemExit('base info.json already has a new column')
    info['features'].update(new_features())
    info['total_tasks'] = total_tasks
    return info


def new_splits(base_splits):
    out = dict(base_splits)
    out['version'] = VERSION
    out['text_release'] = W7.name
    out['derived_from'] = BASE.name
    return out


def stage_meta(P, a):
    meta = a.out / 'meta'
    base_tasks = (BASE / 'meta/tasks.jsonl').read_bytes()
    extra = jsonl_lines({'task_index': k, 'task': P['strings'][k]} for k in range(P['n_base_strings'], len(P['strings'])))
    tasks = base_tasks + extra.encode()
    if not tasks.startswith(base_tasks) or len(read_jsonl_bytes(tasks)) != len(P['strings']):
        raise SystemExit('tasks.jsonl assembly')
    atomic_write(meta / 'tasks.jsonl', tasks)
    for name in COPIED_META:
        copy_new(BASE / 'meta' / name, meta / name)
    atomic_write(meta / 'info.json', dumps(new_info(json.loads((BASE / 'meta/info.json').read_text()), len(P['strings'])), 4))
    modality = json.loads((BASE / 'meta/modality.json').read_text())
    for c, slug in NEW:
        sub = 'human.' + slug
        if sub in modality['annotation']:
            raise SystemExit('base modality.json already lists %s' % sub)
        modality['annotation'][sub] = {'original_key': COLUMN[c]}
    atomic_write(meta / 'modality.json', dumps(modality, 4))
    atomic_write(meta / 'splits.json', dumps(new_splits(json.loads((BASE / 'meta/splits.json').read_text()))))
    log('meta_written', strings=len(P['strings']), base_strings=P['n_base_strings'], appended=P['appended'],
        reused=P['reused'], unique=P['unique'])


def stage_views(P, a):
    for v in VIEWS:
        vdir = a.out / 'views' / v
        if vdir.exists():
            shutil.rmtree(vdir)
        meta, bmeta = vdir / 'meta', BASE / 'views' / v / 'meta'
        for name in ('tasks.jsonl', 'modality.json'):
            link(a.out / 'meta' / name, meta / name)
        for name in COPIED_META + COPIED_VIEW_META:
            if (bmeta / name).exists():
                copy_new(bmeta / name, meta / name)
        if v.startswith('train-') and not (meta / 'relative_stats.json').exists():
            raise SystemExit('%s: base view has no relative_stats.json' % v)
        atomic_write(meta / 'info.json', dumps(new_info(json.loads((bmeta / 'info.json').read_text()), len(P['strings'])), 4))
        atomic_write(meta / 'splits.json', dumps(new_splits(json.loads((bmeta / 'splits.json').read_text()))))
        for i in P['views'][v]:
            link(a.out / data_rel(i), vdir / data_rel(i))
        log('view_written', view=v, episodes=len(P['views'][v]))


# ----------------------------------------------------------------------------------------------------------- finalize
def staging_files(out):
    return sorted(str(p.relative_to(out)) for p in out.rglob('*') if p.is_file())


def stage_finalize(P, a):
    stray = [p for p in a.out.rglob('.*') if p.is_file() and ('.partial' in p.name or '.tmp' in p.name)]
    for p in stray:
        p.unlink()
    if any(a.out.rglob('.*')):
        raise SystemExit('unexpected hidden paths in the staging tree')
    files = {}
    for rel in staging_files(a.out):
        if rel == 'conversion.json':
            continue
        p = a.out / rel
        files[rel] = {'bytes': p.stat().st_size, 'sha256': sha_file(p)}
    bvideos = P['bconv']['videos']
    videos = {}
    for e in P['episodes']:
        for key in CAMERAS:
            rel = video_rel(e['index'], key)
            videos[rel] = dict(bytes=bvideos[rel]['bytes'], sha256=bvideos[rel]['sha256'],
                               source='hard link to %s/%s' % (BASE.name, rel))
    for v in VIEWS:
        for i in P['views'][v]:
            for key in CAMERAS:
                rel = video_rel(i, key)
                videos['views/%s/%s' % (v, rel)] = dict(videos[rel], source='hard link to root %s' % rel)
    here = pathlib.Path(__file__).resolve()
    w7m = P['w7_manifest']
    conversion = {
        'name': NAME, 'version': VERSION, 'created': utc_now(), 'host': platform.node(),
        'derived_from': {'dataset': str(BASE), 'conversion_json_sha256': sha_file(BASE / 'conversion.json'),
                         'tasks_jsonl_sha256': sha_file(BASE / 'meta/tasks.jsonl'), 'version': P['bconv']['version']},
        'text_release': {'path': str(W7), 'release': w7m['release'], 'manifest_sha256': sha_file(W7 / 'manifest.json'),
                         'extends': w7m['extends'], 'p1q_text_version': w7m.get('p1q_text_version'),
                         'prompts_sha256': {c: {'json': sha_file(W7 / ('prompts-%s.json' % c)),
                                                'npy': sha_file(W7 / ('prompts-%s.npy' % c))} for c, _ in NEW}},
        'base_text_release': P['bconv']['text_release'],
        'provenance_checks': P['checks'],
        'code': {here.name: sha_file(here)},
        'tools': {'python': platform.python_version(), 'numpy': np.__version__,
                  'pyarrow': __import__('pyarrow').__version__},
        'conditions': {c: COLUMN[c] for c, _ in ALL},
        'new_conditions': {c: COLUMN[c] for c, _ in NEW},
        'default_language': 'task_index (modality.json human.task_description) = condition I = release instruction',
        'tasks_jsonl': {'strings': len(P['strings']), 'base_strings': P['n_base_strings'],
                        'base_prefix': 'lines 0..%d byte-identical to v2 meta/tasks.jsonl' % (P['n_base_strings'] - 1),
                        'unique_per_condition': P['unique'], 'appended_per_condition': P['appended'],
                        'reused_per_condition': P['reused'],
                        'order': 'v2 strings, then new strings of I+PM-g2, each in first-use '
                                 'row order; a string already present keeps its index'},
        'unchanged_from_base': ['frames, episodes, episode order, pairing, observation.state, action, timestamp, '
                                'frame_index, episode_index, index, task_index and the twelve v2 condition columns',
                                'meta/episodes.jsonl, meta/stats.json and every view\'s episodes.jsonl, stats.json, '
                                'relative_stats.json (byte copies)', 'videos (hard links to the v2 NAS files)'],
        'counts': P['bconv']['counts'], 'views': {v: len(P['views'][v]) for v in VIEWS},
        'p1q_token_audit_paligemma': {c: w7m['token_audit'][c] for c, _ in NEW},
        'files': files, 'videos': videos,
    }
    atomic_write(a.out / 'conversion.json', dumps(conversion, 1))
    log('finalized', files=len(files), videos=len(videos))


# ------------------------------------------------------------------------------------------------------------- verify
def stage_verify(P, a, dataset=None):
    """Independent re-read (pyarrow + json, not GR00T): every root parquet of `dataset` vs the release tables for all 17
    conditions; schema; views; and, for a NAS copy, the video hard links."""
    import pyarrow.parquet as pq
    D = pathlib.Path(dataset or a.out)
    t0 = time.monotonic()
    problems = []
    strings = [t['task'] for t in read_jsonl(D / 'meta/tasks.jsonl')]
    tables = P['tables']
    expected_cols = BASE_COLUMNS + [COLUMN[c] for c, _ in NEW]
    frames = dict.fromkeys([c for c, _ in ALL], 0)
    for e in P['episodes']:
        i, start, end = e['index'], e['start'], e['end']
        t = pq.read_table(D / data_rel(i))
        if t.column_names != expected_cols:
            problems.append('episode %d columns %s' % (i, t.column_names))
            continue
        if not np.array_equal(t.column('index').to_numpy(), np.arange(start, end)):
            problems.append('episode %d index' % i)
        st = np.asarray(t.column('observation.state').combine_chunks().flatten().to_numpy(), np.float32).reshape(-1, 8)
        ac = np.asarray(t.column('action').combine_chunks().flatten().to_numpy(), np.float32).reshape(-1, 8)
        if not (np.array_equal(st, P['state'][start:end]) and np.array_equal(ac, P['actions'][start:end])):
            problems.append('episode %d state/action' % i)
        for c, _ in ALL:
            rel_strings, rel_index = tables[c]
            got = [strings[k] for k in t.column(COLUMN[c]).to_numpy().tolist()]
            want = [rel_strings[k] for k in rel_index[start:end].tolist()]
            if got != want:
                problems.append('episode %d condition %s text' % (i, c))
            frames[c] += len(got)
    base = {'tasks_prefix_identical': (D / 'meta/tasks.jsonl').read_bytes().startswith((BASE / 'meta/tasks.jsonl').read_bytes())}
    for name in COPIED_META:
        base['meta/' + name] = sha_file(D / 'meta' / name) == sha_file(BASE / 'meta' / name)
    info = json.loads((D / 'meta/info.json').read_text())
    base['info_features'] = list(info['features']) == list(json.loads((BASE / 'meta/info.json').read_text())['features']) + \
        [COLUMN[c] for c, _ in NEW]
    base['info_total_tasks'] = info['total_tasks'] == len(strings)
    modality = json.loads((D / 'meta/modality.json').read_text())
    base['modality_annotation'] = all(modality['annotation'].get('human.' + slug, {}).get('original_key') == COLUMN[c]
                                      for c, slug in ALL)
    views = {}
    for v in VIEWS:
        vd, bm = D / 'views' / v, BASE / 'views' / v / 'meta'
        rec = {'episodes': [m['episode_index'] for m in read_jsonl(vd / 'meta/episodes.jsonl')] == P['views'][v]}
        for name in COPIED_META + COPIED_VIEW_META:
            if (bm / name).exists():
                rec[name] = sha_file(vd / 'meta' / name) == sha_file(bm / name)
        for name in ('tasks.jsonl', 'modality.json'):
            rec[name + '_linked'] = os.path.samefile(vd / 'meta' / name, D / 'meta' / name)
        rec['data_linked'] = all(os.path.samefile(vd / data_rel(i), D / data_rel(i)) for i in P['views'][v])
        n_data = sum(1 for _ in (vd / 'data').rglob('*.parquet'))
        rec['data_only_view_episodes'] = n_data == len(P['views'][v])
        if (D / 'videos').exists():
            rec['videos_linked_to_root'] = all(os.path.samefile(vd / video_rel(i, k), D / video_rel(i, k))
                                               for i in P['views'][v] for k in CAMERAS)
            rec['videos_only_view_episodes'] = sum(1 for _ in (vd / 'videos').rglob('*.mp4')) == 2 * len(P['views'][v])
        views[v] = rec
    videos = None
    if (D / 'videos').exists():
        videos = {'root_linked_to_base': all(os.path.samefile(D / video_rel(e['index'], k), BASE / video_rel(e['index'], k))
                                             for e in P['episodes'] for k in CAMERAS),
                  'count': sum(1 for _ in (D / 'videos').rglob('*.mp4'))}
    for k, val in list(base.items()) + [('view %s %s' % (v, k), x) for v, r in views.items() for k, x in r.items()]:
        if val is not True:
            problems.append('check failed: %s' % k)
    if videos is not None and (not videos['root_linked_to_base'] or videos['count'] != 2 * len(P['episodes'])):
        problems.append('videos %s' % videos)
    rep = {'dataset': str(D), 'at': utc_now(), 'frames_checked': frames, 'meta_checks': base, 'views': views,
           'videos': videos, 'problems': problems[:100], 'n_problems': len(problems), 'ok': not problems,
           'seconds': round(time.monotonic() - t0, 1),
           'code': {pathlib.Path(__file__).name: sha_file(pathlib.Path(__file__).resolve())}}
    out = a.report or (a.work / ('verify-%s.json' % ('nas' if D.resolve() == NAS_DIR.resolve() else 'staging')))
    atomic_write(out, dumps(rep, 1))
    log('verified', dataset=str(D), ok=rep['ok'], n_problems=len(problems), frames=frames, seconds=rep['seconds'],
        report=str(out))
    if problems:
        raise SystemExit('verification failed: %s' % problems[:5])


# ------------------------------------------------------------------------------------------------------------ publish
def stage_publish(P, a):
    """NAS tree: staging meta/data/view-meta copied (new inodes), videos hard-linked to the v2 NAS files, views
    hard-linked inside as in v2; built under <name>.partial and renamed into place."""
    if NAS_DIR.exists():
        raise SystemExit('%s exists; refusing to overwrite' % NAS_DIR)
    conv = json.loads((a.out / 'conversion.json').read_text())
    partial = NAS_DIR.with_name(NAS_DIR.name + '.partial')
    if partial.exists():
        shutil.rmtree(partial)
    t0 = time.monotonic()
    root_files = [r for r in conv['files'] if not r.startswith('views/')] + ['conversion.json']
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda r: copy_new(a.out / r, partial / r), root_files))
    t_copy = time.monotonic() - t0
    links = [(BASE / video_rel(e['index'], k), partial / video_rel(e['index'], k)) for e in P['episodes'] for k in CAMERAS]
    for v in VIEWS:
        vd = partial / 'views' / v
        for name in ('tasks.jsonl', 'modality.json'):
            links.append((partial / 'meta' / name, vd / 'meta' / name))
        for name in [n for n in os.listdir(a.out / 'views' / v / 'meta') if n not in ('tasks.jsonl', 'modality.json')]:
            copy_new(a.out / 'views' / v / 'meta' / name, vd / 'meta' / name)
        for i in P['views'][v]:
            links.append((partial / data_rel(i), vd / data_rel(i)))
    view_video_links = [(partial / video_rel(i, k), partial / 'views' / v / video_rel(i, k))
                        for v in VIEWS for i in P['views'][v] for k in CAMERAS]
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda sd: link(*sd), links))
        list(pool.map(lambda sd: link(*sd), view_video_links))
    t_link = time.monotonic() - t0 - t_copy
    bad = []
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        for r, digest in zip(conv['files'], pool.map(lambda r: sha_file(partial / r), conv['files'])):
            if digest != conv['files'][r]['sha256']:
                bad.append(r)
    linked = all(os.path.samefile(s, d) for s, d in links + view_video_links)
    if bad or not linked:
        raise SystemExit('published copy differs: %s linked=%s' % (bad[:5], linked))
    os.rename(partial, NAS_DIR)
    rec = {'published': str(NAS_DIR), 'published_at': utc_now(), 'copied_files': len(root_files),
           'links': len(links) + len(view_video_links), 'copy_seconds': round(t_copy, 1), 'link_seconds': round(t_link, 1),
           'files_rehashed': len(conv['files'])}
    atomic_write(a.work / 'publish.json', dumps(rec, 1))
    log('published', **rec)


# ------------------------------------------------------------------------------------------------------------ archive
def stage_archive(P, a):
    """Uncompressed GNU tar of the NAS tree (top-level directory NAME, sorted, hard links kept), written to NAS and
    hashed by reading it back."""
    if not NAS_DIR.is_dir():
        raise SystemExit('publish first')
    if any(NAS_DIR.rglob('.*')):
        raise SystemExit('hidden paths in %s' % NAS_DIR)
    partial = NAS_TAR.with_name(NAS_TAR.name + '.partial')
    cmd = ['tar', '--sort=name', '--format=gnu', '--owner=0', '--group=0', '--numeric-owner', '--exclude=CONVERSION.md',
           '-cf', str(partial), '-C', str(NAS_DIR.parent), NAME]
    t0 = time.monotonic()
    subprocess.run(cmd, check=True)
    t_write = time.monotonic() - t0
    digest = sha_file(partial)
    size = partial.stat().st_size
    os.replace(partial, NAS_TAR)
    atomic_write(NAS_TAR.with_name(NAS_TAR.name + '.sha256'), '%s  %s\n' % (digest, NAS_TAR.name))
    members = subprocess.run(['tar', '-tvf', str(NAS_TAR)], check=True, capture_output=True, text=True).stdout.splitlines()
    rec = {'path': str(NAS_TAR), 'bytes': size, 'sha256': digest, 'members': len(members),
           'regular_files': sum(1 for m in members if m.startswith('-')),
           'hard_links': sum(1 for m in members if m.startswith('h')),
           'directories': sum(1 for m in members if m.startswith('d')),
           'write_seconds': round(t_write, 1), 'hash_seconds': round(time.monotonic() - t0 - t_write, 1),
           'command': ' '.join(cmd)}
    atomic_write(a.work / 'archive.json', dumps(rec, 1))
    log('archived', **rec)


def stage_verify_archive(P, a):
    """Extract the NAS tar into local /tmp and compare every regular file with its expected sha256 (new files: the
    staging receipts; videos: the base conversion.json); view entries must be hard links to the root entries."""
    rec = json.loads((a.work / 'archive.json').read_text())
    if sha_file(NAS_TAR) != rec['sha256']:
        raise SystemExit('tar sha256 changed since archive')
    dest = pathlib.Path('/tmp') / (NAME + '.verify')
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir()
    t0 = time.monotonic()
    subprocess.run(['tar', '-xf', str(NAS_TAR), '-C', str(dest)], check=True)
    t_extract = time.monotonic() - t0
    D = dest / NAME
    conv = json.loads((NAS_DIR / 'conversion.json').read_text())
    expected = {r: m['sha256'] for r, m in conv['files'].items()}
    expected.update({r: m['sha256'] for r, m in conv['videos'].items() if not r.startswith('views/')})
    for name in ('conversion.json', 'validation.json', 'groot_loader_check.json', 'eval_check.json'):
        if (NAS_DIR / name).exists():
            expected[name] = sha_file(NAS_DIR / name)
    bad = []
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        for r, digest in zip(expected, pool.map(lambda r: sha_file(D / r) if (D / r).is_file() else None, expected)):
            if digest != expected[r]:
                bad.append(r)
    present = set(staging_files(D))
    extra = sorted(present - set(expected) - {r for r in present if r.startswith('views/')})
    view_links = all(os.path.samefile(D / 'views' / v / video_rel(i, k), D / video_rel(i, k)) and
                     os.path.samefile(D / 'views' / v / data_rel(i), D / data_rel(i))
                     for v in VIEWS for i in P['views'][v] for k in CAMERAS)
    out = dict(rec, verified_at=utc_now(), extract_seconds=round(t_extract, 1), files_checked=len(expected),
               files_bad=bad[:20], n_bad=len(bad), unexpected_root_files=extra[:20], view_hard_links_ok=view_links,
               extracted_paths=len(present))
    atomic_write(a.work / 'verify-archive.json', dumps(out, 1))
    shutil.rmtree(dest)
    log('archive_verified', ok=not bad and not extra and view_links, n_bad=len(bad), files_checked=len(expected),
        extract_seconds=out['extract_seconds'])
    if bad or extra or not view_links:
        raise SystemExit('archive verification failed')


# --------------------------------------------------------------------------------------------------------------- main
STAGES = ('plan', 'data', 'meta', 'views', 'finalize', 'verify', 'publish', 'archive', 'verify-archive')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stages', nargs='+', choices=list(STAGES) + ['all'])
    p.add_argument('--out', type=pathlib.Path, default=DEFAULT_OUT)
    p.add_argument('--work', type=pathlib.Path, default=DEFAULT_WORK)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--dataset', type=pathlib.Path, help='verify: dataset directory (default: the staging tree)')
    p.add_argument('--report', type=pathlib.Path, help='verify: report path')
    a = p.parse_args()
    for d in (a.out, a.work):
        if not str(d.resolve()).startswith('/tmp/'):
            raise SystemExit('--out/--work must be below /tmp')
    if a.out.resolve().name != NAME:
        raise SystemExit('the staging directory must be named %s' % NAME)
    stages = ['plan', 'data', 'meta', 'views', 'finalize', 'verify'] if 'all' in a.stages else a.stages
    t0 = time.monotonic()
    P = build_plan()
    a.out.mkdir(parents=True, exist_ok=True)
    a.work.mkdir(parents=True, exist_ok=True)
    log('plan', episodes=len(P['episodes']), frames=P['frames'], strings=len(P['strings']), base_strings=P['n_base_strings'],
        unique=P['unique'], appended=P['appended'], reused=P['reused'], checks=P['checks'],
        seconds=round(time.monotonic() - t0, 1))
    atomic_write(a.work / 'plan.json', dumps({'at': utc_now(), 'checks': P['checks'], 'unique': P['unique'],
                                              'appended': P['appended'], 'reused': P['reused'],
                                              'strings': len(P['strings']), 'base_strings': P['n_base_strings']}, 1))
    for stage in stages:
        if stage == 'plan':
            continue
        if stage == 'verify':
            stage_verify(P, a, a.dataset)
        else:
            globals()['stage_' + stage.replace('-', '_')](P, a)
    log('done', stages=stages, seconds=round(time.monotonic() - t0, 1))


if __name__ == '__main__':
    sys.exit(main())
