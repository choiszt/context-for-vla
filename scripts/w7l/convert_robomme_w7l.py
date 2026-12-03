#!/usr/bin/env python3
"""groot-robomme-20261016-w7l-{dense,pad}: the GR00T RoboMME dataset v2 plus the E1 text columns (Context-for-VLA,
2026-10-16). A copy of scripts/groot/convert_robomme_v2.py with the v2 -> W7L substitutions (that file is not edited).

v2 (datasets/groot-robomme-20261003-v2) carries the 12 language columns annotation.human.cond_<slug> of conditions I, I+P,
I+M, I+PM, N, D0, D25, D50, D100, C, C+PM, I+PM-KV. The W7L variants add, row for row, the E1 texts of the text
release datasets/w7l-robomme-text-20261016 (which extends v1's source release w1-robomme-20260929):

  dense   annotation.human.cond_IPMx2 / _IPMx4        Dense x2 / x4 of the GR00T (Eagle) family: release eagle/ tables
  pad     annotation.human.cond_Nnone1k / _IPMnone1k  N / I+PM + 'none' block (P[task] = 1024 - N target tokens)
          annotation.human.cond_Nfact1k / _IPMfact1k  N / I+PM + fact block; the padded texts are the release's shared
                                                      tables (byte-identical to the pi0.5 training text)
Two datasets, so a Dense run does not load the ~440 MB of padded strings into every dataloader process. Nothing else
changes: frames, episode order, pairing, state/action, videos, statistics and the 12 v2 columns are v2's; v2's
meta/tasks.jsonl is a byte-identical prefix (new strings appended, so every v2 task_index keeps its string); every
parquet = v2's table + the new int64 columns appended; videos are hard links to the v1 NAS files (as in v2); views
hard-link the root files.

Stages: plan | data | meta | views | finalize | verify | publish | archive | verify-archive; `all` = plan..verify
(staging below /tmp). Runs in /tmp/groot-conv-venv (python3.11 + numpy, pyarrow). Writes only below /tmp and, in
publish/archive, datasets/<name>{,.partial,.tar,.tar.partial,.tar.sha256}.
  convert_robomme_w7l.py --variant dense all ; ... publish ; ... archive ; ... verify-archive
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
V1 = ROOT / 'datasets/groot-robomme-20261003'
V2 = ROOT / 'datasets/groot-robomme-20261003-v2'
W1 = ROOT / 'datasets/w1-robomme-20260929'
W7L = ROOT / 'datasets/w7l-robomme-text-20261016'
VERSION = 'groot-robomme-w7l-v1'
OLD = (('I', 'cond_I'), ('I+P', 'cond_IP'), ('I+M', 'cond_IM'), ('I+PM', 'cond_IPM'), ('N', 'cond_N'),
       ('D0', 'cond_D0'), ('D25', 'cond_D25'), ('D50', 'cond_D50'), ('D100', 'cond_D100'), ('C', 'cond_C'),
       ('C+PM', 'cond_CPM'), ('I+PM-KV', 'cond_IPMKV'))
VARIANT_NEW = {'dense': (('I+PM-x2', 'cond_IPMx2'), ('I+PM-x4', 'cond_IPMx4')),
               'pad': (('N-none1k', 'cond_Nnone1k'), ('I+PM-none1k', 'cond_IPMnone1k'), ('N-fact1k', 'cond_Nfact1k'),
                       ('I+PM-fact1k', 'cond_IPMfact1k'))}
BASE_OF = {'I+PM-x2': 'I+PM', 'I+PM-x4': 'I+PM', 'N-none1k': 'N', 'I+PM-none1k': 'I+PM', 'N-fact1k': 'N',
           'I+PM-fact1k': 'I+PM'}
CAMERAS = ('observation.images.front', 'observation.images.wrist')
VIEWS = ('train-d100', 'train-d050', 'train-d025', 'train-d010', 'validation')
CHUNKS_SIZE = 1000
DATA_PATH = 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet'
VIDEO_PATH = 'videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4'
COPIED_META = ('episodes.jsonl', 'stats.json')
COPIED_VIEW_META = ('relative_stats.json',)
NEW = ()
COLUMN = {}
NAME = NAS_DIR = NAS_TAR = None


def configure(variant):
    global NEW, NAME, NAS_DIR, NAS_TAR
    NEW = VARIANT_NEW[variant]
    NAME = 'groot-robomme-20261016-w7l-%s' % variant
    NAS_DIR = ROOT / 'datasets' / NAME
    NAS_TAR = ROOT / 'datasets' / (NAME + '.tar')
    COLUMN.clear()
    COLUMN.update({c: 'annotation.human.' + slug for c, slug in OLD + NEW})


def text_dir(c):
    return W7L / 'eagle' if c in ('I+PM-x2', 'I+PM-x4') else W7L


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
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.%s.tmp%d' % (path.name, os.getpid()))
    with open(tmp, 'wb') as f:
        f.write(data if isinstance(data, bytes) else data.encode())
    os.replace(tmp, path)


def copy_new(src, dst):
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
    return json.loads((release / ('prompts-%s.json' % c)).read_text()), np.load(release / ('prompts-%s.npy' % c))


def build_plan():
    v2conv = json.loads((V2 / 'conversion.json').read_text())
    v1conv = json.loads((V1 / 'conversion.json').read_text())
    src = v1conv['source']
    m = json.loads((W7L / 'manifest.json').read_text())
    checks = {}
    w1_manifest_sha = sha_file(W1 / 'manifest.json')
    checks['v1_source_release_manifest'] = src['release_manifest_sha256'] == w1_manifest_sha
    checks['w7l_extends_v1_source_release'] = (m.get('extends', {}).get('release') == 'w1-robomme-20260929'
                                               and m['extends'].get('manifest_sha256') == w1_manifest_sha)
    checks['w7l_episodes_json_is_v1_source'] = sha_file(W7L / 'episodes.json') == src['release_episodes_sha256']
    checks['w7l_state_is_v1_source'] = sha_file(W7L / 'state.npy') == src['state_sha256']
    checks['w7l_actions_is_v1_source'] = sha_file(W7L / 'actions.npy') == src['actions_sha256']
    for c in ('I', 'I+P', 'I+M', 'I+PM', 'N'):  # the base tables of the W7L release are v1's source tables
        checks['w7l_prompts_%s_is_v1_source' % c] = (sha_file(W7L / ('prompts-%s.json' % c)) == src['prompts_sha256'][c]['json']
                                                    and sha_file(W7L / ('prompts-%s.npy' % c)) == src['prompts_sha256'][c]['npy'])
    checks['w7l_declares_new'] = all(c in m.get('conditions_new', []) for c, _ in NEW)
    checks['v2_tasks_jsonl_sha256'] = sha_file(V2 / 'meta/tasks.jsonl') == v2conv['files']['meta/tasks.jsonl']['sha256']
    checks['v2_conditions'] = v2conv['conditions'] == {c: 'annotation.human.' + s for c, s in OLD}
    bad = [k for k, v in checks.items() if not v]
    if bad:
        raise SystemExit('provenance checks failed: %s' % bad)
    episodes = sorted(json.loads((W7L / 'episodes.json').read_text()), key=lambda e: e['start'])
    v2eps = read_jsonl(V2 / 'meta/episodes.jsonl')
    previous_end = 0
    for i, (e, mm) in enumerate(zip(episodes, v2eps)):
        if mm['episode_index'] != i or mm['episode_id'] != e['episode_id'] or mm['length'] != e['frames'] \
                or e['start'] != previous_end or e['end'] - e['start'] != e['frames']:
            raise SystemExit('episode %d: v2 episodes.jsonl / release rows disagree (%s)' % (i, e['episode_id']))
        e['index'] = i
        previous_end = e['end']
    frames = previous_end
    if len(v2eps) != len(episodes) or frames != m['frames'] or frames != v2conv['counts']['frames']:
        raise SystemExit('episode/frame counts differ')
    v2_tasks = read_jsonl(V2 / 'meta/tasks.jsonl')
    if [t['task_index'] for t in v2_tasks] != list(range(len(v2_tasks))):
        raise SystemExit('v2 tasks.jsonl task_index is not 0..n-1')
    strings = [t['task'] for t in v2_tasks]
    position = {}
    for k, s in enumerate(strings):
        position.setdefault(s, k)
    n_v2 = len(strings)
    per_frame, unique, reused, appended, tables = {}, {}, {}, {}, {}
    for c, _ in (('I+PM', 'cond_IPM'), ('N', 'cond_N')) + NEW:
        rel_strings, rel_index = tables[c] = load_table(W7L if c in ('I+PM', 'N') else text_dir(c), c)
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
                if c in ('I+PM', 'N'):
                    raise SystemExit('base condition %s string missing from v2 tasks.jsonl: %r' % (c, s[:120]))
                position[s] = len(strings)
                strings.append(s)
                n_new += 1
            local_to_global[rid] = position[s]
        per_frame[c] = local_to_global[rel_index]
        if (per_frame[c] < 0).any():
            raise SystemExit('unmapped prompt index in %s' % c)
        unique[c], reused[c], appended[c] = int(len(ids)), n_reused, n_new
    views = {v: [mm['episode_index'] for mm in read_jsonl(V2 / 'views' / v / 'meta/episodes.jsonl')] for v in VIEWS}
    return {'v2conv': v2conv, 'w7l_manifest': m, 'checks': checks, 'episodes': episodes, 'frames': frames,
            'strings': strings, 'n_v2_strings': n_v2, 'per_frame': per_frame, 'unique': unique, 'reused': reused,
            'appended': appended, 'views': views, 'tables': tables}


# --------------------------------------------------------------------------------------------------------------- data
def convert_episode(P, out, i):
    import pyarrow as pa
    import pyarrow.parquet as pq
    e = P['episodes'][i]
    start, end, n = e['start'], e['end'], e['frames']
    table = pq.read_table(V2 / data_rel(i))
    want_cols = ['observation.state', 'action', 'timestamp', 'frame_index', 'episode_index', 'index', 'task_index'] + \
        ['annotation.human.' + s for _, s in OLD]
    if table.column_names != want_cols or table.num_rows != n:
        raise ValueError('episode %d: v2 parquet columns %s rows %d' % (i, table.column_names, table.num_rows))
    if not np.array_equal(table.column('index').to_numpy(), np.arange(start, end)):
        raise ValueError('episode %d: v2 index' % i)
    for c in ('I+PM', 'N'):  # the base columns are the global indices of the W7L base strings of these rows
        if not np.array_equal(table.column(COLUMN[c]).to_numpy(), P['per_frame'][c][start:end]):
            raise ValueError('episode %d: v2 column %s differs from the W7L base table' % (i, COLUMN[c]))
    for c, _ in NEW:
        table = table.append_column(pa.field(COLUMN[c], pa.int64()), pa.array(P['per_frame'][c][start:end], type=pa.int64()))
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
def new_info(v2_info, total_tasks):
    info = json.loads(json.dumps(v2_info))
    if info.get('data_path') != DATA_PATH or info.get('video_path') != VIDEO_PATH:
        raise SystemExit('v2 info.json paths changed')
    if any(COLUMN[c] in info['features'] for c, _ in NEW):
        raise SystemExit('v2 info.json already has a new column')
    info['features'].update(new_features())
    info['total_tasks'] = total_tasks
    return info


def new_splits(v2_splits):
    out = dict(v2_splits)
    out['version'] = VERSION
    out['text_release_w7l'] = W7L.name
    out['derived_from'] = V2.name
    return out


def stage_meta(P, a):
    meta = a.out / 'meta'
    v2_tasks = (V2 / 'meta/tasks.jsonl').read_bytes()
    extra = jsonl_lines({'task_index': k, 'task': P['strings'][k]} for k in range(P['n_v2_strings'], len(P['strings'])))
    tasks = v2_tasks + extra.encode()
    if not tasks.startswith(v2_tasks):
        raise SystemExit('tasks.jsonl assembly')
    atomic_write(meta / 'tasks.jsonl', tasks)
    for name in COPIED_META:
        copy_new(V2 / 'meta' / name, meta / name)
    atomic_write(meta / 'info.json', dumps(new_info(json.loads((V2 / 'meta/info.json').read_text()), len(P['strings'])), 4))
    modality = json.loads((V2 / 'meta/modality.json').read_text())
    for c, slug in NEW:
        sub = 'human.' + slug
        if sub in modality['annotation']:
            raise SystemExit('v2 modality.json already lists %s' % sub)
        modality['annotation'][sub] = {'original_key': COLUMN[c]}
    atomic_write(meta / 'modality.json', dumps(modality, 4))
    atomic_write(meta / 'splits.json', dumps(new_splits(json.loads((V2 / 'meta/splits.json').read_text()))))
    log('meta_written', strings=len(P['strings']), v2_strings=P['n_v2_strings'], appended=P['appended'],
        reused=P['reused'], unique=P['unique'], tasks_jsonl_bytes=len(tasks))


def stage_views(P, a):
    for v in VIEWS:
        vdir = a.out / 'views' / v
        if vdir.exists():
            shutil.rmtree(vdir)
        meta, v2meta = vdir / 'meta', V2 / 'views' / v / 'meta'
        for name in ('tasks.jsonl', 'modality.json'):
            link(a.out / 'meta' / name, meta / name)
        for name in COPIED_META + COPIED_VIEW_META:
            if (v2meta / name).exists():
                copy_new(v2meta / name, meta / name)
        if v.startswith('train-') and not (meta / 'relative_stats.json').exists():
            raise SystemExit('%s: v2 view has no relative_stats.json' % v)
        atomic_write(meta / 'info.json', dumps(new_info(json.loads((v2meta / 'info.json').read_text()), len(P['strings'])), 4))
        atomic_write(meta / 'splits.json', dumps(new_splits(json.loads((v2meta / 'splits.json').read_text()))))
        for i in P['views'][v]:
            link(a.out / data_rel(i), vdir / data_rel(i))
        log('view_written', view=v, episodes=len(P['views'][v]))


# ----------------------------------------------------------------------------------------------------------- finalize
def staging_files(out):
    return sorted(str(p.relative_to(out)) for p in out.rglob('*') if p.is_file())


def stage_finalize(P, a):
    for p in [p for p in a.out.rglob('.*') if p.is_file() and ('.partial' in p.name or '.tmp' in p.name)]:
        p.unlink()
    if any(a.out.rglob('.*')):
        raise SystemExit('unexpected hidden paths in the staging tree')
    files = {}
    for rel in staging_files(a.out):
        if rel == 'conversion.json':
            continue
        files[rel] = {'bytes': (a.out / rel).stat().st_size, 'sha256': sha_file(a.out / rel)}
    v2videos = P['v2conv']['videos']
    videos = {r: dict(v) for r, v in v2videos.items()}  # root and view video entries: v2's (hard links to v1 files)
    here = pathlib.Path(__file__).resolve()
    m = P['w7l_manifest']
    conversion = {
        'name': NAME, 'version': VERSION, 'created': utc_now(), 'host': platform.node(),
        'derived_from': {'dataset': str(V2), 'conversion_json_sha256': sha_file(V2 / 'conversion.json'),
                         'tasks_jsonl_sha256': sha_file(V2 / 'meta/tasks.jsonl'), 'version': P['v2conv']['version']},
        'text_release': {'path': str(W7L), 'release': m['release'], 'manifest_sha256': sha_file(W7L / 'manifest.json'),
                         'extends': m['extends'], 'w7l_text_version': m.get('w7l_text_version'),
                         'prompts_sha256': {c: {'json': sha_file(text_dir(c) / ('prompts-%s.json' % c)),
                                                'npy': sha_file(text_dir(c) / ('prompts-%s.npy' % c)),
                                                'dir': str(text_dir(c))} for c, _ in NEW}},
        'provenance_checks': P['checks'], 'code': {here.name: sha_file(here)},
        'tools': {'python': platform.python_version(), 'numpy': np.__version__, 'pyarrow': __import__('pyarrow').__version__},
        'conditions': {c: COLUMN[c] for c, _ in OLD + NEW}, 'new_conditions': {c: COLUMN[c] for c, _ in NEW},
        'default_language': 'task_index (modality.json human.task_description) = condition I = release instruction',
        'tasks_jsonl': {'strings': len(P['strings']), 'v2_strings': P['n_v2_strings'],
                        'v2_prefix': 'lines 0..%d byte-identical to v2 meta/tasks.jsonl' % (P['n_v2_strings'] - 1),
                        'unique_per_condition': P['unique'], 'appended_per_condition': P['appended'],
                        'reused_per_condition': P['reused']},
        'unchanged_from_v2': ['frames, episodes, order, pairing, observation.state, action, timestamp, frame_index, '
                              'episode_index, index, task_index and the 12 cond_* columns of v2',
                              'meta/episodes.jsonl, meta/stats.json and every view\'s episodes.jsonl, stats.json, '
                              'relative_stats.json (byte copies)', 'videos (hard links to the v1 NAS files)'],
        'counts': P['v2conv']['counts'], 'views': {v: len(P['views'][v]) for v in VIEWS},
        'w7l_token_audit_paligemma': {c: m['token_audit'][c] for c, _ in NEW},
        'w7l_stats_eagle': {c: (m.get('w7l') or {}).get('stats_eagle', {}).get(c) for c, _ in NEW},
        'files': files, 'videos': videos}
    atomic_write(a.out / 'conversion.json', dumps(conversion, 1))
    log('finalized', files=len(files), videos=len(videos))


# ------------------------------------------------------------------------------------------------------------- verify
def stage_verify(P, a, dataset=None):
    import pyarrow.parquet as pq
    D = pathlib.Path(dataset or a.out)
    t0 = time.monotonic()
    problems = []
    strings = [t['task'] for t in read_jsonl(D / 'meta/tasks.jsonl')]
    expected_cols = ['observation.state', 'action', 'timestamp', 'frame_index', 'episode_index', 'index', 'task_index'] + \
        ['annotation.human.' + s for _, s in OLD] + [COLUMN[c] for c, _ in NEW]
    frames = dict.fromkeys([c for c, _ in NEW] + ['I+PM', 'N'], 0)
    for e in P['episodes']:
        i, start, end = e['index'], e['start'], e['end']
        t = pq.read_table(D / data_rel(i))
        if t.column_names != expected_cols:
            problems.append('episode %d columns %s' % (i, t.column_names))
            continue
        old = pq.read_table(V2 / data_rel(i))
        for col in old.column_names:  # every v2 column unchanged
            if not t.column(col).equals(old.column(col)):
                problems.append('episode %d v2 column %s changed' % (i, col))
        for c in [c for c, _ in NEW] + ['I+PM', 'N']:
            rel_strings, rel_index = P['tables'][c]
            got = [strings[k] for k in t.column(COLUMN[c]).to_numpy().tolist()]
            want = [rel_strings[k] for k in rel_index[start:end].tolist()]
            if got != want:
                problems.append('episode %d condition %s text' % (i, c))
            frames[c] += len(got)
    meta = {'tasks_prefix_identical': (D / 'meta/tasks.jsonl').read_bytes().startswith((V2 / 'meta/tasks.jsonl').read_bytes())}
    for name in COPIED_META:
        meta['meta/' + name] = sha_file(D / 'meta' / name) == sha_file(V2 / 'meta' / name)
    info = json.loads((D / 'meta/info.json').read_text())
    meta['info_features'] = list(info['features']) == list(json.loads((V2 / 'meta/info.json').read_text())['features']) + \
        [COLUMN[c] for c, _ in NEW]
    meta['info_total_tasks'] = info['total_tasks'] == len(strings)
    modality = json.loads((D / 'meta/modality.json').read_text())
    meta['modality_annotation'] = all(modality['annotation'].get('human.' + slug, {}).get('original_key') == COLUMN[c]
                                      for c, slug in OLD + NEW)
    views = {}
    for v in VIEWS:
        vd, v2m = D / 'views' / v, V2 / 'views' / v / 'meta'
        rec = {'episodes': [mm['episode_index'] for mm in read_jsonl(vd / 'meta/episodes.jsonl')] == P['views'][v]}
        for name in COPIED_META + COPIED_VIEW_META:
            if (v2m / name).exists():
                rec[name] = sha_file(vd / 'meta' / name) == sha_file(v2m / name)
        for name in ('tasks.jsonl', 'modality.json'):
            rec[name + '_linked'] = os.path.samefile(vd / 'meta' / name, D / 'meta' / name)
        rec['data_linked'] = all(os.path.samefile(vd / data_rel(i), D / data_rel(i)) for i in P['views'][v])
        if (D / 'videos').exists():
            rec['videos_linked_to_root'] = all(os.path.samefile(vd / video_rel(i, k), D / video_rel(i, k))
                                               for i in P['views'][v] for k in CAMERAS)
        views[v] = rec
    videos = None
    if (D / 'videos').exists():
        videos = {'root_linked_to_v1': all(os.path.samefile(D / video_rel(e['index'], k), V1 / video_rel(e['index'], k))
                                           for e in P['episodes'] for k in CAMERAS),
                  'count': sum(1 for _ in (D / 'videos').rglob('*.mp4'))}
    for k, val in list(meta.items()) + [('view %s %s' % (v, k), x) for v, r in views.items() for k, x in r.items()]:
        if val is not True:
            problems.append('check failed: %s' % k)
    if videos is not None and (not videos['root_linked_to_v1'] or videos['count'] != 2 * len(P['episodes'])):
        problems.append('videos %s' % videos)
    rep = {'dataset': str(D), 'at': utc_now(), 'frames_checked': frames, 'meta_checks': meta, 'views': views,
           'videos': videos, 'problems': problems[:100], 'n_problems': len(problems), 'ok': not problems,
           'seconds': round(time.monotonic() - t0, 1), 'code': {pathlib.Path(__file__).name: sha_file(pathlib.Path(__file__).resolve())}}
    out = a.report or (a.work / ('verify-%s.json' % ('nas' if D.resolve() == NAS_DIR.resolve() else 'staging')))
    atomic_write(out, dumps(rep, 1))
    log('verified', dataset=str(D), ok=rep['ok'], n_problems=len(problems), frames=frames, seconds=rep['seconds'],
        report=str(out))
    if problems:
        raise SystemExit('verification failed: %s' % problems[:5])


# ------------------------------------------------------------------------------------------------------------ publish
def stage_publish(P, a):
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
    links = [(V1 / video_rel(e['index'], k), partial / video_rel(e['index'], k)) for e in P['episodes'] for k in CAMERAS]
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


def stage_archive(P, a):
    if not NAS_DIR.is_dir():
        raise SystemExit('publish first')
    if any(NAS_DIR.rglob('.*')):
        raise SystemExit('hidden paths in %s' % NAS_DIR)
    partial = NAS_TAR.with_name(NAS_TAR.name + '.partial')
    cmd = ['tar', '--sort=name', '--format=gnu', '--owner=0', '--group=0', '--numeric-owner', '-cf', str(partial),
           '-C', str(NAS_DIR.parent), NAME]
    t0 = time.monotonic()
    subprocess.run(cmd, check=True)
    t_write = time.monotonic() - t0
    digest = sha_file(partial)
    size = partial.stat().st_size
    os.replace(partial, NAS_TAR)
    atomic_write(NAS_TAR.with_name(NAS_TAR.name + '.sha256'), '%s  %s\n' % (digest, NAS_TAR.name))
    members = subprocess.run(['tar', '-tvf', str(NAS_TAR)], check=True, capture_output=True, text=True).stdout.splitlines()
    rec = {'path': str(NAS_TAR), 'bytes': size, 'sha256': digest, 'members': len(members),
           'regular_files': sum(1 for x in members if x.startswith('-')), 'hard_links': sum(1 for x in members if x.startswith('h')),
           'directories': sum(1 for x in members if x.startswith('d')), 'write_seconds': round(t_write, 1),
           'command': ' '.join(cmd)}
    atomic_write(a.work / 'archive.json', dumps(rec, 1))
    log('archived', **rec)


def stage_verify_archive(P, a):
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
    expected = {r: mm['sha256'] for r, mm in conv['files'].items()}
    expected.update({r: mm['sha256'] for r, mm in conv['videos'].items() if not r.startswith('views/')})
    expected['conversion.json'] = sha_file(NAS_DIR / 'conversion.json')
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
               files_bad=bad[:20], n_bad=len(bad), unexpected_root_files=extra[:20], view_hard_links_ok=view_links)
    atomic_write(a.work / 'verify-archive.json', dumps(out, 1))
    shutil.rmtree(dest)
    log('archive_verified', ok=not bad and not extra and view_links, n_bad=len(bad), files_checked=len(expected))
    if bad or extra or not view_links:
        raise SystemExit('archive verification failed')


STAGES = ('plan', 'data', 'meta', 'views', 'finalize', 'verify', 'publish', 'archive', 'verify-archive')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stages', nargs='+', choices=list(STAGES) + ['all'])
    p.add_argument('--variant', choices=sorted(VARIANT_NEW), required=True)
    p.add_argument('--out', type=pathlib.Path)
    p.add_argument('--work', type=pathlib.Path)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--dataset', type=pathlib.Path)
    p.add_argument('--report', type=pathlib.Path)
    a = p.parse_args()
    configure(a.variant)
    a.out = a.out or pathlib.Path('/tmp') / NAME
    a.work = a.work or pathlib.Path('/tmp') / (NAME + '.work')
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
    log('plan', variant=a.variant, episodes=len(P['episodes']), frames=P['frames'], strings=len(P['strings']),
        v2_strings=P['n_v2_strings'], unique=P['unique'], appended=P['appended'], reused=P['reused'], checks=P['checks'],
        seconds=round(time.monotonic() - t0, 1))
    atomic_write(a.work / 'plan.json', dumps({'at': utc_now(), 'variant': a.variant, 'checks': P['checks'],
                                              'unique': P['unique'], 'appended': P['appended'], 'reused': P['reused'],
                                              'strings': len(P['strings']), 'v2_strings': P['n_v2_strings']}, 1))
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
