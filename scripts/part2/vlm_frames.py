#!/usr/bin/env python3
"""Part 2 VLM frames: camera mosaics and per-frame perception labels computed from the simulator. No language model writes any label.

Sources (nothing is re-simulated here):
  RoboMME  images: the W1 release HDF5 (episodes/<task>/epNNN.h5: front_jpeg, wrist_jpeg, the policy's 256 x 256
           execution frames); labels: the w8 replay record of the same demo (epNNN.w8.json.gz,
           scripts/w8/w8_state.py frame_record) that the w8 state release used (its w8-episodes.json replay_source
           and record_host; a record is chosen only if it
           reproduces the W1 progress / memory / C on every frame), so the labels belong to the replay that reproduces the release frame
           by frame and every frame set uses the same records as the w8 texts.
  LIBERO   images: the ladder corpus HDF5; labels: the w8 LIBERO replay records (scripts/w8/libero/w8_libero_state.py),
           pixel-identical to the corpus images by construction (episodes with any mismatching frame are not used).
Mosaic (FLORA's layout, the main camera on top): RoboMME front over wrist, LIBERO agentview over wrist, each panel the
policy's 256 x 256 image -> one 256 x 512 RGB image per time step (131,072 px; JPEG q95, the release's own quality).
Frames: every --every-th execution frame (default 5 = the chunk starts of the π0.5 RoboMME protocol), frame 0 included.

Per frame one JSON line (frames.jsonl); fields under 'sim' are simulator state for analysis and scoring only and never
enter a VLM target (vlm_schema.target_entries builds the targets from the observable fields):
  id, env, task, category, episode_id, frame, role, instruction, image (relative path), layout
  objects  [{key, kind, colour, label, px: [front, wrist] segmentation pixels, vis: [front >= 20, wrist >= 20],
             rc: [row, col] front-image projection of the object's reference point (null unless visible in the front
             image), grasped (simulator contact; observable through the wrist view and the gripper),
             sim: {rc_any, on_image, xyz_cm}}]
  state    {buttons: {key: pressed}, highlighted: [cube keys whose highlight disk is visible], holding: [keys]}
  sim      {tcp_cm, fingers, subgoal, tk, progress, memory, button_joint}
LIBERO objects also carry 'in' and 'state' (the RoboCasa365 fields), from the oracle
annotation every LIBERO text renders from (posttrain_context.produce) and the task's goal list (ladder_text.TASKS):
  in       the label of the reference entity of a binary goal (on / in, this entity, reference) that holds this frame,
           only when the reference is visible too (a region of the table always is); else null
  state    for the entity of a unary goal: the annotation's own value, 'open' / 'closed' / 'partly open' (open, close)
           or 'on' / 'off' (turnon); else null
and each LIBERO row a task-level 'fields' {in: the task has a binary goal, state: {label: 'open' | 'on'}}: what the
prompt asks for (vlm_schema), the same for every frame of the task.
Visibility, as in w8_state: segmentation >= 20 px in that camera's 256 x 256 image.

Usage (the policy runtime python: h5py, PIL):
  vlm_frames.py robomme --split validation --out DIR [--tasks T1,T2] [--every 5] [--workers 8]
  vlm_frames.py libero --split validation --out DIR [--suites libero_goal,...] [--max-per-task N]
  vlm_frames.py libero-relabel --out DIR [--verify-per-task 1]   (adds in / state / fields to an existing LIBERO
      build from the scene and goal predicates its rows keep under 'sim'; images untouched; old rows kept as
      frames-<split>.v1.jsonl; then recomputes sampled episodes from the w8 records and compares)
  vlm_frames.py vocab --out DIR       (after the train split: the fixed per-task vocabulary, vocab.json)
  vlm_frames.py stats --out DIR
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import concurrent.futures as cf
import datetime
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
HERE = Path(__file__).resolve().parent
MME_RELEASE = ROOT / 'datasets/w1-robomme-20260929'
MME_W8_EPISODES = ROOT / 'datasets/w8-robomme-state-20261018/w8-episodes.json'   # the record each w8 text used
LIB_RELEASE = ROOT / 'datasets/w8-libero-state-20261017'       # episodes.json: roles; manifest w8_replay: record dirs
LIB_CORPUS = ROOT / 'datasets/libero_context_regenerated/20260920-v1/episodes'   # image[t, view] (policy orientation)
LIB_REPLAYS = [ROOT / 'logs/w8-20261017/libero/replay-devhost', ROOT / 'logs/w8-20261017/libero/replay-cpu']
VERSION = 'p2-vlm-frames-v1'
VIS_MIN_PX = 20
PANEL = 256
JPEG_Q = 95
BUTTON_PRESSED_M = -0.005          # RoboMME is_button_pressed: depth = -qpos > 0.005 m
MME_CATEGORY = {'BinFill': 'counting', 'StopCube': 'counting', 'PickXtimes': 'counting', 'SwingXtimes': 'counting',
                'ButtonUnmask': 'permanence', 'ButtonUnmaskSwap': 'permanence', 'VideoUnmask': 'permanence',
                'VideoUnmaskSwap': 'permanence', 'PickHighlight': 'reference', 'VideoRepick': 'reference',
                'VideoPlaceButton': 'reference', 'VideoPlaceOrder': 'reference', 'MoveCube': 'imitation',
                'InsertPeg': 'imitation', 'PatternLock': 'imitation', 'RouteStick': 'imitation'}
KIND_LABEL = {'container': 'container', 'button': 'button', 'target': 'target', 'peg': 'peg', 'box': 'box with a hole',
              'bin': 'board with a hole', 'stick': 'stick'}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def label_of(kind, colour):
    if kind == 'cube':
        return ('%s cube' % colour) if colour else 'cube'
    return KIND_LABEL.get(kind, kind or 'object')


def mosaic_jpeg(top, bottom):
    """Two 256 x 256 RGB images (JPEG bytes or arrays) -> one 256 x 512 JPEG (top over bottom)."""
    from PIL import Image

    def img(x):
        if getattr(x, 'ndim', None) == 1:     # an HDF5 variable-length uint8 array holding the JPEG bytes
            x = x.tobytes()
        im = Image.open(io.BytesIO(bytes(x))) if isinstance(x, (bytes, bytearray, memoryview)) else Image.fromarray(x)
        im = im.convert('RGB')
        if im.size != (PANEL, PANEL):
            raise ValueError('panel %s, expected %dx%d' % (im.size, PANEL, PANEL))
        return im
    canvas = Image.new('RGB', (PANEL, 2 * PANEL))
    canvas.paste(img(top), (0, 0))
    canvas.paste(img(bottom), (0, PANEL))
    buf = io.BytesIO()
    canvas.save(buf, format='JPEG', quality=JPEG_Q)
    return buf.getvalue()


LAYOUT_MME = {'size': [PANEL, 2 * PANEL], 'panels': [{'camera': 'front', 'box': [0, 0, PANEL, PANEL]},
                                                      {'camera': 'wrist', 'box': [0, PANEL, PANEL, 2 * PANEL]}]}


# ---------------------------------------------------------------------------------------------------- RoboMME
def mme_frame_labels(scene, rec):
    objs = []
    for o in scene['objects']:
        v = rec['objs'].get(o['key'])
        if v is None:
            continue
        front_px, wrist_px, row, col, on_image, x, y, z, grasped = v
        posed = row is not None and col is not None   # no finite simulator pose (once: InsertPeg ep034): never rendered
        vis = [int(front_px >= VIS_MIN_PX and posed), int(wrist_px >= VIS_MIN_PX and posed)]
        objs.append({'key': o['key'], 'kind': o['kind'], 'colour': o['colour'], 'label': label_of(o['kind'], o['colour']),
                     'px': [int(front_px), int(wrist_px)], 'vis': vis,
                     'rc': [int(row), int(col)] if vis[0] and on_image else None, 'grasped': int(bool(grasped)),
                     'sim': {'rc_any': [int(row), int(col)] if posed else None, 'on_image': int(bool(on_image)),
                             'xyz_cm': [x, y, z]}})
    st = rec.get('st') or {}
    kinds = {o['key']: o['kind'] for o in scene['objects']}
    buttons = {k: bool(float(v) < BUTTON_PRESSED_M) for k, v in st.items() if kinds.get(k) == 'button'}
    highlighted = sorted(k for k, v in st.items() if kinds.get(k) == 'cube' and isinstance(v, list) and v[0]
                         and (v[1] >= VIS_MIN_PX or v[2] >= VIS_MIN_PX))
    holding = sorted(o['key'] for o in objs if o['grasped'])
    state = {'buttons': buttons, 'highlighted': highlighted, 'holding': holding}
    sim = {'tcp_cm': rec.get('tcp'), 'fingers': rec.get('fing'), 'subgoal': rec.get('sub'), 'tk': rec.get('tk'),
           'progress': rec.get('progress'), 'memory': rec.get('memory'),
           'button_joint': {k: v for k, v in st.items() if kinds.get(k) == 'button'},
           'highlight_raw': {k: v for k, v in st.items() if kinds.get(k) == 'cube'}}
    return objs, state, sim


def guarded(fn):
    """One episode's failure is reported in the meta file instead of ending the whole build."""
    def run(job):
        try:
            return fn(job)
        except Exception as e:  # noqa: BLE001
            import traceback
            e_id = job['episode'].get('episode_id') or 'ep%06d' % job['episode'].get('episode_index', -1)
            return {'episode_id': e_id, 'ok': False, 'why': repr(e)[:300], 'where': traceback.format_exc()[-800:]}
    run.__name__ = fn.__name__
    return run


def mme_episode(job):
    """One release episode -> its sampled frames (labels + mosaic JPEGs written under out/images/)."""
    import h5py
    sys.path.insert(0, str(ROOT / 'scripts/w8'))
    import build_w8_release as bwr
    e, out, every, w8 = job['episode'], Path(job['out']), job['every'], job['w8']
    rec, info = bwr.load_replay([w8['replay_source']], e, ())
    if rec is None or not info.get('w1_full_match') or rec['_host'] != w8['record_host']:
        return {'episode_id': e['episode_id'], 'ok': False, 'why': 'the w8 release record is not reproduced', 'info': info}
    with h5py.File(MME_RELEASE / e['h5'], 'r') as h:
        front, wrist = h['front_jpeg'], h['wrist_jpeg']
        rel_p = [x.decode() if isinstance(x, bytes) else str(x) for x in h['context_progress'][()]]
        rel_m = [x.decode() if isinstance(x, bytes) else str(x) for x in h['context_memory'][()]]
        n = len(front)
        if n != len(rec['records']):
            return {'episode_id': e['episode_id'], 'ok': False, 'why': 'frame count %d vs %d' % (n, len(rec['records']))}
        rows = []
        idir = out / 'images' / e['episode_id']
        idir.mkdir(parents=True, exist_ok=True)
        for k in range(0, n, every):
            r = rec['records'][k]
            if r['progress'] != rel_p[k] or r['memory'] != rel_m[k]:
                return {'episode_id': e['episode_id'], 'ok': False, 'why': 'frame %d text differs from the release' % k}
            objs, state, sim = mme_frame_labels(rec['scene'], r)
            data = mosaic_jpeg(front[k], wrist[k])
            rel = 'images/%s/f%04d.jpg' % (e['episode_id'], k)
            (out / rel).write_bytes(data)
            rows.append({'id': 'MME/%s/f%04d' % (e['episode_id'], k), 'env': 'MME', 'task': e['task'],
                         'category': MME_CATEGORY[e['task']], 'episode_id': e['episode_id'], 'frame': k,
                         'frames': n, 'role': e['role'], 'instruction': e['instruction'], 'image': rel,
                         'image_sha256': hashlib.sha256(data).hexdigest()[:16], 'layout': LAYOUT_MME,
                         'objects': objs, 'state': state, 'sim': sim})
    return {'episode_id': e['episode_id'], 'ok': True, 'rows': rows, 'host': info.get('host'), 'source': info.get('source')}


def cmd_robomme(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((MME_RELEASE / 'episodes.json').read_text())
    want = set(a.tasks.split(',')) if a.tasks else None
    sel = [r for r in rows if r['role'] == a.split and (want is None or r['task'] in want)]
    if a.max_per_task:
        per = collections.Counter()
        keep = []
        for r in sorted(sel, key=lambda r: (r['task'], r['episode_index'])):
            if per[r['task']] < a.max_per_task:
                per[r['task']] += 1
                keep.append(r)
        sel = keep
    w8 = {x['episode_id']: x for x in json.loads(MME_W8_EPISODES.read_text())}
    jobs = [{'episode': e, 'out': str(out), 'every': a.every, 'w8': w8[e['episode_id']]} for e in sel]
    write_frames(a, out, jobs, guarded_mme, 'MME', LAYOUT_MME,
                 {'release': str(MME_RELEASE), 'records_from': str(MME_W8_EPISODES)})


# ---------------------------------------------------------------------------------------------------- LIBERO
LAYOUT_LIB = {'size': [PANEL, 2 * PANEL], 'panels': [{'camera': 'agentview', 'box': [0, 0, PANEL, PANEL]},
                                                      {'camera': 'wrist', 'box': [0, PANEL, PANEL, 2 * PANEL]}]}


def lib_label(entity):
    """'wooden_cabinet_1_middle_region' -> 'wooden cabinet middle region'; 'plate_2' -> 'plate' (instance numbers are
    simulator bookkeeping, not something an image shows)."""
    import re
    return ' '.join(w for w in re.split(r'_+', entity) if not w.isdigit()).strip()


def ladder_text():
    """scripts/ladder_text.py (standard library only): the LIBERO goal table and the annotation's state wording."""
    if str(HERE.parent) not in sys.path:
        sys.path.insert(0, str(HERE.parent))
    import ladder_text as lt
    return lt


def lib_goals(instruction):
    """The task's BDDL goal list, in the order of the annotation's current_predicates (ladder_text.TASKS, checked against
    the parsed goal of all 40 tasks by scripts/dyn_eval/build_goal_swap_table.py --scenes)."""
    return [list(g) for g in ladder_text().TASKS[instruction][3]]


def lib_fields(goals, entities):
    """Task-level: does the prompt ask for 'in', and which labels get a 'state' (and of which kind)."""
    state = {lib_label(g[1]): ('open' if g[0] in ('open', 'close') else 'on')
             for g in goals if len(g) == 2 and g[1] in entities}
    return {'in': any(len(g) == 3 for g in goals), 'state': state}


def lib_relations(objs, goals, ann):
    """Sets 'in' and 'state' on the objects of one frame (module docstring) from the annotation's scene facts and goal
    predicates."""
    unary_value = ladder_text()._unary_value
    sat = ann['current_predicates']
    if len(sat) != len(goals):
        raise ValueError('goal / predicate count mismatch: %d / %d' % (len(goals), len(sat)))
    by_key = {o['key']: o for o in objs}
    for o in objs:
        o['in'], o['state'] = None, None
    for g, ok in zip(goals, sat):
        if len(g) == 3:
            subject, ref = by_key.get(g[1]), by_key.get(g[2])
            if ok and subject is not None and ref is not None and (ref['vis'][0] or ref['vis'][1]) and not subject['in']:
                subject['in'] = ref['label']
        elif g[1] in by_key:
            by_key[g[1]]['state'] = unary_value(ann, g[1])
    return objs


def lib_frame_labels(entities, parents, rec, goals):
    ann = rec['ann']
    objs = []
    for ent in entities:
        front_px, wrist_px = rec['vis'][ent]
        table = front_px < 0       # a region of the table itself: always visible, no object of its own
        vis = [1, 1] if table else [int(front_px >= VIS_MIN_PX), int(wrist_px >= VIS_MIN_PX)]
        u, v = ann['policy_uv'][ent]
        row, col = int(round(v * (PANEL - 1))), int(round(u * (PANEL - 1)))
        on_image = int(0 <= u <= 1 and 0 <= v <= 1)
        objs.append({'key': ent, 'kind': 'region' if (parents.get(ent) not in (None, ent) or table) else 'object',
                     'colour': None, 'label': lib_label(ent), 'px': [int(front_px), int(wrist_px)], 'vis': vis,
                     'rc': [row, col] if vis[0] and on_image else None, 'grasped': int(ent in (ann.get('held') or [])),
                     'sim': {'rc_any': [row, col], 'on_image': on_image, 'xyz_world': ann['world_xyz'][ent],
                             'parent': parents.get(ent), 'table_region': bool(table)}})
    lib_relations(objs, goals, ann)
    state = {'buttons': {}, 'highlighted': [], 'holding': sorted(ann.get('held') or [])}
    sim = {'eef_cm': rec.get('eef'), 'fingers': rec.get('fing'), 'subtask': ann.get('subtask'),
           'predicates': ann.get('current_predicates'), 'scene_text': ann.get('scene')}
    return objs, state, sim


def lib_record(e):
    """The w8 record of a release episode that matches the corpus on every frame (annotation, state, image), or None."""
    for d in LIB_REPLAYS:
        f = d / ('episode_%06d.w8.json.gz' % e['episode_index'])
        if f.is_file():
            r = json.loads(gzip.decompress(f.read_bytes()))
            if r.get('error') is None and all(r.get(k) == '%d/%d' % (e['frames'], e['frames'])
                                              for k in ('ann_match', 'state_match', 'image_match')):
                return r
    return None


def lib_episode(job):
    import h5py
    e, out, every = job['episode'], Path(job['out']), job['every']
    rec = lib_record(e)
    if rec is None:
        return {'episode_id': 'LIB-ep%06d' % e['episode_index'], 'ok': False, 'why': 'no fully matching w8 record'}
    eid = 'LIB-ep%06d' % e['episode_index']
    goals = lib_goals(e['instruction'])
    fields = lib_fields(goals, rec['entities'])
    rows = []
    with h5py.File(LIB_CORPUS / ('episode_%06d.h5' % e['episode_index']), 'r') as h:
        img = h['image']
        n = img.shape[0]
        if n != len(rec['records']) or n != e['frames']:
            return {'episode_id': eid, 'ok': False, 'why': 'frame count %d / %d / %d' % (n, len(rec['records']), e['frames'])}
        idir = out / 'images' / eid
        idir.mkdir(parents=True, exist_ok=True)
        for k in range(0, n, every):
            frames = img[k]
            objs, state, sim = lib_frame_labels(rec['entities'], rec['parents'], rec['records'][k], goals)
            data = mosaic_jpeg(frames[0], frames[1])
            rel = 'images/%s/f%04d.jpg' % (eid, k)
            (out / rel).write_bytes(data)
            rows.append({'id': 'LIB/%s/f%04d' % (eid, k), 'env': 'LIB', 'task': '%s/%d' % (e['suite'], e['task_id']),
                         'category': e['suite'], 'episode_id': eid, 'frame': k, 'frames': n, 'role': e['role'],
                         'instruction': e['instruction'], 'image': rel, 'image_sha256': hashlib.sha256(data).hexdigest()[:16],
                         'layout': LAYOUT_LIB, 'fields': fields, 'objects': objs, 'state': state, 'sim': sim})
    return {'episode_id': eid, 'ok': True, 'rows': rows, 'host': rec.get('host'), 'source': None}


def cmd_libero(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((LIB_RELEASE / 'episodes.json').read_text())
    sel = [r for r in rows if r['role'] == a.split and (not a.suites or r['suite'] in a.suites.split(','))]
    if a.max_per_task:
        per = collections.Counter()
        keep = []
        for r in sorted(sel, key=lambda r: (r['suite'], r['task_id'], r['episode_index'])):
            if per[(r['suite'], r['task_id'])] < a.max_per_task:
                per[(r['suite'], r['task_id'])] += 1
                keep.append(r)
        sel = keep
    jobs = [{'episode': e, 'out': str(out), 'every': a.every} for e in sel]
    write_frames(a, out, jobs, guarded_lib, 'LIB', LAYOUT_LIB,
                 {'release': str(LIB_RELEASE), 'corpus': str(LIB_CORPUS), 'replays': [str(p) for p in LIB_REPLAYS]})


def cmd_libero_relabel(a):
    """Adds in / state / fields to an existing LIBERO build (module docstring). Always starts from the kept v1 rows, so a
    rerun gives the same files."""
    import shutil
    out = Path(a.out)
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report = {}
    for split in ('train', 'validation'):
        src = out / ('frames-%s.jsonl' % split)
        if not src.is_file():
            continue
        keep, meta_p, mkeep = (out / ('frames-%s.v1.jsonl' % split), out / ('meta-%s.json' % split),
                               out / ('meta-%s.v1.json' % split))
        for a_, b_ in ((src, keep), (meta_p, mkeep)):
            if not b_.exists():
                shutil.copy2(a_, b_)
        c, cache = collections.Counter(), {}
        tmp = out / ('frames-%s.jsonl.partial' % split)
        with keep.open() as f, tmp.open('w') as g:
            for line in f:
                r = json.loads(line)
                if r['instruction'] not in cache:
                    goals = lib_goals(r['instruction'])
                    cache[r['instruction']] = (goals, lib_fields(goals, [o['key'] for o in r['objects']]))
                goals, fields = cache[r['instruction']]
                lib_relations(r['objects'], goals, {'scene': r['sim']['scene_text'],
                                                    'current_predicates': r['sim']['predicates']})
                r['fields'] = fields
                c['rows'] += 1
                for o in r['objects']:
                    c['in'] += bool(o['in'])
                    if o['state']:
                        c['state %s (visible)' % o['state'] if (o['vis'][0] or o['vis'][1]) else
                          'state %s (hidden)' % o['state']] += 1
                g.write(json.dumps(r, separators=(',', ':')) + '\n')
        os.replace(tmp, src)
        meta = json.loads(mkeep.read_text())
        meta['relabel'] = {'at': now(), 'added': ['objects[].in', 'objects[].state', 'fields'], 'from': keep.name,
                           'code_sha256': code, 'counts': dict(c), 'tasks_with_state': len([1 for v in cache.values()
                                                                                            if v[1]['state']])}
        meta_p.write_text(json.dumps(meta, indent=1) + '\n')
        report[split] = dict(c)
    print(json.dumps(report, indent=1))
    if a.verify_per_task:
        lib_verify(out, a.verify_per_task)


def lib_verify(out, per_task):
    """Recomputes sampled episodes from their w8 records (lib_frame_labels, the build path) and compares every
    object field of every frame with the relabelled rows."""
    rels = {e['episode_index']: e for e in json.loads((LIB_RELEASE / 'episodes.json').read_text())}
    bad, n_frames, n_eps = [], 0, 0
    for split in ('train', 'validation'):
        by_ep = collections.defaultdict(list)
        for line in (out / ('frames-%s.jsonl' % split)).open():
            r = json.loads(line)
            by_ep[(r['task'], r['episode_id'])].append(r)
        chosen = collections.defaultdict(list)
        for (task, eid) in sorted(by_ep):
            if len(chosen[task]) < per_task:
                chosen[task].append(eid)
        for task, eids in sorted(chosen.items()):
            for eid in eids:
                rows = by_ep[(task, eid)]
                e = rels[int(eid.split('ep')[-1])]
                rec = lib_record(e)
                goals = lib_goals(e['instruction'])
                n_eps += 1
                for r in rows:
                    objs, state, _ = lib_frame_labels(rec['entities'], rec['parents'], rec['records'][r['frame']], goals)
                    want = [(o['key'], o['in'], o['state'], o['vis'], o['rc'], o['grasped']) for o in objs]
                    got = [(o['key'], o['in'], o['state'], o['vis'], o['rc'], o['grasped']) for o in r['objects']]
                    n_frames += 1
                    if want != got or state['holding'] != r['state']['holding']:
                        bad.append({'id': r['id'], 'want': want, 'got': got})
    print(json.dumps({'verified_episodes': n_eps, 'frames': n_frames, 'mismatches': len(bad), 'first': bad[:3]},
                     indent=1))
    if bad:
        raise SystemExit('relabelled rows differ from the w8 records')


def write_frames(a, out, jobs, fn, env, layout, extra):
    t0 = time.time()
    results, n_rows = [], 0
    tmp = out / ('frames-%s.jsonl.partial' % a.split)
    with tmp.open('w') as f, cf.ProcessPoolExecutor(a.workers) as pool:   # h5py serialises threads
        for res in pool.map(fn, jobs, chunksize=1):
            for row in res.pop('rows', []):
                f.write(json.dumps(row, separators=(',', ':')) + '\n')
                n_rows += 1
            results.append(res)
    os.replace(tmp, out / ('frames-%s.jsonl' % a.split))
    bad = [r for r in results if not r['ok']]
    meta = dict({'version': VERSION, 'at': now(), 'env': env, 'split': a.split, 'every': a.every, 'episodes': len(jobs),
                 'episodes_ok': len(results) - len(bad), 'frames': n_rows, 'failed': bad[:50],
                 'record_hosts': dict(collections.Counter(r.get('host') for r in results if r['ok'])),
                 'record_sources': dict(collections.Counter(r.get('source') for r in results if r['ok'])),
                 'layout': layout, 'vis_min_px': VIS_MIN_PX, 'button_pressed_m': BUTTON_PRESSED_M,
                 'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 'seconds': round(time.time() - t0, 1)}, **extra)
    (out / ('meta-%s.json' % a.split)).write_text(json.dumps(meta, indent=1) + '\n')
    print(json.dumps({k: v for k, v in meta.items() if k not in ('failed', 'layout')}, indent=1))
    if bad:
        print('FAILED %d episodes, first: %s' % (len(bad), bad[:3]))


def guarded_mme(job):
    return guarded(mme_episode)(job)


def guarded_lib(job):
    return guarded(lib_episode)(job)


def cmd_vocab(a):
    """vocab.json: per task the union of the object labels of every TRAINING frame (validation labels must be a subset)."""
    out = Path(a.out)
    tasks, check = collections.defaultdict(set), collections.defaultdict(set)
    for f in sorted(out.glob('frames-*.jsonl')):
        target = tasks if f.name == 'frames-train.jsonl' else check
        for line in f.open():
            r = json.loads(line)
            target[r['task']].update(o['label'] for o in r['objects'])
    if not tasks:
        raise SystemExit('no frames-train.jsonl in %s' % out)
    extra = {t: sorted(v - tasks.get(t, set())) for t, v in check.items() if v - tasks.get(t, set())}
    rec = {'version': VERSION, 'at': now(), 'rule': 'union of the object labels of all training frames of the task',
           'tasks': {t: sorted(v) for t, v in sorted(tasks.items())}, 'labels_outside_train': extra}
    (out / 'vocab.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps(rec, indent=1)[:3000])


def cmd_stats(a):
    out = Path(a.out)
    for f in sorted(out.glob('frames-*.jsonl')):
        c = collections.Counter()
        vis = collections.Counter()
        for line in f.open():
            r = json.loads(line)
            c[r['task']] += 1
            for o in r['objects']:
                vis[(o['kind'], o['vis'][0], o['vis'][1])] += 1
        print(f.name, sum(c.values()), dict(c))
        print('  (kind, front-visible, wrist-visible):', dict(sorted(vis.items())))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('robomme')
    r.add_argument('--split', required=True, choices=['train', 'validation'])
    r.add_argument('--out', required=True)
    r.add_argument('--tasks', default='')
    r.add_argument('--every', type=int, default=5)
    r.add_argument('--max-per-task', type=int, default=0)
    r.add_argument('--workers', type=int, default=8)
    lb = sub.add_parser('libero')
    lb.add_argument('--split', required=True, choices=['train', 'validation'])
    lb.add_argument('--out', required=True)
    lb.add_argument('--suites', default='')
    lb.add_argument('--every', type=int, default=5)
    lb.add_argument('--max-per-task', type=int, default=0)
    lb.add_argument('--workers', type=int, default=8)
    rl = sub.add_parser('libero-relabel')
    rl.add_argument('--out', required=True)
    rl.add_argument('--verify-per-task', type=int, default=1)
    v = sub.add_parser('vocab')
    v.add_argument('--out', required=True)
    s = sub.add_parser('stats')
    s.add_argument('--out', required=True)
    a = ap.parse_args()
    {'robomme': cmd_robomme, 'libero': cmd_libero, 'libero-relabel': cmd_libero_relabel, 'vocab': cmd_vocab,
     'stats': cmd_stats}[a.cmd](a)


if __name__ == '__main__':
    main()
