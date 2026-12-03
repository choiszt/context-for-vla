#!/usr/bin/env python3
"""Validate a GR00T-LeRobot RoboMME dataset (convert_robomme.py output) against the W1 release (2026-10-03).

Independent of the converter (reads only the dataset and the releases):
  meta      info.json totals, episodes.jsonl (order, lengths, ids), tasks.jsonl, modality.json, splits.json vs the
            release roles and the subset release tags; counts vs both manifests
  parquet   every episode: schema; observation.state / action bit-equal to state.npy / actions.npy; timestamp,
            frame_index, episode_index, index (= release row); task_index -> the release instruction; for each
            condition the tasks.jsonl string of every frame equals the release prompt string of that frame
  videos    every episode and camera: h264 / yuv420p / 256x256 / 20 fps / BT.601 tv tags; container frame count and
            decoded frame count == episode length; pts == frame index; every frame compared with the release JPEG
            decoded by PIL (PSNR, mean absolute error); alignment: same-index error vs one-frame shifts
  views     episode selection == splits, data/video files are hard links of the root files, info totals,
            stats.json == GR00T's stats formula recomputed from the release arrays (exact)
  orientation  first frame of the phase-0 eval-runner videos (raw env front/wrist arrays) vs the training frame 0
            of the same task: identity vs flips / channel swap
Writes <dataset>/validation.json (or --report). Runs in /tmp/groot-conv-venv.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import concurrent.futures as cf
import datetime
import glob
import io
import json
import math
import multiprocessing as mp
import os
import pathlib
import sys
import time
import traceback

import numpy as np

ROOT = pathlib.Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RELEASE = ROOT / 'datasets/w1-robomme-20260929'
SUBSET_RELEASE = ROOT / 'datasets/w3-robomme-subsets-20261002'
EVAL_VIDEOS = str(ROOT / 'runs/p0929-robomme-bl-base-*/probe-out/eval/videos/*.mp4')
CONDS = (('I', 'annotation.human.cond_I'), ('I+P', 'annotation.human.cond_IP'), ('I+M', 'annotation.human.cond_IM'),
         ('I+PM', 'annotation.human.cond_IPM'), ('N', 'annotation.human.cond_N'))
CAMS = (('front', 'front_jpeg', 'observation.images.front'), ('wrist', 'wrist_jpeg', 'observation.images.wrist'))
VIEWS = {'train-d100': ('train', 'd100'), 'train-d050': ('train', 'd050'), 'train-d025': ('train', 'd025'),
         'train-d010': ('train', 'd010'), 'validation': ('validation', None)}
SCHEMA = {'observation.state': 'list<element: float>', 'action': 'list<element: float>', 'timestamp': 'float',
          'frame_index': 'int64', 'episode_index': 'int64', 'index': 'int64', 'task_index': 'int64',
          **{col: 'int64' for _, col in CONDS}}
FPS = 20

G = {}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def jl(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text().splitlines() if line.strip()]


def load_release():
    eps = sorted(json.loads((RELEASE / 'episodes.json').read_text()), key=lambda e: e['start'])
    tags = {e['episode_id']: e['subsets'] for e in json.loads((SUBSET_RELEASE / 'episodes.json').read_text())}
    for e in eps:
        e['w3_subsets'] = tags[e['episode_id']]
    prompts = {}
    for c, _ in CONDS:
        prompts[c] = (np.asarray(json.loads((RELEASE / ('prompts-%s.json' % c)).read_text()), dtype=object),
                      np.load(RELEASE / ('prompts-%s.npy' % c)))
    return {'manifest': json.loads((RELEASE / 'manifest.json').read_text()),
            'w3_manifest': json.loads((SUBSET_RELEASE / 'manifest.json').read_text()), 'episodes': eps,
            'state': np.load(RELEASE / 'state.npy'), 'actions': np.load(RELEASE / 'actions.npy'), 'prompts': prompts}


def data_path(ds, i):
    return ds / ('data/chunk-%03d/episode_%06d.parquet' % (i // 1000, i))


def video_path(ds, i, key):
    return ds / ('videos/chunk-%03d/%s/episode_%06d.mp4' % (i // 1000, key, i))


# ------------------------------------------------------------------------------------------------------------- meta
def check_meta(ds, rel, problems):
    info = json.loads((ds / 'meta/info.json').read_text())
    eps_meta = jl(ds / 'meta/episodes.jsonl')
    tasks = jl(ds / 'meta/tasks.jsonl')
    modality = json.loads((ds / 'meta/modality.json').read_text())
    splits = json.loads((ds / 'meta/splits.json').read_text())
    eps = rel['episodes']
    n = len(eps)
    out = {'episodes': len(eps_meta), 'tasks': len(tasks)}
    if [t['task_index'] for t in tasks] != list(range(len(tasks))):
        problems.append('tasks.jsonl indices are not 0..K-1')
    strings = [t['task'] for t in tasks]
    if len(set(strings)) != len(strings):
        problems.append('tasks.jsonl has duplicate strings')
    if [e['episode_index'] for e in eps_meta] != list(range(n)):
        problems.append('episodes.jsonl episode_index is not 0..N-1 in order')
    for i, (m, e) in enumerate(zip(eps_meta, eps)):
        if m['length'] != e['frames'] or m['tasks'] != [e['instruction']] or m['episode_id'] != e['episode_id'] \
                or m['role'] != e['role'] or sorted(m['subsets']) != sorted(e['w3_subsets']):
            problems.append('episodes.jsonl row %d differs from the release' % i)
            break
    frames = sum(e['frames'] for e in eps)
    expect_info = {'total_episodes': n, 'total_frames': frames, 'total_tasks': len(tasks), 'total_videos': 2 * n,
                   'fps': FPS, 'chunks_size': 1000, 'codebase_version': 'v2.1'}
    for k, v in expect_info.items():
        if info.get(k) != v:
            problems.append('info.json %s = %s, expected %s' % (k, info.get(k), v))
    for k in ['observation.state', 'action', 'timestamp', 'task_index'] + [c for _, c in CONDS] + [c for _, _, c in CAMS]:
        if k not in info['features']:
            problems.append('info.json lacks feature %s' % k)
    for _, _, key in CAMS:
        f = info['features'][key]
        if f['dtype'] != 'video' or f['shape'] != [256, 256, 3] or f['info']['video.fps'] != FPS:
            problems.append('info.json video feature %s' % key)
    want_mod = {'state': {'arm': (0, 7), 'gripper': (7, 8)}, 'action': {'arm': (0, 7), 'gripper': (7, 8)}}
    for part, slices in want_mod.items():
        if {k: (v['start'], v['end']) for k, v in modality[part].items()} != slices:
            problems.append('modality.json %s slices' % part)
    if {k: v['original_key'] for k, v in modality['video'].items()} != {c: k for c, _, k in CAMS}:
        problems.append('modality.json video keys')
    ann = {k: v.get('original_key') for k, v in modality['annotation'].items()}
    want_ann = {'human.task_description': 'task_index', **{col[len('annotation.'):]: col for _, col in CONDS}}
    if ann != want_ann:
        problems.append('modality.json annotation %s' % ann)
    # splits vs release roles / tags and manifests
    want = {'train': [i for i, e in enumerate(eps) if e['role'] == 'train'],
            'validation': [i for i, e in enumerate(eps) if e['role'] == 'validation']}
    for tag in ('d100', 'd050', 'd025', 'd010'):
        want[tag] = [i for i, e in enumerate(eps) if e['role'] == 'train' and tag in e['w3_subsets']]
    for k, v in want.items():
        if splits.get(k) != v:
            problems.append('splits.json %s differs from the release tags' % k)
    if splits.get('episode_ids') != [e['episode_id'] for e in eps]:
        problems.append('splits.json episode_ids differ')
    m, m3 = rel['manifest'], rel['w3_manifest']
    counts = {k: {'episodes': len(v), 'frames': sum(eps[i]['frames'] for i in v)} for k, v in want.items()}
    expected_counts = {'validation': m['validation'], **m3['subset_counts']}
    for k, v in expected_counts.items():
        if counts[k] != {'episodes': v['episodes'], 'frames': v['frames']}:
            problems.append('count %s %s != manifest %s' % (k, counts[k], v))
    if frames != m['frames'] or frames != m3['frames']:
        problems.append('total frames %d != manifest %d' % (frames, m['frames']))
    asked = {'train_d100_episodes': (counts['d100']['episodes'], 1484), 'validation_episodes':
             (counts['validation']['episodes'], 80), 'frames': (frames, 462892)}
    for k, (got, exp) in asked.items():
        if got != exp:
            problems.append('%s = %d, expected %d' % (k, got, exp))
    out.update(counts=counts, frames=frames, asked=asked)
    return out, strings


# ------------------------------------------------------------------------------------------------------- episodes
def decode_jpeg(blob):
    from PIL import Image
    with Image.open(io.BytesIO(blob.tobytes())) as im:
        return np.asarray(im.convert('RGB'))


def check_episode(i):
    import av
    import h5py
    import pyarrow.parquet as pq
    from av.video.reformatter import VideoReformatter
    if 'reformatter' not in G:
        G['reformatter'] = VideoReformatter()
    ds, rel, strings = G['ds'], G['rel'], G['strings']
    e = rel['episodes'][i]
    n, s0, s1 = e['frames'], e['start'], e['end']
    probs = []
    res = {'index': i, 'frames': n}
    # ---- parquet
    t = pq.read_table(data_path(ds, i))
    got_schema = {f.name: str(f.type) for f in t.schema}
    if got_schema != SCHEMA:
        probs.append('schema %s' % got_schema)
    if t.num_rows != n:
        probs.append('rows %d != %d' % (t.num_rows, n))
    col = lambda k: t.column(k).to_numpy()  # noqa: E731

    def mat(k):
        arr = t.column(k).combine_chunks()
        return arr.flatten().to_numpy(zero_copy_only=False).reshape(n, -1)
    if not np.array_equal(mat('observation.state'), rel['state'][s0:s1]):
        probs.append('observation.state != state.npy')
    if not np.array_equal(mat('action'), rel['actions'][s0:s1]):
        probs.append('action != actions.npy')
    if not np.array_equal(col('timestamp'), (np.arange(n) / FPS).astype(np.float32)):
        probs.append('timestamp')
    if not np.array_equal(col('frame_index'), np.arange(n)) or not (col('episode_index') == i).all() \
            or not np.array_equal(col('index'), np.arange(s0, s1)):
        probs.append('frame_index/episode_index/index')
    if not all(strings[k] == e['instruction'] for k in np.unique(col('task_index')).tolist()):
        probs.append('task_index string != instruction')
    text_frames = {}
    for c, column in CONDS:
        rel_strings, rel_index = rel['prompts'][c]
        mine = strings[col(column)]
        theirs = rel_strings[rel_index[s0:s1]]
        equal = int(np.sum(mine == theirs))
        text_frames[c] = equal
        if equal != n:
            probs.append('%s: %d of %d frames differ' % (c, n - equal, n))
    res['text_frames_equal'] = text_frames
    # ---- videos vs release JPEG, streamed frame by frame (constant memory)
    with h5py.File(RELEASE / e['h5'], 'r') as h:
        blobs = {cam: h[key][()] for cam, key, _ in CAMS}
    res['video'] = {}
    npix = 256 * 256 * 3

    def sqerr(x, y):
        d = x.astype(np.int32) - y.astype(np.int32)
        return float(np.square(d.astype(np.int64)).sum()) / npix, d

    for cam, _, key in CAMS:
        path = video_path(ds, i, key)
        mse, mae, max_abs, shift_m1, shift_p1 = [], [], 0, [], []
        prev_dec = prev_src = None
        with av.open(str(path)) as c:
            st = c.streams.video[0]
            st.thread_type = 'NONE'
            cc = st.codec_context
            meta = {'codec': cc.name, 'w': cc.width, 'h': cc.height, 'pix_fmt': cc.format.name,
                    'rate': float(st.average_rate), 'container_frames': st.frames,
                    'colorspace': int(cc.colorspace), 'color_range': int(cc.color_range),
                    'has_b_frames': bool(cc.has_b_frames)}
            decoded, pts_ok, stock_equal = 0, True, None
            for k, fr in enumerate(c.decode(st)):
                decoded += 1
                if fr.pts is None or abs(float(fr.pts * fr.time_base) - k / FPS) > 1e-6:
                    pts_ok = False
                # one reused swscale context (frame.to_ndarray builds a new one per call, ~5 ms per frame)
                rgb = G['reformatter'].reformat(fr, format='rgb24').to_ndarray()
                if k == 0:
                    stock_equal = bool(np.array_equal(rgb, fr.to_ndarray(format='rgb24')))
                if k >= n:
                    continue
                src = decode_jpeg(blobs[cam][k])
                m0, d = sqerr(rgb, src)
                mse.append(m0)
                ad = np.abs(d)
                mae.append(float(ad.mean()))
                max_abs = max(max_abs, int(ad.max()))
                if prev_src is not None:
                    shift_m1.append(sqerr(rgb, prev_src)[0])      # decoded k vs source k-1
                    shift_p1.append(sqerr(prev_dec, src)[0])      # decoded k-1 vs source k
                prev_dec, prev_src = rgb, src
            if not stock_equal:
                probs.append('%s: reused-reformatter RGB differs from VideoFrame.to_ndarray' % cam)
        if meta['codec'] != 'h264' or (meta['w'], meta['h']) != (256, 256) or meta['pix_fmt'] != 'yuv420p' \
                or meta['rate'] != FPS or meta['colorspace'] != 6 or meta['color_range'] != 1:
            probs.append('%s stream %s' % (cam, meta))
        if decoded != n or meta['container_frames'] != n:
            probs.append('%s decoded %d / container %d frames, expected %d' % (cam, decoded, meta['container_frames'], n))
        if not pts_ok:
            probs.append('%s pts != frame_index / fps' % cam)
        mse, mae = np.asarray(mse), np.asarray(mae)
        psnr = 10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-12))
        res['video'][cam] = {**meta, 'decoded_frames': decoded, 'pts_ok': pts_ok,
                             'sse': float(mse.sum()), 'abs_sum': float(mae.sum()), 'n': int(len(mse)),
                             'psnr_min': float(psnr.min()), 'psnr_mean': float(psnr.mean()),
                             'mae_mean': float(mae.mean()), 'max_abs': max_abs,
                             'mse_shift0': float(mse.mean()),
                             'mse_shift_m1': float(np.mean(shift_m1)) if shift_m1 else None,
                             'mse_shift_p1': float(np.mean(shift_p1)) if shift_p1 else None,
                             'bytes': path.stat().st_size}
    res['problems'] = probs
    return res


def _check_one(i):
    try:
        return check_episode(i)
    except Exception as exc:  # noqa: BLE001
        return {'index': i, 'problems': ['exception %r' % exc], 'traceback': traceback.format_exc()[-2000:]}


# ----------------------------------------------------------------------------------------------------------- views
def gr00t_stats(x):
    return {'mean': np.mean(x, axis=0).tolist(), 'std': np.std(x, axis=0).tolist(), 'min': np.min(x, axis=0).tolist(),
            'max': np.max(x, axis=0).tolist(), 'q01': np.quantile(x, 0.01, axis=0).tolist(),
            'q99': np.quantile(x, 0.99, axis=0).tolist()}


def release_stats(rel, idx):
    eps = rel['episodes']
    rows = np.concatenate([np.arange(eps[i]['start'], eps[i]['end']) for i in idx])
    ts = np.concatenate([(np.arange(eps[i]['frames']) / FPS).astype(np.float32) for i in idx])[:, None]
    return {'observation.state': gr00t_stats(rel['state'][rows]), 'action': gr00t_stats(rel['actions'][rows]),
            'timestamp': gr00t_stats(ts)}


def compare_stats(got, want):
    worst = 0.0
    for k in want:
        for s in want[k]:
            a, b = np.asarray(got[k][s], dtype=np.float64), np.asarray(want[k][s], dtype=np.float64)
            if a.shape != b.shape:
                return float('inf')
            worst = max(worst, float(np.abs(a - b).max()))
    return worst


def check_views(ds, rel, problems):
    out = {}
    eps = rel['episodes']
    root_stats = json.loads((ds / 'meta/stats.json').read_text())
    d = compare_stats(root_stats, release_stats(rel, range(len(eps))))
    out['root'] = {'stats_max_abs_diff': d}
    if d != 0.0:
        problems.append('root stats.json differs from the recomputed stats by %g' % d)
    for view, (role, tag) in VIEWS.items():
        vd = ds / 'views' / view
        sel = [i for i, e in enumerate(eps) if e['role'] == role and (tag is None or tag in e['w3_subsets'])]
        meta = jl(vd / 'meta/episodes.jsonl')
        info = json.loads((vd / 'meta/info.json').read_text())
        rec = {'episodes': len(meta), 'frames': info['total_frames']}
        if [m['episode_index'] for m in meta] != sel:
            problems.append('view %s episodes differ from the release selection' % view)
        if info['total_episodes'] != len(sel) or info['total_frames'] != sum(eps[i]['frames'] for i in sel):
            problems.append('view %s info totals' % view)
        for name in ('tasks.jsonl', 'modality.json'):
            if not os.path.samefile(vd / 'meta' / name, ds / 'meta' / name):
                problems.append('view %s meta/%s is not the root file' % (view, name))
        links = 0
        for i in sel:
            for a, b in [(data_path(vd, i), data_path(ds, i))] + [(video_path(vd, i, k), video_path(ds, i, k))
                                                                 for _, _, k in CAMS]:
                if os.path.samefile(a, b):
                    links += 1
        files = sum(1 for p in (vd / 'data').rglob('*') if p.is_file()) + \
            sum(1 for p in (vd / 'videos').rglob('*') if p.is_file())
        rec.update(hard_links_ok=links, files=files)
        if links != 3 * len(sel) or files != 3 * len(sel):
            problems.append('view %s: %d hard links / %d files for %d episodes' % (view, links, files, len(sel)))
        d = compare_stats(json.loads((vd / 'meta/stats.json').read_text()), release_stats(rel, sel))
        rec['stats_max_abs_diff'] = d
        if d != 0.0:
            problems.append('view %s stats.json differs from the recomputed stats by %g' % (view, d))
        sp = json.loads((vd / 'meta/splits.json').read_text())
        if sp.get('view') != view or sp.get('view_episodes') != sel:
            problems.append('view %s splits.json view_episodes' % view)
        out[view] = rec
    return out


# ------------------------------------------------------------------------------------------------------ orientation
def check_orientation(rel):
    import av
    import h5py
    res = {}
    for v in sorted(glob.glob(EVAL_VIDEOS)):
        task = os.path.basename(v).split('_ep')[0]
        with av.open(v) as c:
            live = next(iter(c.decode(video=0))).to_ndarray(format='rgb24')
        if live.shape != (256, 512, 3):
            continue
        e = next(x for x in rel['episodes'] if x['task'] == task)
        with h5py.File(RELEASE / e['h5'], 'r') as h:
            train = {cam: decode_jpeg(h[key][0]) for cam, key, _ in CAMS}
        r = {}
        for j, (cam, _, _) in enumerate(CAMS):
            a = live[:, 256 * j:256 * (j + 1)].astype(np.float32)
            b = train[cam]
            cands = {'identity': b, 'flip_ud': b[::-1], 'flip_lr': b[:, ::-1], 'rot180': b[::-1, ::-1], 'bgr': b[..., ::-1]}
            r[cam] = {k: round(float(np.abs(a - x.astype(np.float32)).mean()), 2) for k, x in cands.items()}
        res[task] = {'eval_video': v, 'train_episode': e['episode_id'], 'mae': r,
                     'identity_best': all(min(r[c], key=r[c].get) == 'identity' for c in r)}
    return res


# ----------------------------------------------------------------------------------------------------------- main
def summarize(results):
    s = {}
    for cam, _, _ in CAMS:
        v = [r['video'][cam] for r in results if 'video' in r and cam in r['video']]
        sse, ab, n = sum(x['sse'] for x in v), sum(x['abs_sum'] for x in v), sum(x['n'] for x in v)
        s[cam] = {'episodes': len(v), 'frames': n, 'psnr_global_db': round(10 * math.log10(255.0 ** 2 / (sse / n)), 3),
                  'mae_mean': round(ab / n, 4), 'psnr_min_frame_db': round(min(x['psnr_min'] for x in v), 3),
                  'psnr_episode_mean_min_db': round(min(x['psnr_mean'] for x in v), 3),
                  'max_abs_error': max(x['max_abs'] for x in v),
                  'alignment_shift0_best_episodes': sum(1 for x in v if x['mse_shift_m1'] is None or
                                                        x['mse_shift0'] <= min(x['mse_shift_m1'], x['mse_shift_p1'])),
                  'bytes': sum(x['bytes'] for x in v),
                  'b_frames': sum(1 for x in v if x['has_b_frames'])}
    s['text_frames_equal'] = {c: sum(r.get('text_frames_equal', {}).get(c, 0) for r in results) for c, _ in CONDS}
    return s


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dataset', type=pathlib.Path)
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--episodes', type=int, nargs='*')
    p.add_argument('--report', type=pathlib.Path)
    p.add_argument('--skip', nargs='*', default=[], choices=['meta', 'episodes', 'views', 'orientation'])
    a = p.parse_args()
    t0 = time.monotonic()
    rel = load_release()
    ds = a.dataset
    problems = []
    report = {'dataset': str(ds), 'started': now(), 'release': str(RELEASE), 'subset_release': str(SUBSET_RELEASE)}
    tasks = jl(ds / 'meta/tasks.jsonl')
    strings = np.asarray([t['task'] for t in tasks], dtype=object)
    if 'meta' not in a.skip:
        report['meta'], _ = check_meta(ds, rel, problems)
        print(json.dumps({'stage': 'meta', 'problems': len(problems)}), flush=True)
    if 'episodes' not in a.skip:
        G.update(ds=ds, rel=rel, strings=strings)
        todo = list(range(len(rel['episodes']))) if a.episodes is None else a.episodes
        results = []
        with cf.ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context('fork')) as pool:
            for k, r in enumerate(pool.map(_check_one, todo, chunksize=1)):
                results.append(r)
                for q in r['problems']:
                    problems.append('episode %d: %s' % (r['index'], q))
                if (k + 1) % 100 == 0:
                    print(json.dumps({'stage': 'episodes', 'done': k + 1, 'of': len(todo), 'problems': len(problems),
                                      'seconds': round(time.monotonic() - t0)}), flush=True)
        report['episodes_checked'] = len(results)
        report['summary'] = summarize([r for r in results if 'video' in r])
        report['per_episode'] = [{'index': r['index'], 'problems': r['problems'],
                                  **{cam: {k: r['video'][cam][k] for k in ('psnr_mean', 'psnr_min', 'mae_mean')}
                                     for cam, _, _ in CAMS if 'video' in r}} for r in results]
    if 'views' not in a.skip:
        report['views'] = check_views(ds, rel, problems)
        print(json.dumps({'stage': 'views', 'problems': len(problems)}), flush=True)
    if 'orientation' not in a.skip:
        report['orientation'] = check_orientation(rel)
        if not report['orientation'] or not all(v['identity_best'] for v in report['orientation'].values()):
            problems.append('orientation: identity is not the best match for every task')
    report['problems'] = problems
    report['ok'] = not problems
    report['finished'] = now()
    report['seconds'] = round(time.monotonic() - t0, 1)
    path = a.report or (ds / 'validation.json')
    tmp = path.with_name('.%s.tmp%d' % (path.name, os.getpid()))
    tmp.write_text(json.dumps(report, indent=1) + '\n')
    os.replace(tmp, path)
    print(json.dumps({'ok': report['ok'], 'problems': problems[:20], 'summary': report.get('summary'),
                      'report': str(path), 'seconds': report['seconds']}, indent=1), flush=True)
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
