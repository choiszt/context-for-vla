#!/usr/bin/env python3
"""Validate a converted GR00T LIBERO ladder dataset against the ladder release (CPU, dev-host venv).

Checks (all reported in the JSON report):
  counts      episodes/frames per split and subset vs release manifest; info/episodes/parquet agree
  text        per-frame text of every condition column (and task_index / default language key) equals the
              release prompts-<L>.json[prompts-<L>.npy[row]] for ALL frames
  arrays      observation.state == state.npy and action == actions.npy for ALL frames (bit-exact)
  schema      dtypes, list lengths, timestamp = frame_index / fps, global index, episode_index
  views       each view's episode set, language-key resolution (GR00T loader logic), symlinks, stats.json
  videos      every mp4 decodes (PyAV) to exactly `length` frames, h264/yuv420p/256x256/20 fps
  pixels      sampled episodes: decoded frames vs corpus HDF5 (PSNR / MAE / max), frame-alignment check
  orientation agentview frame 0 vs the ladder eval runner's recorded policy input of the same task
  checksums   checksums.sha256
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
from concurrent.futures import ProcessPoolExecutor
import glob
import hashlib
import io
import json
import os
from pathlib import Path
import re

import numpy as np

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RELEASE = ROOT / 'datasets/ladder-20260926-v3'
LANG_KEY = 'annotation.human.action.task_description'
LIBERO_PANDA = {'state': ['x', 'y', 'z', 'roll', 'pitch', 'yaw', 'gripper'],
                'action': ['x', 'y', 'z', 'roll', 'pitch', 'yaw', 'gripper'],
                'video': ['image', 'wrist_image']}
CAMERAS = (('image', 0), ('wrist_image', 1))


def sha_file(path):
    d = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(16 << 20), b''):
            d.update(block)
    return d.hexdigest()


def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def fail(report, key, msg):
    report.setdefault('failures', []).append('%s: %s' % (key, msg))


def gr00t_language_column(modality, key=LANG_KEY):
    """LeRobotEpisodeLoader._load_parquet_data resolution of a language key to a parquet column."""
    subkey = key.replace('annotation.', '')
    return modality['annotation'][subkey].get('original_key', key)


def gr00t_stats(states, actions, timestamps):
    out = {}
    for k, x in (('observation.state', states), ('action', actions), ('timestamp', timestamps[:, None])):
        out[k] = {'mean': np.mean(x, axis=0), 'std': np.std(x, axis=0), 'min': np.min(x, axis=0),
                  'max': np.max(x, axis=0), 'q01': np.quantile(x, 0.01, axis=0), 'q99': np.quantile(x, 0.99, axis=0)}
    return out


def decode_video(path):
    import av
    c = av.open(str(path))
    s = c.streams.video[0]
    info = {'codec': s.codec_context.name, 'pix_fmt': s.codec_context.pix_fmt, 'width': s.codec_context.width,
            'height': s.codec_context.height, 'rate': float(s.average_rate) if s.average_rate else None,
            'container_frames': int(s.frames)}
    frames = [f.to_ndarray(format='rgb24') for f in c.decode(s)]
    c.close()
    return info, frames


def check_video(job):
    path, length = job
    info, frames = decode_video(path)
    info['decoded_frames'] = len(frames)
    info['ok'] = (len(frames) == length and info['container_frames'] == length and info['codec'] == 'h264'
                  and info['pix_fmt'] == 'yuv420p' and info['width'] == 256 and info['height'] == 256
                  and info['rate'] == 20.0)
    info['path'] = str(path)
    return info


def pixel_job(job):
    dataset, corpus, rel_h5, sha, i, length, video_paths = job
    import h5py
    raw = (Path(corpus) / rel_h5).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        return {'episode_index': i, 'error': 'corpus sha mismatch'}
    with h5py.File(io.BytesIO(raw), 'r') as f:
        images = f['image'][()]
    out = {'episode_index': i, 'length': length}
    for cam, view in CAMERAS:
        _, dec = decode_video(Path(dataset) / video_paths[cam])
        dec = np.stack(dec)
        src = images[:, view]
        d = dec.astype(np.float64) - src.astype(np.float64)
        mse = float(np.mean(d ** 2))
        per_frame = np.mean(d ** 2, axis=(1, 2, 3))
        # frame alignment: decoded frame t must be closer to source t than to t-1 / t+1
        align = 0
        for t in range(len(dec)):
            own = per_frame[t]
            for u in (t - 1, t + 1):
                if 0 <= u < len(src) and np.mean((dec[t].astype(np.float64) - src[u]) ** 2) < own:
                    align += 1
                    break
        out[cam] = {'psnr': 10 * np.log10(255 ** 2 / mse), 'mae': float(np.mean(np.abs(d))),
                    'max_abs_err': int(np.abs(d).max()), 'p99_abs_err': float(np.percentile(np.abs(d), 99)),
                    'worst_frame_psnr': float(10 * np.log10(255 ** 2 / per_frame.max())),
                    'misaligned_frames': align, 'mse': mse}
    return out


def corr(a, b):
    a = a.astype(np.float64).ravel(); b = b.astype(np.float64).ravel()
    a -= a.mean(); b -= b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--release', type=Path, default=RELEASE)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--pixel-per-task', type=int, default=1)
    p.add_argument('--eval-rows', default=str(ROOT / 'runs/lad0926-ctl-*-k29999-noctx-i00/eval-*/episodes.jsonl'))
    p.add_argument('--skip-checksums', action='store_true')
    p.add_argument('--report', type=Path, required=True)
    a = p.parse_args()
    if a.workers > 6:
        raise ValueError('Dev-host policy: at most 6 worker processes')
    import pandas as pd
    D = a.dataset
    rep = {'dataset': str(D)}
    man = json.loads((a.release / 'manifest.json').read_text())
    rel_eps = json.loads((a.release / 'episodes.json').read_text())
    files = {r['path']: r for r in json.loads((a.release / 'files.json').read_text())}
    state = np.load(a.release / 'state.npy', mmap_mode='r')
    actions = np.load(a.release / 'actions.npy', mmap_mode='r')
    info = json.loads((D / 'meta/info.json').read_text())
    eps = jsonl(D / 'meta/episodes.jsonl')
    tasks = jsonl(D / 'meta/tasks.jsonl')
    modality = json.loads((D / 'meta/modality.json').read_text())
    splits = json.loads((D / 'meta/splits.json').read_text())
    levels = sorted(splits['levels'])
    task_str = [t['task'] for t in tasks]
    if [t['task_index'] for t in tasks] != list(range(len(tasks))):
        fail(rep, 'meta', 'tasks.jsonl indices not 0..N-1')
    prompts = {L: (json.loads((a.release / ('prompts-%s.json' % L)).read_text()),
                   np.load(a.release / ('prompts-%s.npy' % L))) for L in levels}

    # ---------------------------------------------------------------- meta / counts
    if [e['episode_index'] for e in eps] != list(range(len(eps))):
        fail(rep, 'meta', 'episodes.jsonl not 0..N-1')
    smap = splits['episodes']
    if [s['episode_index'] for s in smap] != list(range(len(eps))):
        fail(rep, 'splits', 'episode list order')
    if sorted(s['release_position'] for s in smap) != list(range(len(rel_eps))):
        fail(rep, 'splits', 'release_position is not a permutation of the release')
    for s in smap:
        r = rel_eps[s['release_position']]
        if (r['episode_index'] != s['release_episode_index'] or [r['start'], r['end']] != s['release_rows']
                or r['instruction'] != s['instruction'] or r['role'] != s['role'] or sorted(r['subsets']) != sorted(s['subsets'])):
            fail(rep, 'splits', 'mapping mismatch at %d' % s['episode_index'])
    counts = {}
    for name in ['d100', 'd050', 'd025', 'd010', 'validation']:
        lo, hi = splits['ranges_half_open'][name]
        sel = smap[lo:hi]
        role = 'validation' if name == 'validation' else 'train'
        ok_members = all(x['role'] == role and (name == 'validation' or name in x['subsets']) for x in sel)
        n_all = sum(1 for x in smap if x['role'] == role and (name == 'validation' or name in x['subsets']))
        want = man['validation'] if name == 'validation' else man['subset_counts'][name]
        got = {'episodes': len(sel), 'frames': int(sum(e['length'] for e in eps[lo:hi]))}
        counts[name] = {'range': [lo, hi], **got, 'manifest': want, 'members_ok': ok_members and n_all == len(sel)}
        if got != {'episodes': want['episodes'], 'frames': want['frames']} or not counts[name]['members_ok']:
            fail(rep, 'counts', '%s %s vs manifest %s' % (name, got, want))
    total_frames = sum(e['length'] for e in eps)
    counts['all'] = {'episodes': len(eps), 'frames': total_frames, 'manifest': {'episodes': man['eligible_episodes'],
                                                                                'frames': man['frames']}}
    if (len(eps), total_frames) != (man['eligible_episodes'], man['frames']):
        fail(rep, 'counts', 'total')
    if (info['total_episodes'], info['total_frames'], info['total_tasks']) != (len(eps), total_frames, len(tasks)):
        fail(rep, 'counts', 'info.json totals')
    rep['counts'] = counts
    for k, keys in LIBERO_PANDA.items():
        if list(modality[k]) != keys:
            fail(rep, 'modality', '%s keys %s' % (k, list(modality[k])))
    rep['modality_default_language_column'] = gr00t_language_column(modality)

    # ---------------------------------------------------------------- parquet: schema, arrays, text (all frames)
    text_mismatch = {L: 0 for L in levels}
    text_mismatch['task_index'] = 0
    text_mismatch[LANG_KEY] = 0
    schema_err, array_err = 0, 0
    per_level_index = {L: np.empty(total_frames, dtype=np.int64) for L in levels}
    view_cols_seen = None
    for e, s in zip(eps, smap):
        i = e['episode_index']
        path = D / info['data_path'].format(episode_chunk=i // info['chunks_size'], episode_index=i)
        df = pd.read_parquet(path)
        if view_cols_seen is None:
            view_cols_seen = list(df.columns)
            rep['parquet_columns'] = view_cols_seen
            rep['parquet_dtypes'] = {c: str(t) for c, t in df.dtypes.items()}
        T = e['length']
        a0, b0 = s['release_rows']
        g0, g1 = s['index_range']
        st = np.stack(df['observation.state'].values)
        ac = np.stack(df['action'].values)
        ok = (len(df) == T and st.shape == (T, 8) and ac.shape == (T, 7) and st.dtype == np.float32
              and ac.dtype == np.float32 and isinstance(df['observation.state'].iloc[0], np.ndarray)
              and df['timestamp'].dtype == np.float32
              and np.array_equal(df['timestamp'].values, (np.arange(T) / info['fps']).astype(np.float32))
              and np.array_equal(df['frame_index'].values, np.arange(T))
              and (df['episode_index'].values == i).all()
              and np.array_equal(df['index'].values, np.arange(g0, g1)) and g1 - g0 == T)
        schema_err += not ok
        if not (np.array_equal(st, state[a0:b0]) and np.array_equal(ac, actions[a0:b0])):
            array_err += 1
        native = [task_str[x] for x in df['task_index'].values]
        text_mismatch['task_index'] += sum(x != s['instruction'] for x in native)
        text_mismatch[LANG_KEY] += sum(task_str[x] != s['instruction'] for x in df[LANG_KEY].values)
        for L in levels:
            strings, idx = prompts[L]
            col = df['annotation.human.cond_%s' % L].values
            want = [strings[j] for j in idx[a0:b0]]
            text_mismatch[L] += sum(task_str[x] != w for x, w in zip(col, want))
            per_level_index[L][g0:g1] = col
    rep['parquet'] = {'files': len(eps), 'schema_errors': schema_err, 'state_or_action_mismatch_episodes': array_err,
                      'frames_checked': total_frames, 'text_mismatched_frames': text_mismatch}
    if schema_err or array_err or any(text_mismatch.values()):
        fail(rep, 'parquet', json.dumps(rep['parquet']))
    l0 = sorted({task_str[x] for x in per_level_index['L0']}) if 'L0' in levels else None
    rep['L0_strings'] = l0

    # ---------------------------------------------------------------- views
    views = {}
    for vdir in sorted((D / 'views').iterdir()):
        v = vdir.name
        cond, sub = v.rsplit('-', 1)
        sub_name = 'validation' if sub == 'val' else sub
        lo, hi = splits['ranges_half_open'][sub_name]
        vm = json.loads((vdir / 'meta/modality.json').read_text())
        col = gr00t_language_column(vm)
        veps = jsonl(vdir / 'meta/episodes.jsonl')
        vinfo = json.loads((vdir / 'meta/info.json').read_text())
        vtasks = [t['task'] for t in jsonl(vdir / 'meta/tasks.jsonl')]
        links_ok = all(os.readlink(vdir / k) == '../../' + k and (vdir / k).resolve() == (D / k).resolve()
                       for k in ('data', 'videos'))
        ep_ok = [x['episode_index'] for x in veps] == list(range(lo, hi)) and all(
            x['length'] == eps[x['episode_index']]['length'] for x in veps)
        rows = np.concatenate([np.arange(*smap[k]['index_range']) for k in range(lo, hi)])
        rel_rows = np.concatenate([np.arange(*smap[k]['release_rows']) for k in range(lo, hi)])
        L = col.replace('annotation.human.cond_', '')
        strings, idx = prompts[cond]
        text_ok = (col == 'annotation.human.cond_%s' % cond and vtasks == task_str
                   and all(task_str[x] == strings[j] for x, j in zip(per_level_index[L][rows], idx[rel_rows])))
        st = np.asarray(state[rel_rows], dtype=np.float32)
        ac = np.asarray(actions[rel_rows], dtype=np.float32)
        ts = np.concatenate([(np.arange(smap[k]['length']) / info['fps']).astype(np.float32) for k in range(lo, hi)])
        want = gr00t_stats(st, ac, ts)
        got = json.loads((vdir / 'meta/stats.json').read_text())
        stats_ok = all(np.allclose(np.asarray(got[k][q], dtype=np.float64), want[k][q], rtol=1e-6, atol=1e-7)
                       for k in want for q in want[k])
        info_ok = (vinfo['total_episodes'] == hi - lo and vinfo['total_frames'] == len(rows)
                   and (vdir / 'meta/relative_stats.json').read_text() == '{}')
        views[v] = {'language_column': col, 'episodes': hi - lo, 'frames': int(len(rows)), 'episode_set_ok': ep_ok,
                    'text_ok': text_ok, 'symlinks_ok': links_ok, 'stats_ok': stats_ok, 'info_ok': info_ok}
        if not (ep_ok and text_ok and links_ok and stats_ok and info_ok):
            fail(rep, 'views', '%s %s' % (v, views[v]))
    rep['views'] = views
    root_stats = json.loads((D / 'meta/stats.json').read_text())
    all_rows = np.concatenate([np.arange(*s['release_rows']) for s in smap])
    ts = np.concatenate([(np.arange(s['length']) / info['fps']).astype(np.float32) for s in smap])
    want = gr00t_stats(np.asarray(state[all_rows]), np.asarray(actions[all_rows]), ts)
    rep['root_stats_ok'] = all(np.allclose(np.asarray(root_stats[k][q], dtype=np.float64), want[k][q], rtol=1e-6,
                                           atol=1e-7) for k in want for q in want[k])
    rep['root_relative_stats_ok'] = (D / 'meta/relative_stats.json').read_text() == '{}'
    if not rep['root_stats_ok'] or not rep['root_relative_stats_ok']:
        fail(rep, 'stats', 'root stats.json / relative_stats.json')

    # ---------------------------------------------------------------- videos: every file decodes fully
    jobs = []
    for e in eps:
        i = e['episode_index']
        for cam, _ in CAMERAS:
            rel = info['video_path'].format(episode_chunk=i // info['chunks_size'], video_key='observation.images.' + cam,
                                            episode_index=i)
            jobs.append((D / rel, e['length']))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        res = list(pool.map(check_video, jobs, chunksize=8))
    bad = [r for r in res if not r['ok']]
    rep['videos'] = {'files': len(res), 'frames_decoded': int(sum(r['decoded_frames'] for r in res)),
                     'bad': bad[:5], 'n_bad': len(bad),
                     'bytes': int(sum(Path(j[0]).stat().st_size for j in jobs)),
                     'format': {k: res[0][k] for k in ('codec', 'pix_fmt', 'width', 'height', 'rate')}}
    if bad:
        fail(rep, 'videos', '%d bad' % len(bad))

    # ---------------------------------------------------------------- pixels vs corpus (sampled episodes)
    corpus = Path(man['corpus'])
    pick, seen = [], {}
    for s in smap:  # first k episodes of every task in dataset order, plus the first validation episode per suite
        key = s['task_id']
        if seen.get(key, 0) < a.pixel_per_task:
            seen[key] = seen.get(key, 0) + 1
            pick.append(s)
    for suite in sorted({s['suite'] for s in smap}):
        pick.append(next(s for s in smap if s['role'] == 'validation' and s['suite'] == suite))
    pjobs = []
    for s in pick:
        h5 = rel_eps[s['release_position']]['h5']
        i = s['episode_index']
        vp = {cam: info['video_path'].format(episode_chunk=i // info['chunks_size'], video_key='observation.images.' + cam,
                                             episode_index=i) for cam, _ in CAMERAS}
        pjobs.append((str(D), str(corpus), h5, files[h5]['sha256'], i, s['length'], vp))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        pres = list(pool.map(pixel_job, pjobs))
    summ = {}
    for cam, _ in CAMERAS:
        rows = [r[cam] for r in pres if cam in r]
        fr = np.asarray([r['length'] for r in pres if cam in r], dtype=np.float64)
        mse = np.asarray([x['mse'] for x in rows])
        summ[cam] = {'episodes': len(rows), 'frames': int(fr.sum()),
                     'psnr_db': float(10 * np.log10(255 ** 2 / (np.sum(mse * fr) / fr.sum()))),
                     'mae': float(np.sum(np.asarray([x['mae'] for x in rows]) * fr) / fr.sum()),
                     'min_episode_psnr_db': float(min(x['psnr'] for x in rows)),
                     'worst_frame_psnr_db': float(min(x['worst_frame_psnr'] for x in rows)),
                     'max_abs_err': int(max(x['max_abs_err'] for x in rows)),
                     'mean_p99_abs_err': float(np.mean([x['p99_abs_err'] for x in rows])),
                     'misaligned_frames': int(sum(x['misaligned_frames'] for x in rows))}
        if summ[cam]['misaligned_frames'] or summ[cam]['psnr_db'] < 35:
            fail(rep, 'pixels', '%s %s' % (cam, summ[cam]))
    errors = [r for r in pres if 'error' in r]
    if errors:
        fail(rep, 'pixels', str(errors[:3]))
    rep['pixels'] = summ

    # ---------------------------------------------------------------- orientation vs ladder eval runner input
    from PIL import Image
    rows = []
    for f in sorted(glob.glob(a.eval_rows)):
        for r in jsonl(f):
            if r.get('artifact_complete') and r.get('video'):
                r['_video'] = str(Path(f).parent / r['video'])
                rows.append(r)
    by_task = {}
    for r in rows:
        by_task.setdefault(r['instruction'], r)
    orient = []
    for instr, r in sorted(by_task.items()):
        s = next((x for x in smap if x['instruction'] == instr), None)
        if s is None or not Path(r['_video']).is_file():
            continue
        _, ev = decode_video(r['_video'])
        ev0 = ev[0]
        i = s['episode_index']
        _, ours = decode_video(D / info['video_path'].format(episode_chunk=i // info['chunks_size'],
                                                             video_key='observation.images.image', episode_index=i))
        o = np.asarray(Image.fromarray(ours[0]).resize(ev0.shape[1::-1], Image.BILINEAR))
        cands = {'as_stored': o, 'rot180': o[::-1, ::-1], 'flip_ud': o[::-1], 'flip_lr': o[:, ::-1]}
        c = {k: corr(v, ev0) for k, v in cands.items()}
        orient.append({'instruction': instr, 'eval_video': r['_video'], 'eval_frame_shape': list(ev0.shape),
                       'dataset_episode': i, 'corr': c, 'best': max(c, key=c.get)})
    rep['orientation'] = {'pairs': len(orient), 'as_stored_best': sum(o['best'] == 'as_stored' for o in orient),
                          'median_corr': {k: float(np.median([o['corr'][k] for o in orient])) for k in
                                          ('as_stored', 'rot180', 'flip_ud', 'flip_lr')} if orient else None,
                          'details': orient}
    if not orient or rep['orientation']['as_stored_best'] != len(orient):
        fail(rep, 'orientation', 'as_stored not best for all pairs')

    # ---------------------------------------------------------------- checksums
    if not a.skip_checksums:
        lines = (D / 'checksums.sha256').read_text().splitlines()
        jobs = [(l[:64], D / l[66:]) for l in lines]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            got = list(pool.map(sha_file, [p for _, p in jobs], chunksize=16))
        bad = [str(p) for (h, p), g in zip(jobs, got) if h != g]
        rep['checksums'] = {'files': len(jobs), 'mismatched': bad[:5], 'n_mismatched': len(bad)}
        if bad:
            fail(rep, 'checksums', '%d mismatched' % len(bad))
    rep['passed'] = not rep.get('failures')
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(rep, indent=1, default=float) + '\n')
    brief = {k: rep[k] for k in ('passed', 'counts', 'parquet', 'pixels', 'L0_strings', 'root_stats_ok',
                                 'root_relative_stats_ok') if k in rep}
    brief['videos'] = {k: rep['videos'][k] for k in ('files', 'frames_decoded', 'n_bad', 'bytes', 'format')}
    brief['views_ok'] = all(all(x for k, x in v.items() if k.endswith('_ok')) for v in views.values())
    brief['orientation'] = {k: rep['orientation'][k] for k in ('pairs', 'as_stored_best', 'median_corr')}
    brief['checksums'] = rep.get('checksums', {}).get('n_mismatched')
    brief['failures'] = rep.get('failures', [])
    print(json.dumps(brief, indent=1, default=float))


if __name__ == '__main__':
    main()
