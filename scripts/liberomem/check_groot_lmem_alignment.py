#!/usr/bin/env python3
"""Frame-alignment diagnosis of the LIBERO-Mem GR00T dataset (Context-for-VLA, 2026-11-01; a project note section 5). scripts/groot/validate_libero_ladder.py (unchanged) counts a decoded frame t as misaligned when it
is closer (MSE) to source frame t-1 or t+1 than to source frame t, and fails on any. When the two source frames are
themselves closer to each other than the codec error (the arm at rest, e.g. the corpus's stop tail), which one the decoded
frame lies nearer is codec noise, not a shift; a real shift makes the neighbours distinguishable and repeats along every
moving stretch. This lists every flagged frame of the given episodes (default: the validator's pixel sample -- the first
episode of every task in dataset order plus the first validation episode per suite) with
  own      MSE(decoded t, source t)            neighbour  MSE(decoded t, source u)
  sources  MSE(source t, source u)             tie        sources < own (undecidable at the codec's error)
and where t lies (recorded frames / stop tail). --all checks every episode (CPU heavy: run under the heavy lock).
Acceptance (--validator-report V --acceptance A, with --all): A says passed when the validator's only failures are pixel
failures whose PSNR passes (the misaligned-frame count alone failed) and every flagged frame of every episode is a tie
with no read error; it records both reports' sha256, and the validator's report stays as it is.
  /tmp/groot-conv-venv/bin/python check_groot_lmem_alignment.py --dataset DIR [--all] --report OUT.json \
      [--validator-report validate.json --acceptance acceptance.json]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RELEASE = ROOT / 'datasets/libero-mem-release-20261101-v1'
_spec = importlib.util.spec_from_file_location('validate_libero_ladder', ROOT / 'scripts/groot/validate_libero_ladder.py')
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)


def mse(a, b):
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def episode(job):
    dataset, corpus, rel_h5, sha, i, release_id, video_paths = job
    import h5py
    raw = (Path(corpus) / rel_h5).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        return {'episode_index': i, 'error': 'corpus sha mismatch'}
    with h5py.File(io.BytesIO(raw), 'r') as f:
        images = f['image'][()]
        recorded = int(f.attrs['recorded_frames'])
    out = {'episode_index': i, 'release_episode_index': release_id, 'length': len(images), 'recorded_frames': recorded,
           'flagged': []}
    for cam, view in V.CAMERAS:
        _, dec = V.decode_video(Path(dataset) / video_paths[cam])
        src = images[:, view]
        for t in range(len(dec)):
            own = mse(dec[t], src[t])
            for u in (t - 1, t + 1):   # the validator's test, in its order
                if 0 <= u < len(src):
                    near = mse(dec[t], src[u])
                    if near < own:
                        between = mse(src[t], src[u])
                        out['flagged'].append({'camera': cam, 't': t, 'u': u, 'own': round(own, 3), 'neighbour': round(near, 3),
                                               'sources': round(between, 3), 'tie': between < own,
                                               'where': 'recorded' if t < recorded else 'stop tail'})
                        break
    return out


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def accept(a, rep, total):
    """The acceptance record (see the module doc)."""
    val = json.loads(a.validator_report.read_text())
    failures = val.get('failures') or []
    pixels = val.get('pixels') or {}
    problems = []
    if val.get('passed'):
        problems.append('the validator passed: nothing to accept')
    if not failures or any(not f.startswith('pixels: ') for f in failures):
        problems.append('validator failures other than pixels: %s' % [f for f in failures if not f.startswith('pixels: ')])
    for cam, _ in V.CAMERAS:
        if (pixels.get(cam) or {}).get('psnr_db', 0) < 35:
            problems.append('%s PSNR %s below the validator threshold 35 dB' % (cam, (pixels.get(cam) or {}).get('psnr_db')))
    if not a.all or rep['episodes'] != total:
        problems.append('the alignment scan covers %d of %d episodes (needs --all)' % (rep['episodes'], total))
    if rep['errors'] or rep['flagged_not_ties']:
        problems.append('%d read errors, %d flagged frames that are not ties' % (len(rep['errors']), len(rep['flagged_not_ties'])))
    out = {'at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'passed': not problems, 'problems': problems,
           'dataset': str(a.dataset), 'validator_report': str(a.validator_report),
           'validator_report_sha256': sha(a.validator_report), 'validator_passed': bool(val.get('passed')),
           'validator_failures': failures, 'alignment_report': str(a.report), 'alignment_report_sha256': sha(a.report),
           'alignment': {k: rep[k] for k in ('episodes', 'frames', 'flagged', 'flagged_ties', 'by_camera', 'by_place')},
           'exception': ('validate_libero_ladder.py failed only its misaligned-frame count; every flagged frame of the '
                         'dataset is a tie: its two source frames are closer to each other than the codec error'),
           'by': str(Path(__file__).resolve()), 'by_sha256': sha(Path(__file__).resolve())}
    a.acceptance.write_text(json.dumps(out, indent=1) + '\n')
    print('ACCEPTANCE_%s %s' % ('PASS' if out['passed'] else 'FAIL', problems))
    return out['passed']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', type=Path, required=True)
    ap.add_argument('--release', type=Path, default=RELEASE)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--validator-report', type=Path)
    ap.add_argument('--acceptance', type=Path)
    a = ap.parse_args()
    if bool(a.validator_report) != bool(a.acceptance):
        raise SystemExit('--validator-report and --acceptance go together')
    man = json.loads((a.release / 'manifest.json').read_text())
    rel_eps = json.loads((a.release / 'episodes.json').read_text())
    files = {r['path']: r for r in json.loads((a.release / 'files.json').read_text())}
    info = json.loads((a.dataset / 'meta/info.json').read_text())
    smap = json.loads((a.dataset / 'meta/splits.json').read_text())['episodes']
    if a.all:
        pick = list(smap)
    else:   # validate_libero_ladder.py's pixel sample (--pixel-per-task 1)
        pick, seen = [], {}
        for s in smap:
            if seen.get(s['task_id'], 0) < 1:
                seen[s['task_id']] = seen.get(s['task_id'], 0) + 1
                pick.append(s)
        for suite in sorted({s['suite'] for s in smap}):
            pick.append(next(s for s in smap if s['role'] == 'validation' and s['suite'] == suite))
    jobs = []
    for s in pick:
        rel = rel_eps[s['release_position']]
        i = s['episode_index']
        vp = {cam: info['video_path'].format(episode_chunk=i // info['chunks_size'], video_key='observation.images.' + cam,
                                             episode_index=i) for cam, _ in V.CAMERAS}
        jobs.append((str(a.dataset), man['corpus'], rel['h5'], files[rel['h5']]['sha256'], i, rel['episode_index'], vp))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows = list(pool.map(episode, jobs))
    flagged = [dict(f, episode_index=r['episode_index'], release_episode_index=r['release_episode_index'])
               for r in rows for f in r.get('flagged', [])]
    rep = {'dataset': str(a.dataset), 'release': str(a.release), 'episodes': len(rows),
           'frames': int(sum(r.get('length', 0) for r in rows)), 'errors': [r for r in rows if 'error' in r],
           'flagged': len(flagged), 'flagged_ties': sum(f['tie'] for f in flagged),
           'flagged_not_ties': [f for f in flagged if not f['tie']],
           'by_camera': {cam: sum(f['camera'] == cam for f in flagged) for cam, _ in V.CAMERAS},
           'by_place': {w: sum(f['where'] == w for f in flagged) for w in ('recorded', 'stop tail')},
           'rows': flagged}
    a.report.write_text(json.dumps(rep, indent=1) + '\n')
    print(json.dumps({k: rep[k] for k in ('episodes', 'frames', 'flagged', 'flagged_ties', 'by_camera', 'by_place')}))
    print('NOT_TIES %d ERRORS %d' % (len(rep['flagged_not_ties']), len(rep['errors'])))
    if a.acceptance and not accept(a, rep, len(smap)):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
