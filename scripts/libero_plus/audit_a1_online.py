#!/usr/bin/env python3
"""Online-vs-offline byte check of the A1 action hint through the LIBERO-PRO / LIBERO-Plus runner of code bundle v6
(Context-for-VLA, 2026-10-26; the experiment record). Python 3.8 LIBERO sim runtime, CPU (OSMesa).

The runner module (scripts/libero_plus/run_perturbation_eval.py, extracted from the bundle, sha256 checked against the
bundle record) is imported, and every online text is ITS current_annotation(level, env, obs) + perturbation_text(level,
instruction, instruction, annotation): the calls run_episode makes. Per corpus demo, the environment is replayed as the
formats online audit does (OffScreenRenderEnv(bddl, 256 x 256), seed 0, reset, set_init_state(the demo's initial state),
10 settle steps, the demo's actions with no-ops dropped). At every frame:
  - online  A1 / L3 / L5 from the live simulator (A1: float32 gripper position, the runner's rule);
  - offline A1 / L3 / L5 = ladder_text.render over the corpus annotation (context_json) with eef_pos = state[i, :3];
  - release rows of ladder-20260926-v4 (prompts-A1 / -L3 / -L5, the A1 model's training text);
all three must be equal byte for byte, and the live annotation and state must equal the corpus.
Also recorded: how close each frame's offset is to the 2 cm naming threshold (A_MIN_M) on any axis, the mismatches among
those frames, and how many frames would differ if the gripper position were taken as float64 (the u1 LIBERO runner).
Writes <work>/a1-online-result.json; exit 0 only if every compared text, annotation and state agrees.
  MUJOCO_GL=osmesa /tmp/context-vla-runtime-20260918/sim/bin/python audit_a1_online.py --work DIR [--per-task 2]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import hashlib
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import tarfile
import time
import traceback

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
INDEX = ROOT / 'runs/preparation/posttrain-20260920/annotations-v1/episode-index.json'
CORPUS = ROOT / 'datasets/libero_context_regenerated/20260920-v1'
RELEASE = ROOT / 'datasets/ladder-20260926-v4'
BUNDLE = ROOT / 'runs/libplus-eval-bundle-v6'
LEVELS = ('A1', 'L3', 'L5')
NEAR = (1e-6, 1e-5, 1e-4, 1e-3)  # metres from the 2 cm threshold


def sha(data):
    return hashlib.sha256(data).hexdigest()


def extract_code(work):
    """The bundle's scripts/*.py and scripts/libero_plus/* (what the runner imports), checked against bundle.json."""
    code = work / 'code'
    record = json.loads((BUNDLE / 'bundle.json').read_text())
    with tarfile.open(BUNDLE / 'code.tar.gz', 'r:gz') as t:
        for m in t:
            top = m.name.startswith('scripts/') and m.name.count('/') == 1 and m.name.endswith('.py')
            if m.isfile() and (top or m.name.startswith('scripts/libero_plus/')):
                t.extract(m, str(code))
    for name, digest in record['changed_files'].items():
        if sha((code / name).read_bytes()) != digest:
            raise SystemExit('extracted %s differs from the bundle record' % name)
    return code, record


def gap_to_threshold(ann, instruction, lt):
    """Smallest | |offset_axis| - A_MIN_M | over the axes of the frame's target (None without a target)."""
    target = lt.action_target(instruction, ann)
    if target is None:
        return None
    return min(abs(abs(float(ann['world_xyz'][target][i]) - float(ann['eef_pos'][i])) - lt.A_MIN_M) for i in range(3))


def audit_episode(job):
    row, code, config_dir, start = job
    os.environ.update(MUJOCO_GL='osmesa', PYOPENGL_PLATFORM='osmesa', LP_NUM_THREADS='1',
                      LIBERO_CONFIG_PATH=str(config_dir))
    libero = ROOT / 'third_party/openpi/third_party/libero/libero/libero'
    for p in (str(libero.parent.parent), str(Path(code) / 'scripts'), str(Path(code) / 'scripts/libero_plus')):
        sys.path.insert(0, p)
    out = {'episode_index': row['episode_index'], 'instruction': row['instruction']}
    env = None
    try:
        import h5py
        import numpy as np
        from libero.libero.envs import OffScreenRenderEnv
        from robosuite.utils.transform_utils import quat2axisangle
        import run_perturbation_eval as R
        import ladder_text as lt
        if Path(R.__file__).resolve() != (Path(code) / 'scripts/libero_plus/run_perturbation_eval.py').resolve() or \
                Path(lt.__file__).resolve() != (Path(code) / 'scripts/ladder_text.py').resolve():
            raise RuntimeError('imported modules are not the bundle copies: %s %s' % (R.__file__, lt.__file__))
        ins = row['instruction']
        with h5py.File(row['raw_file'], 'r') as f:
            initial = f['data'][row['raw_demo']]['states'][0]
            raw = f['data'][row['raw_demo']]['actions'][()]
        actions = []
        for act in raw:
            previous = actions[-1] if actions else None
            if np.linalg.norm(act[:-1]) < 1e-4 and (previous is None or act[-1] == previous[-1]):
                continue
            actions.append(act)
        with h5py.File(CORPUS / 'episodes' / ('episode_%06d.h5' % row['episode_index']), 'r') as f:
            want_ann = [json.loads(x.decode() if isinstance(x, bytes) else x) for x in f['context_json'][()]]
            want_state = f['state'][()]
        if len(want_ann) != len(actions):
            raise RuntimeError('corpus frames %d != replay actions %d' % (len(want_ann), len(actions)))
        rel = {}
        for lv in LEVELS:
            strings = json.loads((RELEASE / ('prompts-%s.json' % lv)).read_text())
            index = np.load(RELEASE / ('prompts-%s.npy' % lv), mmap_mode='r')
            rel[lv] = [strings[int(index[start + k])] for k in range(len(actions))]
        env = OffScreenRenderEnv(bddl_file_name=str(libero / 'bddl_files' / row['suite'] / row['bddl']),
                                 camera_heights=256, camera_widths=256)
        env.seed(0)
        env.reset()
        obs = env.set_init_state(initial)
        for _ in range(10):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
        counts = {'frames': len(actions), 'texts_compared': 0, 'text_mismatches': 0, 'annotation_mismatches': 0,
                  'state_mismatches': 0, 'float64_rule_differs': 0, 'frames_with_target': 0,
                  'near': {str(t): 0 for t in NEAR}, 'near_mismatches': {str(t): 0 for t in NEAR}}
        min_gap, examples = None, []
        for i, act in enumerate(actions):
            ann = R.current_annotation('A1', env, obs)
            live = {k: v for k, v in ann.items() if k != 'eef_pos'}
            counts['annotation_mismatches'] += json.loads(json.dumps(live)) != want_ann[i]
            state = np.r_[obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat']), obs['robot0_gripper_qpos']]
            counts['state_mismatches'] += not np.array_equal(np.asarray(state, dtype=np.float32), want_state[i])
            off_ann = dict(want_ann[i], eef_pos=[float(v) for v in want_state[i][:3]])
            frame_bad = False
            for lv in LEVELS:
                on = R.perturbation_text(lv, ins, ins, ann if lv in R.NEEDS_ANNOTATION else None)
                off = lt.render(lv, ins, off_ann if lv in lt.STATE_LEVELS else None)
                counts['texts_compared'] += 1
                if not (on == off == rel[lv][i]):
                    counts['text_mismatches'] += 1
                    frame_bad = True
                    if len(examples) < 5:
                        examples.append({'frame': i, 'level': lv, 'online': on, 'offline': off, 'release': rel[lv][i]})
            f64 = dict(ann, eef_pos=[float(v) for v in obs['robot0_eef_pos']])
            counts['float64_rule_differs'] += lt.render('A1', ins, f64) != lt.render('A1', ins, ann)
            gap = gap_to_threshold(ann, ins, lt)
            if gap is not None:
                counts['frames_with_target'] += 1
                min_gap = gap if min_gap is None else min(min_gap, gap)
                for t in NEAR:
                    if gap < t:
                        counts['near'][str(t)] += 1
                        counts['near_mismatches'][str(t)] += frame_bad
            obs, _, _, _ = env.step(act.tolist())
        out.update(counts, min_gap_m=min_gap, examples=examples,
                   ok=(counts['text_mismatches'] == 0 and counts['annotation_mismatches'] == 0
                       and counts['state_mismatches'] == 0 and counts['texts_compared'] > 0))
    except Exception as e:  # noqa: BLE001
        out.update(ok=False, error='%s: %s' % (type(e).__name__, e), traceback=traceback.format_exc()[-2000:])
    finally:
        if env is not None:
            env.close()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--per-task', type=int, default=2)
    p.add_argument('--procs', type=int, default=4)
    p.add_argument('--episodes', default='', help='corpus episode indices (tests); default: --per-task demos per task')
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    code, record = extract_code(a.work)
    config = a.work / 'libero-config'
    config.mkdir(exist_ok=True)
    lib = ROOT / 'third_party/openpi/third_party/libero/libero/libero'
    (config / 'config.yaml').write_text(json.dumps({'benchmark_root': str(lib), 'bddl_files': str(lib / 'bddl_files'),
                                                    'init_states': str(lib / 'init_files'), 'assets': str(lib / 'assets'),
                                                    'datasets': str(a.work)}))
    rows = {r['episode_index']: r for r in json.loads(INDEX.read_text())['episodes']}
    eps = sorted(json.loads((RELEASE / 'episodes.json').read_text()), key=lambda e: e['start'])
    starts = {e['episode_index']: e['start'] for e in eps}
    picked, per = [], {}
    for e in eps:
        if per.get(e['instruction'], 0) < a.per_task:
            per[e['instruction']] = per.get(e['instruction'], 0) + 1
            picked.append(e['episode_index'])
    if a.episodes:
        picked = [int(x) for x in a.episodes.split(',') if x]
    t0 = time.time()
    with ProcessPoolExecutor(a.procs, mp_context=multiprocessing.get_context('spawn')) as pool:
        results = list(pool.map(audit_episode, [(rows[i], str(code), str(config), starts[i]) for i in picked]))
    for r in results:
        if not r.get('ok'):
            print('ISSUE', json.dumps({k: r.get(k) for k in ('episode_index', 'error', 'text_mismatches',
                                                              'annotation_mismatches', 'state_mismatches', 'examples')}))

    def total(key):
        return sum(r.get(key, 0) or 0 for r in results)
    gaps = [r['min_gap_m'] for r in results if r.get('min_gap_m') is not None]
    summary = {'levels': list(LEVELS), 'episodes': len(results), 'tasks': len({r['instruction'] for r in results}),
               'ok': sum(bool(r.get('ok')) for r in results), 'frames': total('frames'),
               'texts_compared': total('texts_compared'), 'text_mismatches': total('text_mismatches'),
               'annotation_mismatches': total('annotation_mismatches'), 'state_mismatches': total('state_mismatches'),
               'frames_with_target': total('frames_with_target'),
               'near_threshold_frames': {t: sum(r.get('near', {}).get(t, 0) for r in results) for t in map(str, NEAR)},
               'near_threshold_mismatches': {t: sum(r.get('near_mismatches', {}).get(t, 0) for r in results)
                                             for t in map(str, NEAR)},
               'min_gap_to_threshold_m': min(gaps) if gaps else None,
               'float64_rule_differs_frames': total('float64_rule_differs'),
               'bundle': str(BUNDLE), 'bundle_code_sha256': record['code_sha256'],
               'release': str(RELEASE), 'release_manifest_sha256': sha((RELEASE / 'manifest.json').read_bytes()),
               'seconds': round(time.time() - t0), 'results': results}
    summary['all_ok'] = summary['ok'] == summary['episodes'] > 0
    (a.work / 'a1-online-result.json').write_text(json.dumps(summary, indent=1))
    print('A1_ONLINE_%s %s' % ('PASS' if summary['all_ok'] else 'FAIL',
                               json.dumps({k: v for k, v in summary.items() if k != 'results'})))
    return 0 if summary['all_ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
