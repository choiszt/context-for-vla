#!/usr/bin/env python3
"""CPU replay and image/state alignment audit; outputs candidates, never releases.

Run under an external finite timeout. A new environment is built per episode.
The input index identifies data; producer code cannot see future action targets.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import sys
import time

import h5py
import numpy as np


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data) + '\n')
    tmp.replace(path)


def replay(job):
    root, folder, row, graphics, max_frames, fixture_source = job
    root, folder = Path(root), Path(folder)
    output = folder / 'episodes' / ('episode_%06d.json' % row['episode_index'])
    # A completed result is only reusable for the same immutable code/input index.
    if output.exists():
        return json.loads(output.read_text())['audit']
    os.environ['MUJOCO_GL'] = 'osmesa'
    os.environ['PYOPENGL_PLATFORM'] = 'osmesa'
    os.environ['LP_NUM_THREADS'] = '1'
    libero = root / 'third_party/openpi/third_party/libero/libero/libero'
    os.environ['LIBERO_CONFIG_PATH'] = str(folder / 'libero-config')
    sys.path.insert(0, str(libero.parent.parent))
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle
    from posttrain_context import produce
    started = time.monotonic()
    eid = row['episode_index']
    source = np.load(folder / 'inputs' / ('episode_%06d.npz' % eid), allow_pickle=False)
    with h5py.File(row['raw_file'], 'r') as f:
        demo = f['data'][row['raw_demo']]
        initial = demo['states'][0]
        raw_actions = demo['actions'][()]
        raw_xml = demo.attrs['model_file']
    replay_actions = []
    for action in raw_actions:
        previous = replay_actions[-1] if replay_actions else None
        if np.linalg.norm(action[:-1]) < 1e-4 and (previous is None or action[-1] == previous[-1]):
            continue
        replay_actions.append(action)
    replay_actions = np.asarray(replay_actions)
    if not np.array_equal(replay_actions.astype(np.float32), source['actions']):
        raise ValueError('Full-precision source actions no longer match the pinned float32 targets')
    random.seed(0)
    np.random.seed(0)
    env = ControlEnv(bddl_file_name=str(libero / 'bddl_files' / row['suite'] / row['bddl']),
                     use_camera_obs=False, has_renderer=False, has_offscreen_renderer=True,
                     camera_heights=256, camera_widths=256)
    try:
        env.seed(0)
        env.reset()
        if fixture_source == 'raw_xml':
            import xml.etree.ElementTree as ET
            xml = ET.fromstring(raw_xml)
            for name in env.env.fixtures_dict:
                body_id = env.env.obj_body_id[name]
                body_name = env.sim.model.body_id2name(body_id)
                element = xml.find('.//body[@name="%s"]' % body_name)
                if element is None:
                    raise ValueError('Missing raw fixture body: ' + body_name)
                env.sim.model.body_pos[body_id] = np.fromstring(element.get('pos', '0 0 0'), sep=' ')
                env.sim.model.body_quat[body_id] = np.fromstring(element.get('quat', '1 0 0 0'), sep=' ')
        obs = env.set_init_state(initial)
        for _ in range(10):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        annotations, errors, image_checks = [], [], []
        count = min(len(source['actions']), max_frames) if max_frames else len(source['actions'])
        for i in range(count):
            state = np.r_[obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat']), obs['robot0_gripper_qpos']]
            errors.append(np.abs(state - source['state'][i]))
            ann = produce(env, obs)
            annotations.append(ann)
            if i in source['image_frames']:
                from PIL import Image
                j = list(source['image_frames']).index(i)
                for key, camera in [('image', 'agentview'), ('wrist_image', 'robot0_eye_in_hand')]:
                    # sim.render is OpenGL bottom-up; the published conversion rotates both axes.
                    rendered = env.sim.render(width=256, height=256, camera_name=camera)[::-1, ::-1].copy()
                    target = source[key][j]
                    if rendered.shape != target.shape:
                        raise ValueError('Image shape mismatch: ' + repr((rendered.shape, target.shape)))
                    diff = np.abs(rendered.astype(float) - target.astype(float))
                    crops = []
                    if key == 'image':
                        for name, uv in ann['policy_uv'].items():
                            x, y = [int(round(v * 255)) for v in uv]
                            if 0 <= x < 256 and 0 <= y < 256:
                                crops.append({'entity': name, 'mae': float(diff[max(0,y-16):min(256,y+17),max(0,x-16):min(256,x+17)].mean())})
                    image_checks.append({'frame': i, 'camera': camera, 'mae': float(diff.mean()), 'crops': crops})
                    if i == 0:
                        Image.fromarray(np.concatenate([target, rendered], axis=1)).save(folder / 'previews' / ('%06d-%s.png' % (eid,key)))
            obs, _, _, _ = env.step(replay_actions[i].tolist())
        error = np.asarray(errors)
        max_pos = float(np.linalg.norm(error[:, :3], axis=1).max())
        max_state = float(error.max())
        max_image = max((x['mae'] for x in image_checks), default=float('inf'))
        max_crop = max((x['mae'] for c in image_checks for x in c['crops']), default=0.0)
        # These are screening bounds, not proof of semantic annotation correctness.
        aligned = max_pos < 1e-4 and max_state < 1e-3 and max_image < 8 and max_crop < 15
        audit = {'episode_index': eid, 'frames': count, 'expected_frames': len(source['actions']),
                 'status': 'candidate_aligned' if aligned and count == len(source['actions']) else 'review_required',
                 'max_eef_error_m': max_pos, 'max_state_abs_error': max_state,
                 'max_image_mae': max_image, 'max_goal_crop_mae': max_crop,
                 'image_checks': image_checks, 'elapsed_s': time.monotonic()-started,
                 'final_success_diagnostic_only': bool(env.check_success()),
                 'instruction': row['instruction'], 'gpu_count': 0}
        atomic(output, {'audit': audit, 'annotations': annotations})
        return audit
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path, required=True)
    p.add_argument('--folder', type=Path, required=True)
    p.add_argument('--graphics', required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--one-per-task', action='store_true')
    p.add_argument('--max-frames', type=int, default=0)
    p.add_argument('--fixture-source', choices=['fresh', 'raw_xml'], default='fresh')
    p.add_argument('--episode-ids', help='Comma-separated diagnostic episode IDs')
    a = p.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', LP_NUM_THREADS='1')
    for name in ('episodes','previews','libero-config'):
        (a.folder / name).mkdir(exist_ok=True)
    libero = a.project_root / 'third_party/openpi/third_party/libero/libero/libero'
    (a.folder / 'libero-config/config.yaml').write_text(json.dumps({'benchmark_root': str(libero),
        'bddl_files': str(libero/'bddl_files'), 'init_states': str(libero/'init_files'),
        'assets': str(libero/'assets'), 'datasets': str(a.folder)}))
    rows = json.loads((a.folder/'episode-index.json').read_text())['episodes']
    if a.episode_ids:
        selected_ids = set(map(int, a.episode_ids.split(',')))
        rows = [row for row in rows if row['episode_index'] in selected_ids]
    if a.one_per_task:
        selected = {}
        for row in rows:
            selected.setdefault(row['instruction'], row)
        rows = list(selected.values())
    source_files = [Path(__file__), Path(__file__).with_name('posttrain_context.py')]
    identity = {'code': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
                'index_sha256': hashlib.sha256((a.folder/'episode-index.json').read_bytes()).hexdigest(),
                'max_frames': a.max_frames, 'fixture_source': a.fixture_source,
                'action_replay': 'original float64; verified equal to float32 training targets after cast'}
    identity_path = a.folder / 'replay-identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Replay identity changed; use a separate output folder')
    atomic(identity_path, identity)
    audits, failures = [], []
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = {pool.submit(replay, (str(a.project_root), str(a.folder), row, a.graphics, a.max_frames, a.fixture_source)): row for row in rows}
        for f in as_completed(jobs):
            try:
                result = f.result()
                audits.append(result)
                print(json.dumps({k: result[k] for k in ('episode_index','status','max_eef_error_m','max_image_mae','max_goal_crop_mae','elapsed_s')}), flush=True)
            except Exception as exc:
                failure = {'episode_index': jobs[f]['episode_index'], 'error': repr(exc)}
                failures.append(failure)
                print(json.dumps(failure), flush=True)
            atomic(a.folder/'replay-status.json', {'status': 'running', 'completed': len(audits), 'failed': failures,
                'total': len(rows), 'candidate_aligned': sum(x['status']=='candidate_aligned' for x in audits)})
    atomic(a.folder/'replay-status.json', {'status': 'finished_requires_review', 'completed': len(audits),
        'failed': failures, 'total': len(rows), 'candidate_aligned': sum(x['status']=='candidate_aligned' for x in audits)})
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
