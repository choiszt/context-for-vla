"""NEO-VLA data side, part 2: one run's data as a VLAKit RobotDataset.

VLAKit assembles every training sample in RobotDataset.sample_fields (history step and dropout, state noise, reference
frame, unit and gripper conversion, rotation into the reference camera, normalisation, masks). This module keeps that
code path whole and changes four things only, by subclassing:
  open_reader      our releases through scripts/neo/cvla_neo_reader.py (VLAKit's EpisodeReader surface), one reader
                   per manifest directory over the run's kept episodes;
  draw             index i of the run = pi0.5's stream sample i (LadderDataset / W1Dataset identity) -> its directory,
                   kept episode and step: the rows of the other five families (VLAKit's own draws would sample anew);
  _prompt          the condition's prompt string of that row (pi0.5's, verbatim) inside NEO's own head and tail
                   (render_prompt: frequency, embodiment clause, frame clause, "Instruction: "); VLAKit's prompt cache
                   holds one text per episode, which per-step texts (progress, memory) cannot use;
  _prompt_records  the (head, tail) pairs the trained stamp lists (trained_summary), one per kept episode.

build() writes the corpus the parent class reads: manifests/<corpus>.json (schema 3), metadata/<corpus>/embodiments.json
(stage2's header verbatim, stage_libero's libero_franka_sim entry, one record per directory) and the small tables under
processed/<corpus>/ (episode starts, LIBERO base offsets, scene-camera poses, the wrist mount). No frames or arrow files
are written: the reader serves them from the releases.

LIBERO: one directory per suite, since NEO's unit factors are per suite (stage_libero/eval.json "units"; a fit of the
end-effector motion on our release reproduces them within 0.5-7 %). LIBERO-Mem: one
directory, translation factor fitted the same way (1.2371 cm/unit); its actions command no rotation (a[3:6] == 0 on
every row), so it is a translation_only directory like the OXE ones (drot untrained, the server returns none, the client
sends 0). State: robot0_eef_pos (world) minus the scene's base offset, rotation vector state[3:6] (rotvec3, robosuite
quat2axisangle), aperture robot0_gripper_qpos[0] (0.04 open .. 0 closed, eval.json); no joints in our corpus (masked).
Cameras: agentview (slot 0, pose per scene, kind episode) and the wrist (slot 1, mounted: R_base<-cam = R_base<-ee . C),
both from the NEO geometry tables, intrinsics as eval.json (256 grid; frames are 224 after the runner's
resize_with_pad and NEO rescales intrinsics onto the realised tile).
"""
from __future__ import annotations

import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import json
import os
import sys
from pathlib import Path

import numpy as np

VERSION = 'neo-data-v1'
CORPUS = 'cvla'
CANVAS = {'cell': [256, 352], 'short_side': 256, 'token': 32}
TEMPLATE = 'config/prompt_template/policy.yaml'
FRAME_CLAUSE = {'camera': "Each arm's frame token names the frame that arm's actions and extrinsics are written in.",
                'robot': 'Actions are expressed in the robot base frame.'}
LIBERO_KEY = 'libero_franka_sim'
LIBERO_CLAUSE = 'The robot is a Franka Emika Panda in robosuite simulation with a parallel gripper.'
# LIBERO-Mem (fitted on the LIBERO-Mem release, 322,877 training rows, R^2 0.93);
# no rotation command in its demonstrations, the rotation factor is libero_goal's (same kitchen scene and controller)
LIBERO_MEM_UNITS = {'translation_cm_per_unit': [1.2371, 1.2371, 1.2371], 'rotation_rad_per_unit': 0.1025}
VIEW = {'agentview': {'slot': 0, 'role': 'exterior', 'noun': 'the scene camera', 'camera': 'scene'},
        'eye_in_hand': {'slot': 1, 'role': 'wrist', 'noun': 'the wrist camera', 'camera': 'wrist'}}
FRAME_SIZE = 224


def _vlakit(root):
    root = str(root)
    if root not in sys.path:
        sys.path.insert(0, root)


def _save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.tmp')
    if isinstance(data, np.ndarray):
        with open(tmp, 'wb') as f:
            np.save(f, data)
    else:
        tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def libero_directories(reader, env, eval_json):
    """[(name, suite, positions, units)] in a fixed order: one per suite present in the run's kept episodes."""
    suites = sorted({s for s, _ in reader.tasks})
    out = []
    for suite in suites:
        positions = [i for i, (s, _) in enumerate(reader.tasks) if s == suite]
        if env == 'liberomem':
            units, name = LIBERO_MEM_UNITS, 'libero_cvla_mem_lerobot'
        else:
            units = eval_json['units'][suite]
            name = 'libero_cvla_%s_lerobot' % suite.replace('libero_', '')
        out.append((name, suite, positions, units))
    return out


def build(run, out_root, *, vlakit_root, weights_dir, geometry_dir, reader=None):
    """Write the corpus of one run under out_root; returns {manifest, normaliser, directories}."""
    _vlakit(vlakit_root)
    from neo_vla.data import embodiment as emb_mod
    from neo_vla.data import images
    import cvla_neo_reader as nr
    out_root, weights_dir, geometry_dir = Path(out_root), Path(weights_dir), Path(geometry_dir)
    env = run['env']
    if env in ('robomme', 'robocasa'):
        return build_w1(run, out_root, vlakit_root=vlakit_root, weights_dir=weights_dir, geometry_dir=geometry_dir,
                        reader=reader)
    if env not in ('libero', 'liberomem'):
        raise NotImplementedError('no NEO corpus for env %r' % env)
    reader = reader or nr.make_reader(env, run['data'], run['condition'], run['subset'], run.get('seed', 0))
    eval_json = json.loads((weights_dir / 'stage_libero' / 'eval.json').read_text())
    geometry = json.loads((geometry_dir / ('libero.json' if env == 'libero' else 'liberomem.json')).read_text())
    tasks = {t['key']: t for t in geometry['tasks']}
    # LIBERO: the release's task_id is not the benchmark's index inside the suite (libero_10 has ids past 9); the 40
    # instructions are distinct, so a release episode finds its geometry task by suite and instruction
    by_instruction = {(t.get('suite'), t['instruction'].strip().lower()): t for t in geometry['tasks']}
    C = np.asarray(geometry['wrist_mount']['C'], dtype=np.float64)
    intr = {c['name']: c['intrinsics'] for c in eval_json['cameras']}
    gripper = eval_json['arms'][0]['gripper']
    tile = images.snap_grid((FRAME_SIZE, FRAME_SIZE), short_side=CANVAS['short_side'], token=CANVAS['token'],
                            cell=tuple(CANVAS['cell']))
    grid = [tile.grid_h, tile.grid_w]
    proc = 'processed/%s' % CORPUS
    total_rows = int(reader.episode_starts[-1])
    entries, records, directories = [], {}, []
    for name, suite, positions, units in libero_directories(reader, env, eval_json):
        lengths = np.asarray([reader.kept_ends[p] - reader.kept_starts[p] for p in positions], dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        offsets, scene = [], []
        for p in positions:
            s, tid = reader.tasks[p]
            if env == 'liberomem':   # task_id 0-9 = task_no - 1 = the geometry's libero_mem/<task_index>
                t = tasks['libero_mem/%d' % tid]
            else:
                t = by_instruction.get((s, reader.instructions[p].strip().lower()))
                if t is None:
                    raise ValueError('no geometry task for %s %r' % (s, reader.instructions[p]))
            offsets.append(t['base_offset_m'])
            scene.append(t['scene_camera']['R_base_from_cam_opencv'])
        files = {'episode_starts': '%s/episode_starts/%s.npy' % (proc, name),
                 'base_offset': '%s/base_offset/%s.npy' % (proc, name),
                 'scene': '%s/extrinsics/%s.0.npy' % (proc, name),
                 'wrist': '%s/extrinsics/%s.1.npy' % (proc, name)}
        _save(out_root / files['episode_starts'], starts)
        _save(out_root / files['base_offset'], np.asarray(offsets, dtype=np.float64))
        _save(out_root / files['scene'], np.asarray(scene, dtype=np.float64))
        _save(out_root / files['wrist'], np.repeat(C[None], len(positions), axis=0))
        translation_only = env == 'liberomem'
        views = []
        for key in ('agentview', 'eye_in_hand'):
            v = VIEW[key]
            fx, fy, cx, cy, w, h = intr[v['camera']]
            views.append({
                'key': key, 'role': v['role'], 'slot': v['slot'], 'prompt_noun': v['noun'],
                'arm_slot': 0 if key == 'eye_in_hand' else None, 'shape': [FRAME_SIZE, FRAME_SIZE], 'grid': grid,
                'intrinsics': {'kind': 'constant', 'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy, 'width': int(w),
                               'height': int(h), 'provenance': 'vendor', 'path': None, 'path_source': None},
                'extrinsics': ({'kind': 'mounted', 'path': files['wrist'], 'frame': 'end_effector_from_camera',
                                'key': 'rotation_end_effector_from_camera',
                                'note': 'C of $CVLA_ROOT/datasets/neo-geometry-20261107 (robot0_eye_in_hand on '
                                        'robot0_right_hand, OpenCV axes); the loader composes R_base<-ee . C'}
                               if key == 'eye_in_hand' else
                               {'kind': 'episode', 'path': files['scene'], 'frame': 'base_from_camera',
                                'key': 'rotation_base_from_camera',
                                'note': 'agentview R_base<-cam (OpenCV axes, cam_xmat . diag(1,-1,-1)) of the episode '
                                        "scene, $CVLA_ROOT/datasets/neo-geometry-20261107; images are the raw buffer "
                                        "turned 180 degrees (upright, mirrored), as stage_libero's client pairs them"}),
            })
        entry = {
            'name': name, 'path': 'cvla/%s' % name, 'source': 'libero', 'source_id': 3,
            'weight': round(float(lengths.sum()) / total_rows, 12), 'episodes': len(positions),
            'rows': int(lengths.sum()), 'frame_ref': 'camera:1', 'views': views,
            'arms': [{'name': 'single', 'slot': 0, 'hand': None, 'joints': None,
                      'state': {'position_at': 0, 'rotation_at': 3, 'rotation_kind': 'rotvec3', 'position_unit': 'm',
                                'gripper': {'column': 6, 'raw_open': gripper['raw_open'],
                                            'raw_closed': gripper['raw_closed']},
                                'base_offset': {'kind': 'episode', 'path': files['base_offset']},
                                'provenance': 'Context-for-VLA release state [robot0_eef_pos (world, m), '
                                              'quat2axisangle(robot0_eef_quat), robot0_gripper_qpos (2)]; the '
                                              "scene's base offset is subtracted per episode; aperture qpos[0], "
                                              "stage_libero eval.json raw values"}}],
            'action': {'arms': [{'dpos': [0, 1, 2], 'drot': [3, 4, 5], 'gripper': [6]}], 'base': None,
                       'flat_dim': 7,
                       'gripper': {'method': 'declared', 'raw_open': -1.0, 'raw_closed': 1.0},
                       'rotation': 'translation_only' if translation_only else 'rotate',
                       'rotation_delta_frame': 'none' if translation_only else 'spatial',
                       'rotation_rad_per_unit': float(units['rotation_rad_per_unit']), 'rotation_source': None,
                       'translation_cm_per_unit': [float(x) for x in units['translation_cm_per_unit']],
                       'valid_column': None},
            'body': None,
            'columns': {'action': 'action', 'state': 'observation.state', 'body': None, 'body_command': None,
                        'hand': None, 'joints': None, 'joints_command': None},
            'sidecar': None,
            'cache': {'arrow': 'unused-by-cvla-reader', 'frames': 'unused-by-cvla-reader'},
            'common_base_frame': False, 'control_hz': 20.0, 'control_hz_method': 'declared',
            'control_hz_evidence': 'robosuite control_freq 20 (stage_libero eval.json control_hz 20.0)',
            'embodiment': {'key': LIBERO_KEY, 'kind': 'constant'},
            'episode_starts': files['episode_starts'], 'trajectory_weights': None,
            'history': {'blocked': []},
            'prompt': {'embodiment_clauses': {LIBERO_KEY: LIBERO_CLAUSE}, 'frame_clause': dict(FRAME_CLAUSE)},
        }
        entries.append(entry)
        record = dict(emb_mod.record_from_manifest(entry))
        joints, ee, hand = [False] * 7, [True, True, True] + [not translation_only] * 3 + [True], [False] * 12
        record.update({
            'columns': [joints + ee + hand], 'state_dims': [[False] * 7 + [True] * 10 + [False] * 12],
            'constant': [[False] * 10 + [translation_only] * 3 + [False] * 13],
            'body_columns': [False] * 8, 'body_state_dims': [False] * 8, 'dead_dims': {},
            'drot': 'none' if translation_only else 'spatial', 'history_blocked': 0})
        records[name] = record
        directories.append({'name': name, 'suite': suite, 'positions': positions})
    manifest = {
        'schema_version': 3, 'corpus': CORPUS, 'canvas': dict(CANVAS),
        'prompt': {'template': TEMPLATE, 'cache': '%s/prompt-unused' % proc,
                   'stamp': {'template_name': 'neo', 'tokenizer_id': 'neo-2b',
                             'max_text_tokens': int(run.get('max_text_tokens', 256)), 'prefix_layout': 'native',
                             'n_views': 3, 'intrinsics_mode': 'tokens'}},
        'datasets': entries,
        'provenance': {'schema_version': 3, 'tool': 'scripts/neo/cvla_neo_data.py', 'tool_version': VERSION,
                       'git_commit': 'none (Context-for-VLA scripts; md5s in the run receipt)',
                       'inputs': {'run': run.get('run_id'), 'env': env, 'condition': run['condition'],
                                  'subset': run['subset'], 'data': run['data'],
                                  'geometry': str(geometry_dir), 'weights': str(weights_dir)},
                       'created': __import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()},
        'totals': {'directories': len(entries), 'episodes': sum(e['episodes'] for e in entries),
                   'rows': sum(e['rows'] for e in entries)},
    }
    s2 = json.loads((weights_dir / 'stage2' / 'embodiments.json').read_text())
    lib = json.loads((weights_dir / 'stage_libero' / 'embodiments.json').read_text())
    if lib['normaliser'] != s2['normaliser']:
        raise ValueError('stage_libero and stage2 normaliser headers differ')
    entry = json.loads(json.dumps(lib['embodiments'][LIBERO_KEY]))
    normaliser = {'schema': s2['schema'], 'normaliser': s2['normaliser'], 'embodiments': {LIBERO_KEY: entry},
                  'datasets': records, 'parent': None, 'provenance': {'corpus': CORPUS}, 'trained': None}
    paths = {'manifest': out_root / 'manifests' / ('%s.json' % CORPUS),
             'normaliser': out_root / 'metadata' / CORPUS / 'embodiments.json',
             'directories': out_root / proc / 'directories.json'}
    _save(paths['manifest'], manifest)
    _save(paths['normaliser'], normaliser)
    _save(paths['directories'], {'env': env, 'run': run, 'directories': directories, 'version': VERSION})
    return {k: str(v) for k, v in paths.items()}


# ---------------------------------------------------------------------------------------------------- RoboMME, RoboCasa
# New keys (added to VLAKit's embodiments.yaml; normaliser entries measured on the
# d100 training rows, one entry per key shared by every run of the environment).
STATS_DIR = ('$CVLA_ROOT/datasets/neo-stats-20261107').replace("$CVLA_ROOT", CVLA_ROOT)
W1 = {
    'robomme': {
        'key': 'robomme_panda_sim', 'name': 'robomme_cvla', 'source': 'robomme', 'source_id': 18,
        'clause': 'The robot is a Franka Emika Panda in ManiSkill simulation with a parallel gripper.',
        'frame_ref': 'robot', 'control_hz': 20.0, 'control_hz_method': 'measured',
        'control_hz_evidence': 'RoboMME simulator probe: '
                               'PhysX 100 Hz, control 20 Hz, pd_joint_pos 8-D',
        'frame': 256,
        'views': (('front', 0, 'exterior', 'the front camera', None), ('wrist', 1, 'wrist', 'the wrist camera', 0)),
    },
    'robocasa': {
        'key': 'robocasa_panda_omron_sim', 'name': 'robocasa365_cvla', 'source': 'robocasa365', 'source_id': 19,
        'clause': ('The robot is a Franka Emika Panda arm on an Omron mobile base in robosuite simulation with a '
                   'parallel gripper.'),
        'frame_ref': 'camera:1', 'control_hz': 20.0, 'control_hz_method': 'metadata',
        'control_hz_evidence': 'w1-robocasa-20260929 manifest fps 20 (robosuite control_freq 20)',
        'frame': 224,
        'views': (('agentview_left', 0, 'exterior', 'the left scene camera', None),
                  ('eye_in_hand', 1, 'wrist', 'the wrist camera', 0),
                  ('agentview_right', 2, 'exterior', 'the right scene camera', None)),
        # OSC deltas in the base frame against the next state (state[0:3] base-frame grip site, state[3:7] xyzw):
        # pooled slopes over 299,897 d100 rows (dpos R^2 0.78-0.92, drot 0.76-0.89)
        'units': {'translation_cm_per_unit': [1.1316, 1.1316, 1.1316], 'rotation_rad_per_unit': 0.0958},
    },
}
GEOMETRY_CAMERA = {'agentview_left': 'robot0_agentview_left', 'eye_in_hand': 'robot0_eye_in_hand',
                   'agentview_right': 'robot0_agentview_right'}


def load_stats_entry(key, stats_dir=STATS_DIR):
    """The measured normaliser entry of a new key, or None before the normaliser statistics have been written."""
    path = Path(stats_dir) / ('%s.json' % key)
    return json.loads(path.read_text())['entry'] if path.is_file() else None


def build_w1(run, out_root, *, vlakit_root, weights_dir, geometry_dir, reader=None):
    """RoboMME (joints-only arm, robot frame, two cameras with no pose) or RoboCasa365 (camera:1, three cameras, OSC
    in the base frame, a commanded base): one directory over the run's kept episodes."""
    _vlakit(vlakit_root)
    from neo_vla.data import embodiment as emb_mod
    from neo_vla.data import images
    import cvla_neo_reader as nr
    env = run['env']
    spec = W1[env]
    out_root, weights_dir, geometry_dir = Path(out_root), Path(weights_dir), Path(geometry_dir)
    reader = reader or nr.make_reader(env, run['data'], run['condition'], run['subset'], run.get('seed', 0))
    proc = 'processed/%s' % CORPUS
    name = spec['name']
    n = len(reader.kept_starts)
    files = {'episode_starts': '%s/episode_starts/%s.npy' % (proc, name)}
    _save(out_root / files['episode_starts'], np.asarray(reader.episode_starts, dtype=np.int64))
    tile = images.snap_grid((spec['frame'], spec['frame']), short_side=CANVAS['short_side'], token=CANVAS['token'],
                            cell=tuple(CANVAS['cell']))
    grid = [tile.grid_h, tile.grid_w]
    views = []
    if env == 'robocasa':
        geometry = json.loads((geometry_dir / 'robocasa.json').read_text())
        C = np.asarray(geometry['wrist_mount']['C'], dtype=np.float64)
    for key, slot, role, noun, arm_slot in spec['views']:
        intr = {'kind': 'none', 'path': None, 'path_source': None, 'provenance': None}
        extr = {'kind': 'none', 'path': None}
        if env == 'robocasa':
            cam = geometry['cameras'][GEOMETRY_CAMERA[key]]
            fx, fy, _, _, w, h = cam['intrinsics_256']
            # 127.5: NEO's own pixel-centre convention (stage_libero eval.json); the table's 128 differs by 0.002
            intr = {'kind': 'constant', 'fx': fx, 'fy': fy, 'cx': 127.5, 'cy': 127.5, 'width': int(w), 'height': int(h),
                    'provenance': 'vendor', 'path': None, 'path_source': None}
            path = '%s/extrinsics/%s.%d.npy' % (proc, name, slot)
            if key == 'eye_in_hand':
                _save(out_root / path, np.repeat(C[None], n, axis=0))
                extr = {'kind': 'mounted', 'path': path, 'frame': 'end_effector_from_camera',
                        'key': 'rotation_end_effector_from_camera',
                        'note': 'C of $CVLA_ROOT/datasets/neo-geometry-20261107/robocasa.json (robot0_eye_in_hand on '
                                'robot0_right_hand, OpenCV axes); the loader composes R_base<-ee . C'}
            else:
                _save(out_root / path, np.asarray(cam['R_base_from_cam_opencv'], dtype=np.float64))
                extr = {'kind': 'constant', 'path': path, 'frame': 'base_from_camera', 'key': 'rotation_base_from_camera',
                        'note': 'R_base<-cam (OpenCV axes) in mobilebase0_center, constant over every frame of 96 '
                                'replayed episodes (3e-13 rad); clean videos are row-flipped only, not mirrored'}
        views.append({'key': key, 'role': role, 'slot': slot, 'prompt_noun': noun, 'arm_slot': arm_slot,
                      'shape': [spec['frame'], spec['frame']], 'grid': grid, 'intrinsics': intr, 'extrinsics': extr})
    if env == 'robomme':
        arms = [{'name': 'single', 'slot': 0, 'hand': None,
                 'joints': {'count': 7, 'target': 'command:action.joints', 'unit_factor': 1.0},
                 'state': {'position_at': None, 'rotation_at': None, 'rotation_kind': None, 'position_unit': None,
                           'gripper': {'column': 7, 'raw_open': 0.04, 'raw_closed': 0.0}, 'base_offset': None,
                           'provenance': 'Joints-only: the W1 RoboMME release state is the panda qpos[0:7] (rad) and the '
                                         'finger opening (0.04 open .. 0 closed, measured: 0.04 at the start of most '
                                         'episodes and after an open command, 0.009 median after a close); no '
                                         'end-effector pose recorded. Joints are observation.joints.'}}]
        action = {'arms': [{'gripper': [7]}], 'base': None, 'flat_dim': 8,
                  'gripper': {'method': 'measured', 'raw_open': 1.0, 'raw_closed': -1.0},
                  'rotation': 'translation_only', 'rotation_delta_frame': 'none', 'rotation_rad_per_unit': None,
                  'rotation_source': None, 'translation_cm_per_unit': None, 'valid_column': None}
        body = None
        columns = {'action': 'action', 'state': 'observation.state', 'joints': 'observation.joints',
                   'joints_command': 'action.joints', 'hand': None, 'body': None, 'body_command': None}
        masks = {'columns': [[True] * 7 + [False] * 6 + [True] + [False] * 12],
                 'state_dims': [[True] * 7 + [False] * 9 + [True] + [False] * 12],
                 'constant': [[False] * 26], 'body_columns': [False] * 8, 'body_state_dims': [False] * 8}
    else:
        arms = [{'name': 'single', 'slot': 0, 'hand': None, 'joints': None,
                 'state': {'position_at': 0, 'rotation_at': 3, 'rotation_kind': 'quat_xyzw', 'position_unit': 'm',
                           'gripper': {'column': 14, 'raw_open': 0.04, 'raw_closed': 0.0}, 'base_offset': None,
                           'provenance': 'W1 RoboCasa release state: base_to_eef_pos (m) and base_to_eef_quat (xyzw, '
                                         'checked against the simulator to 8e-7 rad) in mobilebase0_center, robot0 '
                                         'gripper_qpos[0] (0.04 open .. 0 closed, measured); no joint angles recorded'}}]
        units = spec['units']
        action = {'arms': [{'dpos': [0, 1, 2], 'drot': [3, 4, 5], 'gripper': [6]}], 'base': None, 'flat_dim': 12,
                  'gripper': {'method': 'measured', 'raw_open': -1.0, 'raw_closed': 1.0},
                  'rotation': 'rotate', 'rotation_delta_frame': 'spatial',
                  'rotation_rad_per_unit': float(units['rotation_rad_per_unit']), 'rotation_source': None,
                  'translation_cm_per_unit': [float(x) for x in units['translation_cm_per_unit']],
                  'valid_column': None}
        body = {'base': 'command', 'torso': 0, 'head': 0}
        columns = {'action': 'action', 'state': 'observation.state', 'joints': None, 'joints_command': None,
                   'hand': None, 'body': 'observation.body', 'body_command': 'action.body'}
        masks = {'columns': [[False] * 7 + [True] * 7 + [False] * 12],
                 'state_dims': [[False] * 7 + [True] * 10 + [False] * 12],
                 'constant': [[False] * 26], 'body_columns': [True] * 3 + [False] * 5,
                 'body_state_dims': [False] * 8}
    entry = {
        'name': name, 'path': 'cvla/%s' % name, 'source': spec['source'], 'source_id': spec['source_id'],
        'weight': 1.0, 'episodes': int(n), 'rows': int(reader.episode_starts[-1]), 'frame_ref': spec['frame_ref'],
        'views': views, 'arms': arms, 'action': action, 'body': body, 'columns': columns, 'sidecar': None,
        'cache': {'arrow': 'unused-by-cvla-reader', 'frames': 'unused-by-cvla-reader'}, 'common_base_frame': False,
        'control_hz': spec['control_hz'], 'control_hz_method': spec['control_hz_method'],
        'control_hz_evidence': spec['control_hz_evidence'], 'embodiment': {'key': spec['key'], 'kind': 'constant'},
        'episode_starts': files['episode_starts'], 'trajectory_weights': None, 'history': {'blocked': []},
        'prompt': {'embodiment_clauses': {spec['key']: spec['clause']}, 'frame_clause': dict(FRAME_CLAUSE)},
    }
    record = dict(emb_mod.record_from_manifest(entry))
    record.update(masks)
    record.update({'dead_dims': {}, 'drot': emb_mod.DROT_RECORD[action['rotation_delta_frame']], 'history_blocked': 0})
    manifest = {
        'schema_version': 3, 'corpus': CORPUS, 'canvas': dict(CANVAS),
        'prompt': {'template': TEMPLATE, 'cache': '%s/prompt-unused' % proc,
                   'stamp': {'template_name': 'neo', 'tokenizer_id': 'neo-2b',
                             'max_text_tokens': int(run.get('max_text_tokens', 256)), 'prefix_layout': 'native',
                             'n_views': 3, 'intrinsics_mode': 'tokens'}},
        'datasets': [entry],
        'provenance': {'schema_version': 3, 'tool': 'scripts/neo/cvla_neo_data.py', 'tool_version': VERSION,
                       'git_commit': 'none (Context-for-VLA scripts; md5s in the run receipt)',
                       'inputs': {'run': run.get('run_id'), 'env': env, 'condition': run['condition'],
                                  'subset': run['subset'], 'data': run['data'], 'geometry': str(geometry_dir),
                                  'weights': str(weights_dir)},
                       'created': __import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()},
        'totals': {'directories': 1, 'episodes': int(n), 'rows': int(reader.episode_starts[-1])},
    }
    s2 = json.loads((weights_dir / 'stage2' / 'embodiments.json').read_text())
    measured = load_stats_entry(spec['key'], run.get('stats_dir', STATS_DIR))
    normaliser = {'schema': s2['schema'], 'normaliser': s2['normaliser'],
                  'embodiments': {spec['key']: measured} if measured else {},
                  'datasets': {name: record} if measured else {}, 'parent': None, 'provenance': {'corpus': CORPUS},
                  'trained': None}
    paths = {'manifest': out_root / 'manifests' / ('%s.json' % CORPUS),
             'normaliser': out_root / 'metadata' / CORPUS / 'embodiments.json',
             'directories': out_root / proc / 'directories.json'}
    _save(paths['manifest'], manifest)
    _save(paths['normaliser'], normaliser)
    _save(paths['directories'], {'env': env, 'run': run, 'version': VERSION, 'stats_entry': bool(measured),
                                 'directories': [{'name': name, 'suite': env, 'positions': list(range(n))}]})
    return dict({k: str(v) for k, v in paths.items()}, stats_entry=bool(measured))


class DirectoryReader:
    """VLAKit's EpisodeReader for one manifest directory: local kept episode e = the run reader's position
    positions[e]; rows / frames / presence from cvla_neo_reader."""

    def __init__(self, reader, positions):
        self.reader, self.positions = reader, list(positions)

    def rows(self, episode, start, length):
        return self.reader.rows(self.positions[episode], start, length)

    def frames(self, episode, step):
        return self.reader.frames(self.positions[episode], step)

    def frames_at(self, episode, steps):
        return self.reader.frames_at(self.positions[episode], steps)

    def present_views(self, episode, step):
        return self.reader.present_views(self.positions[episode], step)

    def episode_ids(self):
        ids = self.reader.episode_ids()
        return np.asarray([ids[p] for p in self.positions], dtype=np.int64)


try:  # the training process has VLAKit's tree on sys.path (train.py's directory); build() adds it itself
    from neo_vla.data.dataset import RobotDataset as _RobotDataset
    from neo_vla.data.mixture import Draw as _Draw
except ImportError:  # a tool that only builds or reads corpora
    _RobotDataset = None

if _RobotDataset is not None:
    class CvlaNeoDataset(_RobotDataset):
        """RobotDataset over a cvla corpus (build()): our reader, pi0.5's stream, per-step prompts. Module level, so a
        loader worker can unpickle it."""

        def __init__(self, *, cvla_corpus, **kwargs):
            import cvla_neo_reader as nr
            corpus = Path(cvla_corpus)
            meta = json.loads((corpus / 'processed' / CORPUS / 'directories.json').read_text())
            run = meta['run']
            self.cvla_run = run
            self.cvla_reader = nr.make_reader(meta['env'], run['data'], run['condition'], run['subset'],
                                              run.get('seed', 0))
            self.cvla_dirs = meta['directories']
            self.cvla_where = {}
            for d, rec in enumerate(self.cvla_dirs):
                for local, pos in enumerate(rec['positions']):
                    self.cvla_where[int(pos)] = (d, local)
            kwargs.setdefault('manifest', str(corpus / 'manifests' / ('%s.json' % CORPUS)))
            kwargs.setdefault('root', str(corpus))
            kwargs.setdefault('normaliser', str(corpus / 'metadata' / CORPUS / 'embodiments.json'))
            self._cvla_heads = {}
            super().__init__(**kwargs)
            names = [e.name for e in self.manifest.entries]
            if names != [d['name'] for d in self.cvla_dirs]:
                raise ValueError('manifest directories %s != cvla directories %s' % (names, self.cvla_dirs))

        # ---- reader
        def open_reader(self, entry):
            index = self.manifest.index_of(entry.name)
            return DirectoryReader(self.cvla_reader, self.cvla_dirs[index]['positions'])

        # ---- draws: pi0.5's stream
        def draw(self, index):
            from dataclasses import replace
            if int(index) < 0:
                raise ValueError('draw index %d' % int(index))
            pos, step, _ = self.cvla_reader.locate(int(index))
            d, local = self.cvla_where[pos]
            window = _Draw(index=int(index), dataset_index=d, name=self.cvla_dirs[d]['name'], episode=local,
                           start=int(step))
            return replace(window, pass_index=int(index) // self.epoch_samples)

        # ---- prompts: pi0.5's text of the row in NEO's head and tail
        def _cvla_head(self, entry):
            if entry.name not in self._cvla_heads:
                from neo_vla.serve.prompt import render_prompt
                key = entry.embodiment.keys[0]
                marker = '\u0000TASK\u0000'
                text = render_prompt(key, entry.frame_ref, entry.control_hz, marker)
                head, tail = text.split(marker)
                self._cvla_heads[entry.name] = (key, head, tail)
            return self._cvla_heads[entry.name]

        def _prompt_records(self, dataset_index, entry):
            if dataset_index in self._prompts:
                return self._prompts[dataset_index]
            key, head, tail = self._cvla_head(entry)
            ids = self._reader(dataset_index).episode_ids()
            records = tuple({'position': i, 'episode': int(ids[i]), 'frame_ref': entry.frame_ref, 'embodiment': key,
                             'control_hz': entry.control_hz, 'tokens': 0, 'head': head, 'task': '', 'tail': tail,
                             'text': head + tail} for i in range(entry.episodes))
            self._prompts[dataset_index] = records
            return records

        def _prompt(self, dataset_index, entry, episode, *, camera_frame, start=0, wrap=0):
            key, head, tail = self._cvla_head(entry)
            if camera_frame and str(entry.frame_ref).strip() == 'robot':
                raise ValueError('%s: a camera frame drawn under a robot-frame prompt' % entry.name)
            pos = self.cvla_dirs[dataset_index]['positions'][episode]
            task = self.cvla_reader.prompt(pos, start)
            pad = int(os.environ.get('CVLA_NEO_SMOKE_PAD_WORDS') or 0)
            if pad > 0:   # smoke test only: a long prompt to measure a raised max_text_tokens
                task = task + ' ' + ' '.join(['context'] * pad)
            return head + task + tail


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('build',))
    ap.add_argument('--run', required=True, help='run json: env, condition, subset, seed, data, max_text_tokens')
    ap.add_argument('--out', required=True)
    ap.add_argument('--vlakit', required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--geometry', required=True)
    a = ap.parse_args()
    run = json.loads(Path(a.run).read_text())
    print(json.dumps(build(run, a.out, vlakit_root=a.vlakit, weights_dir=a.weights, geometry_dir=a.geometry), indent=1))


if __name__ == '__main__':
    main()
