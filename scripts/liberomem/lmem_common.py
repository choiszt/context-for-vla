"""Shared paths, task table and environment construction for LIBERO-Mem (Context-for-VLA).

LIBERO-Mem (arXiv 2511.11478; github.com/libero-mem/libero-mem @ 0eee0de, MIT; data CC BY 4.0) is OpenPI's LIBERO with
five changed files (benchmark registration, Sequence / Or goals and the subgoal timers in
envs/problems/libero_kitchen_tabletop_manipulation.py and envs/bddl_base_domain.py, camera defaults in env_wrapper.py)
and ten new BDDL files; its assets are byte-identical to OpenPI's LIBERO and its bundled robosuite differs from 1.4.1
only in device / Kinova / texture-modder / int32 segmentation-decode lines. It therefore runs in the LIBERO sim runtime
(/tmp/context-vla-runtime-20260918/sim, robosuite 1.4.1, MuJoCo 3.2.3) with only its own `libero` package on sys.path:
setup() links that package (and nothing else of the downloaded repository) into a private directory.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import json
import os
from pathlib import Path
import sys

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
CODE = ROOT / 'third_party' / 'libero-mem-0eee0de'
RAW = ROOT / 'datasets' / 'libero-mem' / 'raw-6191767'
META = ROOT / 'datasets' / 'libero-mem' / 'full-6df130c' / 'metainfo.json'
CODE_COMMIT = '0eee0defa4024e51511b6e15a79f30e9620209de'
SIZE = 256
SETTLE_STEPS = 10           # our LIBERO corpus convention; the authors' replay used 20
DUMMY_ACTION = [0, 0, 0, 0, 0, 0, -1]

# suite order of libero/libero/benchmark/libero_suite_task_map.py["libero_mem"]; T1..T10 of the paper's Table 2
TASKS = [
    'KITCHEN_SCENE1_1_pick_up_the_bowl_and_place_it_back_on_the_plate',
    'KITCHEN_SCENE1_2_lift_the_bottle_and_put_it_down_on_the_plate',
    'KITCHEN_SCENE1_3_lift_the_bowl_and_place_it_back_on_the_plate_3_times',
    'KITCHEN_SCENE1_4_pick_up_the_bottle_and_put_it_down_the_plate_3_times',
    'KITCHEN_SCENE1_5_lift_the_bowl_and_place_it_back_on_the_plate_5_times',
    'KITCHEN_SCENE1_6_pick_up_the_bowl_and_place_it_on_the_plate_7_times',
    'KITCHEN_SCENE1_7_swap_the_2_bowls_on_their_plates_using_the_empty_plate',
    'KITCHEN_SCENE1_8_rotate_the_3_bowls_on_their_plates_from_left_to_right_using_the_empty_plate',
    'KITCHEN_SCENE1_9_put_the_cream_cheese_in_the_nearest_basket_and_place_that_basket_in_the_center',
    'KITCHEN_SCENE1_10_put_the_cream_cheese_in_the_nearest_basket_and_place_the_empty_basket_in_the_center',
]
# evaluation horizon per instruction (scripts/mem_6_run_evaluation_env_pred.py TASK_LENGTHS of the authors)
HORIZON = {
    'pick up the bowl and place it back on the plate': 200,
    'lift the bottle and put it down on the plate': 290,
    'lift the bowl and place it back on the plate 3 times': 320,
    'pick up the bottle and put it down the plate 3 times': 370,
    'lift the bowl and place it back on the plate 5 times': 450,
    'pick up the bowl and place it on the plate 7 times': 655,
    'swap the 2 bowls on their plates using the empty plate': 480,
    'rotate the 3 bowls on their plates from left to right using the empty plate': 675,
    'put the cream cheese in the nearest basket and place that basket in the center': 390,
    'put the cream cheese in the nearest basket and place the empty basket in the center': 390,
}
EVAL_HELDOUT = 20           # the last 20 of the 120 raw demos per task: the paper's unseen initial states


def setup(work=None):
    """Make `import libero.libero` resolve to the LIBERO-Mem package only; write its LIBERO config. Idempotent."""
    work = Path(work or os.environ.get('LMEM_WORK', '/tmp/liberomem-work'))
    pkg = work / 'pkg'
    pkg.mkdir(parents=True, exist_ok=True)
    link = pkg / 'libero'
    if not link.exists():
        tmp = pkg / ('libero.%d' % os.getpid())
        os.symlink(CODE / 'libero', tmp)
        os.replace(tmp, link)
    if os.path.realpath(link) != os.path.realpath(CODE / 'libero'):
        raise RuntimeError('LIBERO-Mem package link points elsewhere: ' + os.path.realpath(link))
    lib = CODE / 'libero' / 'libero'
    cfg = work / 'libero-config'
    cfg.mkdir(exist_ok=True)
    want = json.dumps({'benchmark_root': str(lib), 'bddl_files': str(lib / 'bddl_files'),
                       'init_states': str(lib / 'init_files'), 'datasets': str(work / 'datasets'),
                       'assets': str(lib / 'assets')})
    path = cfg / 'config.yaml'
    if not path.exists() or path.read_text() != want:
        tmp = cfg / ('config.yaml.%d' % os.getpid())
        tmp.write_text(want)
        os.replace(tmp, path)
    os.environ['LIBERO_CONFIG_PATH'] = str(cfg)
    if str(pkg) not in sys.path:
        sys.path.insert(0, str(pkg))
    for name in list(sys.modules):
        if name == 'libero' or name.startswith('libero.'):
            mod = sys.modules[name]
            places = [mod.__file__] if getattr(mod, '__file__', None) else list(getattr(mod, '__path__', []))
            if not all(os.path.realpath(x).startswith(str(CODE)) for x in places):
                raise RuntimeError('another libero package is already imported: %s %s' % (name, places))


def bddl_path(task):
    return CODE / 'libero' / 'libero' / 'bddl_files' / 'libero_mem' / (task + '.bddl')


def make_env(task, camera_obs=True):
    """OffScreenRenderEnv of one LIBERO-Mem task as our LIBERO corpus builds it: 256 x 256 agentview + wrist RGB, no depth,
    no segmentation observables (masks are rendered on demand by the frame recorder)."""
    setup()
    from libero.libero.envs import OffScreenRenderEnv
    return OffScreenRenderEnv(bddl_file_name=str(bddl_path(task)), camera_heights=SIZE, camera_widths=SIZE,
                              camera_depths=False, camera_segmentations=None, use_camera_obs=camera_obs,
                              has_offscreen_renderer=True)


def reset_episode(env, init_state):
    """Fresh episode state: seed 0, reset, the raw initial state, and the subgoal tracker cleared -- including
    _overshot, which the authors' reset_subgoal_progress() leaves set across episodes of one env."""
    env.seed(0)
    env.reset()
    obs = env.set_init_state(init_state)
    domain = env.env
    domain.reset_subgoal_progress()
    domain._overshot = False
    return obs


def demo_keys(h5data):
    return sorted(h5data.keys(), key=lambda k: int(k.split('_')[1]))


def raw_file(task):
    return RAW / (task + '_demo.hdf5')


def instruction(task):
    words = task.split('_')
    return ' '.join(words[3:])      # KITCHEN_SCENE1_<n>_<words...>


def filter_noops(actions):
    """OpenPI / our LIBERO corpus rule: drop an action whose translation + rotation norm is < 1e-4 and whose gripper
    command repeats the previous kept action's."""
    import numpy as np
    kept = []
    for act in actions:
        prev = kept[-1] if kept else None
        if np.linalg.norm(act[:-1]) < 1e-4 and (prev is None or act[-1] == prev[-1]):
            continue
        kept.append(act)
    return np.asarray(kept)
