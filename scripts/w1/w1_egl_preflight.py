#!/usr/bin/env python3
"""EGL render preflight for one RoboCasa task (Context-for-VLA Wave 1, 2026-09-29). Runs in the sim venv.

MuJoCo EGL aborts (SIGABRT in robosuite binding_utils.read_pixels) are task- and host-dependent: phase 0 saw
PickPlaceToasterToCounter abort 16/16 times on two hosts while composite tasks ran clean on another host. The eval
probe runs this script once per task in its own subprocess before the runners start, so a crash kills only this
process: gym.make(robocasa/<task>, split, seed) -> env.reset(seed) -> one env.step with a zero action (renders the
three policy cameras through read_pixels) -> one env.render() (the video frame path). The last stdout line is a JSON
record; a signal death is seen by the caller as a negative return code.
"""
import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', required=True)
    p.add_argument('--split', default='target')
    p.add_argument('--base-seed', type=int, default=7)
    p.add_argument('--episode', type=int, default=0, help='scene = this episode\'s per-episode seed')
    a = p.parse_args()
    here = pathlib.Path(__file__).resolve().parent
    for extra in (here, here.parent / 'phase0'):
        if (extra / 'robocasa_obs.py').is_file() and str(extra) not in sys.path:
            sys.path.append(str(extra))
    import faulthandler
    faulthandler.enable()
    import robocasa_obs as ro
    import gymnasium as gym
    import robocasa  # noqa: F401  registers robocasa/* ids
    from robocasa.utils.env_utils import convert_action
    rec = {'task': a.task, 'split': a.split, 'mujoco_gl': os.environ.get('MUJOCO_GL'), 'pid': os.getpid()}
    seed = ro.episode_seed(a.base_seed, a.task, a.split, a.episode)
    t0 = time.perf_counter()
    env = gym.make('robocasa/%s' % a.task, split=a.split, seed=seed)
    rec['make_s'] = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter()
    obs, _ = env.reset(seed=seed)
    rec['reset_s'] = round(time.perf_counter() - t0, 2)
    try:
        import robocasa_eval
        rec['renderer'] = robocasa_eval.renderer_identity(env).get('GL_RENDERER')
    except Exception as exc:  # noqa: BLE001
        rec['renderer_error'] = repr(exc)
    t0 = time.perf_counter()
    obs, _, _, _, _ = env.step(convert_action(np.zeros(ro.ACTION_DIM)))
    rec['step_s'] = round(time.perf_counter() - t0, 3)
    frame = np.asarray(env.unwrapped.render())
    rec['render_shape'] = list(frame.shape)
    rec['camera_means'] = {k.split('.')[-1]: round(float(np.asarray(obs[k]).mean()), 2) for _, k in ro.CAMERAS}
    env.close()
    rec['ok'] = True
    print(json.dumps(rec), flush=True)


if __name__ == '__main__':
    main()
