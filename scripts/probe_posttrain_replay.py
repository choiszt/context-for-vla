#!/usr/bin/env python3
"""Bounded CPU probe: replay one recorded action sequence and compare states.

No policy inference, no GPU allocation, no training-label publication. Uses a
fresh environment seeded before construction, so it does not introduce the
previous repeated-hard-reset sampler accumulation bug.
"""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

import h5py
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--raw-hdf5", type=Path, required=True)
    parser.add_argument("--raw-demo", required=True)
    parser.add_argument("--target-npz", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    libero_root = args.project_root / "third_party/openpi/third_party/libero/libero/libero"
    config_dir = args.output.parent / "libero-config"
    config_dir.mkdir(exist_ok=True)
    (config_dir / "config.yaml").write_text(json.dumps({
        "benchmark_root": str(libero_root), "bddl_files": str(libero_root / "bddl_files"),
        "init_states": str(libero_root / "init_files"), "datasets": str(args.raw_hdf5.parent.parent),
        "assets": str(libero_root / "assets")}))
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    sys.path.insert(0, str(libero_root.parent.parent))
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    with h5py.File(args.raw_hdf5, "r") as source:
        demo = source["data"][args.raw_demo]
        initial = demo["states"][0]
        bddl_name = Path(source["data"].attrs["bddl_file_name"]).name
    bddl = libero_root / "bddl_files" / args.raw_hdf5.parent.name / bddl_name
    if not bddl.is_file():
        raise ValueError("Pinned task BDDL not found: " + str(bddl))
    target = np.load(args.target_npz, allow_pickle=False)
    target_states, actions = target["state"], target["actions"]
    random.seed(args.seed)
    np.random.seed(args.seed)
    started = time.monotonic()
    env = ControlEnv(bddl_file_name=str(bddl), use_camera_obs=False, has_renderer=False,
                     has_offscreen_renderer=False, camera_heights=256, camera_widths=256)
    result = {"status": "running", "seed": args.seed, "gpu_count": 0,
              "purpose": "state alignment probe only", "frames": len(actions),
              "raw_demo": args.raw_demo, "fresh_environment": True}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    try:
        env.seed(args.seed)
        env.reset()
        obs = env.set_init_state(initial)
        for _ in range(10):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        states = []
        for index, action in enumerate(actions):
            state = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                    obs["robot0_gripper_qpos"]])
            states.append(state)
            obs, _, _, _ = env.step(action.tolist())
            if index % 50 == 0:
                print(json.dumps({"frame": index, "elapsed_s": time.monotonic() - started}), flush=True)
        states = np.asarray(states)
        differences = np.linalg.norm(states[:, :3] - target_states[:, :3], axis=1)
        result.update(status="complete", elapsed_s=time.monotonic() - started,
                      first_eef_error_m=float(differences[0]), mean_eef_error_m=float(differences.mean()),
                      max_eef_error_m=float(differences.max()),
                      max_gripper_error=float(np.abs(states[:, 6:] - target_states[:, 6:]).max()),
                      final_success=bool(env.check_success()),
                      conclusion="Robot-state agreement does not by itself validate object geometry or images.")
        np.savez_compressed(args.output.with_suffix(".npz"), replay_state=states, target_state=target_states,
                            actions=actions, eef_error_m=differences)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
