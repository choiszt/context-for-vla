#!/usr/bin/env python3
"""Offline w8 LIBERO frame records for every ladder-release demo (Context-for-VLA, 2026-10-17;
project notes). Python 3.8, the LIBERO sim runtime (/tmp/context-vla-runtime-20260918/sim).

Each demo is replayed EXACTLY as its training frames were made (datasets/libero_context_regenerated/20260920-v1/source/
regenerate_posttrain_corpus.py run_episode: fresh ControlEnv with 256 x 256 camera observations, seed 0, reset,
set_init_state(states[0] of the raw demo), 10 settle steps with the closed-gripper dummy action, then the filtered raw
actions), and at every frame -- before the frame's action, as the corpus -- w8_libero_state.frame_record(env, obs, emap)
is stored: the corpus annotation itself (posttrain_context.produce) plus the segmentation pixel counts of the goal entities,
the fingers and the gripper in the robot base frame. Cross-checks per frame against the corpus HDF5 the ladder release was
packed from: json.dumps(annotation) == context_json[k] (goal-entity world positions at full precision, predicates, held),
the 8-d state == state[k] (the release's state rows) and the front / wrist images == image[k] pixel for pixel (the
training images). An episode with any mismatching frame is left out of the w8 releases (build_w8_libero_release.py).

Output: <out>/episode_NNNNNN.w8.json.gz = {episode_index, instruction, frames, error, ann_match, state_match, image_match,
first_mismatch, host, entities,
parents, records, wall_s}. Resumable (outputs without 'error' are skipped).
  MUJOCO_GL=osmesa ... sim/bin/python w8_libero_replay.py --out logs/w8-20261017/libero/replay --procs 8 [--episodes 0,1]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import gzip
import hashlib
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import random
import sys
import time
import traceback

ROOT = Path(("$CVLA_ROOT").replace("$CVLA_ROOT", CVLA_ROOT))
HERE = Path(__file__).resolve().parent
CORPUS = ROOT / "datasets/libero_context_regenerated/20260920-v1"
INDEX = ROOT / "runs/preparation/posttrain-20260920/annotations-v1/episode-index.json"
RELEASE = ROOT / "datasets/ladder-20260926-v4"


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            return next((l.split(":", 1)[1].strip() for l in f if l.startswith("model name")), None)
    except OSError:
        return None


def run_episode(job):
    project_root, out_dir, row, config_dir, code_dir = job
    out = Path(out_dir) / ("episode_%06d.w8.json.gz" % row["episode_index"])
    if out.exists():
        try:
            prev = json.loads(gzip.decompress(out.read_bytes()))
            if prev.get("error") is None:
                return {"episode_index": row["episode_index"], "skipped": True}
        except Exception:  # noqa: BLE001
            pass
    os.environ.update(MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa", LP_NUM_THREADS="1",
                      LIBERO_CONFIG_PATH=str(config_dir))
    libero = Path(project_root) / "third_party/openpi/third_party/libero/libero/libero"
    sys.path.insert(0, str(libero.parent.parent))
    sys.path.insert(0, str(code_dir))
    sys.path.insert(0, str(HERE))
    import h5py
    import numpy as np
    rec = {"episode_index": row["episode_index"], "instruction": row["instruction"], "error": None}
    started = time.monotonic()
    env = None
    try:
        from libero.libero.envs.env_wrapper import ControlEnv
        from robosuite.utils.transform_utils import quat2axisangle
        import w8_libero_state as st
        with h5py.File(row["raw_file"], "r") as f:
            initial = f["data"][row["raw_demo"]]["states"][0]
            raw = f["data"][row["raw_demo"]]["actions"][()]
        actions = []
        for act in raw:
            previous = actions[-1] if actions else None
            if np.linalg.norm(act[:-1]) < 1e-4 and (previous is None or act[-1] == previous[-1]):
                continue
            actions.append(act)
        actions = np.asarray(actions)
        if hashlib.sha256(actions.astype("<f4").tobytes()).hexdigest() != row["action_sha256"]:
            raise ValueError("Action identity mismatch")
        corpus = h5py.File(CORPUS / "episodes" / ("episode_%06d.h5" % row["episode_index"]), "r")
        want_ann = [x.decode() if isinstance(x, bytes) else x for x in corpus["context_json"][()]]
        want_state = corpus["state"][()]
        want_image = corpus["image"]          # the training images (front, wrist), flipped as the corpus stored them
        random.seed(0)
        np.random.seed(0)
        env = ControlEnv(bddl_file_name=str(libero / "bddl_files" / row["suite"] / row["bddl"]),
                         has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True,
                         camera_heights=256, camera_widths=256)
        env.seed(0)
        env.reset()
        obs = env.set_init_state(initial)
        for _ in range(10):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        emap = st.EntityMap(env)
        records, ann_ok, state_ok, image_ok, first_bad = [], 0, 0, 0, None
        for i, act in enumerate(actions):
            state = np.r_[obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]
            r = st.frame_record(env, obs, emap)
            if i < len(want_ann):
                a_ok = json.dumps(r["ann"]) == want_ann[i]
                s_ok = bool(np.array_equal(np.asarray(state, dtype=np.float32), want_state[i]))
                img = want_image[i]
                i_ok = bool(np.array_equal(obs["agentview_image"][::-1, ::-1], img[0])
                            and np.array_equal(obs["robot0_eye_in_hand_image"][::-1, ::-1], img[1]))
                ann_ok += a_ok
                state_ok += s_ok
                image_ok += i_ok
                if first_bad is None and not (a_ok and s_ok and i_ok):
                    first_bad = [i, a_ok, s_ok, i_ok]
            records.append(r)
            obs, _, _, _ = env.step(act.tolist())
        corpus.close()
        rec.update(frames=len(actions), corpus_frames=len(want_ann), ann_match="%d/%d" % (ann_ok, len(actions)),
                   state_match="%d/%d" % (state_ok, len(actions)), image_match="%d/%d" % (image_ok, len(actions)),
                   first_mismatch=first_bad, host=os.uname().nodename, cpu_model=_cpu_model(),
                   entities=emap.entities, parents=emap.parent,
                   records=records, versions={"w8_libero_state": st.VERSION, "sha256": st.module_sha256()})
        if len(actions) != len(want_ann):
            rec["error"] = "frames %d != corpus %d" % (len(actions), len(want_ann))
    except Exception as e:  # noqa: BLE001
        rec["error"] = "%s: %s" % (type(e).__name__, e)
        rec["traceback"] = traceback.format_exc()[-3000:]
    finally:
        if env is not None:
            env.close()
    rec["wall_s"] = round(time.monotonic() - started, 2)
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(rec, separators=(",", ":")).encode(), 6))
    tmp.replace(out)
    return {k: rec.get(k) for k in ("episode_index", "error", "frames", "ann_match", "state_match", "image_match",
                                    "first_mismatch", "wall_s")}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--project-root", type=Path, default=ROOT)
    p.add_argument("--code-dir", type=Path, default=ROOT / "scripts", help="posttrain_context.py / libero_conditions.py")
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--episodes", default="", help="comma list of corpus episode indices (default: the ladder release)")
    p.add_argument("--budget-s", type=float, default=0.0,
                   help="stop starting episodes after this many seconds (0 = no limit); exit 3 when work is left")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    config = a.out.parent / "libero-config"
    config.mkdir(parents=True, exist_ok=True)
    lib = a.project_root / "third_party/openpi/third_party/libero/libero/libero"
    (config / "config.yaml").write_text(json.dumps({"benchmark_root": str(lib), "bddl_files": str(lib / "bddl_files"),
                                                    "init_states": str(lib / "init_files"), "assets": str(lib / "assets"),
                                                    "datasets": str(a.out)}))
    rows = {r["episode_index"]: r for r in json.loads(INDEX.read_text())["episodes"]}
    if a.episodes:
        wanted = [int(x) for x in a.episodes.split(",") if x]
    else:
        wanted = [e["episode_index"] for e in json.loads((RELEASE / "episodes.json").read_text())]
    jobs = [(str(a.project_root), str(a.out), rows[i], str(config), str(a.code_dir)) for i in wanted]
    print("episodes", len(jobs), "procs", a.procs, flush=True)
    t0 = time.monotonic()
    done = bad = 0
    todo = [j for j in jobs if not _finished(Path(a.out) / ("episode_%06d.w8.json.gz" % j[2]["episode_index"]))]
    print("to do", len(todo), "of", len(jobs), flush=True)
    jobs = todo
    with ProcessPoolExecutor(max_workers=a.procs, mp_context=multiprocessing.get_context("spawn")) as pool:
        it = iter(jobs)
        pending = set()

        def refill():
            while len(pending) < a.procs and not (a.budget_s and time.monotonic() - t0 > a.budget_s):
                j = next(it, None)
                if j is None:
                    return
                pending.add(pool.submit(run_episode, j))

        refill()
        while pending:
            fin = next(as_completed(pending))
            pending.discard(fin)
            r = fin.result()
            refill()
            done += 1
            issue = r.get("error") or any(r.get(k) and r[k].split("/")[0] != r[k].split("/")[1]
                                          for k in ("ann_match", "state_match", "image_match"))
            if issue:
                bad += 1
                print("ISSUE", json.dumps(r), flush=True)
            if done % 50 == 0:
                print("progress %d/%d issues=%d elapsed=%.0fs" % (done, len(jobs), bad, time.monotonic() - t0), flush=True)
    left = len(jobs) - done
    print("W8_LIBERO_REPLAY done=%d left=%d issues=%d elapsed=%.0fs" % (done, left, bad, time.monotonic() - t0), flush=True)
    return 3 if left else (1 if bad else 0)


def _finished(path):
    if not path.exists():
        return False
    try:
        return json.loads(gzip.decompress(path.read_bytes())).get("error") is None
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    sys.exit(main())
