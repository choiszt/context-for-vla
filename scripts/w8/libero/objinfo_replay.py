#!/usr/bin/env python3
"""Offline object records for every ladder-release demo: the rotation of every movable task object and the state of
every articulated task object at every frame (Context-for-VLA, 2026-10-27; the experiment record, the experiment record;
objinfo_state.py / objinfo_tasks.py). Python 3.8, the LIBERO sim runtime (/tmp/context-vla-runtime-20260918/sim).

The demo is replayed exactly as w8_libero_replay.py replays it (datasets/libero_context_regenerated/20260920-v1/source/
regenerate_posttrain_corpus.py run_episode: ControlEnv with the 256 x 256 offscreen renderer, seed 0, reset,
set_init_state(states[0] of the raw demo), 10 settle steps with the closed-gripper dummy action, then the filtered raw
actions), with ONE difference: the camera observations are not rendered at every step (use_camera_obs=False; the offscreen
renderer context stays, which the bit-exact reproduction of the annotation needs: without it the goal-entity positions
differ from the corpus in the last bits, checked on libero_object episode 1000). The physics does not depend on rendering;
the segmentation counts the texts need ('vis') come from the w8 replay records of the same episodes
(logs/w8-20261017/libero/replay-*), which are image-exact. At every frame, before the frame's action:
  ann_match    json.dumps(posttrain_context.produce(env, obs)) == the corpus annotation (full-precision goal-entity
               positions, predicates, held objects): the replay is the corpus trajectory
  state_match  the 8-d robot state == the corpus state row (float32)
  obj          objinfo_state.ObjectMap.record(env): {ref: 9 rotation floats | state word | None}
  state_vs_ann the state words of the unary-goal fixtures equal what the corpus annotation says (ladder_text._unary_value)
An episode with any mismatching frame is left out of the release (the builder checks the flags).
--mode R renders the camera observations at every step (the corpus mode) and is used to compare the two modes.
Output: <out>/episode_NNNNNN.obj.json.gz = {episode_index, instruction, frames, corpus_frames, error, ann_match,
state_match, state_vs_ann, host, cpu_model, mode, refs, obj, versions, wall_s}. Resumable (outputs without 'error' are
skipped).
  MUJOCO_GL=osmesa ... sim/bin/python objinfo_replay.py --out logs/appearance-20261027/replay-obj --procs 10
      [--episodes 0,1] [--mode O|R] [--release DIR] [--budget-s N]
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
RELEASE = ROOT / "datasets/ladder-20260926-v5"


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            return next((l.split(":", 1)[1].strip() for l in f if l.startswith("model name")), None)
    except OSError:
        return None


def run_episode(job):
    project_root, out_dir, row, config_dir, code_dir, mode = job
    out = Path(out_dir) / ("episode_%06d.obj.json.gz" % row["episode_index"])
    if out.exists():
        try:
            prev = json.loads(gzip.decompress(out.read_bytes()))
            if prev.get("error") is None and prev.get("mode") == mode:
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
    rec = {"episode_index": row["episode_index"], "instruction": row["instruction"], "error": None, "mode": mode}
    started = time.monotonic()
    env = None
    try:
        from libero.libero.envs.env_wrapper import ControlEnv
        from robosuite.utils.transform_utils import quat2axisangle
        from posttrain_context import produce
        import ladder_text as lt
        import objinfo_state as ost
        import objinfo_tasks as ot
        ins = row["instruction"]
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
        random.seed(0)
        np.random.seed(0)
        env = ControlEnv(bddl_file_name=str(libero / "bddl_files" / row["suite"] / row["bddl"]),
                         has_renderer=False, has_offscreen_renderer=True, use_camera_obs=(mode == "R"),
                         camera_heights=256, camera_widths=256)
        env.seed(0)
        env.reset()
        obs = env.set_init_state(initial)
        for _ in range(10):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        omap = ost.ObjectMap(env, ins)
        unary = {g[1] for g in lt.TASKS[ins][3] if len(g) == 2}
        ann_ok = state_ok = vs_ok = vs_n = 0
        first_bad = None
        objs = []
        for i, act in enumerate(actions):
            state = np.r_[obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]
            ann = produce(env, obs)
            o = omap.record(env)
            a_ok = s_ok = False
            if i < len(want_ann):
                a_ok = json.dumps(ann) == want_ann[i]
                s_ok = bool(np.array_equal(np.asarray(state, dtype=np.float32), want_state[i]))
                ann_ok += a_ok
                state_ok += s_ok
                if first_bad is None and not (a_ok and s_ok):
                    first_bad = [i, a_ok, s_ok]
            for ref, (asset, kind, src) in ((r, ot.REFS[r]) for r in ot.TASK_REFS[ins]):
                if kind == "state" and src[0] in unary:
                    vs_n += 1
                    vs_ok += o[ref] == lt._unary_value(ann, src[0])
            objs.append(o)
            obs, _, _, _ = env.step(act.tolist())
        corpus.close()
        rec.update(frames=len(actions), corpus_frames=len(want_ann), ann_match="%d/%d" % (ann_ok, len(actions)),
                   state_match="%d/%d" % (state_ok, len(actions)), state_vs_ann="%d/%d" % (vs_ok, vs_n),
                   first_mismatch=first_bad, host=os.uname().nodename, cpu_model=_cpu_model(),
                   refs=list(ot.TASK_REFS[ins]), obj=objs,
                   versions={"objinfo_state": ost.VERSION, "objinfo_state_sha256": ost.module_sha256(),
                             "objinfo_tasks": ot.VERSION, "objinfo_tasks_sha256": ot.module_sha256()})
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
    return {k: rec.get(k) for k in ("episode_index", "error", "frames", "ann_match", "state_match", "state_vs_ann",
                                    "first_mismatch", "wall_s")}


def _finished(path, mode):
    if not path.exists():
        return False
    try:
        r = json.loads(gzip.decompress(path.read_bytes()))
        return r.get("error") is None and r.get("mode") == mode
    except Exception:  # noqa: BLE001
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--project-root", type=Path, default=ROOT)
    p.add_argument("--code-dir", type=Path, default=ROOT / "scripts", help="posttrain_context.py / libero_conditions.py")
    p.add_argument("--release", type=Path, default=RELEASE, help="the release whose episodes.json lists the demos")
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--mode", choices=("O", "R"), default="O")
    p.add_argument("--episodes", default="", help="comma list of corpus episode indices (default: the release's)")
    p.add_argument("--budget-s", type=float, default=0.0,
                   help="stop starting episodes after this many seconds (0 = no limit); exit 3 when work is left")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    config = a.out.parent / ("libero-config-" + a.out.name)
    config.mkdir(parents=True, exist_ok=True)
    lib = a.project_root / "third_party/openpi/third_party/libero/libero/libero"
    (config / "config.yaml").write_text(json.dumps({"benchmark_root": str(lib), "bddl_files": str(lib / "bddl_files"),
                                                    "init_states": str(lib / "init_files"), "assets": str(lib / "assets"),
                                                    "datasets": str(a.out)}))
    rows = {r["episode_index"]: r for r in json.loads(INDEX.read_text())["episodes"]}
    if a.episodes:
        wanted = [int(x) for x in a.episodes.split(",") if x]
    else:
        wanted = [e["episode_index"] for e in json.loads((a.release / "episodes.json").read_text())]
    jobs = [(str(a.project_root), str(a.out), rows[i], str(config), str(a.code_dir), a.mode) for i in wanted]
    print("episodes", len(jobs), "procs", a.procs, "mode", a.mode, flush=True)
    t0 = time.monotonic()
    done = bad = 0
    todo = [j for j in jobs if not _finished(Path(a.out) / ("episode_%06d.obj.json.gz" % j[2]["episode_index"]), a.mode)]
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
                                          for k in ("ann_match", "state_match", "state_vs_ann"))
            if issue:
                bad += 1
                print("ISSUE", json.dumps(r), flush=True)
            if done % 50 == 0:
                print("progress %d/%d issues=%d elapsed=%.0fs" % (done, len(jobs), bad, time.monotonic() - t0), flush=True)
    left = len(jobs) - done
    print("OBJINFO_REPLAY done=%d left=%d issues=%d elapsed=%.0fs" % (done, left, bad, time.monotonic() - t0), flush=True)
    return 3 if left else (1 if bad else 0)


if __name__ == "__main__":
    sys.exit(main())
