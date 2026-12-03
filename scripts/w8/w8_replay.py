#!/usr/bin/env python3
"""Offline per-frame w8 state records for every RoboMME release demo (Context-for-VLA, 2026-10-17;
project notes).

The method of scripts/w7/w7_replay.py (itself scripts/w1/robomme_w2_subgoal_replay.py): replay each release episode's OWN
recorded actions (episodes/<task>/epNNN.h5['actions']) through a fresh env built exactly as the evaluation runner builds it
(BenchmarkEnvBuilder(..., dataset 'train', action_space 'joint_angle').make_env_for_episode, reset -- which plays the video
demonstration -- then actions[1:]), with one difference from w7: the cameras are rendered (obs_mode rgb+segmentation, CPU
Vulkan / lavapipe on the dev host) because w8 visibility comes from the segmentation masks of every frame. The video
demonstration inside reset() is simulated without rendering (w8_state.install_hooks: BaseEnv.get_obs returns {} while
u._w8_skip_render is set); frame 0 is then rendered once (w8_state.render_now). After every recorded frame:
ctx.update(), then w8_state.frame_record(ctx, info) is stored.

Cross-checks per episode: progress / memory == the release HDF5's context_progress / context_memory; the C text ==
the W2 release's C table (datasets/w2-robomme-text-20260929).

Output (never inside a release): <out>/<task>/epNNN.w8.json.gz = {episode_id, task, episode, start, frames, replay_frames,
error, instruction, scene (w8_state.scene_info), records: [frame_record per frame], progress_match, memory_match,
subgoal_match, warnings, wall_s, versions}. Resumable (an existing output without 'error' is skipped).
--budget-s stops starting new episodes after that many seconds (the dev host's heavy lock is released between rounds).
Usage (dev host, RoboMME runtime python, CPU rendering; wrap in flock /tmp/context-vla-heavy.lock):
  source /tmp/context-vla-runtime-20260929/robomme/env.sh
  source scripts/phase0/robomme_vulkan_env.sh cpu /tmp/w8-vk
  $ROBOMME_PY scripts/w8/w8_replay.py --out logs/w8-20261017/replay --procs 12 [--episodes ...] [--budget-s 1500]
"""
from __future__ import annotations

import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import concurrent.futures as cf
import gzip
import json
import os
import pathlib
import sys
import time
import traceback

ROOT = pathlib.Path(("$CVLA_ROOT").replace("$CVLA_ROOT", CVLA_ROOT))
HERE = pathlib.Path(__file__).resolve().parent
_W: dict = {}
# the 16 demos the W2 / W4 / w7 online audits replayed (first demo of each task in the W1 alignment sample)
PILOT = ['BinFill-ep073', 'StopCube-ep038', 'PickXtimes-ep005', 'SwingXtimes-ep007', 'ButtonUnmask-ep021',
         'VideoUnmask-ep044', 'VideoUnmaskSwap-ep008', 'ButtonUnmaskSwap-ep015', 'PickHighlight-ep073',
         'VideoRepick-ep058', 'VideoPlaceButton-ep035', 'VideoPlaceOrder-ep012', 'MoveCube-ep072',
         'InsertPeg-ep037', 'PatternLock-ep039', 'RouteStick-ep000']


def _init(code_dir: str, render_backend: str, obs_mode: str, w2_release: str, threads: int):
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = str(threads)
    import torch
    torch.set_num_threads(threads)
    import gymnasium as gym
    orig = gym.make

    def _make(*a, **k):
        k.setdefault("render_backend", render_backend)
        k["obs_mode"] = obs_mode
        return orig(*a, **k)

    gym.make = _make
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, code_dir)
    import robomme_context
    import w8_state
    w8_state.install_hooks()
    _W.update(ctx=robomme_context, st=w8_state)
    if w2_release:
        import numpy as np
        rel = pathlib.Path(w2_release)
        _W["c_strings"] = json.loads((rel / "prompts-C.json").read_text())
        _W["c_index"] = np.load(rel / "prompts-C.npy", mmap_mode="r")


def replay_w8(task: str, ep: int, actions, dataset: str = "train") -> dict:
    from robomme.env_record_wrapper import BenchmarkEnvBuilder
    ctxmod, st = _W["ctx"], _W["st"]
    t0 = time.time()
    env = BenchmarkEnvBuilder(env_id=task, dataset=dataset, action_space="joint_angle",
                              max_steps=100000).make_env_for_episode(ep)
    u = env.unwrapped
    u._w8_skip_render = True
    obs, info = env.reset()
    t_reset = time.time() - t0
    st.render_now(u)
    goals = info.get("task_goal")
    instruction = goals[0] if isinstance(goals, (list, tuple)) else str(goals)
    ctx = ctxmod.EpisodeContext(task, env)
    ctx.update()
    scene = st.scene_info(ctx)
    records = [st.frame_record(ctx, info)]
    error = None
    t1 = time.time()
    for k in range(1, len(actions)):
        obs, _, _, _, info = env.step(actions[k])
        if obs is None or (info or {}).get("status") == "error":
            error = (info or {}).get("error_message", "no observation")
            break
        ctx.update()
        records.append(st.frame_record(ctx, info))
    env.close()
    return {"instruction": instruction, "scene": scene, "records": records, "error": error,
            "warnings": ctx.warnings[:20], "reset_s": round(t_reset, 2), "steps_s": round(time.time() - t1, 2),
            "replay_s": round(time.time() - t0, 2)}


def _one(job: dict) -> dict:
    import h5py
    import numpy as np
    task, ep, episode_id = job["task"], job["episode"], job["episode_id"]
    out_path = pathlib.Path(job["out_dir"]) / task / ("ep%03d.w8.json.gz" % ep)
    if out_path.is_file():
        try:
            prev = json.loads(gzip.decompress(out_path.read_bytes()))
            if prev.get("error") is None:
                return {"task": task, "episode": ep, "skipped": True}
        except Exception:  # noqa: BLE001  (a torn file is redone)
            pass
    rec = {"episode_id": episode_id, "task": task, "episode": ep, "start": job["start"]}
    t0 = time.time()
    try:
        with h5py.File(job["h5"], "r") as f:
            actions = np.asarray(f["actions"][()], dtype=np.float32)
            rel_p = [x.decode() if isinstance(x, bytes) else x for x in f["context_progress"][()]]
            rel_m = [x.decode() if isinstance(x, bytes) else x for x in f["context_memory"][()]]
            frames = int(f.attrs["frames"])
        rp = replay_w8(task, ep, actions, "train")
        fr = rp["records"]
        n = len(fr)
        m = min(n, frames)
        rec.update(frames=frames, replay_frames=n, error=rp["error"], instruction=rp["instruction"],
                   warnings=rp["warnings"], scene=rp["scene"], reset_s=rp["reset_s"], steps_s=rp["steps_s"],
                   progress_match="%d/%d" % (sum(fr[k]["progress"] == rel_p[k] for k in range(m)), n),
                   memory_match="%d/%d" % (sum(fr[k]["memory"] == rel_m[k] for k in range(m)), n))
        if "c_strings" in _W:
            cs, ci = _W["c_strings"], _W["c_index"]
            want = [cs[int(ci[job["start"] + k])].split("\nsubgoal: ", 1)[1] for k in range(m)]
            rec["subgoal_match"] = "%d/%d" % (sum(fr[k]["sub"] == want[k] for k in range(m)), n)
        rec["records"] = fr
        if n < frames and rp["error"] is None:
            rec["error"] = "replay ended after %d of %d frames" % (n, frames)
    except Exception as e:  # noqa: BLE001
        rec["error"] = "%s: %s" % (type(e).__name__, e)
        rec["traceback"] = traceback.format_exc()[-3000:]
    rec["wall_s"] = round(time.time() - t0, 2)
    rec["host"] = os.uname().nodename
    try:
        with open("/proc/cpuinfo") as f:
            rec["cpu_model"] = next((l.split(":", 1)[1].strip() for l in f if l.startswith("model name")), None)
    except OSError:
        rec["cpu_model"] = None
    rec["versions"] = {"w8_state": _W["st"].VERSION, "w8_state_sha256": _W["st"].module_sha256(),
                       "robomme_context": _W["ctx"].VERSION}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(rec, separators=(",", ":")).encode(), 6))
    tmp.replace(out_path)
    return {"task": task, "episode": ep, "skipped": False, "error": rec.get("error"), "wall_s": rec["wall_s"],
            "reset_s": rec.get("reset_s"), "steps_s": rec.get("steps_s"), "frames": rec.get("frames"),
            "progress_match": rec.get("progress_match"), "memory_match": rec.get("memory_match"),
            "subgoal_match": rec.get("subgoal_match")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", default=str(ROOT / "datasets/w1-robomme-20260929"))
    ap.add_argument("--w2-release", default=str(ROOT / "datasets/w2-robomme-text-20260929"))
    ap.add_argument("--out", required=True, help="staging directory (never a release dir)")
    ap.add_argument("--code-dir", default=str(ROOT / "scripts/w1"), help="robomme_context.py (the W1 generator)")
    ap.add_argument("--render-backend", default="cpu")
    ap.add_argument("--obs-mode", default="rgb+segmentation")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--episodes", default="", help="comma list of episode ids, or 'pilot' (default: every episode)")
    ap.add_argument("--budget-s", type=float, default=0, help="stop starting new episodes after this many seconds")
    a = ap.parse_args()
    out = pathlib.Path(a.out).resolve()
    if str(out).startswith(str((ROOT / "datasets").resolve())):
        raise SystemExit("refusing to write into the datasets directory")
    sys.path.insert(0, a.code_dir)
    episodes = json.loads((pathlib.Path(a.release) / "episodes.json").read_text())
    tasks = None if a.tasks == "all" else set(a.tasks.split(","))
    wanted = set(PILOT) if a.episodes == "pilot" else set(x for x in a.episodes.split(",") if x)
    jobs = [{"task": e["task"], "episode": e["episode_index"], "episode_id": e["episode_id"], "start": e["start"],
             "h5": str(pathlib.Path(a.release) / e["h5"]), "out_dir": str(out), "frames": e["frames"]}
            for e in episodes if (tasks is None or e["task"] in tasks) and (not wanted or e["episode_id"] in wanted)]
    todo = []
    for j in jobs:
        p = out / j["task"] / ("ep%03d.w8.json.gz" % j["episode"])
        if p.is_file():
            try:
                if json.loads(gzip.decompress(p.read_bytes())).get("error") is None:
                    continue
            except Exception:  # noqa: BLE001
                pass
        todo.append(j)
    # long episodes (video tasks: long resets) first, so a round's tail is short
    todo.sort(key=lambda j: -j["frames"])
    print("jobs: %d total, %d to do; procs %d; budget %ss" % (len(jobs), len(todo), a.procs, a.budget_s or "none"),
          flush=True)
    t0 = time.time()
    done = errors = mism = 0
    with cf.ProcessPoolExecutor(a.procs, initializer=_init,
                                initargs=(a.code_dir, a.render_backend, a.obs_mode, a.w2_release, a.threads)) as pool:
        pending = set()
        it = iter(todo)
        stop = False

        def submit_more():
            nonlocal stop
            while not stop and len(pending) < a.procs * 2:
                if a.budget_s and time.time() - t0 > a.budget_s:
                    stop = True
                    break
                j = next(it, None)
                if j is None:
                    stop = True
                    break
                pending.add(pool.submit(_one, j))

        submit_more()
        while pending:
            fin, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for f in fin:
                pending.discard(f)
                r = f.result()
                done += 1
                bad = [k for k in ("progress_match", "memory_match", "subgoal_match")
                       if r.get(k) and r[k].split("/")[0] != r[k].split("/")[1]]
                if r.get("error") or bad:
                    errors += bool(r.get("error"))
                    mism += bool(bad)
                    print("ISSUE", json.dumps(r), flush=True)
                if done % 25 == 0:
                    print("progress %d/%d errors=%d mismatched=%d elapsed=%.0fs" % (done, len(todo), errors, mism,
                                                                                   time.time() - t0), flush=True)
            submit_more()
    left = len(todo) - done
    print("W8_REPLAY_ROUND done=%d left=%d errors=%d mismatched=%d elapsed=%.0fs"
          % (done, left, errors, mism, time.time() - t0), flush=True)
    return 3 if left else (1 if errors else (2 if mism else 0))   # 3: budget reached, work left (rerun resumes)


if __name__ == "__main__":
    sys.exit(main())
