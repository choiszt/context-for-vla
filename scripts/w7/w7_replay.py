#!/usr/bin/env python3
"""Offline per-frame w7 records (SP-1 spatial references, PL-1 grounded-subgoal slots) for every RoboMME release demo
(Context-for-VLA, 2026-10-16). The method of scripts/w1/robomme_w2_subgoal_replay.py (W2 condition C): replay each release
episode's OWN recorded actions (episodes/<task>/epNNN.h5['actions']) through a fresh env built exactly as
scripts/w1/build_robomme_release.replay_demo builds it (BenchmarkEnvBuilder(..., dataset 'train').make_env_for_episode,
reset -- which plays the video demonstration -- then actions[1:]), with build_robomme_release.worker_init (imported
UNCHANGED: obs_mode 'state', no camera is rendered). The loop below is replay_demo's, with one addition: at every recorded
frame, after ctx.update(), w7_spatial.frame_record(ctx, info) is stored next to ctx.fields(). Cross-checks per episode:
progress / memory == the release HDF5's own context_progress / context_memory, and the C text (info
['simple_subgoal_online']) == the W2 release's C table (datasets/w2-robomme-text-20260929) when given.

Output (NEVER inside a release): <out>/<task>/epNNN.w7.json.gz = {episode_id, task, episode, frames, replay_frames, error,
instruction, progress_match, memory_match, subgoal_match, runs: [[first_frame, record], ...] (record = the frame record,
stored again only when it changes), wall_s}. Resumable (an existing output without 'error' is skipped).
Usage (dev host, RoboMME runtime python; ~25 min with 4 processes; wrap in flock /tmp/context-vla-heavy.lock):
  source /tmp/context-vla-runtime-20260929/robomme/env.sh
  flock /tmp/context-vla-heavy.lock $ROBOMME_PY scripts/w7/w7_replay.py --out logs/w7-20261016/replay --procs 4
"""
from __future__ import annotations

import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import concurrent.futures as cf
import gzip
import json
import pathlib
import sys
import time
import traceback

ROOT = pathlib.Path(("$CVLA_ROOT").replace("$CVLA_ROOT", CVLA_ROOT))
HERE = pathlib.Path(__file__).resolve().parent
_W: dict = {}


def _init(code_dir: str, render_backend: str, w2_release: str):
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, code_dir)
    import build_robomme_release as brr
    brr.worker_init(render_backend, code_dir, 1)
    import w7_spatial
    _W.update(brr=brr, sp=w7_spatial)
    if w2_release:
        import numpy as np
        rel = pathlib.Path(w2_release)
        _W["c_strings"] = json.loads((rel / "prompts-C.json").read_text())
        _W["c_index"] = np.load(rel / "prompts-C.npy", mmap_mode="r")


def replay_w7(task: str, ep: int, actions, dataset: str = "train") -> dict:
    """build_robomme_release.replay_demo's loop (same env, reset, steps) + the w7 frame record of every frame."""
    import numpy as np  # noqa: F401
    from robomme.env_record_wrapper import BenchmarkEnvBuilder
    brr, sp = _W["brr"], _W["sp"]
    ctxmod = brr._WORKER["ctx"]
    t0 = time.time()
    env = BenchmarkEnvBuilder(env_id=task, dataset=dataset, action_space="joint_angle",
                              max_steps=100000).make_env_for_episode(ep)
    obs, info = env.reset()
    goals = info.get("task_goal")
    instruction = goals[0] if isinstance(goals, (list, tuple)) else str(goals)
    ctx = ctxmod.EpisodeContext(task, env)
    ctx.update()
    frames = []

    def record(inf):
        frames.append(sp.frame_record(ctx, inf))

    record(info)
    error = None
    for k in range(1, len(actions)):
        obs, _, _, _, info = env.step(actions[k])
        if obs is None or (info or {}).get("status") == "error":
            error = (info or {}).get("error_message", "no observation")
            break
        ctx.update()
        record(info)
    env.close()
    return {"instruction": instruction, "frames": frames, "error": error, "warnings": ctx.warnings[:20],
            "replay_s": round(time.time() - t0, 2)}


def _one(job: dict) -> dict:
    import h5py
    import numpy as np
    task, ep, episode_id = job["task"], job["episode"], job["episode_id"]
    out_path = pathlib.Path(job["out_dir"]) / task / ("ep%03d.w7.json.gz" % ep)
    if out_path.is_file():
        try:
            prev = json.loads(gzip.decompress(out_path.read_bytes()))
            if "error" not in prev or prev["error"] is None:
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
        rp = replay_w7(task, ep, actions, "train")
        fr = rp["frames"]
        n = len(fr)
        rec.update(frames=frames, replay_frames=n, error=rp["error"], instruction=rp["instruction"],
                   warnings=rp["warnings"],
                   progress_match="%d/%d" % (sum(fr[k]["progress"] == rel_p[k] for k in range(min(n, frames))), n),
                   memory_match="%d/%d" % (sum(fr[k]["memory"] == rel_m[k] for k in range(min(n, frames))), n))
        if "c_strings" in _W:
            cs, ci = _W["c_strings"], _W["c_index"]
            want = [cs[int(ci[job["start"] + k])].split("\nsubgoal: ", 1)[1] for k in range(min(n, frames))]
            rec["subgoal_match"] = "%d/%d" % (sum(fr[k]["subgoal"] == want[k] for k in range(min(n, frames))), n)
        runs, last = [], None
        for k, r in enumerate(fr):
            if r != last:
                runs.append([k, r])
                last = r
        rec["runs"] = runs
        if n < frames and rp["error"] is None:
            rec["error"] = "replay ended after %d of %d frames" % (n, frames)
    except Exception as e:  # noqa: BLE001
        rec["error"] = "%s: %s" % (type(e).__name__, e)
        rec["traceback"] = traceback.format_exc()[-3000:]
    rec["wall_s"] = round(time.time() - t0, 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(rec, separators=(",", ":")).encode(), 6))
    tmp.replace(out_path)
    return {"task": task, "episode": ep, "skipped": False, "error": rec.get("error"), "wall_s": rec["wall_s"],
            "progress_match": rec.get("progress_match"), "memory_match": rec.get("memory_match"),
            "subgoal_match": rec.get("subgoal_match")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", default=str(ROOT / "datasets/w1-robomme-20260929"),
                    help="READ-ONLY source of episodes.json + per-demo actions/context arrays")
    ap.add_argument("--w2-release", default=str(ROOT / "datasets/w2-robomme-text-20260929"),
                    help="READ-ONLY: its C table is the subgoal cross-check ('' to skip)")
    ap.add_argument("--out", required=True, help="staging directory (never a release dir)")
    ap.add_argument("--code-dir", default=str(ROOT / "scripts/w1"), help="build_robomme_release.py + robomme_context.py")
    ap.add_argument("--render-backend", default="cpu")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--episodes", default="", help="comma list of episode ids (default: every release episode)")
    a = ap.parse_args()
    out = pathlib.Path(a.out).resolve()
    if out in (pathlib.Path(a.release).resolve(), pathlib.Path(a.w2_release).resolve() if a.w2_release else None) \
            or str(out).startswith(str((ROOT / "datasets").resolve())):
        raise SystemExit("refusing to write into a release / datasets directory")
    sys.path.insert(0, a.code_dir)
    import robomme_context as rc
    episodes = json.loads((pathlib.Path(a.release) / "episodes.json").read_text())
    tasks = rc.TASKS if a.tasks == "all" else a.tasks.split(",")
    wanted = set(x for x in a.episodes.split(",") if x)
    jobs = [{"task": e["task"], "episode": e["episode_index"], "episode_id": e["episode_id"], "start": e["start"],
             "h5": str(pathlib.Path(a.release) / e["h5"]), "out_dir": str(out)}
            for e in episodes if e["task"] in tasks and (not wanted or e["episode_id"] in wanted)]
    print("jobs:", len(jobs), "procs:", a.procs, flush=True)
    t0 = time.time()
    done = errors = skipped = mism = 0
    with cf.ProcessPoolExecutor(a.procs, initializer=_init, initargs=(a.code_dir, a.render_backend, a.w2_release)) as pool:
        for r in pool.map(_one, jobs):
            if r.get("skipped"):
                skipped += 1
            else:
                done += 1
                bad = [k for k in ("progress_match", "memory_match", "subgoal_match")
                       if r.get(k) and r[k].split("/")[0] != r[k].split("/")[1]]
                if r.get("error") or bad:
                    errors += bool(r.get("error"))
                    mism += bool(bad)
                    print("ISSUE", json.dumps(r), flush=True)
            if (done + skipped) % 50 == 0:
                print("progress %d/%d done=%d skipped=%d errors=%d mismatched=%d elapsed=%.0fs" %
                      (done + skipped, len(jobs), done, skipped, errors, mism, time.time() - t0), flush=True)
    print("W7_REPLAY_TOTAL done=%d skipped=%d errors=%d mismatched=%d elapsed=%.0fs"
          % (done, skipped, errors, mism, time.time() - t0), flush=True)
    return 1 if errors or mism else 0


if __name__ == "__main__":
    sys.exit(main())
