#!/usr/bin/env python3
"""Offline per-frame subgoal extraction for wave-2 condition C/C+PM (Context-for-VLA, 2026-09-29).

The published w1-robomme-20260929 release stores context_progress/context_memory per frame (from the original
build's offline replay) but not the benchmark's online subgoal (info["simple_subgoal_online"]) -- nobody needed
it for I/I+M/I+P/I+PM/N. This script recovers it WITHOUT touching the raw HuggingFace archives (datasets/
robomme-raw/*.h5.tar.xz, 512 GB decompressed) and WITHOUT any GPU: it replays each release episode's OWN
recorded actions (episodes/<task>/epNNN.h5["actions"], already unpacked, a few hundred KB/episode) through a
fresh env with build_robomme_release.replay_demo -- the SAME mechanism the original release build already used
for context_progress/context_memory (obs_mode="state", no camera rendering; see build_robomme_release.py
worker_init/replay_demo, imported here UNCHANGED, never modified). replay_demo already computes a per-step
`subgoal` list (used internally only for its subgoal_agreement metric against the raw recording, then
discarded) -- this script is the first thing to persist it.

Determinism: env creation is per-episode and uses the episode's own recorded `seed`/`difficulty` (implicitly,
via BenchmarkEnvBuilder(...).make_env_for_episode(ep) against the "train" split, exactly like the original
build). A dev-host timing probe (5 episodes, incl. two video-demo tasks) measured 1.4-6.0 s/episode with no
rendering; per-task cross-check against the release's own context_progress/context_memory matched 100%
(the project notes), so this ran directly on the dev host (no GPU
worker / group spec needed -- see the project notes sec. 9.2 for the estimate that ruled it out).

Output (NEVER inside the published release directory): <out>/<task>/epNNN.subgoal.json, one per episode:
{"episode_id", "task", "frames", "subgoal": [str, ...] (len == frames), "progress_match", "memory_match"
(cross-check count against the release's own arrays, "n/n" form), "replay_frames", "error", "wall_s"}.
Resumable: an episode whose output file already exists and has no "error" is skipped.
"""
from __future__ import annotations

import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import concurrent.futures as cf
import json
import pathlib
import sys
import time
import traceback

ROOT = pathlib.Path(("$CVLA_ROOT").replace("$CVLA_ROOT", CVLA_ROOT))
_W: dict = {}


def _init(code_dir: str, render_backend: str):
    sys.path.insert(0, code_dir)
    import build_robomme_release as brr
    brr.worker_init(render_backend, code_dir, 1)
    _W["brr"] = brr


def _one(job: dict) -> dict:
    import h5py
    import numpy as np
    brr = _W["brr"]
    task, ep, episode_id = job["task"], job["episode"], job["episode_id"]
    out_path = pathlib.Path(job["out_dir"]) / task / ("ep%03d.subgoal.json" % ep)
    if out_path.is_file():
        prev = json.loads(out_path.read_text())
        if "error" not in prev:
            return {"task": task, "episode": ep, "skipped": True}
    rec = {"episode_id": episode_id, "task": task, "episode": ep}
    t0 = time.time()
    try:
        with h5py.File(job["h5"], "r") as f:
            actions = np.asarray(f["actions"][()], dtype=np.float32)
            rel_progress = [x.decode() if isinstance(x, bytes) else x for x in f["context_progress"][()]]
            rel_memory = [x.decode() if isinstance(x, bytes) else x for x in f["context_memory"][()]]
            frames = int(f.attrs["frames"])
        rp = brr.replay_demo(task, ep, actions, "train")
        n = len(rp["subgoal"])
        rec.update(frames=frames, replay_frames=n, error=rp["error"],
                   progress_match="%d/%d" % (sum(a == b for a, b in zip(rp["progress"], rel_progress[:n])), n),
                   memory_match="%d/%d" % (sum(a == b for a, b in zip(rp["memory"], rel_memory[:n])), n),
                   subgoal=(rp["subgoal"] + [rp["subgoal"][-1] if rp["subgoal"] else "All tasks completed"]
                            * (frames - n)))
        if rp["error"] is not None:
            rec["error"] = rp["error"]
    except Exception as e:
        rec["error"] = "%s: %s" % (type(e).__name__, e)
        rec["traceback"] = traceback.format_exc()[-3000:]
    rec["wall_s"] = round(time.time() - t0, 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    tmp.replace(out_path)
    return {"task": task, "episode": ep, "skipped": False, "error": rec.get("error"), "wall_s": rec["wall_s"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", default=str(ROOT / "datasets/w1-robomme-20260929"),
                    help="READ-ONLY source of episodes.json + per-demo actions/context arrays")
    ap.add_argument("--out", required=True, help="staging directory for *.subgoal.json (never the release dir)")
    ap.add_argument("--code-dir", default=str(ROOT / "scripts/w1"))
    ap.add_argument("--render-backend", default="cpu")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--tasks", default="all")
    a = ap.parse_args()
    if pathlib.Path(a.out).resolve() == pathlib.Path(a.release).resolve():
        raise SystemExit("refusing to write into the release directory")
    sys.path.insert(0, a.code_dir)
    import robomme_context as rc
    episodes = json.loads((pathlib.Path(a.release) / "episodes.json").read_text())
    tasks = rc.TASKS if a.tasks == "all" else a.tasks.split(",")
    jobs = [{"task": e["task"], "episode": e["episode_index"], "episode_id": e["episode_id"],
            "h5": str(pathlib.Path(a.release) / e["h5"]), "out_dir": a.out}
           for e in episodes if e["task"] in tasks]
    print("jobs:", len(jobs), "procs:", a.procs, flush=True)
    t0 = time.time()
    done = errors = skipped = 0
    with cf.ProcessPoolExecutor(a.procs, initializer=_init, initargs=(a.code_dir, a.render_backend)) as pool:
        for r in pool.map(_one, jobs):
            if r.get("skipped"):
                skipped += 1
            else:
                done += 1
                if r.get("error"):
                    errors += 1
                    print("ERROR", r["task"], r["episode"], r["error"], flush=True)
            if (done + skipped) % 50 == 0:
                print("progress %d/%d done=%d skipped=%d errors=%d elapsed=%.0fs" %
                     (done + skipped, len(jobs), done, skipped, errors, time.time() - t0), flush=True)
    print("TOTAL done=%d skipped=%d errors=%d elapsed=%.0fs" % (done, skipped, errors, time.time() - t0))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
