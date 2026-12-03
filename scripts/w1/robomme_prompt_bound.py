#!/usr/bin/env python3
"""Worst-case RoboMME prompt length at evaluation time (Context-for-VLA, 2026-09-29).

For every evaluation episode (BenchmarkEnvBuilder dataset=test, episodes 0-49 = the W1 eval plan) the env is built and
reset exactly as in evaluation (fresh env, the video demonstration plays inside reset; state-only observations), and
robomme_context.EpisodeContext renders progress/memory under worst-case assumptions that no rollout can exceed:
  * every subtask of the env's task list is complete (task-list counters are bounded by that list, which is
    fixed at reset), every video-demonstration item is remembered, every gate (containers covered, highlight gone) open;
  * every object position is a 3-digit <row, col> (Gemma splits digits, so any 3-digit pair costs the same);
  * physical counters at their physical bound: BinFill every cube of each colour in the bin, StopCube 1300 arrivals
    (> max_steps / 2, 4 digits).
Token counts use the pi0.5 PaliGemma path of the W1 policy (discrete_state_input=False): BOS + cleaned text + "\\n".
Writes one JSON line per episode and prints per-task maxima per condition.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import sys
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
ROOT = pathlib.Path(("$CVLA_ROOT").replace("$CVLA_ROOT", CVLA_ROOT))
_W = {}


def init(render_backend, pylib):
    sys.path.insert(0, str(HERE))
    if pylib:
        sys.path.insert(0, pylib)
    import build_robomme_release as brr
    brr.worker_init(render_backend, str(HERE), 1)
    import robomme_context as rc
    _W.update(rc=rc, counter=rc.PaligemmaCounter(str(ROOT / "cache/big_vision/paligemma_tokenizer.model")))


def worst(job):
    task, ep, dataset, max_steps = job
    rc, cnt = _W["rc"], _W["counter"]
    out = {"task": task, "episode": ep, "dataset": dataset}
    t0 = time.time()
    try:
        from robomme.env_record_wrapper import BenchmarkEnvBuilder
        env = BenchmarkEnvBuilder(env_id=task, dataset=dataset, action_space="joint_angle",
                                  max_steps=max_steps).make_env_for_episode(ep)
        _, info = env.reset()
        goals = info.get("task_goal")
        instr = goals[0] if isinstance(goals, (list, tuple)) else str(goals)
        u = env.unwrapped
        ctx = rc.EpisodeContext(task, env)
        tl = list(ctx._task_list)
        out.update(instruction=instr, difficulty=getattr(u, "difficulty", None),
                   task_list=[[str(t.get("name", "")), bool(t.get("demonstration", False))] for t in tl])

        def completed(demo):
            return [t for t in tl if bool(t.get("demonstration", False)) == demo
                    and str(t.get("name", "")).strip().lower() not in rc.SKIP_NAMES]

        ctx._completed = completed
        ctx._at = lambda actor: "<255, 255>"
        ctx.bins_seen_away = ctx.bins_covered = True
        ctx.highlight_seen_on = ctx.highlight_done = True
        ctx.stop_visits = max_steps
        if task == "BinFill":
            for c in ("red", "blue", "green"):
                setattr(u, "%s_cubes_in_bin" % c, len(getattr(u, "%s_cubes" % c, []) or []))
        if task in ("ButtonUnmask", "ButtonUnmaskSwap", "VideoUnmask", "VideoUnmaskSwap"):
            out["unmask_pairs"] = len(ctx._unmask_pairs())
        if task == "PickHighlight":
            out["highlight_cubes"] = len(ctx._highlight_cubes())
        p, m = ctx.fields()
        out.update(progress=p, memory=m, warnings=ctx.warnings[:5])
        out["tokens"] = {c: cnt(rc.render_prompt(c, instr, p, m)) for c in ("I", "I+P", "I+M", "I+PM")}
        env.close()
    except Exception as e:
        out["error"] = "%s: %s" % (type(e).__name__, e)
        out["traceback"] = traceback.format_exc()[-1500:]
    out["wall_s"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--episodes", default="0-49")
    ap.add_argument("--dataset", default="test")
    ap.add_argument("--max-steps", type=int, default=1300)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--render-backend", default="cpu")
    ap.add_argument("--pylib", default=str(ROOT / "envs/w1-pylib-20260929"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    import build_robomme_release as brr
    tasks = brr.TASKS if a.tasks == "all" else a.tasks.split(",")
    jobs = [(t, ep, a.dataset, a.max_steps) for t in tasks for ep in brr.parse_episodes(a.episodes)]
    done = set()
    outp = pathlib.Path(a.out)
    if outp.exists():
        for line in outp.read_text().splitlines():
            r = json.loads(line)
            if "error" not in r:
                done.add((r["task"], r["episode"]))
    jobs = [j for j in jobs if (j[0], j[1]) not in done]
    with open(outp, "a") as f, cf.ProcessPoolExecutor(a.procs, initializer=init,
                                                      initargs=(a.render_backend, a.pylib)) as pool:
        for r in pool.map(worst, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(r["task"], r["episode"], r.get("tokens"), r.get("error", ""), r["wall_s"], flush=True)
    rows = [json.loads(line) for line in outp.read_text().splitlines()]
    summary = {}
    for t in tasks:
        rs = [r for r in rows if r["task"] == t and "tokens" in r]
        if rs:
            best = max(rs, key=lambda r: r["tokens"]["I+PM"])
            summary[t] = {"episodes": len(rs), "errors": sum(1 for r in rows if r["task"] == t and "error" in r),
                          **{c: max(r["tokens"][c] for r in rs) for c in ("I", "I+P", "I+M", "I+PM")},
                          "argmax_episode": best["episode"]}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
