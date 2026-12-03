#!/usr/bin/env python3
"""Smoke check of robomme_context.py on live RoboMME episodes without a policy (Context-for-VLA, 2026-09-29).

For each task: fresh env (state observations, no camera capture), reset (plays the video demo), then --steps
"hold" actions (current joints, gripper open); prints progress/memory at the chosen steps so the causal gating is
visible (e.g. ButtonUnmask memory appears only after the containers came down, PickHighlight only after the
highlight ended, StopCube arrivals increase with time). Optional --counter prints N-vs-I+PM token lengths.
"""
import argparse
import json
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--dataset", default="test")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--show", default="0,20,40,110")
    ap.add_argument("--render-backend", default="cpu")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--pylib", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    if a.pylib:
        sys.path.insert(0, a.pylib)
    from build_robomme_release import worker_init
    worker_init(a.render_backend, str(HERE), 1)
    import numpy as np
    import robomme_context as ctxmod
    from robomme.env_record_wrapper import BenchmarkEnvBuilder
    counter = ctxmod.PaligemmaCounter(a.tokenizer) if a.tokenizer else None
    show = {int(x) for x in a.show.split(",")}
    tasks = ctxmod.TASKS if a.tasks == "all" else a.tasks.split(",")
    report = {}
    for t in tasks:
        t0 = time.time()
        env = BenchmarkEnvBuilder(env_id=t, dataset=a.dataset, action_space="joint_angle",
                                  max_steps=100000).make_env_for_episode(a.episode)
        obs, info = env.reset()
        instr = info["task_goal"][0]
        ctx = ctxmod.EpisodeContext(t, env)
        ctx.update()
        rows = []
        q = np.asarray(obs["joint_state_list"][-1], np.float64).reshape(-1)[:7]
        for k in range(a.steps + 1):
            if k in show:
                p, m = ctx.fields()
                row = {"step": k, "progress": p, "memory": m}
                if counter:
                    pm = ctxmod.render_prompt("I+PM", instr, p, m)
                    n = ctxmod.render_prompt("N", instr, p, m, counter)
                    row.update(tokens_I=counter(instr), tokens_IPM=counter(pm), tokens_N=counter(n))
                rows.append(row)
            if k == a.steps:
                break
            obs, _, term, trunc, info = env.step(np.concatenate([q, [1.0]]))
            if obs is None:
                rows.append({"step": k, "error": info.get("error_message")})
                break
            ctx.update()
        env.close()
        report[t] = {"instruction": instr, "rows": rows, "warnings": ctx.warnings, "wall_s": round(time.time() - t0, 1)}
        print("==", t, "|", instr, "| %.1fs" % report[t]["wall_s"], flush=True)
        for r in rows:
            print("   ", json.dumps(r), flush=True)
        if ctx.warnings:
            print("    WARN", ctx.warnings[:3], flush=True)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
