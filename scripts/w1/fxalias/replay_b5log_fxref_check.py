#!/usr/bin/env python3
"""State-level check of the fixture-ref fix on recorded closed-loop episodes (PREPARED, needs a CPU sim worker).

The b5log units (pi0.5 RoboCasa condition I, 2026-10-05) logged every returned action chunk (timing npz 'chunks',
float32) and, like every --condition run, the v2 progress/memory fields per chunk.  This script re-creates each
episode's live scene the way the runner did (gym.make robocasa/<task> split=target seed=make_seed;
env.reset(seed=episode_seed); the scene.sim_state hash must match the record), replays the executed actions
(chunks[:, :replan_steps]) through env.step(convert_action(a)), and observes every step with BOTH generators:
  legacy  = robocasa_context v2 (expected: identical to the recorded fields -> the replay is faithful)
  fixed   = robocasa_context v2.1 (expected: identical to legacy after renaming the aliased fixture to its ref name
            with the generator's preposition; any other difference is a fixture-order tie and is listed).
Pass: for every replayed episode, legacy == recorded on every chunk up to the recorded step count, and
fixed == rename(legacy) on every chunk, or the listed differences are explained by fixture order.
Episodes: b5log_alias_eps.json (119 pi0.5 I episodes whose fields contain the alias; scan of w4rpev-*-b5log-*).

Run in the RoboCasa runtime (source .../robocasa/env.sh; MUJOCO_GL=osmesa), one process per slot:
  replay_b5log_fxref_check.py --plan replay_check_plan.json --slot K --legacy OLD.py --fixed NEW.py --out DIR
  (or --episodes LIST --shard i/n).  Finished episodes are skipped (resume).  CPU only; ~0.3-0.5 s/step with
OSMesa (camera observations are part of the env), ~2 GB per process.  Never on the dev host (no simulators there):
the worker job is built by prepare_replay_check.py (phase-0 group, scripts/w1/fxalias/replay_check_probe.sh).
"""
import argparse
import hashlib
import importlib.util
import json
import pathlib
import re
import sys
import time

import numpy as np

ALIAS = "init robot base ref"
CANON = {"GetToastedBread": "toaster", "WaffleReheat": "microwave", "StirVegetables": "stove",
         "PanTransfer": "stove", "SteamInMicrowave": "sink", "WashLettuce": "sink"}
ON_WORDS = ("counter", "stove", "table", "island", "scale", "burner")


def rename(text, word):
    prep = "on" if any(w in word for w in ON_WORDS) else "in"
    text = re.sub(r"\bin " + re.escape(ALIAS), prep + " " + word, text)
    return text.replace(ALIAS, word)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sim_hash(inner):
    return hashlib.sha256(np.ascontiguousarray(inner.sim.get_state().flatten()).tobytes()).hexdigest()[:16]


def replay(item, legacy, fixed, max_remake=4):
    import gymnasium as gym
    import robocasa  # noqa: F401
    from robocasa.utils.env_utils import convert_action
    rec = json.load(open(item["file"]))
    chunks = np.load(item["file"].replace("/episodes/", "/timing/").replace(".json", ".npz"))["chunks"]
    task, seed = rec["task"], rec["episode_seed"]
    env = None
    for _ in range(max_remake):       # 6 tasks sample their scene non-deterministically per process
        env = gym.make("robocasa/%s" % task, split="target", seed=rec.get("make_seed") or seed)
        env.reset(seed=seed)
        if sim_hash(env.unwrapped.env) == (rec.get("scene") or {}).get("sim_state"):
            break
        env.close()
        env = None
    if env is None:
        return {"file": item["file"], "status": "scene_mismatch"}
    inner = env.unwrapped.env
    instr = rec["instruction"]
    ctx_l, ctx_f = legacy.EpisodeContext(inner, instr), fixed.EpisodeContext(inner, instr)
    ctx_l.observe(inner)
    ctx_f.observe(inner)
    recorded = rec.get("fields_per_chunk") or []
    k = rec.get("replan_steps") or 5
    steps = int(rec.get("steps") or 0)
    word = CANON[task]
    res = {"file": item["file"], "task": task, "chunks": 0, "legacy_mismatch": [], "fixed_vs_rename_mismatch": [],
           "alias_chunks": 0}
    t = 0
    for c in range(len(chunks)):
        if t >= steps:
            break
        fl, ff = ctx_l.fields(), ctx_f.fields()
        if c < len(recorded) and fl != recorded[c] and len(res["legacy_mismatch"]) < 5:
            res["legacy_mismatch"].append([c, recorded[c], fl])
        ren = {kk: rename(v, word) for kk, v in fl.items()}
        res["alias_chunks"] += any(ALIAS in v for v in fl.values())
        if ff != ren and len(res["fixed_vs_rename_mismatch"]) < 20:
            res["fixed_vs_rename_mismatch"].append([c, ren, ff])
        res["chunks"] += 1
        for act in chunks[c][:k]:
            if t >= steps:
                break
            env.step(convert_action(np.asarray(act, dtype=np.float64)))
            ctx_l.observe(inner)
            ctx_f.observe(inner)
            t += 1
    env.close()
    res["status"] = "ok" if not res["legacy_mismatch"] else "replay_diverged"
    res["pass"] = res["status"] == "ok" and not res["fixed_vs_rename_mismatch"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", help="JSON list of {file: absolute episode record path, ...}")
    ap.add_argument("--shard", default="0/1", help="with --episodes: take items i::n")
    ap.add_argument("--plan", help="replay_check_plan.json (prepare_replay_check.py): episodes with a slot each")
    ap.add_argument("--slot", type=int, help="with --plan: replay the episodes of this slot")
    ap.add_argument("--legacy", required=True)
    ap.add_argument("--fixed", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadline-unix", type=float, default=0.0, help="start no new episode after this time")
    a = ap.parse_args()
    legacy = load_module(a.legacy, "rc_legacy")
    fixed = load_module(a.fixed, "rc_fixed")
    if a.plan:
        items = [x for x in json.load(open(a.plan))["episodes"] if x["slot"] == a.slot]
    else:
        i, n = map(int, a.shard.split("/"))
        items = json.load(open(a.episodes))[i::n]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for it in items:
        name = it["file"].replace("/", "__")[-180:]
        dest = out / (name + ".result.json")
        if dest.exists():          # resume: an episode is replayed once
            continue
        if a.deadline_unix and time.time() > a.deadline_unix:
            print(json.dumps({"deadline": True, "left": it["file"]}), flush=True)
            continue
        t0 = time.time()
        try:
            r = replay(it, legacy, fixed)
        except Exception as ex:  # noqa: BLE001
            r = {"file": it["file"], "status": "error", "error": "%s: %s" % (type(ex).__name__, ex)}
        r["wall_s"] = round(time.time() - t0, 1)
        tmp = dest.with_name(dest.name + ".tmp")
        tmp.write_text(json.dumps(r, indent=1))
        tmp.replace(dest)
        print(json.dumps({k: r.get(k) for k in ("file", "status", "pass", "chunks", "alias_chunks", "wall_s")}),
              flush=True)


if __name__ == "__main__":
    main()
