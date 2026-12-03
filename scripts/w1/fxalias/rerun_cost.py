#!/usr/bin/env python3
"""Re-evaluation cost of the fixture-ref fix (read-only estimate, 2026-10-11).

For each candidate rerun cell (family, subset, condition, seeds) and each affected task, the cost per episode is the
mean recorded episode_wall_s of the same family / task / renderer in the existing final own units of that condition
(4 runners share one H100 per shard, as in every RoboCasa shard), plus a fixed per-shard overhead (staging,
policy-server start and checks).  GetToastedBread is priced on OSMesa (EGL-unsafe since 10-09), like StirVegetables
and WashLettuce; the other tasks on EGL.

usage: rerun_cost.py --eval-root runs/w1-eval --out JSON
"""
import argparse
import collections
import glob
import json
import math
import os
import statistics

TASKS = ("GetToastedBread", "WaffleReheat", "StirVegetables", "PanTransfer", "SteamInMicrowave", "WashLettuce",
         "RecycleBottlesByType")
OSMESA = {"GetToastedBread", "StirVegetables", "WashLettuce", "RinseSinkBasin", "ScrubCuttingBoard"}
RUNNERS = 4
SHARD_OVERHEAD_H = 0.25        # staging + server start + policy check, per 1-GPU shard (observed 10-20 min)
CAPACITY_RUNNER_S = 21120      # w1_eval_plan: runner-seconds one shard may plan into one 150-minute round
ROUND_H = 2.5                  # one round (upper bound: every shard holds its GPU for the whole round)
OSM_FACTOR = 3.0               # OSMesa / EGL episode wall when a task has no OSMesa sample in that cell
EPISODES = 20                   # final protocol e00-19
# (label, shard prefix pattern for wall-time samples, seeds)
CELLS = [
    ("pi05 d100 I+PM", "w1ev-robocasa-IPM-s{seed}-k29999-own-rc", [0, 1, 2], 5),
    ("pi05 d100 I+P", "w1ev-robocasa-IP-s{seed}-k29999-own-rc", [0, 1, 2], 5),
    ("pi05 d100 I+M", "w1ev-robocasa-IM-s{seed}-k29999-own-rc", [0, 1, 2], 5),
    ("pi05 d025 I+PM", "w1ev-robocasa-w2d-d025-IPM-s{seed}-k29999-own-rc", [0, 1, 2], 3),
    ("gr00t d100 I+PM", "w1ev-robocasa-g16-d100-IPM-s{seed}-k20000-own-rc", [0, 1, 2], 5),
    ("gr00t d025 I+PM", "w1ev-robocasa-g16-d025-IPM-s{seed}-k20000-own-rc", [0, 1, 2], 3),
    ("hy d100 I+PM", "w1ev-robocasa-hy-d100-IPM-s{seed}-k30000-own-rc", [0, 1, 2], 3),
    ("hy d025 I+PM", "w1ev-robocasa-hy-d025-IPM-s{seed}-k30000-own-rc", [0, 1, 2], 3),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    walls = collections.defaultdict(list)       # (label, task, render) -> [s]
    for label, pat, seeds, _ in CELLS:
        for s in seeds:
            for d in glob.glob(os.path.join(a.eval_root, pat.format(seed=s) + "*")):
                for t in TASKS:
                    for f in glob.glob(os.path.join(d, "out", "episodes", t, "ep*.json")):
                        try:
                            r = json.load(open(f))
                        except Exception:  # noqa: BLE001
                            continue
                        if r.get("episode_wall_s"):
                            walls[(label, t, r.get("render_backend"))].append(float(r["episode_wall_s"]))
    out, total = {}, {}
    for label, _, _, n_seeds in CELLS:
        row, egl_runner_s, osm_shards, osm_runner_s = {}, 0.0, 0, 0.0
        for t in TASKS:
            want = "osmesa" if t in OSMESA else "egl"
            xs = walls.get((label, t, want)) or []
            if not xs and want == "osmesa":       # no OSMesa sample yet (GetToastedBread before its rerun)
                eg = walls.get((label, t, "egl")) or []
                xs = [x * OSM_FACTOR for x in eg]
                want = "osmesa (egl x%.1f)" % OSM_FACTOR
            mean = statistics.mean(xs) if xs else None
            row[t] = {"render": want, "samples": len(xs), "mean_episode_wall_s": round(mean, 1) if mean else None}
            if mean is None:
                continue
            if t in OSMESA:
                osm_runner_s += EPISODES * mean
                osm_shards += max(1, math.ceil(EPISODES * mean / CAPACITY_RUNNER_S))
            else:
                egl_runner_s += EPISODES * mean
        egl_shards = max(1, math.ceil(egl_runner_s / CAPACITY_RUNNER_S))
        shards = n_seeds * (egl_shards + osm_shards)
        busy = n_seeds * (egl_runner_s + osm_runner_s) / RUNNERS / 3600.0
        gpu_h = busy + shards * SHARD_OVERHEAD_H
        total[label] = {"seeds": n_seeds, "episodes": n_seeds * EPISODES * len(TASKS), "shards": shards,
                        "gpu_h": round(gpu_h, 1), "gpu_h_round_upper": round(shards * ROUND_H, 1)}
        out[label] = row
        print("%-16s %s | %d shards, %.0f GPU-h (upper %.0f)" % (label, "  ".join(
            "%s %s" % (t[:8], ("%.0fs" % v["mean_episode_wall_s"]) if v["mean_episode_wall_s"] else "?")
            for t, v in row.items()), shards, gpu_h, shards * ROUND_H))
    json.dump({"cells": out, "totals": total, "runners_per_gpu": RUNNERS, "capacity_runner_s": CAPACITY_RUNNER_S,
               "shard_overhead_h": SHARD_OVERHEAD_H, "osm_factor_if_no_sample": OSM_FACTOR},
              open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
