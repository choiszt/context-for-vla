#!/usr/bin/env python3
"""Effect of the RoboCasa fixture-naming defect on the stage-1 RoboCasa numbers (read-only analysis, 2026-10-11).

Episodes come from scan_alias.py (every closed-loop record) plus scan_rbbt_counter.py (RecycleBottlesByType "counter").
Two bases for which episodes a unit counts:
  --basis snapshot   the units and per-task renderers of a results.json snapshot (the 10-08 report: GetToastedBread on
                     EGL); every unit's per-task successes are checked against the snapshot
  --basis complete   the frozen unit files with extract_data.py's effective-shard rule (a task moved to OSMesa counts
                     only its OSMesa shards); a unit is used only if every planned (task, episode) has a final record
Replication unit = training seed: seed-paired differences with a t interval (as make_report_v2.py).  Episode-paired
analyses use (seed, task, episode) cells whose two runs started from the same scene (scene.sim_state hash).

Affected tasks: alias6 = the six tasks whose aliased fixture is named "init robot base ref"; affected7 = alias6 +
RecycleBottlesByType (dining island named "counter" in about half of its scenes).  other9 = the remaining nine tasks.

usage: alias_effect.py --episodes E.jsonl --rbbt R.jsonl --units-dir D --basis complete|snapshot [--snapshot S.json]
                       --out OUT.json
"""
import argparse
import collections
import glob
import json
import math
import os
import random
import statistics

ALIAS_TASKS = ("GetToastedBread", "WaffleReheat", "StirVegetables", "PanTransfer", "SteamInMicrowave", "WashLettuce")
RBBT = "RecycleBottlesByType"
NONDET = {"RinseSinkBasin", "WashLettuce", "ScrubCuttingBoard", "SteamInMicrowave", "StirVegetables", "PanTransfer"}
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
COND = {"I": "I", "IP": "I+P", "IM": "I+M", "IPM": "I+PM", "N": "N"}
FAMILY_STEP = {"w1": ("pi05", 29999), "w2s": ("pi05", 29999), "w2d": ("pi05", 29999), "g16": ("gr00t", 20000),
               "hy": ("hy", 30000)}
SNAP_CELLS = [("pi05", ("w1", "w2s"), "d100", 29999, "pi05"), ("pi05", ("w2d",), "d025", 29999, "pi05"),
              ("gr00t-n1.6", ("g16",), "d100", 20000, "gr00t"), ("gr00t-n1.6", ("g16",), "d025", 20000, "gr00t"),
              ("hy-vla", ("hy",), "d100", 30000, "hy"), ("hy-vla", ("hy",), "d025", 30000, "hy")]


def tci(diffs):
    n = len(diffs)
    if n == 0:
        return None
    m = sum(diffs) / n
    if n < 2:
        return {"mean": m, "lo": None, "hi": None, "n": n}
    h = T975.get(n - 1, 1.96) * statistics.stdev(diffs) / math.sqrt(n)
    return {"mean": m, "lo": m - h, "hi": m + h, "n": n}


def boot(diffs, draws=4000, seed=0):
    if not diffs:
        return None
    rng = random.Random(seed)
    n = len(diffs)
    sims = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return {"mean": sum(diffs) / n, "lo": sims[int(0.025 * draws)], "hi": sims[int(0.975 * draws) - 1], "n": n}


def fmt(d, scale=1.0):
    if d is None:
        return "—"
    if d.get("lo") is None:
        return "%+.1f (n=%d)" % (scale * d["mean"], d["n"])
    return "%+.1f [%+.1f, %+.1f] (n=%d)" % (scale * d["mean"], scale * d["lo"], scale * d["hi"], d["n"])


def load_rows(path, rbbt):
    rows = collections.defaultdict(dict)       # shard -> (task, episode) -> row
    for line in open(path):
        r = json.loads(line)
        if r.get("task") == RBBT and (r["shard"], r.get("episode")) in rbbt:
            x = rbbt[(r["shard"], r["episode"])]
            r = dict(r, alias_field_chunks=x["bare_counter_field_chunks"], alias_field_first=x["bare_counter_field_first"],
                     alias_prompt_chunks=x["bare_counter_prompt_chunks"], alias_prompt_first=x["bare_counter_prompt_first"])
        k = (r["task"], r["episode"])
        old = rows[r["shard"]].get(k)
        if old is None or (r.get("attempt") or 0) > (old.get("attempt") or 0):
            rows[r["shard"]][k] = r
    return rows


def effective(unit):
    """extract_data.effective_shards for RoboCasa: (shard, tasks, render)."""
    moved = set(unit.get("osmesa_tasks") or [])
    moved.update(t for s in unit.get("shards", []) if s.get("render") == "osmesa" for t in s.get("tasks", []))
    out = []
    for s in unit.get("shards", []):
        render = s.get("render") or "egl"
        tasks = [t for t in s.get("tasks", []) if render == "osmesa" or t not in moved]
        if tasks:
            out.append((s, tasks, render))
    return out


def cells_complete(units_dir, rows):
    data = collections.defaultdict(dict)       # (family, subset, cond) -> seed -> {(task, ep): row}
    status = []
    for f in sorted(glob.glob(os.path.join(units_dir, "*_robocasa_own.json"))):
        run_id, kstep = os.path.basename(f).split("_")[:2]
        parts = run_id.split("-")
        if parts[0] not in FAMILY_STEP or parts[1] != "robocasa" or parts[2] not in COND:
            continue
        fam, step = FAMILY_STEP[parts[0]]
        if int(kstep.lstrip("k")) != step:
            continue
        subset = "d025" if "d025" in parts else "d100"
        seed = int(parts[-1].lstrip("s"))
        u = json.load(open(f))
        cells, missing = {}, 0
        for s, tasks, render in effective(u):
            got = rows.get(s["name"], {})
            for t in tasks:
                for e in s.get("episodes", []):
                    r = got.get((t, e))
                    if r is None or r.get("status") not in ("success", "failure"):
                        missing += 1
                        continue
                    cells[(t, e)] = r
        status.append({"unit": run_id, "seed": seed, "cond": COND[parts[2]], "family": fam, "subset": subset,
                       "episodes": len(cells), "missing": missing})
        if missing == 0 and cells:
            data[(fam, subset, COND[parts[2]])][seed] = cells
    return data, status


def cells_snapshot(snap_path, units_dir, rows):
    snap = json.load(open(snap_path))
    data, checks = collections.defaultdict(dict), []
    for u in snap["eval_units"]:
        if u["env"] != "robocasa" or u.get("mode") != "robocasa" or u["kind"] != "own":
            continue
        cell = [c for c in SNAP_CELLS if u["model"] == c[0] and u["wave"] in c[1] and u["subset"] == c[2]
                and u["step"] == c[3]]
        if not cell or u["condition"] not in COND.values():
            continue
        fam = cell[0][4]
        uf = os.path.join(units_dir, "%s_k%d_robocasa_own.json" % (u["run_id"], u["step"]))
        planned = json.load(open(uf))
        cells = {}
        for s in planned["shards"]:
            render = s.get("render") or "egl"
            for (t, e), r in rows.get(s["name"], {}).items():
                if t in u["tasks"] and u["renderers"].get(t) == render and e in s.get("episodes", []):
                    cells[(t, e)] = r
        for t, v in u["tasks"].items():
            got = [r for (tt, _), r in cells.items() if tt == t]
            k = sum(bool(r["success"]) for r in got)
            if len(got) != v["total"] or k != v["success"]:
                checks.append({"unit": u["run_id"], "task": t, "snapshot": v, "scan": [len(got), k]})
        data[(fam, u["subset"], u["condition"])][u["seed"]] = cells
    return data, checks


def analyse(data, fam, subset):
    res = {}
    get = lambda c: data.get((fam, subset, c), {})  # noqa: E731
    seeds = {c: sorted(get(c)) for c in COND.values()}
    res["seeds"] = {c: v for c, v in seeds.items() if v}
    if not get("I+PM") or not get("I"):
        return res
    all_tasks = sorted({t for c in COND.values() for cells in get(c).values() for (t, _) in cells})
    other9 = [t for t in all_tasks if t not in ALIAS_TASKS and t != RBBT]
    groups = {"all16": all_tasks, "alias6": [t for t in all_tasks if t in ALIAS_TASKS],
              "affected7": [t for t in all_tasks if t in ALIAS_TASKS or t == RBBT], "other9": other9,
              "other10": other9 + [RBBT], "RBBT": [RBBT]}

    def rate(cells, tasks):
        xs = [bool(r["success"]) for (t, _), r in cells.items() if t in tasks]
        return 100.0 * sum(xs) / len(xs) if xs else None

    rates = {(c, g): {s: rate(cells, ts) for s, cells in get(c).items()} for c in COND.values() for g, ts in
             groups.items()}
    res["rates"] = {"%s|%s" % k: v for k, v in rates.items() if v}
    res["means"] = {"%s|%s" % k: (sum(v.values()) / len(v) if v else None) for k, v in rates.items() if v}
    diffs = {}
    for a, b in (("I", "I+PM"), ("I", "I+P"), ("I", "I+M"), ("N", "I+PM")):
        for g in groups:
            ra, rb = rates[(a, g)], rates[(b, g)]
            common = sorted(set(ra) & set(rb))
            diffs["%s-%s|%s" % (b, a, g)] = tci([rb[s] - ra[s] for s in common if ra[s] is not None])
        for ga, gb in (("alias6", "other10"), ("affected7", "other9")):
            xa, xb, ya, yb = rates[(a, ga)], rates[(b, ga)], rates[(a, gb)], rates[(b, gb)]
            common = sorted(set(xa) & set(xb) & set(ya) & set(yb))
            diffs["DiD %s-%s %s-%s" % (b, a, ga, gb)] = tci([(xb[s] - xa[s]) - (yb[s] - ya[s]) for s in common])
    # dropping the episodes that showed the defect (I+PM) or would have (same event in I's own fields): biased
    ipm, i_ = get("I+PM"), get("I")
    for tag, use_i in (("either run", True), ("I+PM run", False)):
        ds = []
        for s in sorted(set(ipm) & set(i_)):
            keys = set(ipm[s]) & set(i_[s])
            bad = {k for k in keys if (ipm[s][k].get("alias_prompt_chunks") or 0) > 0
                   or (use_i and (i_[s][k].get("alias_field_chunks") or 0) > 0)}
            keep = keys - bad
            if keep:
                ds.append(100.0 * (sum(bool(ipm[s][k]["success"]) for k in keep)
                                   - sum(bool(i_[s][k]["success"]) for k in keep)) / len(keep))
        diffs["I+PM-I|all16 minus episodes with the defect in %s (biased)" % tag] = tci(ds)
    res["diffs"] = diffs
    # per affected task: exposure and success, every condition
    per_task = {}
    for t in groups["affected7"]:
        row = {}
        for c in COND.values():
            n = ns = ne = nes = served = 0
            fracs = []
            for cells in get(c).values():
                for (tt, _), r in cells.items():
                    if tt != t:
                        continue
                    n += 1
                    ns += bool(r["success"])
                    ev = (r.get("alias_field_chunks") or 0) > 0
                    ne += ev
                    nes += ev and bool(r["success"])
                    served += (r.get("alias_prompt_chunks") or 0) > 0
                    if ev and r.get("alias_field_first") is not None and r.get("n_chunks"):
                        fracs.append(r["alias_field_first"] / r["n_chunks"])
            if n:
                row[c] = {"episodes": n, "success": ns, "event_episodes": ne, "event_success": nes,
                          "served_alias_episodes": served,
                          "median_first_alias_frac": round(statistics.median(fracs), 3) if fracs else None}
        per_task[t] = row
    res["per_task"] = per_task
    # episode pairs I+PM vs I on the same scene, affected tasks; split by whether each run reached the aliased event
    pairs = collections.defaultdict(list)
    counts = collections.Counter()
    for s in sorted(set(ipm) & set(i_)):
        for k in sorted(set(ipm[s]) & set(i_[s])):
            if k[0] not in groups["affected7"]:
                continue
            a, b = i_[s][k], ipm[s][k]
            if a.get("sim_state") != b.get("sim_state"):
                counts["scene differs"] += 1
                continue
            d = int(bool(b["success"])) - int(bool(a["success"]))
            eb = (b.get("alias_prompt_chunks") or 0) > 0
            ea = (a.get("alias_field_chunks") or 0) > 0
            counts["I+PM %s / I %s" % ("event" if eb else "-", "event" if ea else "-")] += 1
            pairs["all"].append(d)
            pairs["both reached the event" if eb and ea else "I+PM reached only" if eb else
                  "I reached only" if ea else "neither"].append(d)
    res["paired_affected7"] = {k: boot(v) for k, v in pairs.items()}
    res["paired_counts"] = dict(counts)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--rbbt", required=True)
    ap.add_argument("--units-dir", required=True)
    ap.add_argument("--basis", choices=("complete", "snapshot"), required=True)
    ap.add_argument("--snapshot")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rbbt = {}
    for line in open(a.rbbt):
        x = json.loads(line)
        rbbt[(x["shard"], x["episode"])] = x
    rows = load_rows(a.episodes, rbbt)
    if a.basis == "complete":
        data, status = cells_complete(a.units_dir, rows)
        meta = {"unit_status": status}
        print("units complete:", sum(1 for s in status if s["missing"] == 0), "/", len(status),
              "incomplete:", [s["unit"] + ":%d" % s["missing"] for s in status if s["missing"]][:40])
    else:
        data, checks = cells_snapshot(a.snapshot, a.units_dir, rows)
        meta = {"snapshot_checks_failed": checks}
        print("snapshot check mismatches:", len(checks), checks[:5])
    out = {"basis": a.basis, "meta": meta, "cells": {}}
    keys = ("I+PM-I|all16", "I+PM-I|other9", "I+PM-I|alias6", "I+PM-I|affected7", "I+PM-I|RBBT",
            "DiD I+PM-I affected7-other9", "DiD I+PM-I alias6-other10", "I+PM-N|all16", "I+PM-N|other9",
            "DiD I+PM-N affected7-other9", "I+P-I|all16", "I+P-I|other9", "DiD I+P-I affected7-other9",
            "I+M-I|all16", "I+M-I|other9", "DiD I+M-I affected7-other9",
            "I+PM-I|all16 minus episodes with the defect in either run (biased)",
            "I+PM-I|all16 minus episodes with the defect in I+PM run (biased)")
    for fam in ("pi05", "gr00t", "hy"):
        for subset in ("d100", "d025"):
            res = analyse(data, fam, subset)
            out["cells"]["%s %s" % (fam, subset)] = res
            print("\n== %s %s seeds %s" % (fam, subset, res.get("seeds")))
            if "diffs" not in res:
                continue
            m = res["means"]
            print("  means all16: " + "  ".join("%s %.1f" % (c, m["%s|all16" % c]) for c in COND.values()
                                                 if m.get("%s|all16" % c) is not None))
            print("  means other9: " + "  ".join("%s %.1f" % (c, m["%s|other9" % c]) for c in COND.values()
                                                  if m.get("%s|other9" % c) is not None))
            for k in keys:
                if res["diffs"].get(k):
                    print("  %-66s %s" % (k, fmt(res["diffs"][k])))
            pa = res["paired_affected7"]
            print("  pairs (I+PM - I, same scene, affected7): " + " | ".join(
                "%s %s" % (k, fmt(v, 100)) for k, v in pa.items()), res["paired_counts"])
            for t, row in res["per_task"].items():
                print("  %-20s %s" % (t, "  ".join("%s %d/%d ev %d/%d srv %d" % (
                    c, v["success"], v["episodes"], v["event_success"], v["event_episodes"], v["served_alias_episodes"])
                    for c, v in row.items())))
    json.dump(out, open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
