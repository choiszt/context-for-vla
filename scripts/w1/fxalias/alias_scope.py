#!/usr/bin/env python3
"""Scope of the RoboCasa fixture-alias text defect over every scanned closed-loop episode (scan_alias.py output).

Served text = the runner's prompt table (what the policy server received).  Probe kinds that replace the text on the
server side are classified from their recorded prompts, not assumed.  Writes JSON + prints a summary.

usage: alias_scope.py EPISODES.jsonl OUT.json [RBBT.jsonl]
"""
import collections
import json
import sys

AFFECTED_TASKS = ("GetToastedBread", "WaffleReheat", "StirVegetables", "PanTransfer", "SteamInMicrowave", "WashLettuce")
RBBT = "RecycleBottlesByType"


def family(run_id):
    p = (run_id or "").split("-")[0]
    if p.startswith("g16"):
        return "gr00t"
    if p.startswith("hy"):
        return "hy"
    if p.startswith("xv"):
        return "x-vla"
    if p.startswith("oft"):
        return "oft"
    return "pi05"


def kind_group(kind):
    kind = kind or ""
    if kind == "own":
        return "own"
    if kind.startswith("cross"):
        return "cross"
    if kind in ("drop", "wrong"):
        return kind
    if kind.startswith("pev"):
        return "probe-" + kind[4:].split("-")[0] if len(kind) > 4 else "probe"
    return kind or "?"


def main():
    src, out_path = sys.argv[1], sys.argv[2]
    rbbt = {}
    if len(sys.argv) > 3:
        for line in open(sys.argv[3]):
            x = json.loads(line)
            rbbt[(x["shard"], x["episode"])] = x
    agg = collections.defaultdict(collections.Counter)
    task_agg = collections.defaultdict(collections.Counter)
    firsts = collections.defaultdict(list)
    first_frac = collections.defaultdict(list)
    zero = collections.Counter()
    texts = collections.defaultdict(collections.Counter)
    n = 0
    for line in open(src):
        r = json.loads(line)
        n += 1
        t = r.get("task")
        if t == RBBT and (r["shard"], r.get("episode")) in rbbt:
            x = rbbt[(r["shard"], r["episode"])]
            served_n, field_n = x["bare_counter_prompt_chunks"], x["bare_counter_field_chunks"]
            first = x["bare_counter_prompt_first"]
        else:
            served_n, field_n = r.get("alias_prompt_chunks") or 0, r.get("alias_field_chunks") or 0
            first = r.get("alias_prompt_first")
        fam = family(r.get("run_id"))
        kg = kind_group(r.get("kind"))
        cond = r.get("serve_condition") or r.get("condition")
        served, fields = served_n > 0, field_n > 0
        for key in ((fam, kg, cond), (fam, kg, cond, t)):
            c = (agg if len(key) == 3 else task_agg)[key]
            c["episodes"] += 1
            c["chunks"] += r.get("n_prompt_chunks") or 0
            c["episodes_alias_served"] += served
            c["episodes_alias_fields"] += fields
            c["chunks_alias_served"] += served_n
            c["chunks_alias_fields"] += field_n
            c["success"] += bool(r.get("success"))
            c["success_alias_served"] += bool(r.get("success")) and served
        if served and first is not None:
            firsts[(fam, t)].append(first)
            if r.get("n_prompt_chunks"):
                first_frac[(fam, t)].append(first / r["n_prompt_chunks"])
            if first == 0:
                zero[(fam, kg, cond, t)] += 1
        if served and t != RBBT:
            for ev in r.get("alias_events") or []:
                texts[t][str(ev[3]).replace("init robot base ref", "<A>")] += 1
            texts[t]["[in progress]"] += bool(r.get("alias_in_progress"))
            texts[t]["[in memory]"] += bool(r.get("alias_in_memory"))
    res = {"episodes_scanned": n,
           "by_family_kind_condition": {"|".join(map(str, k)): dict(v) for k, v in sorted(agg.items(), key=str)},
           "by_task": {"|".join(map(str, k)): dict(v) for k, v in sorted(task_agg.items(), key=str)
                       if v["episodes_alias_fields"] or v["episodes_alias_served"]},
           "first_alias_chunk": {"|".join(k): sorted(v) for k, v in firsts.items()},
           "first_alias_frac_median": {"|".join(k): sorted(v)[len(v) // 2] for k, v in first_frac.items() if v},
           "alias_at_chunk0": {"|".join(map(str, k)): v for k, v in zero.items()},
           "alias_event_texts": {t: dict(v.most_common(25)) for t, v in texts.items()}}
    json.dump(res, open(out_path, "w"), indent=1)
    print("episodes", n)
    print("%-6s %-12s %-9s %7s %7s %7s %8s %8s" % ("family", "kind", "served", "eps", "eps_srv", "eps_fld", "chunks",
                                                  "chk_srv"))
    for k, v in sorted(agg.items(), key=str):
        if v["episodes_alias_fields"] == 0 and v["episodes_alias_served"] == 0:
            continue
        print("%-6s %-12s %-9s %7d %7d %7d %8d %8d" % (k[0], k[1], k[2], v["episodes"], v["episodes_alias_served"],
                                                     v["episodes_alias_fields"], v["chunks"], v["chunks_alias_served"]))
    print("alias at chunk 0:", dict(zero) or "none")


if __name__ == "__main__":
    main()
