#!/usr/bin/env python3
"""Wave-1 RoboCasa eval summary per condition and task: success and length-guard statistics (any python3).

Reads the episode JSONs of scripts/w1/robocasa_eval.py under one or more --out directories (eval units; each unit
has one condition).  Only complete episodes (success / failure) count.  Success per task, then averaged over tasks
(the RoboCasa convention).  Length guard (robocasa_context.GUARD_VERSION): an episode "fired" if any chunk's prompt
had to be shortened to fit the server's max_token_len; chunk_fired_rate = shortened chunks / all chunks.

Usage: robocasa_w1_summary.py OUT_DIR [OUT_DIR ...] [--json PATH]
"""
import argparse
import collections
import json
import pathlib


def load_rows(dirs):
    rows = []
    for d in dirs:
        for p in sorted(pathlib.Path(d).glob("episodes/*/*.json")):
            try:
                r = json.loads(p.read_text())
            except ValueError:
                continue
            r["_unit"] = str(d)
            rows.append(r)
    return rows


def summarize(rows):
    per = collections.OrderedDict()
    errors = collections.Counter()
    for r in sorted(rows, key=lambda r: (str(r.get("condition")), r.get("task", ""), str(r.get("name")))):
        cond = r.get("condition") or "official"
        if r.get("status") not in ("success", "failure"):
            errors[(cond, r.get("task"))] += 1
            continue
        s = per.setdefault((cond, r["task"]), {"episodes": 0, "success": 0, "guard_episodes": 0, "guard_fired_episodes": 0,
                                               "chunks": 0, "fired_chunks": 0, "dropped_memory_items": 0,
                                               "dropped_progress_items": 0, "max_tokens_before": 0, "max_tokens": None})
        s["episodes"] += 1
        s["success"] += int(bool(r.get("success")))
        g = r.get("length_guard")
        if g:
            s["guard_episodes"] += 1
            s["guard_fired_episodes"] += int(g.get("fired_chunks", 0) > 0)
            for k in ("chunks", "fired_chunks", "dropped_memory_items", "dropped_progress_items"):
                s[k] += int(g.get(k, 0))
            s["max_tokens_before"] = max(s["max_tokens_before"], g.get("max_tokens_before") or 0)
            s["max_tokens"] = g.get("max_tokens")
    by_cond = collections.OrderedDict()
    for (cond, task), s in per.items():
        s["success_rate"] = round(s["success"] / s["episodes"], 4)
        s["guard_fired_episode_rate"] = round(s["guard_fired_episodes"] / s["guard_episodes"], 4) if s["guard_episodes"] else None
        s["guard_fired_chunk_rate"] = round(s["fired_chunks"] / s["chunks"], 6) if s["chunks"] else None
        by_cond.setdefault(cond, []).append((task, s))
    conditions = collections.OrderedDict()
    for cond, items in by_cond.items():
        ge = sum(s["guard_episodes"] for _, s in items)
        conditions[cond] = {
            "tasks": len(items), "episodes": sum(s["episodes"] for _, s in items),
            "mean_task_success": round(sum(s["success_rate"] for _, s in items) / len(items), 4),
            "guard_fired_episode_rate": round(sum(s["guard_fired_episodes"] for _, s in items) / ge, 4) if ge else None,
            "guard_fired_chunk_rate": round(sum(s["fired_chunks"] for _, s in items)
                                            / max(1, sum(s["chunks"] for _, s in items)), 6) if ge else None,
            "tasks_with_guard_firing": sorted(t for t, s in items if s["guard_fired_episodes"]),
            "per_task": {t: s for t, s in items}}
    return {"conditions": conditions,
            "incomplete_or_error": {"%s|%s" % k: v for k, v in sorted(errors.items(), key=lambda kv: str(kv[0]))}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dirs", nargs="+")
    p.add_argument("--json", type=pathlib.Path, default=None)
    a = p.parse_args()
    out = summarize(load_rows(a.dirs))
    for cond, c in out["conditions"].items():
        print("%-8s tasks %2d  episodes %5d  mean task success %.3f  guard fired: episodes %s  chunks %s  tasks %s" % (
            cond, c["tasks"], c["episodes"], c["mean_task_success"], c["guard_fired_episode_rate"],
            c["guard_fired_chunk_rate"], c["tasks_with_guard_firing"] or "-"))
    if out["incomplete_or_error"]:
        print("incomplete / error episodes:", out["incomplete_or_error"])
    if a.json:
        a.json.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
