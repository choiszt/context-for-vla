#!/usr/bin/env python3
"""RecycleBottlesByType: closed-loop text that names the dining island "counter" (read-only, 2026-10-11).

In scenes where the task's "counter" ref resolves to the same fixture as "dining_counter" (233 of 520 training demos),
the training replay names it "dining counter" (first registered ref) while v2 in a live scene names it "counter"
(sorted attribute order).  The training I+PM text of this task never contains "counter" outside "dining counter".
One row per RecycleBottlesByType episode record: chunks whose fields / served prompt contain a bare "counter".

usage: scan_rbbt_counter.py OUT.jsonl
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = ("$CVLA_ROOT/runs/w1-eval").replace("$CVLA_ROOT", CVLA_ROOT)
TASK = "RecycleBottlesByType"
BARE = re.compile(r"(?<!dining )(?<![a-z])counter(?![a-z])")
SHARD = re.compile(r"robocasa|-rc-|-rc$")


def body(text):
    return text.split("\n", 1)[1] if "\n" in text else ""


def scan(shard):
    d = os.path.join(ROOT, shard, "out", "episodes", TASK)
    if not os.path.isdir(d):
        return []
    try:
        meta = json.load(open(os.path.join(ROOT, shard, "shard.json")))
    except Exception:  # noqa: BLE001
        meta = {}
    out = []
    for fn in sorted(os.listdir(d)):
        if not (fn.startswith("ep") and fn.endswith(".json")):
            continue
        try:
            r = json.load(open(os.path.join(d, fn)))
        except Exception:  # noqa: BLE001
            continue
        fc = r.get("fields_per_chunk") or []
        flags = [bool(BARE.search(c.get("progress", "") + " ; " + c.get("memory", ""))) for c in fc]
        pr = r.get("prompts") or {}
        sflags = [bool(BARE.search(body(s))) for s in pr.get("strings") or []]
        cflags = [sflags[i] if 0 <= i < len(sflags) else False for i in pr.get("index_per_chunk") or []]
        out.append({"shard": shard, "unit": meta.get("unit"), "run_id": meta.get("run_id"), "kind": meta.get("kind"),
                    "serve_condition": meta.get("serve_condition"), "seed": meta.get("seed"), "step": meta.get("step"),
                    "task": TASK, "episode": r.get("episode"), "attempt": r.get("attempt"),
                    "success": r.get("success"), "render_backend": r.get("render_backend"),
                    "sim_state": (r.get("scene") or {}).get("sim_state"),
                    "n_chunks": len(fc), "bare_counter_field_chunks": sum(flags),
                    "bare_counter_field_first": flags.index(True) if any(flags) else None,
                    "bare_counter_prompt_chunks": sum(cflags),
                    "bare_counter_prompt_first": cflags.index(True) if any(cflags) else None,
                    "dining_counter_field_chunks": sum("dining counter" in c.get("progress", "") + c.get("memory", "")
                                                       for c in fc)})
    return out


def main():
    shards = sorted(s for s in os.listdir(ROOT) if SHARD.search(s))
    n = 0
    with open(sys.argv[1] + ".tmp", "w") as f, ThreadPoolExecutor(8) as ex:
        for rows in ex.map(scan, shards):
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")
                n += 1
    os.replace(sys.argv[1] + ".tmp", sys.argv[1])
    print("rows", n)


if __name__ == "__main__":
    main()
