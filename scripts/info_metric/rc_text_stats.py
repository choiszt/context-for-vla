#!/usr/bin/env python3
"""RoboCasa text statistics per task (info-metric v0, 2026-10-11). Read-only over the w1/w2 releases.
Per task, over role=train frames of the d100 subset: memory / progress item statistics, counters, dose coverage."""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import collections, json, re, sys, os
import numpy as np

R = ("$CVLA_ROOT/datasets").replace("$CVLA_ROOT", CVLA_ROOT)
W1 = R + "/w1-robocasa-20260929"
OUT = sys.argv[1]

eps = json.load(open(W1 + "/episodes.json"))
strings = json.load(open(W1 + "/prompts-I+PM.json"))
idx = np.load(W1 + "/prompts-I+PM.npy", mmap_mode="r")

COUNTER = re.compile(r"(water ran at spout|under water|touched .* \d+(\.\d+)?\+? s$)")

def split(s):
    lines = s.split("\n")
    prog = mem = "none"
    for l in lines[1:]:
        if l.startswith("progress: "):
            prog = l[len("progress: "):]
        elif l.startswith("memory: "):
            mem = l[len("memory: "):]
    pi = [] if prog == "none" else prog.split("; ")
    mi = [] if mem == "none" else mem.split("; ")
    return pi, mi

parsed = [split(s) for s in strings]
acc = collections.defaultdict(lambda: collections.Counter())
last_items = collections.defaultdict(list)
ep_len = collections.defaultdict(list)
counter_kinds = collections.defaultdict(collections.Counter)
mem_examples = collections.defaultdict(collections.Counter)
prog_examples = collections.defaultdict(collections.Counter)
for e in eps:
    if e.get("role") != "train" or "d100" not in (e.get("subsets") or []):
        continue
    t = e["task"]
    a, b = e["start"], e["end"]
    rows = np.asarray(idx[a:b])
    c = acc[t]
    c["episodes"] += 1
    c["frames"] += b - a
    ep_len[t].append(b - a)
    for r in rows:
        pi, mi = parsed[int(r)]
        ctr = [x for x in pi if COUNTER.search(x)]
        non_ctr = [x for x in pi if not COUNTER.search(x)]
        c["mem_frames"] += bool(mi)
        c["mem_items"] += len(mi)
        c["closed_frames"] += any("(closed)" in x for x in mi)
        c["closed_items"] += sum("(closed)" in x for x in mi)
        c["prog_frames"] += bool(pi)
        c["prog_items"] += len(pi)
        c["ctr_frames"] += bool(ctr)
        c["ctr_items"] += len(ctr)
        c["noctr_prog_items"] += len(non_ctr)
        c["earlier_frames"] += any("earlier steps" in x for x in pi)
        for x in ctr:
            counter_kinds[t][re.sub(r"\d+(\.\d+)?\+? s$", "N s", x)] += 1
    pi, mi = parsed[int(rows[-1])]
    last_items[t].append(len([x for x in pi if not COUNTER.search(x)]))
    # a few examples
    for r in rows[:: max(1, (b - a) // 6)]:
        pi, mi = parsed[int(r)]
        for x in mi:
            mem_examples[t][re.sub(r"\d+", "#", x)] += 1
        for x in pi:
            prog_examples[t][re.sub(r"\d+(\.\d+)?", "#", x)] += 1

out = {}
for t, c in acc.items():
    f = c["frames"]
    li = sorted(last_items[t])
    out[t] = dict(episodes=c["episodes"], frames=f, mean_len=f / c["episodes"],
                  frac_mem=c["mem_frames"] / f, mean_mem_items=c["mem_items"] / f,
                  frac_closed=c["closed_frames"] / f, mean_closed_items=c["closed_items"] / f,
                  frac_prog=c["prog_frames"] / f, mean_prog_items=c["prog_items"] / f,
                  frac_ctr=c["ctr_frames"] / f, mean_ctr_items=c["ctr_items"] / f,
                  mean_noctr_prog_items=c["noctr_prog_items"] / f, frac_earlier=c["earlier_frames"] / f,
                  final_events_median=li[len(li) // 2], final_events_p10=li[len(li) // 10], final_events_p90=li[(9 * len(li)) // 10],
                  counter_kinds=dict(counter_kinds[t].most_common(6)),
                  mem_examples=dict(mem_examples[t].most_common(6)),
                  prog_examples=dict(prog_examples[t].most_common(8)))
json.dump(out, open(OUT, "w"), indent=1, sort_keys=True)
print("tasks", len(out))
