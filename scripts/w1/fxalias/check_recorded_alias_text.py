#!/usr/bin/env python3
"""Recorded affected episodes: what v2.1 changes in their text, and whether the result is training-style (2026-10-11).

For every recorded closed-loop episode whose served prompt contains "init robot base ref", the v2 -> v2.1 change is
applied to every distinct served prompt of the episode: the aliased fixture gets its ref name (the mapping the stub
test derived from robocasa's task code: GetToastedBread toaster, WaffleReheat microwave, StirVegetables / PanTransfer
stove, SteamInMicrowave / WashLettuce sink) with the generator's own preposition rule (EpisodeContext._where: "on"
for counter / stove / table / island / scale / burner, else "in").  Checks:
  1. no alias remains, and only alias-bearing items change (every other item byte-identical, same order);
  2. every changed item exists verbatim in the training release items of the same task (prompts-I+PM.json /
     prompts-I+P.json / prompts-I+M.json), i.e. the text becomes training-style; items that still are not
     verbatim training items are listed (new object/fixture combinations, not names).
This is a text-level check on recorded prompts.  The state-level check (same simulator states through both
generators) needs a simulator: replay_b5log_fxref_check.py (prepared, CPU worker).

usage: check_recorded_alias_text.py --episodes episodes.jsonl --release DIR --eval-root runs/w1-eval --out JSON
"""
import argparse
import collections
import json
import os
import re

ALIAS = "init robot base ref"
CANON = {"GetToastedBread": "toaster", "WaffleReheat": "microwave", "StirVegetables": "stove",
         "PanTransfer": "stove", "SteamInMicrowave": "sink", "WashLettuce": "sink"}
ON_WORDS = ("counter", "stove", "table", "island", "scale", "burner")   # robocasa_context EpisodeContext._where


def fix_item(item, word):
    prep = "on" if any(w in word for w in ON_WORDS) else "in"
    item = re.sub(r"\bin " + re.escape(ALIAS), prep + " " + word, item)      # _where: "in <alias>" (alias -> "in")
    return item.replace(ALIAS, word)                                         # events: opened / lever / ...


def split_fields(prompt):
    lines = prompt.split("\n")
    out = {}
    for ln in lines[1:]:
        k, _, v = ln.partition(": ")
        out[k] = v
    return lines[0], out


def items_of(v):
    return [] if v in ("none", "") else v.split("; ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--release", required=True)
    ap.add_argument("--eval-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kinds", default="own,cross-IPM")
    a = ap.parse_args()
    task_instr = collections.defaultdict(set)
    for e in json.load(open(os.path.join(a.release, "episodes.json"))):
        task_instr[e["instruction"].strip()].add(e["task"])
    train_items = collections.defaultdict(set)
    for cond in ("I+PM", "I+P", "I+M"):
        for s in json.load(open(os.path.join(a.release, "prompts-%s.json" % cond))):
            instr, f = split_fields(s)
            for t in task_instr.get(instr.strip(), ()):
                if t in CANON:
                    for v in f.values():
                        train_items[t].update(items_of(v))
    kinds = set(a.kinds.split(","))
    stats = collections.defaultdict(collections.Counter)
    unseen = collections.defaultdict(collections.Counter)
    failures = []
    n_eps = 0
    seen_files = set()
    for line in open(a.episodes):
        r = json.loads(line)
        if not r.get("alias_prompt_chunks") or r.get("kind") not in kinds or r.get("task") not in CANON:
            continue
        t = r["task"]
        path = os.path.join(a.eval_root, r["shard"], "out", "episodes", t, r["name"] + ".json")
        if path in seen_files:
            continue
        seen_files.add(path)
        word = CANON[t]
        d = json.load(open(path))
        n_eps += 1
        pr = d.get("prompts") or {}
        used = collections.Counter(pr.get("index_per_chunk") or [])
        for i, s in enumerate(pr.get("strings") or []):
            if ALIAS not in s:
                continue
            _, f = split_fields(s)
            for v in f.values():
                old_items = items_of(v)
                new_items = [fix_item(x, word) for x in old_items]
                for o, n in zip(old_items, new_items):
                    if ALIAS in n:
                        failures.append((r["shard"], r["name"], "alias remains", n))
                    if ALIAS not in o and o != n:
                        failures.append((r["shard"], r["name"], "non-alias item changed", o))
                    if ALIAS in o:
                        seen = n in train_items[t]
                        stats[t]["changed_items"] += 1
                        stats[t]["changed_item_chunks"] += used[i]
                        stats[t]["changed_items_in_training"] += seen
                        stats[t]["changed_item_chunks_in_training"] += used[i] * seen
                        stats[t]["old_items_in_training"] += o in train_items[t]
                        if not seen:
                            unseen[t][n] += used[i]
    out = {"episodes": n_eps, "failures": failures[:50], "n_failures": len(failures),
           "per_task": {t: dict(c) for t, c in stats.items()},
           "still_unseen_items_top": {t: c.most_common(15) for t, c in unseen.items()}}
    json.dump(out, open(a.out, "w"), indent=1)
    print("episodes", n_eps, "failures", len(failures))
    for t, c in sorted(stats.items()):
        print("%-18s changed item-strings %5d (chunks %6d): verbatim in training after fix %5d (chunks %6d) | "
              "before fix %d" % (t, c["changed_items"], c["changed_item_chunks"], c["changed_items_in_training"],
                                 c["changed_item_chunks_in_training"], c["old_items_in_training"]))
        for item, k in unseen[t].most_common(4):
            print("      still not a verbatim training item: %r (%d chunks)" % (item, k))


if __name__ == "__main__":
    main()
