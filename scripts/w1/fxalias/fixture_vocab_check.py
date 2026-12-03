#!/usr/bin/env python3
"""Fixture words per task: training release text vs closed-loop evaluation text (read-only, 2026-10-11).

Every fixture word the generator can emit (fixture_word() of every ref/attribute in the training replay specs, plus
"init robot base ref") is searched as a whole phrase in the progress/memory items of
  * the training release (prompts-I+PM.json, task identified by its instruction strings), and
  * evaluation episodes (fields_per_chunk) of the given shard-name prefixes.
"counter" is counted only when not part of "dining counter"; "toaster" only when not part of "toaster oven".
A word that occurs in a task's evaluation text but never in that task's training text is a naming mismatch.

usage: fixture_vocab_check.py --release DIR --rc-meta rc_meta.jsonl --eval-root runs/w1-eval --prefix P [--prefix P ...] --out JSON
"""
import argparse
import collections
import glob
import json
import os
import re


def pattern(word, others):
    # whole phrase, not inside a longer fixture phrase that contains it
    longer = [o for o in others if o != word and word in o]
    pat = r"(?<![a-z])" + re.escape(word) + r"(?![a-z])"
    return re.compile(pat), [re.compile(r"(?<![a-z])" + re.escape(o) + r"(?![a-z])") for o in longer]


def count_words(text, pats):
    found = set()
    for w, (p, longer) in pats.items():
        t = text
        for lp in longer:
            t = lp.sub(" ", t)
        if p.search(t):
            found.add(w)
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--rc-meta", required=True)
    ap.add_argument("--eval-root", required=True)
    ap.add_argument("--prefix", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    words, task_instr = set(), collections.defaultdict(set)
    for line in open(a.rc_meta):
        r = json.loads(line)
        for w in ((r.get("spec") or {}).get("fixtures") or {}).values():
            words.add(w)
    words.add("init robot base ref")
    eps = json.load(open(os.path.join(a.release, "episodes.json")))
    for e in eps:
        task_instr[e["instruction"].strip()].add(e["task"])
    pats = {w: pattern(w, words) for w in sorted(words)}
    train = collections.defaultdict(collections.Counter)
    for s in json.load(open(os.path.join(a.release, "prompts-I+PM.json"))):
        instr, _, body = s.partition("\n")
        tasks = task_instr.get(instr.strip(), {"?"})
        for w in count_words(body, pats):
            for t in tasks:
                train[t][w] += 1
    evals = collections.defaultdict(collections.Counter)
    eval_eps = collections.Counter()
    examples = {}
    for pref in a.prefix:
        for f in sorted(glob.glob(os.path.join(a.eval_root, pref + "*", "out", "episodes", "*", "ep*.json"))):
            d = json.load(open(f))
            t = d.get("task")
            eval_eps[t] += 1
            seen = set()
            for c in d.get("fields_per_chunk") or []:
                body = "progress: %s\nmemory: %s" % (c.get("progress", ""), c.get("memory", ""))
                for w in count_words(body, pats):
                    if w not in seen:
                        seen.add(w)
                        if w not in train[t] and (t, w) not in examples:
                            examples[(t, w)] = [os.path.relpath(f, a.eval_root), body[:240]]
            for w in seen:
                evals[t][w] += 1
    report = {}
    for t in sorted(evals):
        mism = {w: n for w, n in evals[t].items() if w not in train[t]}
        report[t] = {"eval_episodes": eval_eps[t], "eval_words_episodes": dict(evals[t]),
                     "train_words_strings": dict(train[t]), "eval_only_words": mism,
                     "examples": {w: examples.get((t, w)) for w in mism}}
        print("%-22s eval eps %4d | eval-only words: %s" % (t, eval_eps[t], mism or "-"))
    json.dump({"words": sorted(words), "tasks": report}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
