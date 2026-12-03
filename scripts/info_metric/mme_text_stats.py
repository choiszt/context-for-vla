#!/usr/bin/env python3
"""RoboMME text statistics for the incremental-information metric v0 (Context-for-VLA, 2026-10-11).

Read-only over the published text tables (needs numpy for the per-frame .npy index):
  <w1>  datasets/w1-robomme-20260929        prompts-I+PM, prompts-I (episodes.json: role, subsets, difficulty)
  <w2>  datasets/w2-robomme-text-20260929   prompts-D0 / D25 / D50 / C
  <w4>  datasets/w4-robomme-nocoord-20261003 prompts-I+PM-nc

Per training episode (role=train, every d100 episode) it writes frame sums the metric needs:
  frames, memory onset (first frame whose memory is not "none"), memory-active frames, memory-active frames
  within HY_WINDOW frames of the onset (what a 6-frame / 1 s history can still see), and per-frame item counts
  of progress / memory in I+PM and the number of items each dose reveals (items that are not "withheld").
Per task it also writes the plug-in mutual information between the progress line of I+PM and the progress line
(or subgoal line) of D0 / D25 / D50 / C, given the instruction, over the same frames; "counter" repeats this for
the decision-relevant counter only (PickXtimes: completed placements, SwingXtimes: completed left visits; every
other task: the whole progress line).

  python mme_text_stats.py --w1 DIR --w2 DIR --w4 DIR --out robomme-text-stats.json
"""
import argparse
import collections
import json
import math
import re

import numpy as np

HY_WINDOW = 100  # frames (20 Hz): Hy-Embodied sees the current frame and 6 past frames 1 s apart (about 5 s back)
MEM_PREFIX = {  # robomme_context._MEMORY_PREFIX
    "ButtonUnmask": ("", "; "), "ButtonUnmaskSwap": ("", "; "), "VideoUnmask": ("", "; "),
    "VideoUnmaskSwap": ("", "; "), "VideoPlaceButton": ("in the video: ", ", then "),
    "VideoPlaceOrder": ("in the video: ", ", then "), "MoveCube": ("in the video: ", ", then "),
    "InsertPeg": ("in the video: ", ", then "), "PatternLock": ("pattern in the video: ", ", "),
    "RouteStick": ("path in the video: ", ", "),
}
HIGHLIGHT_ITEM = re.compile(r"[A-Za-z]+ cube(?: at <-?\d+, -?\d+>)?|withheld")


def lines(prompt):
    out = {"instruction": prompt.split("\n")[0]}
    for line in prompt.split("\n")[1:]:
        for key in ("progress", "memory", "subgoal"):
            if line.startswith(key + ": "):
                out[key] = line[len(key) + 2:]
            elif line.startswith(key + "="):
                out[key] = line[len(key) + 1:]
    return out


def strip_pad(memory):
    """dose prompts append ' none' pad words to the memory line (robomme_context.dose_prompt)."""
    m = memory
    while m.endswith(" none"):
        m = m[:-5]
    return m


def items(text, task, kind):
    if text is None or text == "none" or text == "":
        return []
    if kind == "progress":
        return text.split("; ")
    if task == "PickHighlight":
        return HIGHLIGHT_ITEM.findall(text[len("highlighted cubes: "):] if text.startswith("highlighted cubes: ") else text)
    if task == "VideoRepick":
        return [text]
    prefix, sep = MEM_PREFIX[task]
    return (text[len(prefix):] if text.startswith(prefix) else text).split(sep)


COUNT_RE = {  # the decision-relevant counter inside the progress line (other tasks: the whole line)
    "PickXtimes": re.compile(r"placed it on the target (\d+) time"),
    "SwingXtimes": re.compile(r"left-side target (\d+) time"),
}


def canonical_progress(task, progress):
    rx = COUNT_RE.get(task)
    if rx is None:
        return progress
    m = rx.search(progress or "")
    return int(m.group(1)) if m else 0


def entropy(counter):
    n = sum(counter.values())
    return -sum(c / n * math.log2(c / n) for c in counter.values() if c)


def cond_entropy(joint):
    """joint: Counter over (cond, value) -> H(value | cond) in bits."""
    by = collections.defaultdict(collections.Counter)
    for (c, v), k in joint.items():
        by[c][v] += k
    n = sum(joint.values())
    return sum(sum(cnt.values()) / n * entropy(cnt) for cnt in by.values())


def table(root, cond):
    return json.load(open("%s/prompts-%s.json" % (root, cond))), np.load("%s/prompts-%s.npy" % (root, cond))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--w1", required=True)
    ap.add_argument("--w2", required=True)
    ap.add_argument("--w4", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    eps = json.load(open(a.w1 + "/episodes.json"))
    tabs = {"I+PM": table(a.w1, "I+PM"), "I+PM-nc": table(a.w4, "I+PM-nc")}
    for c in ("D0", "D25", "D50", "C"):
        tabs[c] = table(a.w2, c)
    parsed = {c: [lines(s) for s in strs] for c, (strs, _) in tabs.items()}

    records = []
    mi_joint = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))  # task -> cond -> Counter
    for e in eps:
        if e.get("role") != "train" or "d100" not in (e.get("subsets") or []):
            continue
        task, a0, b0 = e["task"], e["start"], e["end"]
        rec = collections.Counter()
        onset = None
        for t in range(a0, b0):
            full = parsed["I+PM"][int(tabs["I+PM"][1][t])]
            p_items = items(full.get("progress"), task, "progress")
            v_star = canonical_progress(task, full.get("progress", "none"))
            m_items = items(full.get("memory"), task, "memory")
            if m_items and onset is None:
                onset = t - a0
            rec["frames"] += 1
            rec["p_items"] += len(p_items)
            rec["m_items"] += len(m_items)
            rec["p_nonnone"] += bool(p_items)
            if m_items:
                rec["m_active"] += 1
                if (t - a0) - onset < HY_WINDOW:
                    rec["m_active_hywin"] += 1
                    rec["m_items_hywin"] += len(m_items)
            for c in ("D0", "D25", "D50"):
                d = parsed[c][int(tabs[c][1][t])]
                dp = items(d.get("progress"), task, "progress")
                dm = items(strip_pad(d.get("memory", "none")), task, "memory")
                rec["p_rev_" + c] += sum(1 for x in dp if x != "withheld")
                rec["m_rev_" + c] += sum(1 for x in dm if x != "withheld")
                rec["p_slots_" + c] += len(dp)
                rec["m_slots_" + c] += len(dm)
                mi_joint[task][c][((full["instruction"], d.get("progress", "none")), full.get("progress", "none"))] += 1
                mi_joint[task][c + "*"][((full["instruction"], d.get("progress", "none")), v_star)] += 1
            sg = parsed["C"][int(tabs["C"][1][t])].get("subgoal", "none")
            mi_joint[task]["C"][((full["instruction"], sg), full.get("progress", "none"))] += 1
            mi_joint[task]["C*"][((full["instruction"], sg), v_star)] += 1
            mi_joint[task]["I"][(full["instruction"], full.get("progress", "none"))] += 1
            mi_joint[task]["I*"][(full["instruction"], v_star)] += 1
            nc = parsed["I+PM-nc"][int(tabs["I+PM-nc"][1][t])]
            rec["m_items_nc"] += len(items(nc.get("memory"), task, "memory"))
        records.append(dict(episode_id=e["episode_id"], task=task, difficulty=e["difficulty"],
                            instruction=e["instruction"], memory_onset=onset, **rec))
    mi = {}
    for task, conds in mi_joint.items():
        mi[task] = {}
        for star in ("", "*"):
            h0 = cond_entropy(conds["I" + star])
            key = "progress" if not star else "counter"
            mi[task]["H_%s_given_instruction" % key] = h0
            for c in ("D0", "D25", "D50", "C"):
                h = cond_entropy(conds[c + star])
                mi[task]["I_%s_%s" % (key, c)] = h0 - h
                mi[task]["frac_%s_%s" % (key, c)] = (h0 - h) / h0 if h0 > 0 else None
    json.dump({"hy_window_frames": HY_WINDOW, "episodes": records, "progress_mi": mi}, open(a.out, "w"), indent=0)
    print("episodes", len(records), "tasks", len(mi))


if __name__ == "__main__":
    main()
