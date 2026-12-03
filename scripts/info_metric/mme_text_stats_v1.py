#!/usr/bin/env python3
"""RoboMME text statistics for the incremental-information metric v1 (Context-for-VLA, 2026-10-14).

Adds to mme_text_stats.py (whose output it reproduces field for field, so v0 still runs on it):

  min-entropy   per task, the average-case conditional min-entropy H_inf(V | X) = -log2 E_x[max_v p(v | x)] of the
                progress state V (the whole progress line, and the decision-relevant counter: PickXtimes completed
                placements, SwingXtimes completed left visits) given the instruction alone and given the instruction
                plus the text of D0 / D25 / D50 / C. 2^-H_inf is the success of the best guess of V, which is what the
                guessing model needs (the Shannon numbers of v0 stay alongside).
  per episode   the memory reveal of each dose at the episode's last memory-active frame (items shown / items present):
                a dose reveals a fixed set of item ranks for the whole episode (robomme_context.dose_eligible_ranks),
                so an item is either shown on every frame or withheld on every frame.

Read-only over the published text tables (numpy for the per-frame index):
  <w1>  datasets/w1-robomme-20260929        prompts-I+PM (episodes.json: role, subsets, difficulty)
  <w2>  datasets/w2-robomme-text-20260929   prompts-D0 / D25 / D50 / C
  <w4>  datasets/w4-robomme-nocoord-20261003 prompts-I+PM-nc

  python mme_text_stats_v1.py --w1 DIR --w2 DIR --w4 DIR --out robomme-text-stats-v1.json
"""
import argparse
import collections
import json
import math


import mme_text_stats as V0  # same parsing (lines, items, strip_pad, canonical_progress) and Shannon helpers

DOSES = ("D0", "D25", "D50")


def min_entropy(joint):
    """joint: Counter over (x, v) -> H_inf(V | X) = -log2 sum_x max_v p(x, v), in bits."""
    by = collections.defaultdict(collections.Counter)
    for (x, v), k in joint.items():
        by[x][v] += k
    n = sum(joint.values())
    return -math.log2(sum(max(cnt.values()) for cnt in by.values()) / n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--w1", required=True)
    ap.add_argument("--w2", required=True)
    ap.add_argument("--w4", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    eps = json.load(open(a.w1 + "/episodes.json"))
    tabs = {"I+PM": V0.table(a.w1, "I+PM"), "I+PM-nc": V0.table(a.w4, "I+PM-nc")}
    for c in DOSES + ("C",):
        tabs[c] = V0.table(a.w2, c)
    parsed = {c: [V0.lines(s) for s in strs] for c, (strs, _) in tabs.items()}

    records = []
    joint = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))  # task -> key -> Counter
    for e in eps:
        if e.get("role") != "train" or "d100" not in (e.get("subsets") or []):
            continue
        task, a0, b0 = e["task"], e["start"], e["end"]
        rec = collections.Counter()
        onset = None
        last_mem = None  # (frame, items) of the last memory-active frame
        for t in range(a0, b0):
            full = parsed["I+PM"][int(tabs["I+PM"][1][t])]
            p_items = V0.items(full.get("progress"), task, "progress")
            v_star = V0.canonical_progress(task, full.get("progress", "none"))
            v_line = full.get("progress", "none")
            m_items = V0.items(full.get("memory"), task, "memory")
            if m_items and onset is None:
                onset = t - a0
            if m_items:
                last_mem = t
            rec["frames"] += 1
            rec["p_items"] += len(p_items)
            rec["m_items"] += len(m_items)
            rec["p_nonnone"] += bool(p_items)
            if m_items:
                rec["m_active"] += 1
                if (t - a0) - onset < V0.HY_WINDOW:
                    rec["m_active_hywin"] += 1
                    rec["m_items_hywin"] += len(m_items)
            ins = full["instruction"]
            for c in DOSES:
                d = parsed[c][int(tabs[c][1][t])]
                dp = V0.items(d.get("progress"), task, "progress")
                dm = V0.items(V0.strip_pad(d.get("memory", "none")), task, "memory")
                rec["p_rev_" + c] += sum(1 for x in dp if x != "withheld")
                rec["m_rev_" + c] += sum(1 for x in dm if x != "withheld")
                rec["p_slots_" + c] += len(dp)
                rec["m_slots_" + c] += len(dm)
                joint[task][c][((ins, d.get("progress", "none")), v_line)] += 1
                joint[task][c + "*"][((ins, d.get("progress", "none")), v_star)] += 1
            sg = parsed["C"][int(tabs["C"][1][t])].get("subgoal", "none")
            joint[task]["C"][((ins, sg), v_line)] += 1
            joint[task]["C*"][((ins, sg), v_star)] += 1
            joint[task]["I"][(ins, v_line)] += 1
            joint[task]["I*"][(ins, v_star)] += 1
            nc = parsed["I+PM-nc"][int(tabs["I+PM-nc"][1][t])]
            rec["m_items_nc"] += len(V0.items(nc.get("memory"), task, "memory"))
        final = {}
        if last_mem is not None:
            full = parsed["I+PM"][int(tabs["I+PM"][1][last_mem])]
            final["m_final_items"] = len(V0.items(full.get("memory"), task, "memory"))
            for c in DOSES:
                d = parsed[c][int(tabs[c][1][last_mem])]
                dm = V0.items(V0.strip_pad(d.get("memory", "none")), task, "memory")
                final["m_final_rev_" + c] = sum(1 for x in dm if x != "withheld")
        records.append(dict(episode_id=e["episode_id"], task=task, difficulty=e["difficulty"],
                            instruction=e["instruction"], memory_onset=onset, **rec, **final))
    mi = {}
    for task, conds in joint.items():
        mi[task] = {}
        for star in ("", "*"):
            key = "progress" if not star else "counter"
            h0 = V0.cond_entropy(conds["I" + star])
            m0 = min_entropy(conds["I" + star])
            mi[task]["H_%s_given_instruction" % key] = h0
            mi[task]["Hmin_%s_given_instruction" % key] = m0
            for c in DOSES + ("C",):
                h = V0.cond_entropy(conds[c + star])
                m = min_entropy(conds[c + star])
                mi[task]["I_%s_%s" % (key, c)] = h0 - h
                mi[task]["frac_%s_%s" % (key, c)] = (h0 - h) / h0 if h0 > 0 else None
                mi[task]["Hmin_%s_%s" % (key, c)] = m
                mi[task]["fracmin_%s_%s" % (key, c)] = (m0 - m) / m0 if m0 > 0 else None
    json.dump({"version": "robomme-text-stats-v1", "hy_window_frames": V0.HY_WINDOW, "episodes": records,
               "progress_mi": mi}, open(a.out, "w"), indent=0)
    print("episodes", len(records), "tasks", len(mi))


if __name__ == "__main__":
    main()
