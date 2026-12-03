#!/usr/bin/env python3
"""Incremental-information metric v0 for text context in VLA training (Context-for-VLA, 2026-10-11).

Definition (a project note): the incremental information of a text condition is the part of
the text that (a) bears on a decision the policy has to make and (b) cannot be read from the model's own inputs.
Two units, both averaged over decision steps (frames of the training demonstrations, all tasks weighted equally):

  bits   sum over the task's decision variables of log2(#candidates) x the fraction of that variable the condition
         reveals x the fraction of steps on which the variable is active and invisible to the model;
  facts  the number of text items (facts) per step that are invisible to the model and decision-relevant.

Inputs (all in a project note/ unless given):
  results-20261009.json        RoboMME / RoboCasa complete evaluation units (extract_data.py snapshot)
  robomme-text-stats.json      scripts/info_metric/mme_text_stats.py over the w1 / w2 / w4 RoboMME text releases
  robocasa-text-stats.json     scripts/info_metric/rc_text_stats.py over the w1 RoboCasa release (dev host)
  libero-oft-20261011.json     libero_xmodel_agg.py over oftlad-ev-* (OpenVLA-OFT LIBERO, 30k final)
  a project note-{pi05,xmodel}.json, report-full/data/libero-pertask.json,
  report-full/data/curves.json, report3/t2_per_run.csv   (LIBERO episodes, training curves, LIBERO held-out loss)

Outputs (a project note/): info-metric-v0.csv / .json (rows, fits, held-out tests, loss readout),
info-metric-all.png, info-metric-robomme-tasks.png, info-metric-loss.png.

Needs numpy + matplotlib (plots and fits); everything else is standard library.
"""
import argparse
import collections
import csv
import hashlib
import json
import math
import os
import re
import statistics
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "scripts", "dashboard"))
import ladder_text  # noqa: E402  (LIBERO L1 / L2 table)
import make_report_v2 as MR  # noqa: E402  (results.json access, LIBERO snapshot aggregation, t intervals)
from extract_data import ROBOMME_FAMILIES  # noqa: E402

L2 = math.log2
NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}
ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6}

# ============================================================================ RoboMME decision variables
# Candidate counts come from the RoboMME environment configs (third_party/robomme_benchmark robomme_env/*.py).
N_BINS = {"VideoUnmask": {"easy": 3, "medium": 5, "hard": 10}, "ButtonUnmask": {"easy": 3, "medium": 5, "hard": 10},
          # hard asks for 15 bins by rejection sampling in a 0.4 m square; a packing simulation gives 9.7 (6-14)
          "VideoUnmaskSwap": {"easy": 3, "medium": 4, "hard": 4}, "ButtonUnmaskSwap": {"easy": 3, "medium": 4, "hard": 4}}
PICKHL = {"easy": (3, 1), "medium": (4, 2), "hard": (6, 3)}            # (cubes spawned, cubes highlighted)
PICKHL_COLOUR_KEEP = {"easy": 0.609, "medium": 0.652, "hard": 0.645}  # MC: identity bits kept by colours in column order
REPICK_CUBES = {"easy": 3, "medium": 3, "hard": 15}                   # easy/medium: 3 cubes of one colour; hard 5 x 3 colours
PLACE_TARGETS = {"easy": 3, "medium": 4, "hard": 4}                   # VideoPlaceButton
PATTERN_DIR_BITS = {"easy": L2(40 / 9), "medium": L2(84 / 16), "hard": L2(144 / 25)}  # mean 8-neighbour degree, 3x3/4x4/5x5
LIVE_REVEAL = {"ButtonUnmask", "ButtonUnmaskSwap", "PickHighlight"}   # shown during the episode, not in the opening video
MME_TASKS = ["BinFill", "PickXtimes", "SwingXtimes", "StopCube", "VideoUnmask", "ButtonUnmask", "VideoUnmaskSwap",
             "ButtonUnmaskSwap", "PickHighlight", "VideoRepick", "VideoPlaceButton", "VideoPlaceOrder", "MoveCube",
             "InsertPeg", "PatternLock", "RouteStick"]


def mme_episode_bits(rec):
    """One training episode -> dict(bP, bM, nc_keep, c_keep_M): progress / memory decision bits per step, the share
    of the memory bits left after removing image coordinates, and the share a command-style subgoal (C) carries."""
    task, diff, ins = rec["task"], rec["difficulty"], rec["instruction"]
    moves = rec["m_items"] / rec["m_active"] if rec["m_active"] else 0.0
    two_picks = "finally pick up another container" in ins
    bP = bM = 0.0
    nc_keep = c_keep = 1.0
    if task == "BinFill":
        counts = [NUM[w] for w, _ in re.findall(r"\b(one|two|three|four|five|six) (red|blue|green) cubes?\b", ins)]
        bP = sum(L2(c + 1) for c in counts)                     # binned count per colour, 0..target each
    elif task == "PickXtimes":
        m = re.search(r"action (\w+) times", ins)
        bP = L2((NUM[m.group(1)] if m else 1) + 1)                # completed placements 0..X
    elif task == "SwingXtimes":
        m = re.search(r"motion (\w+) times", ins)
        bP = L2((NUM[m.group(1)] if m else 1) + 1)                # completed swings 0..X
    elif task == "StopCube":
        m = re.search(r"for the (\w+) time|on its (\w+) visit", ins)
        bP = L2(ORD[m.group(1) or m.group(2)] + 1)                # arrivals so far 0..k
    elif task in N_BINS:
        bM = L2(N_BINS[task][diff])                              # which container hides the asked colour
        bP = (1.0 if two_picks else 0.0) + {"ButtonUnmask": 1.0, "ButtonUnmaskSwap": L2(3)}.get(task, 0.0)
        nc_keep, c_keep = 0.0, 0.0                               # colour -> "the container": no pointer left
    elif task == "PickHighlight":
        n, k = PICKHL[diff]
        bM = L2(math.comb(n, k))                                 # which k of n cubes were highlighted
        bP = 1.0 + L2(k + 1)                                     # button pressed + highlighted cubes picked 0..k
        nc_keep = c_keep = PICKHL_COLOUR_KEEP[diff]
    elif task == "VideoRepick":
        bM = L2(REPICK_CUBES[diff])                              # which cube was picked in the video
        m = re.search(r"for (\w+) times", ins)
        bP = L2((NUM[m.group(1)] if m else 1) + 1)                # repetitions so far
        nc_keep = L2(3) / L2(15) if diff == "hard" else 0.0      # only the colour survives (5 cubes per colour)
        c_keep = 0.0
    elif task == "VideoPlaceButton":
        bM = L2(PLACE_TARGETS[diff])                             # target right before / after the button press
        nc_keep = c_keep = 0.0
    elif task == "VideoPlaceOrder":
        bM = 2.0                                                 # which of 4 targets was the k-th placement
        nc_keep = c_keep = 0.0
    elif task == "MoveCube":
        bM = L2(3)                                               # peg push / gripper push / pick-and-place
    elif task == "InsertPeg":
        bM = L2(3) + 2.0                                         # which of 3 pegs, which end, which side
        nc_keep = c_keep = 2.0 / bM                              # end and side survive, the peg does not
    elif task == "PatternLock":
        bM = PATTERN_DIR_BITS[diff]                              # next move direction (8-connected grid)
        bP = L2(moves + 1)                                       # moves done 0..m
    elif task == "RouteStick":
        bM = 2.0                                                 # next target side x circling direction
        bP = L2(moves + 1)
    # episode level (all decisions of the episode, for the guessing link): only the sequence tasks differ, where a
    # step needs one move but the episode needs every move
    bM_ep = bM * moves if task in ("PatternLock", "RouteStick") else bM
    return dict(bP=bP, bM=bM, nc_keep=nc_keep, c_keep=c_keep, bP_ep=bP, bM_ep=bM_ep)


def robomme_info(stats):
    """Per task and per visibility model ('single' = current frame(s) only, 'hist6' = Hy's 6 x 1 s history):
    bits and facts for every RoboMME condition."""
    keys = {k for r in stats["episodes"] for k, v in r.items() if isinstance(v, (int, float)) and k != "memory_onset"}
    by_task = collections.defaultdict(list)
    for r in stats["episodes"]:
        by_task[r["task"]].append({**{k: 0 for k in keys}, **r})  # Counter fields that never fired are absent
    mi = stats["progress_mi"]
    out = {}
    for task in MME_TASKS:
        recs = by_task[task]
        F = sum(r["frames"] for r in recs)
        res = {}
        for vis in ("single", "hist6"):
            sP = sM = sMnc = sMc = 0.0
            fP = fM = fMnc = 0.0
            fPrev = collections.Counter()
            fMrev = collections.Counter()
            mi_items = collections.Counter()
            ep_x = []  # per episode: (bP_ep, bM_ep visible-adjusted, nc_keep, c_keep)
            for r in recs:
                b = mme_episode_bits(r)
                vis_share = (r["m_active_hywin"] / r["m_active"]) if (vis == "hist6" and task in LIVE_REVEAL
                                                                      and r["m_active"]) else 0.0
                ep_x.append((b["bP_ep"], b["bM_ep"] * (1 - vis_share), b["nc_keep"], b["c_keep"]))
                hidden = r["m_active"] - (r["m_active_hywin"] if vis == "hist6" and task in LIVE_REVEAL else 0)
                hidden_items = r["m_items"] - (r["m_items_hywin"] if vis == "hist6" and task in LIVE_REVEAL else 0)
                share = hidden_items / r["m_items"] if r["m_items"] else 0.0
                relP = 1.0 if b["bP"] > 0 else 0.0
                sP += b["bP"] * r["frames"]
                sM += b["bM"] * hidden
                sMnc += b["bM"] * b["nc_keep"] * hidden
                sMc += b["bM"] * b["c_keep"] * hidden
                fP += relP * r["p_items"]
                fM += hidden_items
                fMnc += hidden_items * b["nc_keep"]
                for c in ("D0", "D25", "D50"):
                    fPrev[c] += relP * r["p_rev_" + c]
                    fMrev[c] += r["m_rev_" + c] * share
                    mi_items[c] += r["m_rev_" + c]
                mi_items["all"] += r["m_items"]
            BP, BM, BMnc, BMc = sP / F, sM / F, sMnc / F, sMc / F
            covP = {c: (mi[task]["frac_counter_" + c] or 0.0) for c in ("D0", "D25", "D50")}
            covM = {c: (mi_items[c] / mi_items["all"] if mi_items["all"] else 0.0) for c in ("D0", "D25", "D50")}
            covP["D100"] = covM["D100"] = 1.0
            info = {
                "I": (0.0, 0.0, 0.0), "N": (0.0, 0.0, 0.0),
                "I+P": (BP, BP, 0.0), "I+M": (BM, 0.0, BM), "I+PM": (BP + BM, BP, BM),
                "I+PM-KV": (BP + BM, BP, BM), "C+PM": (BP + BM, BP, BM),
                "C": (BP + BMc, BP, BMc),        # the subgoal names the next step: progress covered, memory as c_keep
                "I+M-nc": (BMnc, 0.0, BMnc), "I+PM-nc": (BP + BMnc, BP, BMnc),
            }
            for c in ("D0", "D25", "D50", "D100"):
                info[c] = (covP[c] * BP + covM[c] * BM, covP[c] * BP, covM[c] * BM)
            facts = {"I": 0.0, "N": 0.0, "I+P": fP / F, "I+M": fM / F, "I+PM": (fP + fM) / F, "I+PM-KV": (fP + fM) / F,
                     "C+PM": (fP + fM) / F, "I+M-nc": fMnc / F, "I+PM-nc": (fP + fMnc) / F,
                     "C": 1.0 if (BP > 0 or BMc > 0) else 0.0,
                     "D100": (fP + fM) / F}
            for c in ("D0", "D25", "D50"):
                facts[c] = (fPrev[c] + fMrev[c]) / F
            # guessing link: with the information the policy succeeds at its execution rate s; without it, it picks
            # uniformly among 2^H candidates, so s * 2^-H.  Mean over episodes of 1 - 2^-x and of x (episode bits).
            xs_by_cond = {
                "I": lambda e: 0.0, "N": lambda e: 0.0, "I+P": lambda e: e[0], "I+M": lambda e: e[1],
                "I+PM": lambda e: e[0] + e[1], "I+PM-KV": lambda e: e[0] + e[1], "C+PM": lambda e: e[0] + e[1],
                "C": lambda e: e[0] + e[1] * e[3], "I+M-nc": lambda e: e[1] * e[2], "I+PM-nc": lambda e: e[0] + e[1] * e[2]}
            for c in ("D0", "D25", "D50", "D100"):
                xs_by_cond[c] = (lambda cp, cm: (lambda e: cp * e[0] + cm * e[1]))(covP[c], covM[c])
            guess = {c: sum(1 - 2 ** (-f(e)) for e in ep_x) / len(ep_x) for c, f in xs_by_cond.items()}
            bits_ep = {c: sum(f(e) for e in ep_x) / len(ep_x) for c, f in xs_by_cond.items()}
            res[vis] = {"bits": {c: v[0] for c, v in info.items()}, "bits_P": {c: v[1] for c, v in info.items()},
                        "bits_M": {c: v[2] for c, v in info.items()}, "facts": facts,
                        "cov_P": covP, "cov_M": covM, "guess": guess, "bits_ep": bits_ep,
                        "_ep_x": ep_x, "_xfun": xs_by_cond}  # (not written out) for the efficiency fit
        res["category"] = ROBOMME_FAMILIES[task]
        res["frames"] = F
        res["episodes"] = len(recs)
        out[task] = res
    return out


# ============================================================================ RoboCasa decision variables
RC_TASKS = ["GetToastedBread", "PanTransfer", "PackIdenticalLunches", "PortionHotDogs", "RecycleBottlesByType",
            "SeparateFreezerRack", "StoreLeftoversInBowl", "StackBowlsCabinet", "SteamInMicrowave", "HeatKebabSandwich",
            "WaffleReheat", "LoadDishwasher", "RinseSinkBasin", "ScrubCuttingBoard", "StirVegetables", "WashLettuce"]
RC_SUBTASKS = {  # median subtask count of the target demonstrations (the project notes)
    "GetToastedBread": 5, "PanTransfer": 3, "PackIdenticalLunches": 15, "PortionHotDogs": 8, "RecycleBottlesByType": 6,
    "SeparateFreezerRack": 7, "StoreLeftoversInBowl": 7, "StackBowlsCabinet": 4, "SteamInMicrowave": 7,
    "HeatKebabSandwich": 8, "WaffleReheat": 5, "LoadDishwasher": 5, "RinseSinkBasin": 2, "ScrubCuttingBoard": 2,
    "StirVegetables": 6, "WashLettuce": 3}
RC_COUNTERS = {  # history counters the success check depends on: (counter text, bits of the stop / where-next decision)
    "RinseSinkBasin": ("water ran at spout", L2(3)), "ScrubCuttingBoard": ("sponge touched cutting board", 1.0),
    "WashLettuce": ("under water", 1.0), "StirVegetables": ("spatula touched pot", 1.0)}


def robocasa_info(stats):
    """strict: progress counts as hidden only while a task object sits in a closed appliance (memory "(closed)") or
    a success counter runs; broad: while any task object is out of every camera view (memory not "none")."""
    out = {}
    for task in RC_TASKS:
        s = stats[task]
        stage = L2(RC_SUBTASKS[task])
        ctr_text, ctr_bits = RC_COUNTERS.get(task, (None, 0.0))
        f_ctr = 0.0
        if ctr_text:
            f_ctr = min(s["frac_ctr"], sum(v for k, v in s["counter_kinds"].items() if ctr_text in k) / s["frames"])
        res = {}
        for mode, f_hid, n_hid in (("strict", s["frac_closed"], s["mean_closed_items"]),
                                   ("broad", s["frac_mem"], s["mean_mem_items"])):
            pm = stage * f_hid + ctr_bits * f_ctr
            m = stage * f_hid
            bits = {"I": 0.0, "N": 0.0, "I+P": pm, "I+M": m, "I+PM": pm, "I+PM-KV": pm, "C+PM": pm, "C": stage * f_hid}
            for c, frac in (("D0", 0.0), ("D25", 0.25), ("D50", 0.5), ("D100", 1.0)):
                bits[c] = frac * pm
            facts_pm = n_hid + f_ctr
            facts = {"I": 0.0, "N": 0.0, "I+P": facts_pm, "I+M": n_hid, "I+PM": facts_pm, "I+PM-KV": facts_pm,
                     "C+PM": facts_pm, "C": 1.0 if f_hid > 0 else 0.0}
            for c, frac in (("D0", 0.0), ("D25", 0.25), ("D50", 0.5), ("D100", 1.0)):
                facts[c] = frac * facts_pm
            res[mode] = {"bits": bits, "facts": facts, "f_hidden": f_hid, "f_counter": f_ctr}
        res["subtasks"] = RC_SUBTASKS[task]
        out[task] = res
    return out


# ============================================================================ LIBERO decision variable: the task
LIBERO_GROUPS = [  # tasks whose BDDL regions / fixtures / objects / init are identical (first frame says nothing)
    ["open the middle drawer of the cabinet", "open the top drawer and put the bowl inside",
     "push the plate to the front of the stove", "put the bowl on the plate", "put the bowl on the stove",
     "put the bowl on top of the cabinet", "put the cream cheese in the bowl", "put the wine bottle on the rack",
     "put the wine bottle on top of the cabinet", "turn on the stove"],
    # same layout with the two identical black bowls' roles swapped
    ["pick up the black bowl on the stove and place it on the plate",
     "pick up the black bowl on the wooden cabinet and place it on the plate"],
    # LIVING_ROOM_SCENE2: one scene, two goals
    ["put both the alphabet soup and the tomato sauce in the basket",
     "put both the cream cheese box and the butter in the basket"],
]


def libero_text(level, instruction):
    if level == "L0":
        return ""
    if level == "L1":
        return ladder_text.TASKS[instruction][1]
    if level == "L2":
        return ladder_text.TASKS[instruction][2]
    return instruction


def libero_info(instruction, level):
    """bits of the task identity that the text of `level` resolves, given the first frame (uniform over the tasks
    whose first frames are indistinguishable)."""
    group = next((g for g in LIBERO_GROUPS if instruction in g), [instruction])
    same = [t for t in group if libero_text(level, t) == libero_text(level, instruction)]
    return L2(len(group)) - L2(len(same))


# ============================================================================ outcomes
FAM_OF = {"pi05": "pi05", "gr00t-n1.6": "groot", "hy-vla": "hy", "x-vla": "xvla", "openvla-oft": "oft"}
FAM_LABEL = {"pi05": "π0.5", "groot": "GR00T N1.6", "groot_frozen": "GR00T（冻结骨干）", "hy": "Hy（K=6）",
             "hy_k1": "Hy（K=1）", "xvla": "X-VLA", "oft": "OpenVLA-OFT"}
VIS_OF = {"hy": "hist6"}  # every other family sees only its current frame(s)
FIELD = ["I", "I+P", "I+M", "I+PM"]
DOSE = ["D0", "D25", "D50", "D100"]
FORM = ["I+PM-KV", "C", "C+PM"]
NC = ["I+M-nc", "I+PM-nc"]


def src(model, waves, step, execs=None, mode=None, subset="d100"):
    return dict(model=model, waves=waves, step=step, execs=execs, mode=mode, subset=subset)


def experiments():
    """(family, env, subset, conditions, source, baseline source, role, flags)."""
    E = []
    pi_mme = src("pi05", ["w1", "w2s"], 29999, {5})
    pi_mme_n012 = src("pi05", [("w1", {0, 1, 2})], 29999, {5})
    E += [("pi05", "robomme", "d100", FIELD, pi_mme, pi_mme, "field", [])]
    E += [("pi05", "robomme", "d100", DOSE, src("pi05", ["w2t"], 29999, {5}), pi_mme_n012, "dose", [])]
    E += [("pi05", "robomme", "d100", FORM, src("pi05", ["w2t"], 29999, {5}), pi_mme_n012, "form", [])]
    E += [("pi05", "robomme", "d100", NC, src("pi05", ["w4n"], 29999, {5}), pi_mme_n012, "nocoord", [])]
    for w, p in (("w4f30", "0.3"), ("w4f50", "0.5")):
        E += [("pi05", "robomme", "d100", [("I+PM", "I+PM 丢弃%s" % p)], src("pi05", [w], 29999, {5}), pi_mme_n012,
               "intervention", ["field_dropout"])]
    for st in (30000, 59999):
        js = src("pi05", ["w1"], st, {5}, mode="joint")
        E += [("pi05", "robomme", "d100", [(c, "%s 联合%dk" % (c, round(st / 1000))) for c in FIELD], js, js, "joint",
               ["joint_training"])]
    for sub, w in (("d010", "w3d10"), ("d025", "w2d"), ("d050", "w3d50")):
        s = src("pi05", [w], 29999, {5}, subset=sub)
        E += [("pi05", "robomme", sub, ["I", "I+PM"], s, s, "data", [])]
    g_main = src("gr00t-n1.6", [("g16r", {0, 1, 2}), ("g16", {3, 4})], 20000, {16})
    g_n012 = src("gr00t-n1.6", [("g16r", {0, 1, 2})], 20000, {16})
    E += [("groot", "robomme", "d100", FIELD, g_main, g_main, "field", [])]
    E += [("groot", "robomme", "d100", DOSE, src("gr00t-n1.6", ["g16"], 20000, {16}), g_n012, "dose", [])]
    E += [("groot", "robomme", "d100", FORM, src("gr00t-n1.6", ["g16"], 20000, {16}), g_n012, "form", [])]
    gf = src("gr00t-n1.6", ["g16f"], 20000, {16})
    E += [("groot_frozen", "robomme", "d100", ["I", "I+PM"], gf, gf, "field", ["variant"])]
    h_main = src("hy-vla", ["hy"], 30000, {10})
    h_n012 = src("hy-vla", [("hy", {0, 1, 2})], 30000, {10})
    E += [("hy", "robomme", "d100", FIELD, h_main, h_main, "field", [])]
    E += [("hy", "robomme", "d100", DOSE, src("hy-vla", ["hyt"], 30000, {10}), h_n012, "dose", [])]
    E += [("hy", "robomme", "d100", FORM, src("hy-vla", ["hyt"], 30000, {10}), h_n012, "form", [])]
    E += [("hy", "robomme", "d100", NC, src("hy-vla", ["hyt"], 30000, {10}), h_n012, "nocoord", [])]
    hk = src("hy-vla", ["hyk1"], 30000, {10})
    E += [("hy_k1", "robomme", "d100", ["I", "I+PM"], hk, hk, "field", ["variant"])]
    h25 = src("hy-vla", ["hy"], 30000, {10}, subset="d025")
    E += [("hy", "robomme", "d025", ["I", "I+PM"], h25, h25, "data", [])]
    xv = src("x-vla", ["xv"], 30000, {5})
    E += [("xvla", "robomme", "d100", FIELD, xv, xv, "field", ["xvla_robomme_exec5_stall"])]
    of = src("openvla-oft", ["oft"], 20000, {5})
    E += [("oft", "robomme", "d100", FIELD, of, of, "field", ["oft_robomme_20k_exec5_diagnosis"])]
    # ---------------------------------------------------------------- RoboCasa
    pi_rc = src("pi05", ["w1", "w2s"], 29999, {5}, mode="robocasa")
    pi_rc_n012 = src("pi05", [("w1", {0, 1, 2})], 29999, {5}, mode="robocasa")
    E += [("pi05", "robocasa", "d100", FIELD, pi_rc, pi_rc, "field", ["pi05_robocasa_d100_anomaly"])]
    E += [("pi05", "robocasa", "d100", DOSE, src("pi05", ["w2t"], 29999, {5}), pi_rc_n012, "dose",
           ["pi05_robocasa_d100_anomaly"])]
    E += [("pi05", "robocasa", "d100", FORM, src("pi05", ["w2t"], 29999, {5}), pi_rc_n012, "form",
           ["pi05_robocasa_d100_anomaly"])]
    for w, p in (("w4f30", "0.3"), ("w4f50", "0.5")):
        E += [("pi05", "robocasa", "d100", [("I+PM", "I+PM 丢弃%s" % p)], src("pi05", [w], 29999, {5}), pi_rc_n012,
               "intervention", ["field_dropout", "pi05_robocasa_d100_anomaly"])]
    for st in (30000, 59999):
        js = src("pi05", ["w1"], st, {5}, mode="joint")
        E += [("pi05", "robocasa", "d100", [(c, "%s 联合%dk" % (c, round(st / 1000))) for c in FIELD], js, js, "joint",
               ["joint_training"])]
    s = src("pi05", ["w2d"], 29999, {5}, subset="d025")
    E += [("pi05", "robocasa", "d025", ["I", "I+PM"], s, s, "data", [])]
    for sub in ("d100", "d025"):
        g = src("gr00t-n1.6", ["g16"], 20000, {5}, subset=sub)
        E += [("groot", "robocasa", sub, ["I", "I+PM"], g, g, "field" if sub == "d100" else "data", [])]
        h = src("hy-vla", ["hy"], 30000, {5}, subset=sub)
        E += [("hy", "robocasa", sub, ["I", "I+PM"], h, h, "field" if sub == "d100" else "data", [])]
    for sub in ("d100", "d025"):
        x = src("x-vla", ["xv"], 30000, {5}, subset=sub)
        E += [("xvla", "robocasa", sub, ["I", "I+PM"], x, x, "field" if sub == "d100" else "data",
               ["xvla_robocasa_decode_failure"])]
        o = src("openvla-oft", ["oft"], 10000, {5}, subset=sub)
        E += [("oft", "robocasa", sub, ["I", "I+PM"], o, o, "field" if sub == "d100" else "data",
               ["oft_robocasa_collapse"])]
    return E


EXCLUDE_FLAGS = {"pi05_robocasa_d100_anomaly", "xvla_robocasa_decode_failure", "oft_robocasa_collapse",
                 "xvla_robomme_exec5_stall", "oft_robomme_20k_exec5_diagnosis"}


def rate(u):
    return 100.0 * u["success"] / u["total"]


def task_rate(u, task):
    t = u["tasks"].get(task)
    return 100.0 * t["success"] / t["total"] if t and t["total"] else None


def get_units(R, s, env, cond):
    return R.get(s["model"], s["waves"], env, cond, s["step"], subset=s["subset"], mode=s["mode"], execs=s["execs"])


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def outcome_rows(R, mme, rc):
    rows = []
    for fam, env, sub, conds, s, b, role, flags in experiments():
        base = get_units(R, b, env, "N")
        for cond in conds:
            cond, label = cond if isinstance(cond, tuple) else (cond, cond)
            cu = get_units(R, s, env, cond)
            common = sorted(set(cu) & set(base))
            if not common:
                continue
            diffs = [rate(cu[x]) - rate(base[x]) for x in common]
            m, lo, hi = MR.tci(diffs) if len(diffs) > 1 else (diffs[0], None, None)
            tasks = sorted(cu[common[0]]["tasks"])
            vis = VIS_OF.get(fam, "single")
            for task in ["ALL"] + tasks:
                if task == "ALL":
                    g, br, cr = m, mean([rate(base[x]) for x in common]), mean([rate(cu[x]) for x in common])
                else:
                    per = [(task_rate(cu[x], task), task_rate(base[x], task)) for x in common]
                    per = [(c, bb) for c, bb in per if c is not None and bb is not None]
                    if not per:
                        continue
                    g = mean([c - bb for c, bb in per])
                    br, cr = mean([bb for _, bb in per]), mean([c for c, _ in per])
                if env == "robomme":
                    src_tasks = MME_TASKS if task == "ALL" else [task]
                    bits = mean([mme[t][vis]["bits"][cond] for t in src_tasks])
                    bitsP = mean([mme[t][vis]["bits_P"][cond] for t in src_tasks])
                    bitsM = mean([mme[t][vis]["bits_M"][cond] for t in src_tasks])
                    facts = mean([mme[t][vis]["facts"][cond] for t in src_tasks])
                    alt = bits
                    bits_ep = mean([mme[t][vis]["bits_ep"][cond] for t in src_tasks])
                    guess = mme[task][vis]["guess"][cond] if task != "ALL" else None
                    cat = "ALL" if task == "ALL" else mme[task]["category"]
                else:
                    src_tasks = RC_TASKS if task == "ALL" else [task]
                    bits = mean([rc[t]["strict"]["bits"][cond] for t in src_tasks])
                    facts = mean([rc[t]["strict"]["facts"][cond] for t in src_tasks])
                    alt = mean([rc[t]["broad"]["bits"][cond] for t in src_tasks])
                    bitsP = bitsM = None
                    bits_ep = bits
                    guess = (1 - 2 ** (-bits)) if task != "ALL" else None
                    cat = "ALL"
                rows.append(dict(family=fam, env=env, subset=sub, condition=label, base_condition="N", task=task,
                                 category=cat, info_bits=bits, info_bits_P=bitsP, info_bits_M=bitsM,
                                 info_bits_alt=alt, info_facts=facts, info_bits_ep=bits_ep, guess_ratio=guess,
                                 gain_pp=g,
                                 gain_lo=lo if task == "ALL" else None, gain_hi=hi if task == "ALL" else None,
                                 base_rate=br, cond_rate=cr,
                                 gain_rel=(g / (100.0 - br)) if (g is not None and br is not None and br < 100) else None,
                                 n_seeds=len(common), seeds=",".join(map(str, common)), step=s["step"],
                                 exec_steps=",".join(map(str, sorted(s["execs"] or []))), role=role,
                                 flags=";".join(flags), cond_key=cond))
    return rows


LIB_FINAL = {"pi05": 29999, "groot": 20000, "hy": 30000, "xvla": 30000, "oft": 30000}
SUITE_OFFSET = {"libero_spatial": 0, "libero_object": 10, "libero_goal": 20, "libero_10": 30}


def libero_rows(L, instr_of):
    """LIBERO pairs: instruction levels vs L0, visible-state text vs its null, fillers vs L3."""
    rows = []
    fams = sorted({k[0] for k in L})
    for famkey in fams:
        fam = FAM_OF.get(famkey, famkey)
        st = LIB_FINAL[fam]
        subs = sorted({k[3] for k in L if k[0] == famkey})
        pairs = []
        for sub in subs:
            for lev in ("L1", "L2", "L3"):
                pairs.append((sub, lev, "L0", st, st, "instruction"))
            pairs.append((sub, "L4", "L3", st, st, "visible_state"))
            pairs.append((sub, "L5", "L5N", st, st, "visible_state"))
            pairs.append((sub, "L5N", "L3", st, st, "filler"))
            for f in ("PS", "PL", "PR", "PI"):
                pairs.append((sub, f, "L3", 19999, 20000, "filler"))
        for sub, cond, basec, st_c, st_b, role in pairs:
            a = L.get((famkey, "x5", basec, sub, st_b, "own"))
            b = L.get((famkey, "x5", cond, sub, st_c, "own"))
            if not a or not b:
                continue
            common = sorted(set(a) & set(b))
            keys = set.intersection(*[set(a[x]) & set(b[x]) for x in common])
            per_task = collections.defaultdict(list)
            for k in keys:
                suite, tid, _ = k.split("|")
                # episode keys carry the global task id 0-39 (spatial, object, goal, libero_10 in blocks of 10);
                # libero-pertask.json uses the index within the suite
                per_task[(suite, str(int(tid) - SUITE_OFFSET[suite]))].append(k)
            seed_diffs = []
            for x in common:
                seed_diffs.append(100.0 * (sum(b[x][k] for k in keys) - sum(a[x][k] for k in keys)) / len(keys))
            m, lo, hi = MR.tci(seed_diffs)
            flags = ["filler_20k"] if cond in ("PS", "PL", "PR", "PI") else []
            if fam == "oft":
                flags.append("oft_libero_30k_from_dev_host")
            for task in ["ALL"] + sorted(per_task):
                if task == "ALL":
                    ks = keys
                    infos = [libero_info(instr_of[t], cond) if role == "instruction" else 0.0 for t in per_task]
                    facts = [1.0 if (role == "instruction" and libero_info(instr_of[t], cond) > 0) else 0.0 for t in per_task]
                    info, fact = mean(infos), mean(facts)
                    cat = "ALL"
                    name = "ALL"
                else:
                    ks = per_task[task]
                    ins = instr_of[task]
                    info = libero_info(ins, cond) if role == "instruction" else 0.0
                    fact = 1.0 if info > 0 else 0.0
                    cat = task[0]
                    name = ins
                ca = mean([100.0 * sum(a[x][k] for k in ks) / len(ks) for x in common])
                cb = mean([100.0 * sum(b[x][k] for k in ks) / len(ks) for x in common])
                g = cb - ca
                rows.append(dict(family=fam, env="libero", subset=sub, condition=cond, base_condition=basec, task=name,
                                 category=cat, info_bits=info, info_bits_P=None, info_bits_M=None, info_bits_alt=info,
                                 info_facts=fact, info_bits_ep=info,
                                 guess_ratio=(1 - 2 ** (-info)) if task != "ALL" else None,
                                 gain_pp=g if task != "ALL" else m,
                                 gain_lo=lo if task == "ALL" else None, gain_hi=hi if task == "ALL" else None,
                                 base_rate=ca, cond_rate=cb, gain_rel=(g / (100.0 - ca)) if ca < 100 else None,
                                 n_seeds=len(common), seeds=",".join(map(str, common)), step=st_c, exec_steps="5",
                                 role=role, flags=";".join(flags), cond_key=cond))
    return rows


# ============================================================================ fits
def fit_models():
    """name -> (predict(x, params), fit(x, y) -> params). x in bits."""
    def lin0_fit(x, y):
        return {"a": float(np.dot(x, y) / np.dot(x, x))} if np.dot(x, x) > 0 else {"a": 0.0}

    def lin_fit(x, y):
        A = np.vstack([x, np.ones_like(x)]).T
        a, b = np.linalg.lstsq(A, y, rcond=None)[0]
        return {"a": float(a), "b": float(b)}

    def log_fit(x, y):
        z = np.log2(1 + x)
        return {"a": float(np.dot(z, y) / np.dot(z, z))} if np.dot(z, z) > 0 else {"a": 0.0}

    def sat_fit(x, y):
        best = None
        for tau in np.exp(np.linspace(np.log(0.05), np.log(50), 400)):
            z = 1 - np.exp(-x / tau)
            if np.dot(z, z) == 0:
                continue
            G = np.dot(z, y) / np.dot(z, z)
            sse = float(np.sum((y - G * z) ** 2))
            if best is None or sse < best[0]:
                best = (sse, float(G), float(tau))
        return {"G": best[1], "tau": best[2]}

    def pow_fit(x, y):
        best = None
        for p in np.linspace(0.2, 3.0, 281):
            z = np.power(x, p)
            if np.dot(z, z) == 0:
                continue
            a = np.dot(z, y) / np.dot(z, z)
            sse = float(np.sum((y - a * z) ** 2))
            if best is None or sse < best[0]:
                best = (sse, float(a), float(p))
        return {"a": best[1], "p": best[2]}

    return {
        "linear0": (lambda x, p: p["a"] * x, lin0_fit),
        "linear": (lambda x, p: p["a"] * x + p["b"], lin_fit),
        "log": (lambda x, p: p["a"] * np.log2(1 + x), log_fit),
        "saturating": (lambda x, p: p["G"] * (1 - np.exp(-x / p["tau"])), sat_fit),
        "power": (lambda x, p: p["a"] * np.power(x, p["p"]), pow_fit),
    }


def score(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    res = y - yhat
    sst = float(np.sum((y - y.mean()) ** 2))
    return {"n": int(len(y)), "rmse": float(np.sqrt(np.mean(res ** 2))), "mae": float(np.mean(np.abs(res))),
            "bias": float(np.mean(yhat - y)), "r2": (1 - float(np.sum(res ** 2)) / sst) if sst > 0 else None}


def spearman(x, y):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2.0
            i = j + 1
        return r
    rx, ry = rank(list(x)), rank(list(y))
    if len(rx) < 3 or statistics.pstdev(rx) == 0 or statistics.pstdev(ry) == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def select(rows, **kw):
    out = []
    for r in rows:
        ok = True
        for k, v in kw.items():
            if callable(v):
                ok = ok and v(r.get(k))
            elif isinstance(v, (set, list, tuple)):
                ok = ok and r.get(k) in v
            else:
                ok = ok and r.get(k) == v
        if ok:
            out.append(r)
    return out


def excluded(r):
    return bool(set(filter(None, (r["flags"] or "").split(";"))) & EXCLUDE_FLAGS)


def run_fits(rows, xkey="info_bits"):
    M = fit_models()
    out = {"xkey": xkey}
    main_fams = {"pi05", "groot", "hy"}
    agg_main = [r for r in select(rows, task="ALL", subset="d100", family=main_fams,
                                  role={"field", "instruction", "visible_state", "filler"}) if not excluded(r)]
    agg_main += [{**r, "condition": "N", "info_bits": 0.0, "info_facts": 0.0, "gain_pp": 0.0}
                 for r in select(rows, task="ALL", subset="d100", family=main_fams, role="field", cond_key="I")
                 if not excluded(r)]  # the null point (N vs N) once per model and environment
    # 1) pooled fit over the three environments, condition level
    out["pooled_condition_level"] = {}
    for name, (pred, fit) in M.items():
        x = np.array([r[xkey] for r in agg_main], float)
        y = np.array([r["gain_pp"] for r in agg_main], float)
        p = fit(x, y)
        sc = score(y, pred(x, p))
        by_env = {}
        for env in ("libero", "robomme", "robocasa"):
            sel = [i for i, r in enumerate(agg_main) if r["env"] == env]
            if sel:
                by_env[env] = score(y[sel], pred(x[sel], p))
        out["pooled_condition_level"][name] = {"params": p, **sc, "by_env": by_env}
    out["pooled_points"] = len(agg_main)
    # 2) per family, condition level, all environments
    out["per_family_condition_level"] = {}
    for fam in sorted(main_fams):
        pts = [r for r in agg_main if r["family"] == fam]
        x = np.array([r[xkey] for r in pts], float)
        y = np.array([r["gain_pp"] for r in pts], float)
        out["per_family_condition_level"][fam] = {
            name: {"params": fit(x, y), **score(y, pred(x, fit(x, y)))} for name, (pred, fit) in M.items()}
        out["per_family_condition_level"][fam]["spearman"] = spearman(x, y)
    # 3) RoboMME field factor -> held-out conditions (dose, no-coordinate) and other environments
    out["heldout"] = {}
    for fam in ("pi05", "groot", "hy"):
        res = {}
        for level in ("task", "condition"):
            task_sel = (lambda t: t != "ALL") if level == "task" else "ALL"
            train = select(rows, family=fam, env="robomme", subset="d100", role="field", task=task_sel)
            train = [r for r in train if not excluded(r)]
            if level == "condition":
                train = train + [{**train[0], "info_bits": 0.0, "info_facts": 0.0, "gain_pp": 0.0}]
            x = np.array([r[xkey] for r in train], float)
            y = np.array([r["gain_pp"] for r in train], float)
            res[level] = {"train_points": len(train)}
            for name, (pred, fit) in M.items():
                p = fit(x, y)
                entry = {"params": p, "train": score(y, pred(x, p)), "test": {}}
                for tname, tsel in (("dose", dict(env="robomme", role="dose")),
                                    ("nocoord", dict(env="robomme", role="nocoord")),
                                    ("form", dict(env="robomme", role="form")),
                                    ("libero_instruction", dict(env="libero", role="instruction")),
                                    ("libero_zero_info", dict(env="libero", role={"visible_state", "filler"})),
                                    ("robocasa_field", dict(env="robocasa", role="field"))):
                    test = [r for r in select(rows, family=fam, task=task_sel, **tsel) if not excluded(r)]
                    test = [r for r in test if r["subset"] == "d100" or r["env"] == "libero" and r["subset"] == "d100"]
                    if not test:
                        continue
                    xt = np.array([r[xkey] for r in test], float)
                    yt = np.array([r["gain_pp"] for r in test], float)
                    yh = pred(xt, p)
                    sc = score(yt, yh)
                    if level == "condition":
                        sc["points"] = [{"condition": r["condition"], "info": r[xkey], "gain": r["gain_pp"],
                                         "pred": float(v)} for r, v in zip(test, yh)]
                    entry["test"][tname] = sc
                res[level][name] = entry
        out["heldout"][fam] = res
    # 4) per-task RoboMME correlation per family (field factor)
    out["robomme_task_spearman"] = {}
    for fam in ("pi05", "groot", "hy", "hy_k1", "groot_frozen", "xvla", "oft"):
        pts = select(rows, family=fam, env="robomme", subset="d100", role="field", task=lambda t: t != "ALL")
        if len(pts) > 3:
            out["robomme_task_spearman"][fam] = {"n": len(pts), "rho": spearman([r[xkey] for r in pts],
                                                                                [r["gain_pp"] for r in pts])}
    return out


# ============================================================================ guessing link
def guess_ratio(mme, r, eta):
    """share of the with-information success that the information buys under the guessing model, with the
    policy using a share eta of the bits: 1 - 2^(-eta * x), averaged over episodes for RoboMME."""
    if r["env"] == "robomme":
        d = mme[r["task"]][VIS_OF.get(r["family"], "single")]
        f = d["_xfun"][r["cond_key"]]
        return sum(1 - 2 ** (-eta * f(e)) for e in d["_ep_x"]) / len(d["_ep_x"])
    return 1 - 2 ** (-eta * r["info_bits_ep"])


def guess_link(rows, mme):
    """Zero-parameter prediction (eta = 1): gain = cond_rate * (1 - 2^-H); then one efficiency eta per family,
    fitted on the RoboMME field-factor task rows only, and its errors on everything else."""
    task_rows = collections.defaultdict(list)
    for r in rows:
        if r["task"] != "ALL" and r["cond_rate"] is not None:
            task_rows[(r["family"], r["env"], r["subset"], r["condition"], r["base_condition"], r["role"], r["step"])].append(r)

    def predict(eta_of):
        for r in rows:
            if r["task"] != "ALL" and r["cond_rate"] is not None:
                r["_pred"] = r["cond_rate"] * guess_ratio(mme, r, eta_of(r["family"]))
        for r in rows:
            if r["task"] == "ALL":
                ts = task_rows.get((r["family"], r["env"], r["subset"], r["condition"], r["base_condition"], r["role"],
                                    r["step"]), [])
                r["_pred"] = mean([t["_pred"] for t in ts]) if ts else None

    def errors(level):
        out = {}
        for key, sel in (("robomme_field", dict(env="robomme", role="field")), ("robomme_dose", dict(env="robomme", role="dose")),
                         ("robomme_nocoord", dict(env="robomme", role="nocoord")), ("robomme_form", dict(env="robomme", role="form")),
                         ("libero_instruction", dict(env="libero", role="instruction")),
                         ("libero_zero_info", dict(env="libero", role={"visible_state", "filler"})),
                         ("robocasa_field", dict(env="robocasa", role="field"))):
            for fam in ("pi05", "groot", "hy"):
                pts = [r for r in select(rows, family=fam, subset="d100", **sel) if not excluded(r) and r.get("_pred") is not None
                       and ((r["task"] == "ALL") == (level == "condition"))]
                if pts:
                    sc = score([r["gain_pp"] for r in pts], [r["_pred"] for r in pts])
                    if level == "condition":
                        sc["points"] = [{"condition": r["condition"], "gain": r["gain_pp"], "pred": r["_pred"]} for r in pts]
                    out["%s|%s" % (key, fam)] = sc
        return out

    res = {}
    predict(lambda fam: 1.0)
    for r in rows:
        r["pred_gain_guess"] = r.get("_pred")
    res["eta1"] = {"task": errors("task"), "condition": errors("condition")}
    res["eta1_other_pi05"] = [{"env": r["env"], "subset": r["subset"], "condition": r["condition"], "role": r["role"],
                               "gain": r["gain_pp"], "cond_rate": r["cond_rate"], "pred": r["_pred"]}
                              for r in rows if r["family"] == "pi05" and r["task"] == "ALL" and r.get("_pred") is not None
                              and r["role"] in ("data", "intervention", "joint")]
    etas = {}
    for fam in ("pi05", "groot", "hy", "hy_k1", "groot_frozen"):
        train = [r for r in select(rows, family=fam, env="robomme", subset="d100", role="field") if r["task"] != "ALL"
                 and not excluded(r)]
        best = None
        for eta in np.linspace(0.0, 3.0, 301):
            sse = sum((t["gain_pp"] - t["cond_rate"] * guess_ratio(mme, t, eta)) ** 2 for t in train)
            if best is None or sse < best[0]:
                best = (sse, float(eta))
        etas[fam] = best[1]
    res["eta_fit"] = etas
    predict(lambda fam: etas.get(fam, 1.0))
    for r in rows:
        r["pred_gain_guess_eta"] = r.get("_pred")
    res["eta_fitted"] = {"task": errors("task"), "condition": errors("condition")}
    for r in rows:
        r.pop("_pred", None)
    return res


# ============================================================================ loss readout (Haoqi-style)
def loss_rows(curves, t2_path, mme, rc):
    """pi0.5 final training loss (RoboMME / RoboCasa, curves.json, mean of the last 2k steps) and LIBERO held-out
    loss (report3 t2_per_run.csv, final checkpoint): relative reduction against the null of the same seed."""
    final = collections.defaultdict(dict)
    for r in curves["runs"]:
        if not r["complete"] or r["env"] not in ("robomme", "robocasa", "libero"):
            continue
        pts = [v for s, v in r["loss"] if s >= r["steps"] - 2000]
        if pts:
            final[(r["env"], r["subset"], r["condition"])][r["seed"]] = sum(pts) / len(pts)
    out = []
    lib_base = {"L1": "L0", "L2": "L0", "L3": "L0", "L4": "L3", "L5": "L5N", "L5N": "L3",
                "PS": "L3", "PL": "L3", "PR": "L3", "PI": "L3"}
    instr_all = list(ladder_text.TASKS)
    for (env, sub, cond), per in sorted(final.items()):
        if env == "libero":
            if cond not in lib_base:
                continue
            base = final.get((env, sub, lib_base[cond]), {})
            common = sorted(set(per) & set(base))
            if not common or cond in ("PS", "PL", "PR", "PI"):
                continue  # fillers stop at 20k; their L3 reference runs 30k
            red = [100.0 * (base[s] - per[s]) / base[s] for s in common]
            m, lo, hi = MR.tci(red) if len(red) > 1 else (red[0], None, None)
            info = mean([libero_info(t, cond) for t in instr_all]) if cond in ("L1", "L2", "L3") else 0.0
            out.append(dict(env=env, subset=sub, condition=cond, base=lib_base[cond], loss_kind="train",
                            info_bits=info, loss_reduction_pct=m, lo=lo, hi=hi, n_seeds=len(common)))
            continue
        if cond == "N":
            continue
        base = final.get((env, sub, "N"), {})
        common = sorted(set(per) & set(base))
        if not common:
            continue
        red = [100.0 * (base[s] - per[s]) / base[s] for s in common]
        m, lo, hi = MR.tci(red) if len(red) > 1 else (red[0], None, None)
        if env == "robomme":
            info = mean([mme[t]["single"]["bits"][cond] for t in MME_TASKS])
        else:
            info = mean([rc[t]["strict"]["bits"][cond] for t in RC_TASKS])
        out.append(dict(env=env, subset=sub, condition=cond, base="N", loss_kind="train", info_bits=info,
                        loss_reduction_pct=m, lo=lo, hi=hi, n_seeds=len(common)))
    # LIBERO held-out loss
    if t2_path and os.path.exists(t2_path):
        held = collections.defaultdict(dict)
        with open(t2_path) as f:
            for r in csv.DictReader(f):
                if r["step"] != "29999" or not r["heldout_loss"]:
                    continue
                sub = "d%03d" % int(r["data_%"])
                held[(sub, r["level"])][int(r["seed"])] = float(r["heldout_loss"])
        instr_all = [t for t in ladder_text.TASKS]
        for (sub, lev), per in sorted(held.items()):
            basec = {"L1": "L0", "L2": "L0", "L3": "L0", "L4": "L3", "L5": "L5N", "L5N": "L3"}.get(lev)
            if not basec:
                continue
            base = held.get((sub, basec), {})
            common = sorted(set(per) & set(base))
            if not common:
                continue
            red = [100.0 * (base[s] - per[s]) / base[s] for s in common]
            m, lo, hi = MR.tci(red) if len(red) > 1 else (red[0], None, None)
            info = mean([libero_info(t, lev) for t in instr_all]) if lev in ("L1", "L2", "L3") else 0.0
            out.append(dict(env="libero", subset=sub, condition=lev, base=basec, loss_kind="heldout", info_bits=info,
                            loss_reduction_pct=m, lo=lo, hi=hi, n_seeds=len(common)))
    return out


# ============================================================================ figures
ENV_COLOR = {"libero": "#2a78d6", "robomme": "#eb6834", "robocasa": "#1baf7a"}  # dataviz slots 1-3 (all-pairs pass)
ENV_LABEL = {"libero": "LIBERO", "robomme": "RoboMME", "robocasa": "RoboCasa365"}
FAM_MARKER = {"pi05": "o", "groot": "s", "groot_frozen": "s", "hy": "^", "hy_k1": "v", "xvla": "D", "oft": "P"}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    avail = {f.name for f in fm.fontManager.ttflist}
    chain = [n for n in ["Hiragino Sans GB", "PingFang HK", "Heiti TC", "STHeiti", "Arial Unicode MS", "Arial"]
             if n in avail] + ["sans-serif"]
    matplotlib.rcParams.update({"font.family": chain, "axes.unicode_minus": True, "figure.dpi": 150,
                                "savefig.dpi": 200, "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.8,
                                "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK})
    import matplotlib.pyplot as plt
    return plt


def style_ax(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.axhline(0, color="#c3c2b7", linewidth=1.0, zorder=1)


def plot_all(rows, fits, path):
    plt = setup_mpl()
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), sharey=True)
    pts = [r for r in rows if r["task"] == "ALL" and r["family"] in FAM_MARKER]
    for ax, xkey, xlabel in ((axes[0], "info_bits", "增量信息量（比特 / 决策步）"),
                             (axes[1], "info_facts", "不可见且决策相关的事实（条 / 决策步）")):
        style_ax(ax)
        for r in pts:
            if excluded(r) and r["env"] == "robocasa" and r["family"] in ("xvla", "oft"):
                continue  # decoding failure / training collapse: not plotted (rows stay in the table)
            main = (r["subset"] == "d100" and r["role"] in ("field", "instruction", "visible_state", "filler")
                    and not excluded(r) and r["family"] in ("pi05", "groot", "hy"))
            col = ENV_COLOR[r["env"]]
            ax.scatter(r[xkey], r["gain_pp"], s=58 if main else 46, marker=FAM_MARKER[r["family"]],
                       facecolor=col if main else "white", edgecolor=col if not main else "white",
                       linewidth=1.6 if not main else 1.2, alpha=1.0 if main else 0.9, zorder=3 if main else 2)
        if xkey == "info_bits":
            xs = np.linspace(0, max(r["info_bits"] for r in pts) * 1.05, 200)
            for fam, ls in (("pi05", "-"), ("groot", "--"), ("hy", ":")):
                p = fits["heldout"][fam]["condition"]["linear0"]["params"]
                ax.plot(xs, p["a"] * xs, color=INK2, linewidth=1.4, linestyle=ls, zorder=1)
                ax.annotate("%s %.1f pp/bit" % (FAM_LABEL[fam], p["a"]), xy=(xs[-1], p["a"] * xs[-1]),
                            xytext=(4, 0), textcoords="offset points", fontsize=8.5, color=INK2, va="center")
            # selective labels
            for r in pts:
                lab = None
                if r["family"] == "pi05" and r["env"] == "libero" and r["subset"] == "d100" and r["condition"] == "L3":
                    lab = "LIBERO 指令 L3"
                if (r["family"] == "pi05" and r["env"] == "robomme" and r["subset"] == "d100"
                        and r["condition"] in ("I+PM", "I+M-nc", "I+PM-nc", "C", "D0")):
                    lab = {"I+PM": "I+PM", "I+M-nc": "I+M 去坐标", "I+PM-nc": "I+PM 去坐标", "C": "C 命令式",
                           "D0": "D0"}[r["condition"]]
                if r["family"] == "groot" and r["env"] == "robocasa" and r["condition"] == "I+PM" and r["subset"] == "d100":
                    lab = "RoboCasa I+PM"
                if r["family"] == "pi05" and r["env"] == "robomme" and r["condition"] == "I+PM" and r["subset"] == "d010":
                    lab = "10% 数据"
                if lab:
                    ax.annotate(lab, xy=(r[xkey], r["gain_pp"]), xytext=(6, -10 if lab == "10% 数据" else 5),
                                textcoords="offset points", fontsize=8.5, color=INK)
        ax.set_xlabel(xlabel, fontsize=10.5)
    axes[0].set_ylabel("闭环收益（pp，对无信息对照）", fontsize=10.5)
    handles = [Line2D([], [], marker="o", linestyle="", markerfacecolor=ENV_COLOR[e], markeredgecolor=ENV_COLOR[e],
                      markersize=8, label=ENV_LABEL[e]) for e in ("libero", "robomme", "robocasa")]
    handles += [Line2D([], [], marker=FAM_MARKER[f], linestyle="", markerfacecolor=MUTED, markeredgecolor=MUTED,
                       markersize=7.5, label=FAM_LABEL[f]) for f in ("pi05", "groot", "hy", "hy_k1", "xvla", "oft")]
    handles += [Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=INK2, markersize=7.5,
                       markeredgewidth=1.5, label="空心：剂量 / 去坐标 / 写法 / 数据量 /\n干预 / 联合训练 / 带标记的格子")]
    axes[1].legend(handles=handles, loc="upper left", fontsize=8.5, frameon=False, ncols=1, bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("闭环收益 vs 增量信息量（v0，最终 checkpoint，条件级，各 seed 平均）", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 0.005, "对照：RoboMME / RoboCasa 对 N；LIBERO 指令对 L0，状态文字对 L5N 或 L3。实心 = 100% 数据、主协议的 π0.5 / GR00T / Hy；"
             "直线 = 只用各自 RoboMME 字段因子（N、I、I+P、I+M、I+PM）拟合的过原点直线。\n"
             "π0.5 RoboCasa 全量（反常）、X-VLA / OFT 的 RoboMME（执行步数待定）为空心；X-VLA、OFT 的 RoboCasa 不画。",
             fontsize=8.5, color=MUTED, ha="left", va="bottom", linespacing=1.5)
    fig.tight_layout(rect=(0, 0.05, 0.86, 0.95))
    fig.savefig(path)
    plt.close(fig)


def plot_guess(rows, guess, path):
    """observed gain / with-information success vs effective bits, against the zero-parameter curve 1 - 2^-x."""
    plt = setup_mpl()
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), sharey=True)
    xs = np.linspace(0, 6, 300)
    for ax, level in zip(axes, ("condition", "task")):
        style_ax(ax)
        ax.plot(xs, 1 - 2 ** (-xs), color=INK, linewidth=1.6, zorder=2)
        for fam, eta, ls in (("pi05", guess["eta_fit"]["pi05"], "--"), ("hy", guess["eta_fit"]["hy"], ":")):
            ax.plot(xs, 1 - 2 ** (-eta * xs), color=INK2, linewidth=1.2, linestyle=ls, zorder=2)
        for r in rows:
            if r["family"] not in ("pi05", "groot", "hy") or r.get("pred_gain_guess") is None or excluded(r):
                continue
            if (r["task"] == "ALL") != (level == "condition") or r["cond_rate"] is None:
                continue
            if r["role"] not in ("field", "dose", "nocoord", "form", "instruction", "visible_state", "filler", "data"):
                continue
            if r["env"] == "libero" and r["subset"] != "d100":
                continue
            if level == "task" and (r["subset"] != "d100" or r["role"] not in ("field", "instruction")):
                continue
            if r["cond_rate"] < (20 if level == "task" else 5):
                continue
            pr = r["pred_gain_guess"] / r["cond_rate"]
            if pr >= 0.999:
                continue
            x_eff = -math.log2(1 - pr) if pr > 0 else 0.0
            main = r["subset"] == "d100" and r["role"] in ("field", "instruction", "visible_state", "filler")
            col = ENV_COLOR[r["env"]]
            ax.scatter(x_eff, r["gain_pp"] / r["cond_rate"], s=(46 if level == "condition" else 22),
                       marker=FAM_MARKER[r["family"]], facecolor=col if main else "white",
                       edgecolor="white" if main else col, linewidth=1.0 if main else 1.4,
                       alpha=1.0 if level == "condition" else 0.75, zorder=3)
        ax.set_xlim(-0.1, 6.2)
        ax.set_ylim(-0.35, 1.05)
        ax.set_xlabel("有效增量信息量 H（比特；各任务 1 − 2^(−H) 按带信息成功率加权后折回比特）" if level == "condition"
                      else "逐任务增量信息量 H（比特，按局平均）", fontsize=9.5)
        ax.set_title("条件级（各 seed 平均）" if level == "condition" else "逐任务（带信息时成功率 ≥ 20% 的格子）",
                     loc="left", fontsize=11, color=INK)
    axes[0].set_ylabel("收益 / 带信息时的成功率", fontsize=10.5)
    handles = [Line2D([], [], color=INK, linewidth=1.6, label="1 − 2^(−H)（无参数）"),
               Line2D([], [], color=INK2, linewidth=1.2, linestyle="--",
                      label="1 − 2^(−ηH)，π0.5 η=%.2f" % guess["eta_fit"]["pi05"]),
               Line2D([], [], color=INK2, linewidth=1.2, linestyle=":",
                      label="1 − 2^(−ηH)，Hy η=%.2f" % guess["eta_fit"]["hy"])]
    handles += [Line2D([], [], marker="o", linestyle="", markerfacecolor=ENV_COLOR[e], markeredgecolor=ENV_COLOR[e],
                       markersize=8, label=ENV_LABEL[e]) for e in ("libero", "robomme", "robocasa")]
    handles += [Line2D([], [], marker=FAM_MARKER[f], linestyle="", markerfacecolor=MUTED, markeredgecolor=MUTED,
                       markersize=7.5, label=FAM_LABEL[f]) for f in ("pi05", "groot", "hy")]
    handles += [Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=INK2, markersize=7.5,
                       markeredgewidth=1.4, label="空心：剂量 / 去坐标 / 写法 / 数据量")]
    axes[1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8.5, frameon=False)
    fig.suptitle("猜测模型：收益 ≈ 带信息时的成功率 × (1 − 2^(−H))", x=0.01, ha="left", fontsize=13,
                 fontweight="bold", color=INK)
    fig.text(0.01, 0.005, "H 为该条件揭示、模型自己输入看不到的决策比特（逐局）；没有信息时策略在 2^H 个候选中均匀猜。"
             "η 只用 RoboMME 字段因子的逐任务点拟合。RoboCasa 用 strict 判定。", fontsize=8.5, color=MUTED, ha="left",
             va="bottom")
    fig.tight_layout(rect=(0, 0.03, 0.84, 0.94))
    fig.savefig(path)
    plt.close(fig)


COND_COLOR = {"I+P": "#2a78d6", "I+M": "#eb6834", "I+PM": "#1baf7a"}
CAT_MARKER = {"计数": "o", "物体恒存": "s", "指代": "^", "模仿": "D"}


def plot_tasks(rows, fits, path):
    plt = setup_mpl()
    from matplotlib.lines import Line2D
    fams = [("pi05", "π0.5（执行 5 步）"), ("groot", "GR00T N1.6（执行 16 步）"), ("hy", "Hy（K=6，执行 10 步）")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), sharey=True)
    for ax, (fam, title) in zip(axes, fams):
        style_ax(ax)
        pts = [r for r in select(rows, family=fam, env="robomme", subset="d100", role="field") if r["task"] != "ALL"
               and r["condition"] in COND_COLOR]
        for r in pts:
            ax.scatter(r["info_bits"], r["gain_pp"], s=52, marker=CAT_MARKER[r["category"]],
                       facecolor=COND_COLOR[r["condition"]], edgecolor="white", linewidth=1.0, zorder=3)
        p = fits["heldout"][fam]["task"]["linear0"]["params"]
        xs = np.linspace(0, 5.5, 200)
        ax.plot(xs, p["a"] * xs, color=INK2, linewidth=1.4, zorder=2)
        rho = fits["robomme_task_spearman"].get(fam, {}).get("rho")
        ax.set_title("%s   ρ=%.2f" % (title, rho) if rho is not None else title, loc="left", fontsize=11, color=INK)
        # label the largest residuals
        resid = sorted(pts, key=lambda r: -abs(r["gain_pp"] - p["a"] * r["info_bits"]))[:3]
        for i, r in enumerate(sorted(resid, key=lambda r: -r["gain_pp"])):
            ax.annotate("%s %s" % (r["task"], r["condition"]), xy=(r["info_bits"], r["gain_pp"]),
                        xytext=(6, 6 if i % 2 == 0 else -11), textcoords="offset points", fontsize=7.5, color=INK2)
        ax.set_xlabel("逐任务增量信息量（比特 / 决策步）", fontsize=10)
    axes[0].set_ylabel("逐任务收益（对 N，pp）", fontsize=10.5)
    handles = [Line2D([], [], marker="o", linestyle="", markerfacecolor=COND_COLOR[c], markeredgecolor="white",
                      markersize=8, label=c) for c in COND_COLOR]
    handles += [Line2D([], [], marker=m, linestyle="", markerfacecolor=MUTED, markeredgecolor="white", markersize=7.5,
                       label=c) for c, m in CAT_MARKER.items()]
    handles += [Line2D([], [], color=INK2, linewidth=1.4, label="过原点直线，逐任务点拟合")]
    axes[2].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8.5, frameon=False)
    fig.suptitle("RoboMME 逐任务：收益 vs 增量信息量（16 任务 × I+P / I+M / I+PM，最终 checkpoint）", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 0.005, "每点为一个任务在一个条件下、各 seed 平均的成功率差（π0.5 5 seed，GR00T 4–5，Hy 3–5；每 seed 每任务 50 局）。"
             "x = 0 的点是该字段在该任务上没有不可见信息（例如计数任务的 memory）。标注离直线最远的 3 个点。",
             fontsize=8.5, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 0.9, 0.94))
    fig.savefig(path)
    plt.close(fig)


def plot_loss(lrows, path):
    plt = setup_mpl()
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    style_ax(ax)
    for r in lrows:
        if r["subset"] != "d100":
            continue
        col = ENV_COLOR[r["env"]]
        heldout = r["loss_kind"] == "heldout"
        filled = r["condition"] not in FORM and not heldout
        ax.scatter(r["info_bits"], r["loss_reduction_pct"], s=34 if heldout else 56, marker="s" if heldout else "o",
                   facecolor=col if filled else "white", edgecolor="white" if filled else col, linewidth=1.3,
                   zorder=2 if heldout else 3)
        if not heldout and r["env"] != "robocasa" and r["condition"] in ("I+PM", "I+P", "I+M", "D0", "D25", "D50", "C",
                                                                         "C+PM", "L3", "L1", "L2"):
            ax.annotate(r["condition"], xy=(r["info_bits"], r["loss_reduction_pct"]), xytext=(5, 3),
                        textcoords="offset points", fontsize=8, color=INK2)
    handles = [Line2D([], [], marker="o", linestyle="", markerfacecolor=ENV_COLOR[e], markeredgecolor="white",
                      markersize=8, label="%s（训练 loss，最后 2k 步）" % ENV_LABEL[e]) for e in ("libero", "robomme", "robocasa")]
    handles += [Line2D([], [], marker="s", linestyle="", markerfacecolor="white", markeredgecolor=ENV_COLOR["libero"],
                       markersize=7.5, markeredgewidth=1.5, label="LIBERO（200 条验证示范的 held-out loss）"),
                Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=INK2, markersize=7.5,
                       markeredgewidth=1.5, label="空心圆：写法（KV、C、C+PM）")]
    ax.legend(handles=handles, loc="upper left", fontsize=8.5, frameon=False)
    ax.set_xlabel("增量信息量（比特 / 决策步）", fontsize=10.5)
    ax.set_ylabel("相对无信息对照的 loss 降低（%）", fontsize=10.5)
    ax.set_title("π0.5：flow-matching loss 读出 vs 增量信息量（100% 数据，最终 checkpoint）", loc="left", fontsize=12,
                 fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ============================================================================ main
def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    d = os.path.join(REPO, "docs", "research")
    inp = os.path.join(d, "info-metric", "inputs")
    ap.add_argument("--results", default=os.path.join(inp, "results-20261009.json"))
    ap.add_argument("--mme-stats", default=os.path.join(inp, "robomme-text-stats.json"))
    ap.add_argument("--rc-stats", default=os.path.join(inp, "robocasa-text-stats.json"))
    ap.add_argument("--libero-pi05", default=os.path.join(d, "report-full", "data", "snapshot-20261008", "libero-pi05.json"))
    ap.add_argument("--libero-xmodel", default=os.path.join(d, "report-full", "data", "snapshot-20261008", "libero-xmodel.json"))
    ap.add_argument("--libero-oft", default=os.path.join(inp, "libero-oft-20261011.json"))
    ap.add_argument("--pertask", default=os.path.join(d, "report-full", "data", "libero-pertask.json"))
    ap.add_argument("--curves", default=os.path.join(d, "report-full", "data", "curves.json"))
    ap.add_argument("--t2", default=os.path.join(d, "report3", "t2_per_run.csv"))
    ap.add_argument("--out", default=os.path.join(d, "info-metric"))
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()

    mme = robomme_info(json.load(open(a.mme_stats)))
    rc = robocasa_info(json.load(open(a.rc_stats)))
    R = MR.Results(json.load(open(a.results)))
    rows = outcome_rows(R, mme, rc)

    L = {}
    L.update(MR.libero_cells(MR.load_libero(a.libero_xmodel)))
    L = {k: v for k, v in L.items() if k[0] != "openvla-oft"}  # OFT: only the 30k aggregation below
    L.update(MR.libero_cells(MR.load_libero(a.libero_oft)))
    L.update(MR.libero_cells(MR.load_libero(a.libero_pi05, family_from_dir="pi05")))
    instr_of = {(r["suite"], str(r["task"])): r["instruction"] for r in json.load(open(a.pertask))["rows"]}
    rows += libero_rows(L, instr_of)

    guess = guess_link(rows, mme)
    fits_bits = run_fits(rows, "info_bits")
    fits_facts = run_fits(rows, "info_facts")
    lrows = loss_rows(json.load(open(a.curves)), a.t2, mme, rc)
    lfit = {}
    for kind in ("train", "heldout"):
        for env in ("all", "robomme", "robocasa", "libero"):
            pts = [r for r in lrows if r["loss_kind"] == kind and r["subset"] == "d100" and r["condition"] not in FORM
                   and (env == "all" or r["env"] == env)]
            if len(pts) > 2:
                lfit["%s_%s" % (kind, env)] = {"n": len(pts), "spearman": spearman(
                    [r["info_bits"] for r in pts], [r["loss_reduction_pct"] for r in pts])}
    # loss reduction vs closed-loop gain, same conditions (pi0.5, d100)
    pair = []
    for lr in lrows:
        if lr["subset"] != "d100" or lr["loss_kind"] != "train":
            continue
        g = [r for r in rows if r["family"] == "pi05" and r["env"] == lr["env"] and r["subset"] == "d100"
             and r["task"] == "ALL" and r["cond_key"] == lr["condition"] and r["role"] not in ("joint", "intervention")
             and (r["env"] != "libero" or r["base_condition"] == lr["base"])]
        if g:
            pair.append((lr["env"], lr["condition"], lr["loss_reduction_pct"], g[0]["gain_pp"]))
    lfit["loss_vs_gain_spearman"] = spearman([p[2] for p in pair], [p[3] for p in pair]) if len(pair) > 3 else None
    lfit["loss_vs_gain_points"] = pair

    # shape within one model and environment: share of the full condition's information vs share of its gain
    shape = []
    for r in rows:
        if r["task"] != "ALL" or r["subset"] != "d100" or excluded(r) or r["env"] == "robocasa":
            continue  # RoboCasa: the full condition has no gain to share
        full_key = "L3" if r["env"] == "libero" else "I+PM"
        if r["env"] == "libero" and r["role"] != "instruction":
            continue
        full = [f for f in rows if f["family"] == r["family"] and f["env"] == r["env"] and f["subset"] == "d100"
                and f["task"] == "ALL" and f["condition"] == full_key and f["role"] in ("field", "instruction")]
        if not full or not full[0]["info_bits"] or not full[0]["gain_pp"]:
            continue
        f = full[0]
        shape.append(dict(family=r["family"], env=r["env"], condition=r["condition"], role=r["role"],
                          info_share=r["info_bits"] / f["info_bits"], gain_share=r["gain_pp"] / f["gain_pp"],
                          facts_share=(r["info_facts"] / f["info_facts"]) if f["info_facts"] else None))

    os.makedirs(a.out, exist_ok=True)
    cols = ["family", "env", "subset", "condition", "base_condition", "task", "category", "info_bits", "info_bits_P",
            "info_bits_M", "info_bits_alt", "info_facts", "info_bits_ep", "guess_ratio", "gain_pp", "gain_lo", "gain_hi",
            "base_rate", "cond_rate", "gain_rel", "pred_gain_guess", "pred_gain_guess_eta", "n_seeds", "seeds", "step",
            "exec_steps", "role", "flags"]

    def fmt(v):
        return ("%.4f" % v) if isinstance(v, float) else ("" if v is None else v)

    with open(os.path.join(a.out, "info-metric-v0.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([fmt(r.get(c)) for c in cols])
    task_defs = {"robomme": {t: {"category": mme[t]["category"], "episodes": mme[t]["episodes"],
                                 "single": {k: mme[t]["single"][k] for k in ("bits", "bits_P", "bits_M", "facts",
                                                                             "cov_P", "cov_M", "guess", "bits_ep")},
                                 "hist6_bits": mme[t]["hist6"]["bits"]} for t in MME_TASKS},
                 "robocasa": rc,
                 "libero": {ins: {lev: libero_info(ins, lev) for lev in ("L1", "L2", "L3")} for ins in ladder_text.TASKS}}
    meta = {"version": "info-metric-v0", "date": "2026-10-11",
            "inputs": {k: {"path": os.path.relpath(v, REPO), "sha256": sha(v)} for k, v in
                       (("results", a.results), ("robomme_text_stats", a.mme_stats), ("robocasa_text_stats", a.rc_stats),
                        ("libero_pi05", a.libero_pi05), ("libero_xmodel", a.libero_xmodel),
                        ("libero_oft", a.libero_oft), ("curves", a.curves), ("t2", a.t2))},
            "exclude_flags": sorted(EXCLUDE_FLAGS)}
    json.dump({"meta": meta, "task_info": task_defs, "rows": rows, "fits_bits": fits_bits, "fits_facts": fits_facts,
               "loss_rows": lrows, "loss_summary": lfit, "shape": shape, "guess_link": guess},
              open(os.path.join(a.out, "info-metric-v0.json"), "w"), ensure_ascii=False, indent=1, default=float)
    if not a.no_plots:
        plot_all(rows, fits_bits, os.path.join(a.out, "info-metric-all.png"))
        plot_tasks(rows, fits_bits, os.path.join(a.out, "info-metric-robomme-tasks.png"))
        plot_loss(lrows, os.path.join(a.out, "info-metric-loss.png"))
        plot_guess(rows, guess, os.path.join(a.out, "info-metric-guess.png"))
    print("rows", len(rows), "loss rows", len(lrows))


if __name__ == "__main__":
    main()
