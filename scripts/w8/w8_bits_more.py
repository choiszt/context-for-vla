"""Per-episode information bits (info metric v1) of the w8 RoboMME plan / motion / step conditions (Context-for-VLA,
2026-10-17; project notes). Imported by w8_bits.release_bits.

Same unit and guessing model as w8_bits (v1): an episode needs its progress bits BP and its memory items b_i; a condition
leaves a residual and contributes f_e = 2^-(BP * rho_c) * prod_i 2^-residual_i; U = -log2 E_e[f_e]; L = U(I) - U(c).

Progress share rho_c (per task): the min-entropy of the decision-relevant progress counter V* (mme_text_stats.
canonical_progress) given (instruction, skeleton_c) over every d100 training frame, divided by the min-entropy given the
instruction alone -- the v1 method for C and the doses. skeleton_c = the condition's discrete content: the 'next:' line
(I+Plan), the motion line (I+Mot), the subgoal line (G-ord), the target's name for the displacement texts (I+Disp-p0
names it; P1 / P2 / statement point at it, so the policy can tell which object is meant) plus the P1 direction words.
Memory items (per decision, from the frame records):
  referent choices -- container tasks (which container), VideoRepick (which cube), VideoPlaceButton / Order (which
  target), PickHighlight (which cubes), InsertPeg (which peg): at the first frame of each acting step, n = visible objects
  of the referent's kind, m = those consistent with everything the text says about the target (P0 name; P1 direction
  words; P2 / statement rounded centimetres; G-ord the C text's description and ordinal; I+Plan / I+Mot nothing about the
  current referent: m = n); residual = b_i * log2(m) / log2(n). The step's text decides the referent only when its object
  is visible (C4 lines are omitted otherwise: m = n).
  non-referent items -- InsertPeg end / side (1 bit each, named only by the C text: G-ord), MoveCube manner (log2 3: the
  C text names it; I+Mot's vocabulary separates pick from push / hook: residual 1 bit for push / hook, 0 for pick),
  PatternLock / RouteStick moves (the C text names the current move: G-ord resolves them; the plan lists only later
  moves, so the current decision is not resolved by I+Plan).
"""
from __future__ import annotations

import collections
import gzip
import json
import math
import re
from pathlib import Path

import w8_bits as B
import w8_motion as wm
import w8_text as wt

L2 = math.log2
DECISION = {"ButtonUnmask": "pick up the container that hides", "VideoUnmask": "pick up the container that hides",
            "VideoUnmaskSwap": "pick up the container that hides", "ButtonUnmaskSwap": "pick up the container that hides",
            "VideoRepick": "pick up the correct cube", "VideoPlaceButton": "place the cube onto the correct target",
            "VideoPlaceOrder": "place the cube onto the correct target", "PickHighlight": "highlighted cube",
            "InsertPeg": "pick up the peg by grasping"}
COLOURS = wt.__dict__.get("COLOURS_TEXT", ("red", "green", "blue", "yellow", "purple", "orange", "white", "black"))


def skeleton(cond, scene, frame, text):
    lines = wt.split_lines(cond, text)[1]
    if cond in ("I+Plan", "I+Mot", "G-ord"):
        return next(iter(lines.values()), "")
    if cond in wt.COMBOS:   # every line's discrete content; the displacement as its target, memory without coordinates
        parts = []
        for key in wt.FIELDS[cond]:
            val = lines.get(key, "")
            if key == "displacement" and val:
                tk = wt.target_key(scene, frame)
                val = wt.desc(*wt.kinds(scene)[tk]) if tk is not None else ""
            elif key == "memory":
                val = re.sub(r"<[^>]*>", "<>", val)
            parts.append(val)
        return "|".join(parts)
    key = wt.target_key(scene, frame)
    name = wt.desc(*wt.kinds(scene)[key]) if key is not None else ""
    if cond == "I+Disp-p1":
        return name + "|" + lines.get("displacement", "")
    return name


def decisions(task, frames, scene=None):
    """[(frame index, referent key)] of the episode: for each acting step whose segment is a task object (distinct
    referents in order), the first frame of the step at which the referent is visible (else the step's first frame)."""
    key = DECISION.get(task)
    out, seen = [], set()
    if key is None:
        return out
    k = 0
    while k < len(frames):
        sub = (frames[k]["sub"] or "").strip()
        j = k
        while j < len(frames) and (frames[j]["sub"] or "").strip() == sub:
            j += 1
        low = sub.lower()
        acting = (low.startswith("pick up") and key in low) if task == "PickHighlight" else low.startswith(key)
        segs = [s_ for s_ in frames[k]["seg"] if s_ is not None]
        if acting and segs and segs[0] not in seen:
            ref = segs[0]
            pick = k
            if scene is not None:
                pick = next((i for i in range(k, j) if wt.visible(scene, frames[i], ref)), k)
            seen.add(ref)
            out.append((pick, ref))
        k = j
    return out


def _cm_phrase(scene, frame, key, form):
    d = wt.displacement_cm(scene, frame, key)
    if "top of" in (frame["sub"] or "").lower():
        d = d[:2] + [0.0]
    words = []
    for v, (pos, neg) in zip(d, wt.AXES):
        if abs(v) < wt.A_MIN_CM:
            continue
        words.append((pos if v > 0 else neg) if form == "P1" else "%d %s" % (abs(wt.whole_cm(v)), pos if v > 0 else neg))
    return tuple(words)


def consistent(cond, scene, frame, key):
    """(m, n): visible objects of the referent's kind, and those the condition's text cannot tell from the referent."""
    kc = wt.kinds(scene)
    kind, colour = kc[key]
    cands = [k for k in wt.visible_keys(scene, frame) if kc[k][0] == kind]
    n = len(cands)
    if key not in cands:          # the referent is not visible: no text of this frame can point at it
        return max(n, 2), max(n, 2)
    if n <= 1:
        return 1, 1
    if cond in ("I+Disp", "I+Disp-st", "I+Disp-p1", "I+Disp-p0"):
        if wt.target_key(scene, frame) != key:   # the line names no target / another object at this frame
            return n, n
        if cond == "I+Disp-p0":
            return sum(1 for k in cands if kc[k] == kc[key]), n
        form = "P1" if cond == "I+Disp-p1" else "P2"
        me = _cm_phrase(scene, frame, key, form)
        return sum(1 for k in cands if _cm_phrase(scene, frame, k, form) == me), n
    if cond == "C":   # the benchmark's C text at P0 (the combos' subgoal line): its description, no order
        text = (frame["sub"] or "").lower()
        said_colour = next((c for c in COLOURS if (c + " cube") in text or ("which is " + c) in text), None)
        pool = [k for k in cands if said_colour is None or kc[k][1] == said_colour]
        return max(1, len(pool)), n
    if cond == "G-ord":
        text = wt.ordinal_subgoal(scene, frame).lower()
        said_colour = next((c for c in COLOURS if (c + " cube") in text or ("which is " + c) in text), None)
        pool = [k for k in cands if said_colour is None or kc[k][1] == said_colour]
        if " from the left" in text and wt.on_front(frame, key):
            r = wt.rank_from_left(scene, frame, key)
            pool = [k for k in pool if wt.on_front(frame, k) and wt.rank_from_left(scene, frame, k) == r]
        return max(1, len(pool)), n
    return n, n   # I+Plan / I+Mot: nothing about the current referent


COMBO_COMPONENT = {1: "C", 2: "I+Plan", 3: "I+Mot", 4: "I+Disp"}   # the single-content condition of each combo line


def item_residuals(cond, task, v, scene, frames):
    """Residual memory bits of one episode under `cond`, per item (module docstring). The list has the same length for
    every condition of a task (one entry per referent choice; PatternLock / RouteStick / MoveCube one entry for the whole
    memory; InsertPeg [peg, end + side]), so a combination takes, item by item, the best of its lines. A combination
    with the memory line (C6/C7, the W1 memory at P2) resolves every remembered referent."""
    items = list(v["items"])
    if not items:
        return []
    if cond in wt.COMBOS:
        contents = wt.COMBOS[cond]
        n_items = len(item_residuals("I+Plan", task, v, scene, frames))
        if 67 in contents:
            return [0.0] * n_items
        comps = [item_residuals(COMBO_COMPONENT[c], task, v, scene, frames) for c in contents if c in COMBO_COMPONENT]
        if not comps:
            return item_residuals("I+Plan", task, v, scene, frames)
        return [min(col) for col in zip(*comps)]
    total = sum(items)
    named_by_c = cond in ("G-ord", "C")
    if task in ("PatternLock", "RouteStick"):
        return [0.0 if named_by_c else total]
    if task == "MoveCube":
        if named_by_c:
            return [0.0]
        if cond == "I+Mot":
            mot = {t for t, _ in wm.episode_texts(scene, frames)}
            pushes = any("push it" in t for t in mot)
            lifts = any(t.startswith("lift") or ", then lift" in t for t in mot)
            return [1.0 if pushes else (0.0 if lifts else total)]
        return [total]
    decs = decisions(task, frames, scene)
    if task == "InsertPeg":
        peg = L2(3)
        res = peg
        if decs:
            k, key = decs[0]
            m, n = consistent(cond, scene, frames[k], key)
            res = peg * (L2(m) / L2(n) if n > 1 else 0.0)
        return [res, 0.0 if named_by_c else 2.0]   # end + side: named by the C text only
    # referent choices: one item per decision, in order (container tasks: 1 or 2; PickHighlight: L items)
    out = []
    for i, b in enumerate(items):
        if i >= len(decs):
            out.append(b)
            continue
        k, key = decs[i]
        m, n = consistent(cond, scene, frames[k], key)
        out.append(b * (L2(m) / L2(n) if n > 1 else 0.0))
    return out


def episode_memory_residual(cond, task, v, scene, frames):
    """Residual memory bits of one episode under `cond` (module docstring)."""
    return sum(item_residuals(cond, task, v, scene, frames))


def release_bits(set_name, conds, episodes, replay_dir, tables, index):
    eps = B.v1_episodes()
    train = [e for e in episodes if e["role"] == "train" and "d100" in (e.get("subsets") or [])]
    joint = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    mem = collections.defaultdict(dict)
    by_task = collections.defaultdict(list)
    for e in train:
        v = eps.get(e["episode_id"])
        if v is None:
            continue
        task = e["task"]
        rec = json.loads(gzip.decompress((Path(replay_dir[e["episode_id"]] if isinstance(replay_dir, dict) else replay_dir) / task / ("ep%03d.w8.json.gz" % e["episode_index"])).read_bytes()))
        scene, frames = rec["scene"], rec["records"]
        for k, f in enumerate(frames):
            ctr = B.canonical_progress(task, f["progress"])
            joint[task]["I"][(e["instruction"], ctr)] += 1
            for c in conds:
                text = tables[c]["strings"][int(index[c][e["start"] + k])]
                joint[task][c][((e["instruction"], skeleton(c, scene, f, text)), ctr)] += 1
        for c in conds:
            mem[e["episode_id"]][c] = episode_memory_residual(c, task, v, scene, frames)
        by_task[task].append(e["episode_id"])
    rho = {}
    for task, J in joint.items():
        h0 = B.min_entropy(J["I"])
        rho[task] = {c: (B.min_entropy(J[c]) / h0 if h0 > 0 else 0.0) for c in conds}
    per_episode, per_task = {}, {}
    for task, ids in sorted(by_task.items()):
        fI, fc = [], {c: [] for c in conds}
        for eid in ids:
            v = eps[eid]
            bI = v["BP"] + sum(v["items"])
            fI.append(2 ** -bI)
            per_episode[eid] = {"total_bits_v1": round(bI, 4)}
            for c in conds:
                res = v["BP"] * rho[task][c] + mem[eid][c]
                fc[c].append(2 ** -res)
                per_episode[eid][c] = {"progress_residual_share": round(rho[task][c], 4),
                                       "memory_residual_bits": round(mem[eid][c], 4),
                                       "revealed_bits": round(bI - res, 4), "U_episode": round(res, 4)}
        uI = B.task_U(fI)
        per_task[task] = {c: {"U_I": round(uI, 4), "U": round(B.task_U(fc[c]), 4),
                              "L": round(uI - B.task_U(fc[c]), 4), "rho_progress": round(rho[task][c], 4)}
                          for c in conds}
    levels = {c: round(sum(per_task[t][c]["L"] for t in per_task) / len(per_task), 4) for c in conds}
    return {"per_episode": per_episode,
            "summary": {"metric": "info metric v1 (per-episode min-entropy, zero point = instruction only)",
                        "episodes_scored": len(per_episode), "levels": levels, "per_task": per_task,
                        "method": __doc__}}
