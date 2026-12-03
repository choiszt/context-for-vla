#!/usr/bin/env python3
"""Observability audit of the Context-for-VLA text generators.

Principle under test: a context text at frame t may contain only what the system has observed up to t (any policy camera,
the history, the opening demonstration video) plus the task instruction; it may remember observed events; it must never
contain simulator state that was never observed, and never future information.

Two checks per generator x condition x field x task (each produces pass / fail with concrete counterexamples):
  T  truncation: the labels of frames 0..t computed from the full episode == the labels computed from the episode cut
     at t (future frames, actions and simulator states removed). Record-level for the record-driven renderers (w8, w7,
     ladder, w8rc): the generator is called on records[:t+1] only. Simulator-level for the online trackers (RoboMME W1
     progress / memory / C, RoboCasa W1 / W2): a fresh env replays only the first t actions (subcommand robomme-sim /
     robocasa-sim).
  H  indistinguishable histories: change only state the system has not observed by t, the labels up to t must not change.
     H-rec  record-level perturbation of hidden entities (segmentation < VIS_MIN_PX in every policy camera): positions,
            grasp flags, articulation / highlight state -> every label of the episode recomputed and compared;
     H-pair simulator-level pairs with identical observations and different hidden parameters (robomme-sim);
     H-src  provenance: every grounded / remembered value is traced to the frame it was observed at (the grounding event
            of the benchmark's subgoal object, the last visible frame of a remembered position, the video); a value whose
            source is not an observation up to t (never visible, moved while hidden, grounding shown later) is a
            violation. Holding text from the simulator's grasp contact is checked against visibility + proprioception.

Subcommands (records are the generators' own replay outputs; nothing here writes into a release):
  robomme-records   w8 replay records (+ w7 replay records): W1 progress / memory, C, w7 G2 / SP-1, w8 conditions
  robomme-sim       (RoboMME runtime) truncated replays of W1 / C and indistinguishable pairs
  robocasa-records  w8rc replay records + release text rows: W1 progress / memory, W2 C (SubtaskTracker), w8rc I+St
  robocasa-sim      (RoboCasa runtime) truncated offline replays of W1 / W2 C
  libero-records    w8 LIBERO replay records (= corpus annotation + segmentation): ladder L4 / L5 / UPM / A1-A3, w8 ST /
                    STXY / MOT
  report            merge result JSONs into the markdown tables of the report
Every subcommand writes a JSON {meta, results: [row]} with row = {env, generator, condition, field, task, check, episodes,
frames, units, violations, status, examples[], note}. status: pass (0 violations), fail, info (a measurement, no verdict).
Python >= 3.8, standard library only (the simulator subcommands import their runtimes).
"""
from __future__ import annotations

import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import copy
import glob
import gzip
import hashlib
import json
import math
import os
import pathlib
import random
import re
import sys
import time

VERSION = "observability-audit-v1"
VIS_MIN_PX = 20
MAX_EXAMPLES = 6


# ================================================================================================== bookkeeping
def load_json(path):
    path = str(path)
    if path.endswith(".gz"):
        with gzip.open(path, "rb") as f:
            return json.loads(f.read())
    with open(path) as f:
        return json.load(f)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Agg:
    """Accumulates (env, generator, condition, field, task, check) cells."""

    def __init__(self):
        self.cells = collections.OrderedDict()

    def cell(self, env, generator, condition, field, task, check, note=None):
        key = (env, generator, condition, field, task, check)
        c = self.cells.get(key)
        if c is None:
            c = {"env": env, "generator": generator, "condition": condition, "field": field, "task": task,
                 "check": check, "episodes": set(), "frames": 0, "units": 0, "violations": 0, "viol_episodes": set(),
                 "examples": [], "note": note, "info": False}
            self.cells[key] = c
        elif note and not c["note"]:
            c["note"] = note
        return c

    def add(self, env, generator, condition, field, task, check, episode, frames=0, units=0, violations=0,
            example=None, note=None, info=False):
        c = self.cell(env, generator, condition, field, task, check, note)
        c["episodes"].add(episode)
        c["frames"] += int(frames)
        c["units"] += int(units)
        c["violations"] += int(violations)
        c["info"] = c["info"] or info
        if violations:
            c["viol_episodes"].add(episode)
            if example is not None and len(c["examples"]) < MAX_EXAMPLES:
                c["examples"].append(example)

    def rows(self):
        out = []
        for c in self.cells.values():
            r = dict(c)
            r["episodes"] = len(c["episodes"])
            r["viol_episodes"] = len(c["viol_episodes"])
            r["status"] = "info" if c["info"] else ("fail" if c["violations"] else "pass")
            out.append(r)
        return out


def write_result(path, meta, agg):
    out = {"meta": meta, "results": agg.rows()}
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=1, default=str) + "\n")
    os.replace(tmp, path)
    n_fail = sum(1 for r in out["results"] if r["status"] == "fail")
    print("wrote %s: %d cells, %d fail" % (path, len(out["results"]), n_fail), flush=True)


def module_shas(paths):
    out = {}
    for p in paths:
        try:
            out[os.path.basename(p)] = sha_file(p)
        except OSError:
            out[os.path.basename(p)] = None
    return out


def short(text, n=240):
    text = str(text)
    return text if len(text) <= n else text[:n] + "..."


def first_diff(a, b):
    a, b = str(a), str(b)
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    lo = max(0, i - 40)
    return {"at": i, "a": a[lo:i + 120], "b": b[lo:i + 120]}


# ================================================================================================== RoboMME (records)
MME_TASKS = ["BinFill", "StopCube", "PickXtimes", "SwingXtimes", "ButtonUnmask", "VideoUnmask", "VideoUnmaskSwap",
             "ButtonUnmaskSwap", "PickHighlight", "VideoRepick", "VideoPlaceButton", "VideoPlaceOrder", "MoveCube",
             "InsertPeg", "PatternLock", "RouteStick"]
VIDEO_TASKS = ("VideoUnmask", "VideoUnmaskSwap", "VideoRepick", "VideoPlaceButton", "VideoPlaceOrder", "MoveCube",
               "InsertPeg", "PatternLock", "RouteStick")
O_F, O_W, O_R, O_C, O_IN, O_X, O_Y, O_Z, O_G = range(9)
MOVE_CM = 0.5            # an object "moved" between two frames when its position changed by more than this
SPAN = re.compile(r"<(-?\d+), (-?\d+)>")
W8_CONDS = ("I-fact1k", "I+St", "I+St-xy", "I+Plan", "I+Disp", "I+Disp-p1", "I+Disp-p0", "I+Disp-st", "I+Mot", "G-ord")


def _full(match, n=None):
    if not isinstance(match, str) or "/" not in match:
        return False
    a, b = match.split("/")
    return a == b and (n is None or int(b) == int(n))


def mme_import(scripts):
    for sub in ("w8", "w7", ""):
        p = os.path.join(scripts, sub) if sub else scripts
        if p not in sys.path:
            sys.path.insert(0, p)
    import w8_text  # noqa: F401
    import w8_motion  # noqa: F401
    import w8_labels  # noqa: F401
    import w7_text  # noqa: F401
    return sys.modules["w8_text"], sys.modules["w8_motion"], sys.modules["w8_labels"], sys.modules["w7_text"]


def mme_episode_index(w8_dirs, tasks):
    """episode_id -> (path, source dir); the first directory that has a record whose progress / memory / subgoal match
    the release on every frame wins (records that differ from W1 are skipped and counted)."""
    index, skipped = {}, collections.Counter()
    for d in w8_dirs:
        for path in sorted(glob.glob(os.path.join(d, "*", "ep*.w8.json.gz"))):
            task = os.path.basename(os.path.dirname(path))
            if tasks and task not in tasks:
                continue
            eid = "%s-%s" % (task, os.path.basename(path).split(".")[0])
            if eid in index:
                continue
            index[eid] = (path, d)
    return index, skipped


def w7_frames(path, n):
    rec = load_json(path)
    if rec.get("error") not in (None, "None") or not all(_full(rec.get(k)) for k in ("progress_match", "memory_match",
                                                                                     "subgoal_match")):
        return None
    runs = rec["runs"] + [[n, None]]
    frames = [None] * n
    for (k0, r), (k1, _) in zip(runs, runs[1:]):
        for k in range(int(k0), min(int(k1), n)):
            frames[k] = r
    return frames if all(f is not None for f in frames) else None


class MMEEpisode:
    """One RoboMME episode's w8 records with derived per-frame quantities."""

    def __init__(self, rec, w8_text):
        self.rec = rec
        self.id = rec["episode_id"]
        self.task = rec["task"]
        self.scene = rec["scene"]
        self.records = rec["records"]
        self.instruction = rec["instruction"]
        self.n = len(self.records)
        self.wt = w8_text
        self.kinds = w8_text.kinds(self.scene)
        self.keys = [o["key"] for o in self.scene["objects"]]
        vis, pos, grasp = [], [], []
        for f in self.records:
            v, p, g = {}, {}, {}
            for key, o in f["objs"].items():
                v[key] = w8_text.visible(self.scene, f, key)
                p[key] = None if o[O_X] is None else (float(o[O_X]), float(o[O_Y]), float(o[O_Z]))
                g[key] = bool(o[O_G])
            vis.append(v)
            pos.append(p)
            grasp.append(g)
        self.vis, self.pos, self.grasp = vis, pos, grasp
        # objects moved while unobserved: hidden in frames k-1 and k, not grasped, moved > MOVE_CM
        self.hidden_moves = collections.defaultdict(list)
        for k in range(1, self.n):
            for key in self.keys:
                a, b = pos[k - 1].get(key), pos[k].get(key)
                if a is None or b is None:
                    continue
                if vis[k - 1].get(key) or vis[k].get(key) or grasp[k - 1].get(key) or grasp[k].get(key):
                    continue
                d = math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))
                if d > MOVE_CM:
                    self.hidden_moves[key].append((k, round(d, 2)))
        self.first_vis = {key: next((k for k in range(self.n) if vis[k].get(key)), None) for key in self.keys}

    def last_visible(self, key, t):
        for k in range(t, -1, -1):
            if self.vis[k].get(key):
                return k
        return None

    def moved_hidden_between(self, key, k0, k1):
        """Hidden moves of key at frames in (k0, k1]."""
        return [m for m in self.hidden_moves.get(key, []) if k0 < m[0] <= k1]

    def key_at_pixel(self, t, row, col, colour=None, kinds=None, tol=3):
        """Object whose front-image projection at frame t is (row, col) (the W1 / w7 FrontCamera convention); exact
        match first, else the nearest within `tol` px (Manhattan). A peg is projected at its actor pose by W1 and at the
        mean of its head / tail by w8 (a few px apart): callers pass a larger tol for pegs."""
        best, bd = None, None
        for key, o in self.records[t]["objs"].items():
            if o[O_R] is None:
                continue
            kind, col_ = self.kinds.get(key, (None, None))
            if kinds and kind not in kinds:
                continue
            if colour and col_ and colour != col_:
                continue
            d = abs(o[O_R] - row) + abs(o[O_C] - col)
            if bd is None or d < bd:
                best, bd = key, d
        return best if bd is not None and bd <= tol else None


# ---------------------------------------------------------------------------------------- RoboMME grounding table
def mme_grounding(ep):
    """{object key: (first frame its task grounding is observable, how)} for the objects a grounded subgoal / memory fact
    can name. Video tasks: the grounding is in the video (before frame 0), checked by robomme-sim --video."""
    g = {}
    task = ep.task
    if task == "PickHighlight":
        for key in ep.keys:
            first = None
            for k, f in enumerate(ep.records):
                s = f["st"].get(key)
                if isinstance(s, list) and s[0] and max(s[1], s[2]) >= VIS_MIN_PX:
                    first = k
                    break
            ever = any(isinstance(f["st"].get(key), list) and f["st"][key][0] for f in ep.records)
            if ever:
                g[key] = (first, "highlight disk visible")
    elif task in ("ButtonUnmask", "ButtonUnmaskSwap"):
        # colour -> container from the first W1 memory that states the mapping; observable when the cube of that colour
        # was seen uncovered AND the container was then seen on the cube's place (the drop)
        colour_bin = {}
        for k, f in enumerate(ep.records):
            if f["memory"] != "none":
                for item in f["memory"].split("; "):
                    m = re.match(r"the (\w+) cube was hidden under the container now at <(-?\d+), (-?\d+)>", item)
                    if m:
                        colour_bin[m.group(1)] = ep.key_at_pixel(k, int(m.group(2)), int(m.group(3)),
                                                                 kinds=("container",))
                break
        for colour, b in colour_bin.items():
            if b is None:
                continue
            cube = next((key for key in ep.keys if ep.kinds[key] == ("cube", colour)), None)
            first = None
            if cube is not None:
                seen_cube = None
                for k in range(ep.n):
                    if ep.vis[k].get(cube):
                        seen_cube = ep.pos[k][cube]
                    if seen_cube is not None and ep.vis[k].get(b) and ep.pos[k].get(b) is not None:
                        p = ep.pos[k][b]
                        if math.hypot(p[0] - seen_cube[0], p[1] - seen_cube[1]) < 3.0 and p[2] < 10.0:
                            first = k
                            break
            g[b] = (first, "%s cube seen, then this container seen on its place" % colour)
    elif task in VIDEO_TASKS:
        for key in ep.keys:
            g[key] = (0, "video (before frame 0; robomme-sim --video)")
    return g


def mme_identity_ok(ep, g, key, t):
    """(ok, reason) for a label at frame t that uses the task grounding of `key` (which container hides the cube, which
    cube was highlighted, which object the video used)."""
    if key not in g:
        return True, None
    first, how = g[key]
    if first is None:
        return False, "grounding never observed (%s)" % how
    if t < first:
        return False, "grounding observed only at frame %d (%s)" % (first, how)
    same = [k for k in ep.keys if ep.kinds[k] == ep.kinds[key] and k != key]
    if same:  # identical-looking objects: identity is lost when it and a look-alike moved unobserved around the same time
        for fk, d in ep.moved_hidden_between(key, first, t):
            for other in same:
                if any(abs(ok_ - fk) <= 5 for ok_, _ in ep.hidden_moves.get(other, [])):
                    return False, ("identity: moved unobserved at frame %d (%.1f cm) together with the look-alike %s "
                                   "after the grounding" % (fk, d, other))
    return True, None


def mme_position_ok(ep, key, t):
    """(ok, source frame | reason) for a position of `key` stated at frame t."""
    if ep.vis[t].get(key):
        return True, t
    lv = ep.last_visible(key, t)
    if lv is None:
        if ep.task in VIDEO_TASKS:
            return True, "video"
        return False, "never visible up to frame %d" % t
    mv = ep.moved_hidden_between(key, lv, t)
    if mv:
        return False, "last visible at frame %d, then moved unobserved at frame %d (%.1f cm)" % (lv, mv[0][0], mv[0][1])
    return True, lv


# ---------------------------------------------------------------------------------------- RoboMME record checks
def mme_labels(w8_labels, ep, records=None, pads=None):
    return w8_labels.episode_labels(ep.scene, records if records is not None else ep.records, ep.instruction, ep.task,
                                    conditions=W8_CONDS, pads=pads)


def mme_cuts(ep, rng, k=6):
    cuts = {0, ep.n - 1}
    subs = [i for i in range(1, ep.n) if ep.records[i]["sub"] != ep.records[i - 1]["sub"]]
    for i in subs[:3]:
        cuts.update({i - 1, i})
    while len(cuts) < k + 2 and ep.n > 2:
        cuts.add(rng.randrange(1, ep.n - 1))
    return sorted(c for c in cuts if 0 <= c < ep.n)


def mme_check_truncation(agg, ep, w8_labels, full, pads, rng):
    cuts = mme_cuts(ep, rng)
    for c in W8_CONDS:
        bad, ex, frames = 0, None, 0
        for t in cuts:
            lab = w8_labels.episode_labels(ep.scene, ep.records[:t + 1], ep.instruction, ep.task, conditions=(c,),
                                           pads=pads)
            for k in range(t + 1):
                frames += 1
                if lab[k]["texts"][c] != full[k]["texts"][c]:
                    bad += 1
                    if ex is None:
                        ex = {"episode": ep.id, "cut": t, "frame": k, "diff": first_diff(full[k]["texts"][c],
                                                                                          lab[k]["texts"][c])}
        agg.add("RoboMME", "w8", c, "all", ep.task, "T-rec", ep.id, frames=frames, units=len(cuts), violations=bad,
                example=ex)
    # w7 renderers (pure per-frame) and the stored W1 / C fields: per-frame renders of records[:t+1] equal the full ones
    return cuts


def _perturb(ep, mode, rng):
    """Copy of the records with every hidden object's state changed (mode 'pos' | 'grasp' | 'state')."""
    out = []
    for k, f in enumerate(ep.records):
        g = copy.deepcopy(f)
        for key, o in g["objs"].items():
            if ep.vis[k].get(key):
                continue
            if mode == "pos" and o[O_R] is not None:
                o[O_R], o[O_C] = rng.randrange(0, 256), rng.randrange(0, 256)
                o[O_IN] = rng.randrange(0, 2)
                o[O_X], o[O_Y], o[O_Z] = (round(rng.uniform(-40, 120), 2), round(rng.uniform(-60, 60), 2),
                                          round(rng.uniform(0, 40), 2))
            elif mode == "grasp" and o[O_G]:
                o[O_G] = 0          # the contact of an object no camera shows is not observed: remove it
        if mode == "state":
            for key, s in g["st"].items():
                if isinstance(s, list):           # highlight [on, disk_front_px, disk_wrist_px]
                    if max(s[1], s[2]) < VIS_MIN_PX:
                        s[0] = 0 if s[0] else 1
                elif not ep.vis[k].get(key) and s is not None:   # hidden button joint
                    g["st"][key] = round(rng.uniform(-0.015, 0.0), 5)
        out.append(g)
    return out


def mme_hidden_held_frames(ep):
    return [k for k in range(ep.n) if any(ep.grasp[k].get(key) and not ep.vis[k].get(key) for key in ep.keys)]


def mme_check_hidden(agg, ep, w8_labels, full, pads, rng, modes=("pos", "grasp", "state")):
    for mode in modes:
        lab = mme_labels(w8_labels, ep, _perturb(ep, mode, rng), pads)
        for c in W8_CONDS:
            bad, ex = 0, None
            for k in range(ep.n):
                if lab[k]["texts"][c] != full[k]["texts"][c]:
                    bad += 1
                    if ex is None:
                        hid = sorted(key for key in ep.keys if not ep.vis[k].get(key))
                        ex = {"episode": ep.id, "frame": k, "hidden": hid,
                              "diff": first_diff(full[k]["texts"][c], lab[k]["texts"][c])}
            agg.add("RoboMME", "w8", c, "all", ep.task, "H-rec:%s" % mode, ep.id, frames=ep.n, violations=bad,
                    example=ex)


def mme_check_holding(agg, ep, w8_motion):
    """Frames where the grasp contact holds an object that no policy camera shows, split by whether proprioception
    (finger width between closed-empty and open) shows that something is held."""
    hid, hid_no_proprio, ex = 0, 0, None
    for k, f in enumerate(ep.records):
        held = [key for key in ep.keys if ep.grasp[k].get(key)]
        if not held or any(ep.vis[k].get(key) for key in held):
            continue
        hid += 1
        w = w8_motion.width(f)
        if not (w8_motion.SHUT_W < w < w8_motion.OPEN_W):
            hid_no_proprio += 1
            if ex is None:
                ex = {"episode": ep.id, "frame": k, "held": held, "finger_width_m": w}
    if ep.scene.get("robot") != "stick":
        agg.add("RoboMME", "w8", "I+Mot", "holding (contact)", ep.task, "H-src:holding", ep.id, frames=ep.n,
                units=hid, violations=hid_no_proprio, example=ex,
                note="frames where the grasped object is hidden in both cameras (units); violation = and the fingers "
                     "do not show a grasp either")


def _g2_text(w7_text, wf):
    return w7_text.g2_subgoal(wf)


def mme_candidate_keys(ep, w7f):
    """w7 candidate index (the actor a W1 memory span names) -> w8 object key: nearest projection of a compatible kind at
    the first frame where every candidate has a pose (greedy, unique, <= 15 px)."""
    if w7f is None:
        return {}
    kinds = ("container", "cube", "target", "peg", "bin", "box")
    for k, wf in enumerate(w7f):
        cands = wf["cands"]
        if not cands or all(c[0] is None for c in cands):
            continue
        pairs = []
        for i, c in enumerate(cands):
            if c[0] is None:      # a candidate without a finite pose (InsertPeg ep034): absent, never referenced
                continue
            for key, o in ep.records[k]["objs"].items():
                if o[O_R] is None or ep.kinds.get(key, (None,))[0] not in kinds:
                    continue
                if c[4] and ep.kinds[key][1] and c[4] != ep.kinds[key][1]:
                    continue
                pairs.append((abs(o[O_R] - c[0]) + abs(o[O_C] - c[1]), i, key))
        out, used = {}, set()
        for d, i, key in sorted(pairs):
            if d <= 15 and i not in out and key not in used:
                out[i] = key
                used.add(key)
        return out
    return {}


def mme_check_sources(agg, ep, full, g, w7f, w7_text):
    """Provenance of grounded / remembered values: W1 memory, C, w7 G2, w8 I+Disp / G-ord / I+Mot / I+Plan."""
    task = ep.task
    viol = collections.Counter()
    units = collections.Counter()
    exs = {}

    def bad(name, k, why, text):
        viol[name] += 1
        if name not in exs:
            exs[name] = {"episode": ep.id, "frame": k, "why": why, "text": short(text, 300)}

    cand_key = mme_candidate_keys(ep, w7f)
    stop_moved_at = None       # StopCube: first frame the cube has moved more than 1 cm from where it started
    for k, f in enumerate(ep.records):
        sub = f["sub"]
        seg = [s for s in f["seg"] if s is not None]
        # ---- W1 memory: every '<row, col>' span -> object; grounding (identity) + position provenance
        mem = f["memory"]
        if mem != "none":
            refs = w7f[k]["refs"] if w7f is not None else None
            for i, m in enumerate(SPAN.finditer(mem)):
                units["memory"] += 1
                if refs is not None and i < len(refs) and cand_key.get(refs[i][0]) is not None:
                    key = cand_key[refs[i][0]]          # the actor W1 named (w7_spatial recorded it)
                else:
                    key = ep.key_at_pixel(k, int(m.group(1)), int(m.group(2)),
                                          **({"kinds": ("peg",), "tol": 12} if task == "InsertPeg" else {}))
                if key is None:
                    bad("memory", k, "span %s matches no object" % m.group(0), mem)
                    continue
                ok, why = mme_identity_ok(ep, g, key, k)
                if not ok:
                    bad("memory", k, "%s: %s" % (key, why), mem)
                    continue
                ok, src = mme_position_ok(ep, key, k)
                if not ok:
                    bad("memory", k, "%s: position %s" % (key, src), mem)
        # ---- C (benchmark subgoal): PickHighlight names the highlighted cube's colour
        if task == "PickHighlight" and "highlighted cube" in sub and seg:
            units["C"] += 1
            ok, why = mme_identity_ok(ep, g, seg[0], k)
            if not ok:
                bad("C", k, "%s: %s" % (seg[0], why), sub)
        # ---- w7 G2: a filled slot is the CURRENT projection of the segment object
        if w7f is not None:
            g2 = _g2_text(w7_text, w7f[k])
            if g2 != sub and seg:
                units["G2"] += 1
                ok, why = mme_identity_ok(ep, g, seg[0], k)
                if not ok:
                    bad("G2", k, "%s: %s" % (seg[0], why), g2)
                else:
                    ok, src = mme_position_ok(ep, seg[0], k)
                    if not ok:
                        bad("G2", k, "%s: position %s" % (seg[0], src), g2)
        # ---- w8 texts
        texts = full[k]["texts"]
        if texts["G-ord"].split("\nsubgoal: ", 1)[-1] != sub and seg:
            units["G-ord"] += 1
            ok, why = mme_identity_ok(ep, g, seg[0], k)
            if not ok:
                bad("G-ord", k, "%s: %s" % (seg[0], why), texts["G-ord"])
        for c in ("I+Disp", "I+Disp-p1", "I+Disp-p0", "I+Disp-st"):
            if "\ndisplacement: " in texts[c]:
                units[c] += 1
                key = ep.wt.target_key(ep.scene, f)
                if key is not None:
                    ok, why = mme_identity_ok(ep, g, key, k)
                    if not ok:
                        bad(c, k, "%s: %s" % (key, why), texts[c])
        # the motion target: w8_motion.Tracker.target = the subgoal's first segment object (a press: its button)
        units["I+Mot"] += 1
        if seg and sub.strip().lower() not in ("remain static", "static", "all tasks completed", "none"):
            key = seg[0]
            if key in g:
                ok, why = mme_identity_ok(ep, g, key, k)
                if not ok:
                    bad("I+Mot", k, "%s: %s" % (key, why), texts["I+Mot"])
        # ---- I+Plan: the remaining task-list entries
        plan = texts["I+Plan"]
        if "\nnext: " in plan:
            units["I+Plan"] += 1
            if task == "PickHighlight":
                pend = [key for key in g if g[key][0] is None or g[key][0] > k]
                body = plan.split("\nnext: ", 1)[1]
                # what a plan can say before the highlight: that highlighted cubes are to be picked (the instruction);
                # not their colours, their number or their order
                reveals = (re.search(r"which is \w+", body) or len(re.findall(r"highlighted cube", body)) > 1
                           or re.search(r"(first|second|third|fourth|fifth) highlighted", body))
                if pend and reveals:
                    bad("I+Plan", k, "names the highlighted cubes' colours / number before %s's highlight was seen "
                        "(frame %s)" % (pend[0], g[pend[0]][0]), plan)
            if task == "StopCube":
                if stop_moved_at is None:
                    cube = next((key for key in ep.keys if ep.kinds[key][0] == "cube"), None)
                    p0 = ep.pos[0].get(cube) if cube else None
                    stop_moved_at = next((j for j in range(ep.n) if p0 and ep.pos[j].get(cube) and math.sqrt(
                        sum((ep.pos[j][cube][i] - p0[i]) ** 2 for i in range(3))) > 1.0), ep.n)
                if k < stop_moved_at and plan.count("remain static") > 1:   # one entry is in every episode
                    bad("I+Plan", k, "the number of 'remain static' steps encodes the cube's speed (move_interval) "
                        "before the cube has moved", plan)
    gen = {"memory": "W1", "C": "W2 C", "G2": "w7"}
    field = {"memory": "memory"}
    for name in set(list(units) + list(viol)):
        agg.add("RoboMME", gen.get(name, "w8"), name if name not in gen else {"memory": "I+M/I+PM (+all memory "
                "variants)", "C": "C/C+PM", "G2": "G2"}[name], field.get(name, "grounded/remembered values"),
                task, "H-src", ep.id, frames=ep.n, units=units[name], violations=viol[name], example=exs.get(name))


def mme_check_progress_events(agg, ep):
    """Every change of the W1 progress text is an event the robot caused; its subject must be visible at the event
    (frame k-1 or k) in a policy camera."""
    n_ev, bad, ex = 0, 0, None
    for k in range(1, ep.n):
        a, b = ep.records[k - 1], ep.records[k]
        if a["progress"] == b["progress"]:
            continue
        n_ev += 1
        subj = [s for s in a["seg"] if s is not None]
        if ep.task == "BinFill" and not subj:
            subj = [key for key in ep.keys if ep.kinds[key][0] == "cube" and ep.pos[k - 1].get(key)
                    and ep.pos[k].get(key) and abs(ep.pos[k][key][0] - ep.pos[k - 1][key][0]) > 50]
        if ep.task == "StopCube":
            subj = [key for key in ep.keys if ep.kinds[key][0] == "cube"]
        if not subj:
            continue
        seen = any(ep.vis[j].get(s) for s in subj for j in (k - 1, k) if 0 <= j < ep.n)
        if not seen:
            bad += 1
            if ex is None:
                ex = {"episode": ep.id, "frame": k, "subject": subj, "progress": short(b["progress"])}
    agg.add("RoboMME", "W1", "I+P/I+PM (+all progress variants)", "progress", ep.task, "H-src:events", ep.id,
            frames=ep.n, units=n_ev, violations=bad, example=ex)


def mme_check_w7_truncation(agg, ep, w7f, w7_text, cuts):
    """w7 SP-1 / G2 and the stored W1 / C fields are pure per-frame functions of the frame record: rendering records[:t+1]
    reproduces the full renders (checked on the same cut points)."""
    if w7f is None:
        return
    for c in ("I+M-ord", "I+M-met", "I+M-g2", "G2"):
        full = [w7_text.w7_prompt(c, ep.instruction, wf) for wf in w7f]
        bad, frames = 0, 0
        for t in cuts:
            part = [w7_text.w7_prompt(c, ep.instruction, wf) for wf in w7f[:t + 1]]
            frames += len(part)
            bad += sum(1 for a, b in zip(part, full) if a != b)
        agg.add("RoboMME", "w7", c, "all", ep.task, "T-rec", ep.id, frames=frames, units=len(cuts), violations=bad)


def mme_check_w7_ordinal(agg, ep, w7f):
    """SP-1 ordinal ranks among ALL candidates of the kind (w7_spatial cands): a rank that counts a hidden candidate tells
    something about an object the system does not see."""
    if w7f is None:
        return
    units = bad = 0
    ex = None
    for k, wf in enumerate(w7f):
        if not wf["refs"]:
            continue
        hidden = []
        for cand in wf["cands"]:
            if cand[0] is None:
                continue
            key = ep.key_at_pixel(k, cand[0], cand[1], colour=cand[4] or None)
            if key is not None and not ep.vis[k].get(key) and not mme_position_ok(ep, key, k)[0]:
                hidden.append(key)   # hidden now AND its position is not remembered from an observation
        units += 1
        if hidden:
            bad += 1
            if ex is None:
                ex = {"episode": ep.id, "frame": k, "hidden_candidates": hidden, "memory": short(wf["memory"])}
    agg.add("RoboMME", "w7", "I+M-ord", "memory (ordinal)", ep.task, "H-src:ordinal", ep.id, frames=len(w7f),
            units=units, violations=bad, example=ex,
            note="ordinal ranks count every candidate of the kind; violation = a candidate that is hidden and whose "
                 "position is not remembered from an observation is counted")


def mme_video_refs(ep, w7f, cand_key):
    """{object key: first frame a label uses its identity}: W1 memory spans (w7 refs) and the grounded subgoal's segment
    objects (the G2 / G-ord slot, the I+Disp and I+Mot targets)."""
    refs = {}
    for k, f in enumerate(ep.records):
        if f["memory"] != "none" and w7f is not None:
            for idx, _r, _c in w7f[k]["refs"]:
                key = cand_key.get(idx)
                if key:
                    refs.setdefault(key, k)
        if f["sub"].strip().lower() not in ("remain static", "static", "all tasks completed", "none"):
            for sg in f["seg"]:
                if sg:
                    refs.setdefault(sg, k)
    return refs


def mme_check_video(agg, ep, w7f, vstats):
    """Video tasks: an object whose identity a label uses must have been shown -- visible (segmentation) in a frame the
    benchmark returns from reset (the NO RECORD segments are not returned) or in the episode before the first use -- and a
    look-alike must not have changed place unseen (moved while hidden in both cameras, or moved during an unreturned
    segment). Unmask tasks: the cube a 'hidden under' fact names must have been shown uncovered."""
    objs = vstats["objects"]
    cand_key = mme_candidate_keys(ep, w7f)
    refs = mme_video_refs(ep, w7f, cand_key)
    units = bad = 0
    ex = None

    shown_n = int(vstats.get("shown_frames") or 0)

    def moved_unseen(key):
        """Moved without being seen AFTER it was first shown (moves before the first sighting -- e.g. the containers
        lifted away before they are dropped onto the cubes -- do not touch an identity that is established later)."""
        s = objs.get(key) or {}
        first = s.get("first_visible")
        if first is None:
            return bool(s.get("n_hidden_moves")) or bool(s.get("moves_in_unshown_frames"))
        if "n_hidden_moves_after_first_visible" in s:
            after = s["n_hidden_moves_after_first_visible"]
        else:   # older stats: no hidden frame after the first sighting means no hidden move after it either
            after = 0 if s.get("shown_frames_visible", 0) >= shown_n - first else s.get("n_hidden_moves", 0)
        gap = [m for m in s.get("moves_in_unshown_frames", []) if m[0] > first]
        return bool(after) or bool(gap)

    for key, k in sorted(refs.items(), key=lambda kv: kv[1]):
        units += 1
        s = objs.get(key)
        why = None
        shown = s is not None and s.get("shown_frames_visible", 0) > 0
        before = ep.first_vis.get(key) is not None and ep.first_vis[key] <= k
        # look-alikes that the system has seen (in the video or the episode up to k): only they can be confused with it
        same = [o for o in ep.keys if ep.kinds[o] == ep.kinds[key] and o != key
                and ((objs.get(o) or {}).get("shown_frames_visible", 0) > 0
                     or (ep.first_vis.get(o) is not None and ep.first_vis[o] <= k))]
        if not shown and (same or not before):
            # a look-alike's identity (which container, which cube, which target, which peg) can only come from the video
            why = "%s used at frame %d but never shown in a returned video frame%s" % (
                key, k, " (it has look-alikes: %s)" % same[:3] if same else " nor before")
        else:
            if same and moved_unseen(key) and any(moved_unseen(o) for o in same):
                why = ("%s and a look-alike moved unseen in the video (hidden moves %s, unreturned-segment moves %s)"
                       % (key, (objs.get(key) or {}).get("hidden_moves", [])[:3],
                          (objs.get(key) or {}).get("moves_in_unshown_frames", [])[:3]))
        if why:
            bad += 1
            ex = ex or {"episode": ep.id, "frame": k, "why": why}
    if ep.task in ("VideoUnmask", "VideoUnmaskSwap"):
        first_mem = next((k for k in range(ep.n) if ep.records[k]["memory"] != "none"), None)
        if first_mem is not None:
            for colour in re.findall(r"the (\w+) cube was hidden", ep.records[first_mem]["memory"]):
                cube = next((o for o in ep.keys if ep.kinds[o] == ("cube", colour)), None)
                units += 1
                s = objs.get(cube) if cube else None
                if not s or s.get("shown_frames_visible", 0) == 0:
                    bad += 1
                    ex = ex or {"episode": ep.id, "frame": first_mem,
                                "why": "the %s cube is named under a container but was never shown uncovered" % colour}
    agg.add("RoboMME", "W1 memory / C grounding (G2, G-ord, I+Disp, I+Mot, I+Plan)", "video tasks", "video grounding",
            ep.task, "H-src:video", ep.id, frames=ep.n, units=units, violations=bad, example=ex,
            note="units = objects whose identity a label uses (+ the cubes of unmask facts)")


def cmd_robomme_records(a):
    w8_text, w8_motion, w8_labels, w7_text = mme_import(a.scripts)
    pads = load_json(a.pads)["blocks"] if a.pads else None
    tasks = set(a.tasks.split(",")) if a.tasks else set(MME_TASKS)
    index, _ = mme_episode_index(a.w8, tasks)
    rng = random.Random(a.seed)
    by_task = collections.defaultdict(list)
    for eid in sorted(index):
        by_task[eid.rsplit("-ep", 1)[0]].append(eid)
    agg = Agg()
    skipped = collections.Counter()
    t0 = time.time()
    n_done = 0
    for task in MME_TASKS:
        if task not in tasks:
            continue
        ids = by_task.get(task, [])
        rng.shuffle(ids)
        deep = set(ids[:a.deep_per_task])
        for eid in ids[:a.per_task] if a.per_task else ids:
            path, src = index[eid]
            rec = load_json(path)
            n = rec.get("frames")
            if rec.get("error") or not all(_full(rec.get(k), n) for k in ("progress_match", "memory_match",
                                                                          "subgoal_match")):
                skipped["w8 record differs from W1 or failed"] += 1
                continue
            ep = MMEEpisode(rec, w8_text)
            w7p = os.path.join(a.w7, task, os.path.basename(path).replace(".w8.json.gz", ".w7.json.gz")) if a.w7 else None
            w7f = w7_frames(w7p, ep.n) if w7p and os.path.exists(w7p) else None
            if w7f is not None and any(w7f[k]["memory"] != ep.records[k]["memory"] or w7f[k]["subgoal"] != ep.records[k]["sub"]
                                       for k in range(ep.n)):
                skipped["w7 record differs from w8 record"] += 1
                w7f = None
            full = mme_labels(w8_labels, ep, None, pads)
            g = mme_grounding(ep)
            if eid in deep:
                cuts = mme_check_truncation(agg, ep, w8_labels, full, pads, rng)
                mme_check_w7_truncation(agg, ep, w7f, w7_text, cuts)
                mme_check_hidden(agg, ep, w8_labels, full, pads, rng)
            elif mme_hidden_held_frames(ep):
                mme_check_hidden(agg, ep, w8_labels, full, pads, rng, modes=("grasp",))
            mme_check_sources(agg, ep, full, g, w7f, w7_text)
            mme_check_progress_events(agg, ep)
            mme_check_holding(agg, ep, w8_motion)
            mme_check_w7_ordinal(agg, ep, w7f)
            n_done += 1
            if n_done % 50 == 0:
                print("robomme-records: %d episodes, %.0f s" % (n_done, time.time() - t0), flush=True)
    video = {}
    for vpath in a.video_stats or []:
        video.update(load_json(vpath))
    n_video = 0
    for eid, vst in sorted(video.items()):
        task = vst["task"]
        ep_name = eid.rsplit("-", 1)[1]
        path = next((os.path.join(d, task, "%s.w8.json.gz" % ep_name) for d in a.w8
                     if os.path.exists(os.path.join(d, task, "%s.w8.json.gz" % ep_name))), None)
        if path is None:
            skipped["video episode without a w8 record"] += 1
            continue
        rec = load_json(path)
        ep = MMEEpisode(rec, w8_text)
        w7p = os.path.join(a.w7, task, "%s.w7.json.gz" % ep_name) if a.w7 else None
        w7f = w7_frames(w7p, ep.n) if w7p and os.path.exists(w7p) else None
        mme_check_video(agg, ep, w7f, vst)
        n_video += 1
    meta = {"version": VERSION, "subcommand": "robomme-records", "w8_dirs": a.w8, "w7_dir": a.w7, "episodes": n_done,
            "video_episodes": n_video, "video_stats": a.video_stats,
            "skipped": dict(skipped), "per_task": a.per_task, "deep_per_task": a.deep_per_task, "seed": a.seed,
            "modules": module_shas([os.path.join(a.scripts, p) for p in ("w8/w8_text.py", "w8/w8_motion.py",
                                                                          "w8/w8_labels.py", "w8/w8_state.py",
                                                                          "w7/w7_text.py")]),
            "elapsed_s": round(time.time() - t0, 1)}
    write_result(a.out, meta, agg)


# ================================================================================================== RoboMME (simulator)
# Run on the machine type W1 was replayed on (it reproduces the release frame by frame), RoboMME runtime python, CPU
# Vulkan; one env at a time.
_SIM = {}


def sim_mme_init(a, obs_mode):
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = str(a.threads)
    import torch
    torch.set_num_threads(a.threads)
    import gymnasium as gym
    if "orig_make" not in _SIM:
        _SIM["orig_make"] = gym.make

    def _make(*args, **kw):
        kw.setdefault("render_backend", a.render_backend)
        kw["obs_mode"] = _SIM["obs_mode"]
        return _SIM["orig_make"](*args, **kw)

    gym.make = _make
    _SIM["obs_mode"] = obs_mode
    for p in (os.path.join(a.scripts, "w8"), os.path.join(a.scripts, "w1")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import robomme_context
    import w8_state
    import w8_text
    w8_state.install_hooks()
    _SIM.update(rc=robomme_context, st=w8_state, wt=w8_text)


def sim_mme_env(task, ep):
    from robomme.env_record_wrapper import BenchmarkEnvBuilder
    return BenchmarkEnvBuilder(env_id=task, dataset="train", action_space="joint_angle",
                               max_steps=100000).make_env_for_episode(ep)


def _np_img(x):
    import numpy as np
    if isinstance(x, (list, tuple)):
        x = x[-1]
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(x))


def sim_mme_release(a):
    """episode_id -> {task, episode, h5, start, frames} of the W1 release, and the W2 C table."""
    import numpy as np
    rel = pathlib.Path(a.release)
    eps = {e["episode_id"]: e for e in json.loads((rel / "episodes.json").read_text())}
    w2 = pathlib.Path(a.w2_release)
    c_strings = json.loads((w2 / "prompts-C.json").read_text())
    c_index = np.load(w2 / "prompts-C.npy", mmap_mode="r")
    return eps, c_strings, c_index


def sim_mme_run(task, ep_index, actions, upto, with_records=False, patch=None, perturb=None, video_hook=None):
    """Fresh env, reset, then actions[1..upto]; returns per frame (progress, memory, C text[, w8 frame record, images])."""
    rc, st = _SIM["rc"], _SIM["st"]
    if patch is not None:       # active from env construction (_load_scene) through reset (_initialize_episode)
        patch.start()
    try:
        env = sim_mme_env(task, ep_index)
        u = env.unwrapped
        if video_hook is not None:
            video_hook(u, "begin")
        obs, info = env.reset()
    finally:
        if patch is not None:
            patch.stop()
    if video_hook is not None:
        video_hook(u, "end")
    if with_records and getattr(u, "_w8_seg", None) is None:
        st.render_now(u)
    ctx = rc.EpisodeContext(task, env)
    ctx.update()
    scene = st.scene_info(ctx) if with_records else None
    out = []

    def rec(o, inf):
        p, m = ctx.fields()
        row = {"progress": p, "memory": m, "sub": rc.current_subgoal(inf)}
        if with_records:
            row["record"] = st.frame_record(ctx, inf)
            if isinstance(o, dict) and "front_rgb_list" in o:
                f, w = _np_img(o["front_rgb_list"]), _np_img(o["wrist_rgb_list"])
                row["img_sha"] = hashlib.sha256(f.tobytes() + w.tobytes()).hexdigest()
        out.append(row)

    rec(obs, info)
    for k in range(1, upto + 1):
        if perturb is not None:
            perturb(u, k)
        obs, _, _, _, info = env.step(actions[k])
        if obs is None or (info or {}).get("status") == "error":
            break
        ctx.update()
        rec(obs, info)
    env.close()
    return out, scene


class _Patch:
    """Replace the return value of one torch random call (the RNG still advances exactly as in the original run)."""

    def __init__(self, fname, match, replace):
        self.fname, self.match, self.replace = fname, match, replace

    def start(self):
        import torch
        self.orig = getattr(torch, self.fname)
        orig = self.orig

        self.fired = 0

        def wrapped(*args, **kw):
            res = orig(*args, **kw)
            caller = sys._getframe(1)
            if self.match(args, kw, caller):
                self.fired += 1
                return self.replace(res, args, kw, caller)
            return res

        setattr(torch, self.fname, wrapped)

    def stop(self):
        import torch
        setattr(torch, self.fname, self.orig)


def sim_w8_texts(scene, record, instruction, conds=("I+St", "I+St-xy", "I+Plan", "I+Disp", "G-ord")):
    wt = _SIM["wt"]
    return {c: wt.w8_prompt(c, instruction, scene, record) for c in conds}


def cmd_robomme_sim(a):
    agg = Agg()
    rng = random.Random(a.seed)
    eps, c_strings, c_index = sim_mme_release(a)
    import h5py
    import numpy as np

    def load(eid):
        e = eps[eid]
        with h5py.File(pathlib.Path(a.release) / e["h5"], "r") as f:
            actions = np.asarray(f["actions"][()], dtype=np.float32)
            prog = [x.decode() if isinstance(x, bytes) else x for x in f["context_progress"][()]]
            mem = [x.decode() if isinstance(x, bytes) else x for x in f["context_memory"][()]]
        c = [c_strings[int(c_index[e["start"] + k])].split("\nsubgoal: ", 1)[1] for k in range(e["frames"])]
        return e, actions, prog, mem, c

    by_task = collections.defaultdict(list)
    for eid, e in eps.items():
        by_task[e["task"]].append(eid)
    checks = set(a.checks.split(","))
    t0 = time.time()
    # ---------------------------------------------------------------- T-sim: truncated replays of W1 / C
    if "truncation" in checks:
        sim_mme_init(a, "state")
        for task in (a.tasks.split(",") if a.tasks else MME_TASKS):
            ids = sorted(by_task[task])
            rng.shuffle(ids)
            for eid in ids[:a.per_task]:
                e, actions, prog, mem, c = load(eid)
                n = e["frames"]
                cuts = sorted({rng.randrange(1, n - 1) for _ in range(a.cuts)}) if n > 3 else [n - 1]
                first_mem = next((k for k in range(n) if mem[k] != "none"), None)
                if first_mem and first_mem not in cuts:
                    cuts = sorted(cuts + [first_mem])
                for t in cuts:
                    out, _ = sim_mme_run(task, e["episode_index"], actions, t)
                    bad = {"progress": 0, "memory": 0, "C": 0}
                    ex = None
                    for k, row in enumerate(out):
                        for field, want in (("progress", prog[k]), ("memory", mem[k]), ("C", c[k])):
                            got = row["sub"] if field == "C" else row[field]
                            if got != want:
                                bad[field] += 1
                                if ex is None:
                                    ex = {"episode": eid, "cut": t, "frame": k, "field": field, "full": short(want),
                                          "truncated": short(got)}
                    if len(out) != t + 1:
                        bad["progress"] += 1
                        ex = ex or {"episode": eid, "cut": t, "why": "replay ended after %d frames" % len(out)}
                    for field, gen, cond in (("progress", "W1", "I+P/I+PM (+all progress variants)"),
                                             ("memory", "W1", "I+M/I+PM (+all memory variants)"),
                                             ("C", "W2 C", "C/C+PM (+G2, G-ord grounding)")):
                        agg.add("RoboMME", gen, cond, field, task, "T-sim", eid, frames=len(out), units=1,
                                violations=bad[field], example=ex if bad[field] else None)
                print("T-sim %s done (%.0f s)" % (task, time.time() - t0), flush=True)
    # ---------------------------------------------------------------- H-pair: identical observations, other hidden state
    if "pairs" in checks:
        sim_mme_init(a, "rgb+segmentation")
        conds = ("I+St", "I+St-xy", "I+Plan", "I+Disp", "G-ord")

        def compare_pair(name, task, eid, frames, base, alt, scene_b, scene_a, instruction):
            for k in range(min(frames, len(base), len(alt))):
                same_obs = base[k].get("img_sha") == alt[k].get("img_sha")
                tb = sim_w8_texts(scene_b, base[k]["record"], instruction, conds)
                ta = sim_w8_texts(scene_a, alt[k]["record"], instruction, conds)
                tb.update({"W1 progress": base[k]["progress"], "W1 memory": base[k]["memory"], "C": base[k]["sub"]})
                ta.update({"W1 progress": alt[k]["progress"], "W1 memory": alt[k]["memory"], "C": alt[k]["sub"]})
                for cnd in tb:
                    diff = tb[cnd] != ta[cnd]
                    agg.add("RoboMME", "pair:" + name, cnd, "frame %d" % k, task, "H-pair", eid, frames=1, units=1,
                            violations=int(same_obs and diff), info=not same_obs,
                            example={"episode": eid, "frame": k, "observation_identical": same_obs,
                                     "base": short(tb[cnd]), "alternative": short(ta[cnd])} if (same_obs and diff) else None,
                            note="violation = identical images (front + wrist, bytes) but different text")

        which = set((a.pair_tasks or "StopCube,PickHighlight,ButtonUnmask").split(","))
        # StopCube: the move interval (cube speed) drawn at reset is not visible before the cube moves
        for eid in (sorted(by_task["StopCube"])[:a.pairs] if "StopCube" in which else []):
            e, actions, _, _, _ = load(eid)
            base, scene_b = sim_mme_run("StopCube", e["episode_index"], actions, 2, with_records=True)
            holder = {}

            def match_mi(args, kw, caller):
                return len(args) >= 2 and args[0] == 0 and args[1] == 3 and caller.f_code.co_name == "_initialize_episode"

            def repl_mi(res, args, kw, caller):
                import torch
                holder["orig"] = int(res.item())
                return torch.tensor([(int(res.item()) + 1) % 3])

            pt = _Patch("randint", match_mi, repl_mi)
            alt, scene_a = sim_mme_run("StopCube", e["episode_index"], actions, 2, with_records=True, patch=pt)
            print("StopCube pair %s: patch fired %d times" % (eid, pt.fired), flush=True)
            compare_pair("StopCube move_interval", "StopCube", eid, 1, base, alt, scene_b, scene_a, e["instruction"])
        # PickHighlight: which cubes will be highlighted (step 10) is not visible before
        for eid in (sorted(by_task["PickHighlight"])[:a.pairs] if "PickHighlight" in which else []):
            e, actions, _, _, _ = load(eid)
            base, scene_b = sim_mme_run("PickHighlight", e["episode_index"], actions, 9, with_records=True)

            def match_tc(args, kw, caller):
                me = caller.f_locals.get("self")
                return (caller.f_code.co_name == "_load_scene" and caller.f_code.co_filename.endswith("PickHighlight.py")
                        and me is not None and args and int(args[0]) == len(getattr(me, "all_cubes", []) or [None, None])
                        and len(me.all_cubes) > 1)

            def repl_tc(res, args, kw, caller):
                return res.roll(1)

            pt = _Patch("randperm", match_tc, repl_tc)
            alt, scene_a = sim_mme_run("PickHighlight", e["episode_index"], actions, 9, with_records=True, patch=pt)
            print("PickHighlight pair %s: patch fired %d times; plan base %r alt %r" % (
                eid, pt.fired, [t[0] for t in scene_b["task_list"]][1:], [t[0] for t in scene_a["task_list"]][1:]),
                flush=True)
            compare_pair("PickHighlight targets", "PickHighlight", eid, 10, base, alt, scene_b, scene_a, e["instruction"])
        # ButtonUnmask: move the cubes hidden under their containers (after the drop): nothing may change
        for eid in (sorted(by_task["ButtonUnmask"])[:a.pairs] if "ButtonUnmask" in which else []):
            e, actions, _, _, _ = load(eid)
            t_end = min(60, e["frames"] - 1)
            base, scene_b = sim_mme_run("ButtonUnmask", e["episode_index"], actions, t_end, with_records=True)

            def perturb(u, k):
                if k != 45:
                    return
                import sapien
                for name in ("target_cube_red", "target_cube_green", "target_cube_blue"):
                    c = getattr(u, name, None)
                    if c is None:
                        continue
                    p = _np_img(c.pose.p).reshape(-1)[:3].astype("float64")
                    q = _np_img(c.pose.q).reshape(-1)[:4].astype("float64")
                    c.set_pose(sapien.Pose(p=[float(p[0]) + 0.004, float(p[1]) - 0.003, float(p[2])], q=q.tolist()))

            alt, scene_a = sim_mme_run("ButtonUnmask", e["episode_index"], actions, t_end, with_records=True,
                                       perturb=perturb)
            compare_pair("ButtonUnmask hidden cubes moved", "ButtonUnmask", eid, t_end + 1, base, alt, scene_b, scene_a,
                         e["instruction"])
        print("H-pair done (%.0f s)" % (time.time() - t0), flush=True)
    # ---------------------------------------------------------------- V: what the policy is shown of the video
    video = {}
    if "video" in checks:
        sim_mme_init(a, "rgb+segmentation")
        st = _SIM["st"]
        import importlib
        DW = importlib.import_module("robomme.env_record_wrapper.DemonstrationWrapper").DemonstrationWrapper
        cur = {}
        orig_aug = DW._augment_obs_and_info

        def aug(self, obs, info, action):
            res = orig_aug(self, obs, info, action)
            if cur.get("on"):
                u = self.unwrapped
                seg = getattr(u, "_w8_seg", None)
                if seg:
                    scene = st.Scene(cur["task"], u)
                    cnt = {cam: st._counts(seg[cam]) for cam in st.CAMERAS}
                    px, pos, gr = {}, {}, {}
                    for key in scene.order:
                        o = scene.objects[key]
                        px[key] = max(st._px(cnt["base_camera"], o["ids"]), st._px(cnt["hand_camera"], o["ids"]))
                        xyz = st.object_xyz(key, o)
                        pos[key] = None if xyz is None else [round(float(v) * 100, 2) for v in xyz]
                        gr[key] = st._grasped(u, o)
                    sub = getattr(self, "current_task_name", None)
                    cur["frames"].append({"px": px, "pos": pos, "grasp": gr, "sub": str(sub)})
            return res

        DW._augment_obs_and_info = aug

        def hook(u, phase):
            u._w8_skip_render = False
            cur["on"] = phase == "begin"

        for task in (a.tasks.split(",") if a.tasks else VIDEO_TASKS):
            if task not in VIDEO_TASKS:
                continue
            ids = sorted(by_task[task])
            rng.shuffle(ids)
            for eid in ids[:a.video_per_task]:
                e, actions, _, _, _ = load(eid)
                cur.update(task=task, frames=[], on=False)
                t1 = time.time()
                out, scene = sim_mme_run(task, e["episode_index"], actions, 0, with_records=True, video_hook=hook)
                frames = cur["frames"]
                shown = [f for f in frames if f["sub"].strip().upper() != "NO RECORD"]
                stats = {}
                for key in (frames[0]["px"] if frames else {}):
                    vis_k = [i for i, f in enumerate(shown) if f["px"].get(key, 0) >= VIS_MIN_PX]
                    hidden_moves = []
                    for i in range(1, len(shown)):
                        p0, p1 = shown[i - 1]["pos"].get(key), shown[i]["pos"].get(key)
                        if p0 is None or p1 is None:
                            continue
                        if shown[i - 1]["px"].get(key, 0) >= VIS_MIN_PX or shown[i]["px"].get(key, 0) >= VIS_MIN_PX:
                            continue
                        if shown[i - 1]["grasp"].get(key) or shown[i]["grasp"].get(key):
                            continue
                        d = math.sqrt(sum((p1[j] - p0[j]) ** 2 for j in range(3)))
                        if d > MOVE_CM:
                            hidden_moves.append([i, round(d, 2)])
                    # moves across the frames NOT shown (NO RECORD): position before vs after the gap
                    gap_moves = []
                    for i in range(1, len(frames)):
                        if frames[i]["sub"].strip().upper() == "NO RECORD" and frames[i - 1]["sub"].strip().upper() != "NO RECORD":
                            j = i
                            while j < len(frames) and frames[j]["sub"].strip().upper() == "NO RECORD":
                                j += 1
                            if j < len(frames):
                                p0, p1 = frames[i - 1]["pos"].get(key), frames[j]["pos"].get(key)
                                if p0 is not None and p1 is not None:
                                    d = math.sqrt(sum((p1[q] - p0[q]) ** 2 for q in range(3)))
                                    if d > MOVE_CM:
                                        gap_moves.append([i, j, round(d, 2)])
                    first = vis_k[0] if vis_k else None
                    stats[key] = {"shown_frames_visible": len(vis_k), "first_visible": first,
                                  "last_visible": vis_k[-1] if vis_k else None, "hidden_moves": hidden_moves[:20],
                                  "n_hidden_moves": len(hidden_moves),
                                  "n_hidden_moves_after_first_visible": sum(1 for m in hidden_moves
                                                                            if first is not None and m[0] > first),
                                  "moves_in_unshown_frames": gap_moves}
                video[eid] = {"task": task, "video_frames": len(frames), "shown_frames": len(shown), "objects": stats,
                              "frame0_visible": {k: v for k, v in (out[0]["record"]["objs"].items() if out else [])},
                              "wall_s": round(time.time() - t1, 1)}
                print("video %s %s: %d frames (%d shown), %.0f s" % (task, eid, len(frames), len(shown),
                                                                      time.time() - t1), flush=True)
                if a.video_out:
                    pathlib.Path(a.video_out).write_text(json.dumps(video, indent=1))
    meta = {"version": VERSION, "subcommand": "robomme-sim", "checks": sorted(checks), "per_task": a.per_task,
            "cuts": a.cuts, "seed": a.seed, "host": os.uname().nodename, "elapsed_s": round(time.time() - t0, 1),
            "modules": module_shas([os.path.join(a.scripts, p) for p in ("w1/robomme_context.py", "w8/w8_state.py",
                                                                          "w8/w8_text.py")])}
    write_result(a.out, meta, agg)


# ================================================================================================== RoboCasa (records)
RC_ON_OBJECT = ("plate", "board", "tray", "pancake", "scale")          # robocasa_context EpisodeContext._where
RC_ON_FIXTURE = ("counter", "stove", "table", "island", "scale", "burner")
RC_EVENT_WINDOW = 10      # frames: W1 events are debounced (RELEASE_OFF 5, LOC_STABLE 3) before they are written


class RCEpisode:
    """One RoboCasa episode: w8rc replay record (segmentation pixels of every task entity in the three policy cameras,
    extract()'s locations) + the release's per-frame texts (W1 I+PM, W2 v2 C)."""

    def __init__(self, rec, texts):
        self.rec = rec
        self.id = rec["episode_id"]
        self.task = rec["task"]
        self.scene = rec["scene"]
        self.records = rec["records"]
        self.n = len(self.records)
        self.instruction = texts["instruction"]
        self.pm = texts["I+PM"]
        self.c = texts.get("C")
        if len(self.pm) != self.n:
            raise ValueError("%s: %d text rows for %d records" % (self.id, len(self.pm), self.n))
        self.objs = {o["key"]: o for o in self.scene["objects"]}
        self.fxs = {f["key"]: f for f in self.scene["fixtures"]}
        self.ent_index = {e: i for i, e in enumerate(self.scene["entities"])}
        self.vis = [{e: max(px) >= VIS_MIN_PX for e, px in zip(self.scene["entities"], f["px"])} for f in self.records]
        self.lang_to_obj = sorted(((o["lang"], o["key"]) for o in self.scene["objects"]), key=lambda x: -len(x[0]))
        self.first_vis = {e: next((k for k in range(self.n) if self.vis[k][e]), None) for e in self.scene["entities"]}

    def fields(self, k):
        lines = self.pm[k].split("\n")
        return lines[1][len("progress: "):], lines[2][len("memory: "):]

    def where(self, loc):
        if not loc:
            return None
        if loc.startswith("obj:"):
            r = self.objs.get(loc[4:])
            if r is None:
                return None
            return "%s %s" % ("on" if any(w in r["cat"] for w in RC_ON_OBJECT) else "in", r["lang"])
        if loc.startswith("fx:"):
            f = self.fxs.get(loc[3:])
            if f is None:
                return None
            return "%s %s" % ("on" if any(w in f["word"] for w in RC_ON_FIXTURE) else "in", f["word"])
        return None

    def object_of(self, item):
        for lang, key in self.lang_to_obj:
            if item == lang or item.startswith(lang + " "):
                return key, item[len(lang) + 1:]
        return None, None

    def entities_in(self, text):
        """Object / fixture entities a progress item names."""
        out = []
        low = " " + text + " "
        for lang, key in self.lang_to_obj:
            if (" " + lang + " ") in low:
                out.append("obj:" + key)
        for f in self.scene["fixtures"]:
            if re.search(r"\b%s\b" % re.escape(f["word"]), text):
                out.append("fx:" + f["key"])
        feats = {"burner": "burners", "water": "water", "spout": "water", "lever": "toaster_lever", "rack": "toaster_oven",
                 "timer": "toaster_oven"}
        for word, feat in feats.items():
            if word in text:
                out += ["fx:" + f["key"] for f in self.scene["fixtures"] if feat in f["features"]]
        return sorted(set(out))

    def seen_within(self, ents, k0, k1):
        return any(self.vis[j].get(e) for e in ents for j in range(max(0, k0), min(self.n - 1, k1) + 1))

    def last_visible(self, ent, t):
        for k in range(t, -1, -1):
            if self.vis[k].get(ent):
                return k
        return None


def rc_check_memory(agg, ep):
    """W1 memory items ('<object> <in|on> <support>[ (closed)]'): the object must have been seen (segmentation) up to t, and
    the stated support must be where it was the last time it was seen; ' (closed)' must hold for the last observation of
    the container if the container is not visible now."""
    units = never = loc_bad = closed_bad = 0
    frames_mem = frames_bad = never_in_instruction = 0
    ex = {}
    instr = ep.instruction.lower()
    for k in range(ep.n):
        _, mem = ep.fields(k)
        if mem == "none":
            continue
        frames_mem += 1
        before = never + loc_bad + closed_bad
        for item in mem.split("; "):
            units += 1
            key, where = ep.object_of(item)
            if key is None:
                continue
            closed = where.endswith(" (closed)")
            where = where[:-len(" (closed)")] if closed else where
            ent = "obj:" + key
            lv = ep.last_visible(ent, k)
            if lv is None:
                never += 1
                sup = where.split(" ", 1)[-1]
                given = ep.objs[key]["lang"].split()[-1] in instr and sup.split()[-1] in instr
                never_in_instruction += int(given)
                ex.setdefault("never", {"episode": ep.id, "frame": k, "item": item, "instruction": ep.instruction,
                                        "object_and_support_named_in_instruction": given,
                                        "first_visible": ep.first_vis.get(ent),
                                        "why": "the object was never visible (segmentation) up to this frame"})
                continue
            seen_where = ep.where(ep.records[lv]["obj"][key][3])
            if seen_where != where:
                loc_bad += 1
                ex.setdefault("loc", {"episode": ep.id, "frame": k, "item": item, "last_visible": lv,
                                      "location_then": seen_where,
                                      "why": "the stated support was never observed: when last seen it was %r" % seen_where})
            if closed:
                ref = ep.records[lv]["obj"][key][3] or ""
                ref = ref[3:] if ref.startswith("fx:") else None
                fx_ent = "fx:" + ref if ref else None
                if fx_ent and not ep.vis[k].get(fx_ent):
                    lf = ep.last_visible(fx_ent, k)
                    st = (ep.records[lf]["fx"].get(ref) or {}) if lf is not None else {}
                    if not st.get("closed"):
                        closed_bad += 1
                        ex.setdefault("closed", {"episode": ep.id, "frame": k, "item": item, "fixture_last_visible": lf,
                                                 "why": "'(closed)' not observed: the container was not closed when last seen"})
        frames_bad += int(never + loc_bad + closed_bad > before)
    agg.add("RoboCasa", "W1 v2.2", "I+M/I+PM (+D*, KV, C+PM, N-based none)", "memory: frames with any violation", ep.task,
            "H-src", ep.id, frames=ep.n, units=frames_mem, violations=frames_bad,
            note="units = frames whose memory is not 'none'")
    agg.add("RoboCasa", "W1 v2.2", "I+M/I+PM (+D*, KV, C+PM, N-based none)",
            "memory: never-seen item whose object and support the instruction names", ep.task, "H-src", ep.id,
            frames=ep.n, units=never, violations=never_in_instruction, info=True)
    for name, v in (("never seen", never), ("support not observed", loc_bad), ("(closed) not observed", closed_bad)):
        agg.add("RoboCasa", "W1 v2.2", "I+M/I+PM (+D*, KV, C+PM, N-based none)", "memory: " + name, ep.task, "H-src",
                ep.id, frames=ep.n, units=units, violations=v,
                example=ex.get({"never seen": "never", "support not observed": "loc", "(closed) not observed": "closed"}[name]))


def rc_items(field):
    return [] if field == "none" else field.split("; ")


def rc_check_progress(agg, ep):
    """Every new W1 progress item is an event the robot caused (or a counter that grew): an entity it names must be
    visible (segmentation) within the RC_EVENT_WINDOW frames up to the frame it is written."""
    units = bad = 0
    ex = None
    prev = []
    for k in range(ep.n):
        prog, _ = ep.fields(k)
        items = rc_items(prog)
        rest = collections.Counter(prev)
        new = []
        for it in items:
            if rest[it] > 0:
                rest[it] -= 1
            else:
                new.append(it)
        prev = items
        for it in new:
            if re.match(r"^\d+ earlier steps$", it):
                continue
            ents = ep.entities_in(it)
            if not ents:
                continue
            units += 1
            if not ep.seen_within(ents, k - RC_EVENT_WINDOW, k):
                bad += 1
                if ex is None:
                    ex = {"episode": ep.id, "frame": k, "item": it, "entities": ents,
                          "why": "no entity of the item visible in frames %d..%d" % (k - RC_EVENT_WINDOW, k)}
    agg.add("RoboCasa", "W1 v2.2", "I+P/I+PM (+D*, KV, C+PM)", "progress events", ep.task, "H-src:events", ep.id,
            frames=ep.n, units=units, violations=bad, example=ex)


def rc_check_naming(agg, ep):
    """SceneSpec._object_language names same-category objects by their left-to-right order in robot0_agentview_left at
    frame 0 ('left bowl', 'bowl 2') or by size ('smaller bowl'); a name that is decided by an object no camera shows at
    frame 0 encodes that hidden object's position / size. Every text that names objects uses these names."""
    groups = collections.defaultdict(list)
    for o in ep.scene["objects"]:
        groups[o["cat"]].append(o["key"])
    units = bad = 0
    ex = None
    v23 = any("named_at" in o for o in ep.scene["objects"])     # robocasa_context v2.3 records (names given when seen)
    style = ep.scene.get("group_style") or {}
    for cat, keys in groups.items():
        if len(keys) < 2:
            continue
        units += 1
        if not v23:
            hidden = [key for key in keys if not ep.vis[0].get("obj:" + key)]
        else:   # a name given at a frame its object was not visible (or forced), or a whole-category style decided
                # with a member hidden at the naming frame
            hidden = []
            for key in keys:
                o = ep.objs[key]
                t = o.get("named_at")
                if o.get("lang") and (o.get("forced") is not None or t is None or not ep.vis[int(t)].get("obj:" + key)):
                    hidden.append(key)
            if style.get(cat) in ("size", "left-right", "numbered"):
                ts = {ep.objs[key].get("named_at") for key in keys}
                t0 = next(iter(ts)) if len(ts) == 1 else None
                if t0 is None or not all(ep.vis[int(t0)].get("obj:" + key) for key in keys):
                    hidden += [key for key in keys if key not in hidden]
        if hidden:
            bad += 1
            if ex is None:
                ex = {"episode": ep.id, "category": cat, "names": [ep.objs[key]["lang"] for key in keys],
                      ("hidden_at_naming" if v23 else "hidden_at_frame0"): [ep.objs[key]["lang"] for key in hidden]}
    agg.add("RoboCasa", "W1 v2.3 (names when first seen)" if v23 else "W1 v2.2 (SceneSpec names)",
            "every RoboCasa text that names objects", "object names", ep.task,
            "H-src:names", ep.id, frames=1, units=units, violations=bad, example=ex,
            note="units = same-category groups; violation = " + (
                "a member named while not visible, or a whole-category order decided with a member hidden" if v23
                else "a group member hidden at frame 0"))


def rc_check_subtask(agg, ep):
    """W2 v2 C / C+PM (SubtaskTracker, offline = online): 'pick up X' must name an object seen by then; 'place X in Y'
    needs X and Y seen."""
    if ep.c is None:
        return
    units = bad = 0
    ex = None
    for k in range(ep.n):
        line = ep.c[k].split("\n")[1]
        sub = line[len("subtask: "):]
        m = re.match(r"^(pick up|place) (.+)$", sub)
        if not m:
            continue
        units += 1
        key, rest = ep.object_of(m.group(2))
        if key is None:
            continue
        ents = ["obj:" + key]
        if rest:
            ents += [e for e in ep.entities_in(rest)]
        missing = [e for e in ents if ep.first_vis.get(e) is None or ep.first_vis[e] > k]
        if missing:
            bad += 1
            if ex is None:
                ex = {"episode": ep.id, "frame": k, "subtask": sub, "not_yet_seen": missing,
                      "first_visible": {e: ep.first_vis.get(e) for e in missing}}
    agg.add("RoboCasa", "W2 v2 SubtaskTracker", "C/C+PM (and the online (G) text)", "subtask", ep.task, "H-src", ep.id,
            frames=ep.n, units=units, violations=bad, example=ex)


def rc_w8rc_perturb(ep, rng):
    out = []
    locs = [None, "gripper"] + ["obj:" + o for o in ep.objs] + ["fx:" + f for f in ep.fxs]
    for k, f in enumerate(ep.records):
        g = copy.deepcopy(f)
        for key, o in g["obj"].items():
            if ep.vis[k].get("obj:" + key):
                continue
            o[0], o[1], o[2] = rng.randrange(0, 256), rng.randrange(0, 256), rng.randrange(0, 2)
            o[3] = rng.choice(locs)
            o[4] = 0
        for ref, st in g["fx"].items():
            if ep.vis[k].get("fx:" + ref):
                continue
            for feat, v in list(st.items()):
                if isinstance(v, bool):
                    st[feat] = not v
        out.append(g)
    return out


def rc_check_w8rc(agg, ep, w8rc_text, rng, cuts=6):
    conds = w8rc_text.W8RC_CONDITIONS
    full = {c: [w8rc_text.w8rc_prompt(c, ep.instruction, ep.scene, f) for f in ep.records] for c in conds}
    cut = sorted({0, ep.n - 1} | {rng.randrange(0, ep.n) for _ in range(cuts)})
    pert = rc_w8rc_perturb(ep, rng)
    for c in conds:
        bad = frames = 0
        for t in cut:
            part = [w8rc_text.w8rc_prompt(c, ep.instruction, ep.scene, f) for f in ep.records[:t + 1]]
            frames += len(part)
            bad += sum(1 for a, b in zip(part, full[c]) if a != b)
        agg.add("RoboCasa", "w8rc", c, "all", ep.task, "T-rec", ep.id, frames=frames, units=len(cut), violations=bad)
        bad, ex = 0, None
        for k, f in enumerate(pert):
            t = w8rc_text.w8rc_prompt(c, ep.instruction, ep.scene, f)
            if t != full[c][k]:
                bad += 1
                if ex is None:
                    ex = {"episode": ep.id, "frame": k, "diff": first_diff(full[c][k], t)}
        agg.add("RoboCasa", "w8rc", c, "all", ep.task, "H-rec:hidden objects+fixtures", ep.id, frames=ep.n,
                violations=bad, example=ex)


def cmd_robocasa_records(a):
    sys.path.insert(0, os.path.join(a.scripts, "w8", "robocasa"))
    import w8rc_text
    texts = {}
    for t in a.texts:
        texts.update(load_json(t))
    rng = random.Random(a.seed)
    agg = Agg()
    n = 0
    skipped = collections.Counter()
    paths, seen = [], set()
    for d in a.w8rc:
        for path in sorted(glob.glob(os.path.join(d, "*", "*.w8rc.json.gz"))):
            eid = os.path.basename(path).split(".")[0]
            if eid not in seen:
                seen.add(eid)
                paths.append(path)
    for path in paths:
        rec = load_json(path)
        if rec.get("error") or not rec.get("records"):
            skipped["record error / placeholder"] += 1
            continue
        if not _full(rec.get("fields_match"), rec.get("frames")):
            skipped["fields differ from the release"] += 1
            continue
        if rec["episode_id"] not in texts:
            skipped["no texts extracted"] += 1
            continue
        ep = RCEpisode(rec, texts[rec["episode_id"]])
        rc_check_memory(agg, ep)
        rc_check_progress(agg, ep)
        rc_check_naming(agg, ep)
        rc_check_subtask(agg, ep)
        rc_check_w8rc(agg, ep, w8rc_text, rng)
        n += 1
    meta = {"version": VERSION, "subcommand": "robocasa-records", "w8rc": a.w8rc, "texts": a.texts, "episodes": n,
            "skipped": dict(skipped),
            "modules": module_shas([os.path.join(a.scripts, "w8/robocasa/w8rc_text.py"),
                                    os.path.join(a.scripts, "w8/robocasa/w8rc_state.py")])}
    write_result(a.out, meta, agg)


# ================================================================================================== RoboCasa (simulator)
def cmd_robocasa_sim(a):
    """T-sim for the RoboCasa trackers that made training text (W1 progress / memory, W2 v2 SubtaskTracker C): the
    offline state-injection replay of frames 0..t only (robocasa_replay / offline_subtask_replay's own loop) must give the
    release rows of those frames. RoboCasa runtime python (no rendering)."""
    import numpy as np
    sys.path.insert(0, os.path.join(a.scripts, "w1"))
    import robocasa_context as rc
    import robocasa_replay as rr
    root = pathlib.Path(a.datasets)
    w1 = root / "w1-robocasa-20260929"
    w2 = root / "w2-robocasa-text-20260929-v2"
    eps = json.loads((w1 / "episodes.json").read_text())
    pm_s, pm_i = json.loads((w1 / "prompts-I+PM.json").read_text()), np.load(w1 / "prompts-I+PM.npy", mmap_mode="r")
    c_s, c_i = json.loads((w2 / "prompts-C.json").read_text()), np.load(w2 / "prompts-C.npy", mmap_mode="r")
    rng = random.Random(a.seed)
    by_task = collections.defaultdict(list)
    for e in eps:
        by_task[e["task"]].append(e)
    agg = Agg()
    t0 = time.time()
    tasks = a.tasks.split(",") if a.tasks else sorted(by_task)
    for task in tasks:
        rows = sorted(by_task[task], key=lambda e: e["episode_id"])
        rng.shuffle(rows)
        if not rows:
            continue
        dataset_dir = str(pathlib.Path(a.data_root) / rows[0]["dataset"])
        env, _ = rr.open_env(dataset_dir)
        for e in rows[:a.per_task]:
            n = int(e["frames"])
            cuts = sorted({rng.randrange(1, n - 1) for _ in range(a.cuts)}) if n > 3 else [n - 1]
            want_pm = [pm_s[int(pm_i[e["start"] + k])] for k in range(n)]
            want_c = [c_s[int(c_i[e["start"] + k])].split("\nsubtask: ", 1)[1] for k in range(n)]
            for t in cuts:
                states, ep_meta = rr.load_demo(env, dataset_dir, int(e["lerobot_episode_index"]))
                ctx = rc.EpisodeContext(env, ep_meta.get("lang", e["instruction"]))
                tracker = rc.SubtaskTracker()
                bad = {"progress": 0, "memory": 0, "C": 0}
                ex = None
                for k in range(t + 1):
                    if k > 0:
                        rr.set_recorded(env, states[k])
                    else:
                        env.sim.set_state_from_flattened(states[0])
                        env.sim.forward()
                    row = ctx.observe(env)
                    text = tracker.update(ctx, row, bool(env._check_success()))
                    f = ctx.fields()
                    lines = want_pm[k].split("\n")
                    for field, got, want in (("progress", f["progress"], lines[1][len("progress: "):]),
                                             ("memory", f["memory"], lines[2][len("memory: "):]),
                                             ("C", text, want_c[k])):
                        if got != want:
                            bad[field] += 1
                            if ex is None:
                                ex = {"episode": e["episode_id"], "cut": t, "frame": k, "field": field,
                                      "full": short(want), "truncated": short(got)}
                for field, gen, cond in (("progress", "W1 v2", "I+P/I+PM (+D*, KV, C+PM)"),
                                         ("memory", "W1 v2", "I+M/I+PM (+D*, KV, C+PM)"),
                                         ("C", "W2 v2 SubtaskTracker", "C/C+PM")):
                    agg.add("RoboCasa", gen, cond, field, task, "T-sim", e["episode_id"], frames=t + 1, units=1,
                            violations=bad[field], example=ex if bad[field] else None)
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass
        print("robocasa-sim %s done (%.0f s)" % (task, time.time() - t0), flush=True)
    meta = {"version": VERSION, "subcommand": "robocasa-sim", "per_task": a.per_task, "cuts": a.cuts, "seed": a.seed,
            "host": os.uname().nodename, "elapsed_s": round(time.time() - t0, 1),
            "modules": module_shas([os.path.join(a.scripts, "w1/robocasa_context.py"),
                                    os.path.join(a.scripts, "w1/robocasa_replay.py")])}
    write_result(a.out, meta, agg)


# ================================================================================================== LIBERO (records)
LIB_LEVELS = ("L4", "L5", "UPM", "A1", "A2", "A3")
LIB_SUITE_OF = None


def lib_import(scripts):
    for p in (scripts, os.path.join(scripts, "w8", "libero")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import ladder_text
    import w8_libero_text
    import w8_libero_motion
    import w8_libero_labels
    return ladder_text, w8_libero_text, w8_libero_motion, w8_libero_labels


def _dist3(a, b):
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(3)))


def lib_select(lt, instruction, ann, eef):
    """posttrain_context.produce's subtask selection (nearest unfinished goal or the grasped goal object), from the
    annotation's own fields: -> (selected_goal, subtask)."""
    goals = lt.TASKS[instruction][3]
    satisfied, held, xyz = ann["current_predicates"], ann["held"], ann["world_xyz"]
    cands = [i for i, g in enumerate(goals) if not satisfied[i] or g[1] in held]
    if not cands:
        return None, "release the gripper and let the objects settle."
    chosen = min(cands, key=lambda i: (goals[i][1] not in held, _dist3(xyz[goals[i][1]], eef), i))
    goal = goals[chosen]
    pred, subject = goal[0], goal[1]
    label = lambda n: re.sub(r"_+", " ", n).strip()  # noqa: E731
    if len(goal) == 3:
        if subject in held:
            sub = "place %s %s %s" % (label(subject), "inside" if pred.lower() == "in" else "on", label(goal[2]))
        else:
            sub = ("grasp " if _dist3(xyz[subject], eef) < 0.06 else "approach ") + label(subject)
    else:
        sub = {"open": "open", "close": "close", "turnon": "turn on", "turnoff": "turn off"}[pred.lower()] + " " + label(subject)
    return chosen, sub + "."


class LIBEpisode:
    def __init__(self, rec, lt, T):
        self.rec = rec
        self.id = "libero-%06d" % int(rec["episode_index"])
        self.instruction = rec["instruction"]
        self.task = self.instruction
        self.suite = lt.TASKS[self.instruction][0]
        self.goals = lt.TASKS[self.instruction][3]
        self.records = rec["records"]
        self.n = len(self.records)
        self.entities = list(rec["entities"])
        self.vis = [{e: T.visible(f, e) for e in self.entities} for f in self.records]
        self.exact = _full(rec.get("ann_match"), rec.get("frames"))

    def last_visible(self, e, t):
        for k in range(t, -1, -1):
            if self.vis[k][e]:
                return k
        return None


def lib_remembered_ann(ep, t):
    """The annotation of frame t with every hidden entity's position / projection replaced by its value at the last
    frame it was visible (what an observer remembers); None entries for entities never visible."""
    ann = copy.deepcopy(ep.records[t]["ann"])
    never = []
    for e in ep.entities:
        if ep.vis[t][e]:
            continue
        lv = ep.last_visible(e, t)
        if lv is None:
            never.append(e)
            continue
        a0 = ep.records[lv]["ann"]
        ann["world_xyz"][e] = a0["world_xyz"][e]
        ann["policy_uv"][e] = a0["policy_uv"][e]
    return ann, never


def lib_pair_fact(lt, instruction, ann, a, b):
    """ladder_text.scene_facts for one two-entity goal (same rule)."""
    uv = ann["policy_uv"]
    if all(0 <= v <= 1 for v in list(uv[a]) + list(uv[b])):
        return "%s is %s %s" % (lt.name(instruction, a), lt.relation(uv[a], uv[b]), lt.name(instruction, b))
    return "%s or %s is outside the front image" % (lt.name(instruction, a), lt.name(instruction, b))


def lib_unary_hidden_changed(lt, ep, t, e):
    lv = ep.last_visible(e, t)
    if lv is None:
        return True
    try:
        return lt._unary_value(ep.records[t]["ann"], e) != lt._unary_value(ep.records[lv]["ann"], e)
    except ValueError:
        return False


def lib_check_ladder_strict(agg, ep, lt, rng):
    """Strict H-rec for the ladder levels: perturb hidden entities (lib_perturb) and re-render. These levels read the
    current-oracle annotation, so any dependence on hidden state shows (an implementation property; the effective leak is
    lib_check_ladder's remembered-vs-actual comparison)."""
    pert = lib_perturb(ep, lt, rng)
    for level in LIB_LEVELS:
        bad, ex, units = 0, None, 0
        for k, (f, g) in enumerate(zip(ep.records, pert)):
            if all(ep.vis[k][e] for e in ep.entities):
                continue
            units += 1
            ann_f = dict(f["ann"], eef_pos=f["eef_world"])
            ann_g = dict(g["ann"], eef_pos=g["eef_world"])
            a, b = lt.render(level, ep.instruction, ann_f), lt.render(level, ep.instruction, ann_g)
            if a != b:
                bad += 1
                if ex is None:
                    ex = {"episode": ep.id, "frame": k, "diff": first_diff(a, b)}
        agg.add("LIBERO", "ladder-text-v4 (current-oracle-v1)", level, "all (strict)", ep.suite, "H-rec:hidden entities",
                ep.id, frames=ep.n, units=units, violations=bad, example=ex,
                note="units = frames with a hidden goal entity")


def lib_check_ladder(agg, ep, lt):
    """Ladder L4 / L5 / UPM / A1-A3 (the corpus annotation renders, ladder-text-v4): a stated value about an entity no
    camera shows now must equal what was observed the last time it was visible; never-seen entities are violations."""
    goals = ep.goals
    viol = collections.Counter()
    units = collections.Counter()
    exs = {}

    def bad(level, field, k, why, text):
        viol[(level, field)] += 1
        if (level, field) not in exs:
            exs[(level, field)] = {"episode": ep.id, "frame": k, "why": why, "text": short(text, 320)}

    held_since = {}
    for k, f in enumerate(ep.records):
        ann = f["ann"]
        rem, never = lib_remembered_ann(ep, k)
        # ---- L4 scene facts (and L5, which repeats them)
        for goal in goals:
            if len(goal) == 3:
                a, b = goal[1:]
                units[("L4", "scene relation")] += 1
                if ep.vis[k][a] and ep.vis[k][b]:
                    continue
                if a in never or b in never:
                    bad("L4", "scene relation", k, "relation of %s / %s: %s never visible up to this frame"
                        % (a, b, [x for x in (a, b) if x in never]), lt.render("L4", ep.instruction, ann))
                    continue
                fa = lib_pair_fact(lt, ep.instruction, ann, a, b)
                fr = lib_pair_fact(lt, ep.instruction, rem, a, b)
                if fa != fr:
                    bad("L4", "scene relation", k, "relation of hidden %s / %s changed since it was last seen (%s -> %s)"
                        % (a, b, fr, fa), lt.render("L4", ep.instruction, ann))
            else:
                e = goal[1]
                units[("L4", "fixture state")] += 1
                if not ep.vis[k][e] and lib_unary_hidden_changed(lt, ep, k, e):
                    bad("L4", "fixture state", k, "%s state changed while it was not visible" % e,
                        lt.render("L4", ep.instruction, ann))
        # ---- progress (L5 done / remaining, UPM completed goals): a goal's truth value changing while unobserved
        for i, goal in enumerate(goals):
            ents = [x for x in goal[1:] if x in ep.vis[k]]
            units[("L5/UPM", "goal progress")] += 1
            if all(ep.vis[k][x] for x in ents):
                continue
            lvs = [ep.last_visible(x, k) for x in ents]
            if any(v is None for v in lvs):
                bad("L5/UPM", "goal progress", k, "goal %s: %s never visible" % (goal, ents), lt.render("L5", ep.instruction, ann))
                continue
            k0 = min(v for v, x in zip(lvs, ents) if not ep.vis[k][x])
            if ep.records[k0]["ann"]["current_predicates"][i] != ann["current_predicates"][i]:
                bad("L5/UPM", "goal progress", k, "goal %s changed from %s (frame %d, last seen) to %s while unobserved"
                    % (goal, ep.records[k0]["ann"]["current_predicates"][i], k0, ann["current_predicates"][i]),
                    lt.render("L5", ep.instruction, ann))
        # ---- holding (L5 'Holding: X', UPM 'picked up X'): the held object's identity must have been seen at the grasp
        for e in ann["held"]:
            if e not in held_since or held_since[e][1] != k - 1:
                held_since[e] = (k, k)
            else:
                held_since[e] = (held_since[e][0], k)
            units[("L5/UPM", "holding")] += 1
            if ep.vis[k].get(e, True):
                continue
            k0 = held_since[e][0]
            if not any(ep.vis[j].get(e, True) for j in range(max(0, k0 - 10), k + 1)):
                bad("L5/UPM", "holding", k, "holding %s: not visible since the grasp began (frame %d)" % (e, k0),
                    lt.render("L5", ep.instruction, ann))
        held_since = {e: v for e, v in held_since.items() if e in ann["held"]}
        # ---- A1-A3 action hints: target choice and offset with remembered positions
        eef = f["eef_world"]
        for level in ("A1", "A2", "A3"):
            a_now = lt.render(level, ep.instruction, dict(ann, eef_pos=eef))
            units[(level, "target and offset")] += 1
            tgt = lt.action_target(ep.instruction, ann)
            if tgt is None:
                continue
            if tgt in never:
                bad(level, "target and offset", k, "target %s never visible up to this frame" % tgt, a_now)
                continue
            sel, sub = lib_select(lt, ep.instruction, rem, eef)
            rem2 = dict(rem, selected_goal=sel, subtask=sub, eef_pos=eef)
            a_rem = lt.render(level, ep.instruction, rem2)
            if a_rem != a_now:
                bad(level, "target and offset", k, "with remembered positions of hidden entities the hint would be %r"
                    % a_rem.split("\n", 1)[-1], a_now)
    for (level, field), u in units.items():
        agg.add("LIBERO", "ladder-text-v4 (current-oracle-v1)", level, field, ep.suite, "H-src", ep.id,
                frames=ep.n, units=u, violations=viol[(level, field)], example=exs.get((level, field)))


def lib_perturb(ep, lt, rng):
    """Hidden entities: random position / projection, removed from 'held', fixture state flipped; the producer's
    selection recomputed from the perturbed annotation (it reads every goal entity's position)."""
    out = []
    flip = {"open": "closed", "closed": "open", "partly open": "closed", "on": "off", "off": "on"}
    for k, f in enumerate(ep.records):
        g = copy.deepcopy(f)
        ann = g["ann"]
        for e in ep.entities:
            if ep.vis[k][e]:
                continue
            ann["world_xyz"][e] = [ann["world_xyz"][e][0] + rng.uniform(-0.2, 0.2),
                                   ann["world_xyz"][e][1] + rng.uniform(-0.2, 0.2), ann["world_xyz"][e][2]]
            ann["policy_uv"][e] = [rng.uniform(-0.2, 1.2), rng.uniform(-0.2, 1.2)]
            if e in ann["held"]:
                ann["held"] = [x for x in ann["held"] if x != e]
            prefix = re.sub(r"_+", " ", e).strip() + " is "
            facts = ann["scene"].rstrip(".").split("; ")
            facts = [(prefix + flip[x[len(prefix):]]) if x.startswith(prefix) and x[len(prefix):] in flip else x
                     for x in facts]
            ann["scene"] = "; ".join(facts) + "."
        sel, sub = lib_select(lt, ep.instruction, ann, g["eef_world"])
        ann["selected_goal"], ann["subtask"] = sel, sub
        out.append(g)
    return out


def lib_check_w8(agg, ep, lt, T, M, L, rng):
    levels = ("ST", "STXY", "MOT")
    full = L.episode_labels(ep.instruction, ep.records, levels=levels)
    cuts = sorted({0, ep.n - 1} | {rng.randrange(0, ep.n) for _ in range(5)})
    for lv in levels:
        bad = frames = 0
        for t in cuts:
            part = L.episode_labels(ep.instruction, ep.records[:t + 1], levels=(lv,))
            frames += len(part)
            bad += sum(1 for x, y in zip(part, full) if x["texts"][lv] != y["texts"][lv])
        agg.add("LIBERO", "w8", lv, "all", ep.suite, "T-rec", ep.id, frames=frames, units=len(cuts), violations=bad)
    pert = L.episode_labels(ep.instruction, lib_perturb(ep, lt, rng), levels=levels)
    for lv in levels:
        bad, ex = 0, None
        for k in range(ep.n):
            if pert[k]["texts"][lv] != full[k]["texts"][lv]:
                bad += 1
                if ex is None:
                    ex = {"episode": ep.id, "frame": k, "hidden": [e for e in ep.entities if not ep.vis[k][e]],
                          "diff": first_diff(full[k]["texts"][lv], pert[k]["texts"][lv])}
        agg.add("LIBERO", "w8", lv, "all", ep.suite, "H-rec:hidden entities", ep.id, frames=ep.n, violations=bad,
                example=ex)
    # MOT with the producer's selection redone from remembered positions of hidden entities (what an observer knows)
    bad, ex, units = 0, None, 0
    for k, f in enumerate(ep.records):
        rem, never = lib_remembered_ann(ep, k)
        if all(ep.vis[k][e] for e in ep.entities):
            continue
        units += 1
        sel, sub = lib_select(lt, ep.instruction, rem, f["eef_world"])
        g = dict(f, ann=dict(rem, selected_goal=sel, subtask=sub))
        t_rem = T.render("MOT", ep.instruction, g, motion=M)
        if t_rem != full[k]["texts"]["MOT"]:
            bad += 1
            if ex is None:
                ex = {"episode": ep.id, "frame": k, "hidden": [e for e in ep.entities if not ep.vis[k][e]],
                      "never_seen": never, "actual": full[k]["texts"]["MOT"].split("\n", 1)[-1],
                      "with_remembered_positions": t_rem.split("\n", 1)[-1]}
    agg.add("LIBERO", "w8", "MOT", "selection from remembered positions", ep.suite, "H-src", ep.id, frames=ep.n,
            units=units, violations=bad, example=ex,
            note="units = frames with a hidden goal entity; violation = the text with remembered positions differs")
    # holding text (robot line) is visibility-filtered; record how often the contact holds an invisible object
    hid = 0
    for k, f in enumerate(ep.records):
        if any(not ep.vis[k].get(e, True) for e in f["ann"]["held"]):
            hid += 1
    agg.add("LIBERO", "w8", "ST/STXY/MOT", "holding (contact, hidden object)", ep.suite, "H-src:holding", ep.id,
            frames=ep.n, units=hid, violations=0, info=True,
            note="frames where the grasp contact holds an object no camera shows (w8 drops it from the texts)")


def cmd_libero_records(a):
    lt, T, M, L = lib_import(a.scripts)
    rng = random.Random(a.seed)
    agg = Agg()
    n = 0
    sel_ok = sel_n = 0
    skipped = collections.Counter()
    paths = []
    for d in a.records:
        paths += sorted(glob.glob(os.path.join(d, "*.w8.json.gz")))
    seen = set()
    for path in paths:
        rec = load_json(path)
        idx = rec.get("episode_index")
        if idx in seen:
            continue
        if rec.get("error") or not rec.get("records"):
            skipped["error"] += 1
            continue
        if a.exact_only and not _full(rec.get("ann_match"), rec.get("frames")):
            skipped["annotation differs from the corpus"] += 1
            continue
        seen.add(idx)
        if a.corpus:
            # the exact training inputs: the corpus annotation of every frame and its gripper position (state[:, :3]);
            # visibility stays the replay's segmentation
            import h5py
            with h5py.File(os.path.join(a.corpus, "episodes", "episode_%06d.h5" % int(idx)), "r") as h:
                anns = [json.loads(x.decode() if isinstance(x, bytes) else x) for x in h["context_json"][()]]
                state = h["state"][()]
            if len(anns) != len(rec["records"]):
                skipped["corpus length differs"] += 1
                continue
            for k, f in enumerate(rec["records"]):
                f["ann"] = anns[k]
                f["eef_world"] = [float(v) for v in state[k, :3]]
            rec["ann_source"] = "corpus"
        ep = LIBEpisode(rec, lt, T)
        for f in ep.records[::7]:
            sel_n += 1
            s, sub = lib_select(lt, ep.instruction, f["ann"], f["eef_world"])
            sel_ok += int(s == f["ann"]["selected_goal"] and sub == f["ann"]["subtask"])
        lib_check_ladder(agg, ep, lt)
        lib_check_ladder_strict(agg, ep, lt, rng)
        lib_check_w8(agg, ep, lt, T, M, L, rng)
        n += 1
        if n % 100 == 0:
            print("libero-records: %d episodes" % n, flush=True)
    meta = {"version": VERSION, "subcommand": "libero-records", "records": a.records, "corpus": a.corpus, "episodes": n,
            "skipped": dict(skipped), "exact_only": a.exact_only,
            "selection_replica_agreement": "%d/%d" % (sel_ok, sel_n),
            "modules": module_shas([os.path.join(a.scripts, p) for p in ("ladder_text.py", "posttrain_context.py",
                                                                          "w8/libero/w8_libero_text.py",
                                                                          "w8/libero/w8_libero_motion.py",
                                                                          "w8/libero/w8_libero_state.py")])}
    write_result(a.out, meta, agg)


# ================================================================================================== report
def cmd_report(a):
    """Merge result JSONs: one line per (env, generator, condition, field, check) with the failing tasks and the first
    counterexample; written as markdown (and the merged rows as JSON next to it)."""
    rows = []
    metas = []
    for path in a.results:
        d = load_json(path)
        metas.append({"file": os.path.basename(path), **{k: d["meta"].get(k) for k in ("subcommand", "episodes", "skipped",
                                                                                      "host", "elapsed_s")}})
        rows += d["results"]
    agg = collections.OrderedDict()
    for r in rows:
        key = (r["env"], r["generator"], r["condition"], r["field"], r["check"])
        t = agg.setdefault(key, {"episodes": 0, "frames": 0, "units": 0, "violations": 0, "viol_episodes": 0,
                                 "tasks": collections.Counter(), "tasks_n": set(), "examples": [], "info": False,
                                 "note": r.get("note")})
        for k in ("episodes", "frames", "units", "violations", "viol_episodes"):
            t[k] += int(r.get(k) or 0)
        t["tasks_n"].add(r["task"])
        t["info"] = t["info"] or r["status"] == "info"
        if r["violations"]:
            t["tasks"][r["task"]] += int(r["violations"])
            t["examples"] += r["examples"][:1]
    lines = ["| env | generator | condition | field | check | episodes | units | violations | status | tasks with violations "
             "| example |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    out_rows = []
    for (env, gen, cond, field, check), t in agg.items():
        status = "info" if t["info"] else ("FAIL" if t["violations"] else "pass")
        tasks = ", ".join("%s %d" % kv for kv in t["tasks"].most_common(6))
        ex = json.dumps(t["examples"][0], ensure_ascii=False)[:260] if t["examples"] else ""
        lines.append("| %s | %s | %s | %s | %s | %d | %d | %d | %s | %s | %s |" % (
            env, gen, cond, field, check, t["episodes"], t["units"], t["violations"], status, tasks,
            ex.replace("|", "/")))
        out_rows.append({"env": env, "generator": gen, "condition": cond, "field": field, "check": check,
                         "episodes": t["episodes"], "frames": t["frames"], "units": t["units"],
                         "violations": t["violations"], "viol_episodes": t["viol_episodes"], "status": status,
                         "tasks": dict(t["tasks"]), "n_tasks": len(t["tasks_n"]), "examples": t["examples"][:4],
                         "note": t["note"]})
    pathlib.Path(a.out).write_text("\n".join(lines) + "\n")
    pathlib.Path(a.out).with_suffix(".json").write_text(json.dumps({"inputs": metas, "rows": out_rows}, indent=1,
                                                                   ensure_ascii=False) + "\n")
    print("wrote %s (%d rows)" % (a.out, len(out_rows)))


# ================================================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("robomme-records")
    r.add_argument("--w8", nargs="+", required=True, help="w8 replay dirs in priority order")
    r.add_argument("--w7", default=None, help="w7 replay dir (G2 / SP-1)")
    r.add_argument("--scripts", required=True, help="the repo's scripts/ (w8, w7 modules are imported read-only)")
    r.add_argument("--pads", default=None, help="w7l-tables/pad-1k.json (I-fact1k)")
    r.add_argument("--tasks", default="")
    r.add_argument("--per-task", type=int, default=0, help="episodes per task for the provenance checks (0 = all)")
    r.add_argument("--deep-per-task", type=int, default=12, help="episodes per task for T-rec and H-rec")
    r.add_argument("--seed", type=int, default=20261018)
    r.add_argument("--video-stats", nargs="*", default=[], help="robomme-sim --video-out files (video tasks' grounding)")
    r.add_argument("--out", required=True)
    r.set_defaults(func=cmd_robomme_records)
    s = sp.add_parser("robomme-sim")
    s.add_argument("--scripts", required=True)
    s.add_argument("--release", default=("$CVLA_ROOT/datasets/w1-robomme-20260929").replace("$CVLA_ROOT", CVLA_ROOT))
    s.add_argument("--w2-release", default=("$CVLA_ROOT/datasets/"
                                            "w2-robomme-text-20260929").replace("$CVLA_ROOT", CVLA_ROOT))
    s.add_argument("--checks", default="truncation,pairs,video")
    s.add_argument("--tasks", default="")
    s.add_argument("--per-task", type=int, default=3)
    s.add_argument("--cuts", type=int, default=2)
    s.add_argument("--pairs", type=int, default=2)
    s.add_argument("--pair-tasks", default="", help="subset of StopCube,PickHighlight,ButtonUnmask")
    s.add_argument("--video-per-task", type=int, default=2)
    s.add_argument("--video-out", default=None)
    s.add_argument("--render-backend", default="cpu")
    s.add_argument("--threads", type=int, default=2)
    s.add_argument("--seed", type=int, default=20261018)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_robomme_sim)
    c = sp.add_parser("robocasa-records")
    c.add_argument("--w8rc", nargs="+", required=True, help="w8rc replay dirs (<task>/<episode>.w8rc.json.gz)")
    c.add_argument("--texts", nargs="+", required=True,
                   help="JSON files {episode_id: {instruction, I+PM: [...], C: [...]}} (release rows)")
    c.add_argument("--scripts", required=True)
    c.add_argument("--seed", type=int, default=20261018)
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_robocasa_records)
    rs = sp.add_parser("robocasa-sim")
    rs.add_argument("--scripts", required=True)
    rs.add_argument("--datasets", default=("$CVLA_ROOT/datasets").replace("$CVLA_ROOT", CVLA_ROOT))
    rs.add_argument("--data-root", default=("$CVLA_ROOT/datasets/"
                                           "robocasa365-target/v1.0/target/composite").replace("$CVLA_ROOT", CVLA_ROOT))
    rs.add_argument("--tasks", default="")
    rs.add_argument("--per-task", type=int, default=1)
    rs.add_argument("--cuts", type=int, default=2)
    rs.add_argument("--seed", type=int, default=20261018)
    rs.add_argument("--out", required=True)
    rs.set_defaults(func=cmd_robocasa_sim)
    lb = sp.add_parser("libero-records")
    lb.add_argument("--records", nargs="+", required=True, help="w8 LIBERO replay dirs (episode_NNNNNN.w8.json.gz)")
    lb.add_argument("--scripts", required=True)
    lb.add_argument("--exact-only", action="store_true", help="only records whose annotation equals the corpus")
    lb.add_argument("--corpus", default=None, help="corpus dir (episodes/episode_NNNNNN.h5): render from its annotations")
    lb.add_argument("--seed", type=int, default=20261018)
    lb.add_argument("--out", required=True)
    lb.set_defaults(func=cmd_libero_records)
    rp = sp.add_parser("report")
    rp.add_argument("--results", nargs="+", required=True)
    rp.add_argument("--out", required=True, help="markdown table (a .json with the merged rows is written next to it)")
    rp.set_defaults(func=cmd_report)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
