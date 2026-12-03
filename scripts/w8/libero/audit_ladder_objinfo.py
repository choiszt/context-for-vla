#!/usr/bin/env python3
"""Observability checks of the LIBERO object-information levels OB2 / OB3 / OB4 = C[0,8]_F[L2 / L3 / L4] (ladder_text_objinfo,
rendered from the objinfo_obs observed objects), with the episode / visibility helpers of scripts/audit/observability_audit.py
(Context-for-VLA, 2026-10-27; the experiment record, the experiment record; the checks of audit_ladder_formats.py, with its decoders
replaced by ladder_text_objinfo.check_text).

Per episode (records equal to the corpus on every frame: the w8 record's segmentation counts 'vis' with the objinfo record's
rotations and states as frame['obj']):
  release     the release holds exactly these texts (the three new tables)
  facts       check_text(text) (template, the task's own noun phrases in task order, canonical form, no spatial word) returns
              the entries rendered from the observed objects, on every frame and level
  T-rec       truncation: the texts of records[:t+1] equal the first t+1 texts of the whole episode (7 cut points)
  H-rec:obj   the rotation / state of every task object at the frames where it is NOT observed replaced at random (a random
              rotation matrix, a random allowed state word): every text unchanged
  H-src       an independent re-derivation from the visibility rows alone (bisect over the frames an object was visible, no
              memory object): the text lists exactly the task objects visible at some frame <= t, in task order, each with the
              phrase of its asset at the level (static attributes: history) and, at L4, the orientation / state computed from
              the record of frame t ITSELF when the object is visible at t and NO detail otherwise (dynamic attributes: nothing
              remembered); an object never visible so far must not appear, nothing from a later frame may change an entry
  H-rec:obj   (above) now also covers the objects seen earlier: their values at the frames where they are hidden never matter
  nested      L2, L3 and L4 of one frame list the same objects in the same order; L3's phrase contains L2's words in order; L4's
              phrase is L3's (it only adds the detail); L2 / L3 carry no detail
  frame       the orientation rule is relative to gravity: invariant under any turn about the vertical, equal to an independent
              angle computation (up axis x rotation -> angle to the vertical) on random rotations, never reading the camera
  spatial     no relation word, region name, digit or underscore in the text ADDED to the instruction (spatial_hits: from
              ". Objects: " on, the module's exact detail words removed; the instruction is never scanned -- its identifying
              words ("in the basket", "between the plate and the ramekin") are the benchmark's own -- and the text must start
              with it byte for byte, i.e. with C[0]): the module's SPATIAL_WORDS (LT.spatial_violations), FORBIDDEN_PHRASES and
              FORBIDDEN_IDS (the independent lists below), on every string of every table and on every episode text. The
              info counters "table strings scanned ..." are string counts, not violations (r1 listed them as spatial:strings:*)
Self-test (--selftest N): wrong generators (live read of an occluded object, last-seen pose / state kept as history, early
unlock, few-pixel unlock, relation word, region name) must each be caught at least once, the correct generator never. Rows (r2,
10-27): per task the episode with the most natural seen-but-hidden-now entries (frames at which a task object that was seen is
not observed now and carries an orientation / state), the N tasks with the most (ties: corpus order); occluded_copy gives every
task object an early window and a late window (after it was seen), so every row has seen-but-hidden-now frames also in a
single-object task. r1 took the first N episodes of the corpus: 24 episodes of one single-object task ("open the middle
drawer of the cabinet"), which has no such frame, so the live-read / last-seen mutations were not caught. The result reports
the frames used (selftest.hidden_now_*).
ST1 / RP2 (ladder_text_stepplan: C[0,1]_F[P0] current step, C[0,2] remaining plan), rendered from w8_libero_obs.ObservedMemory.
annotation() as v5's L5 / A1 are, are checked beside them: release rows, facts (decode == the facts of the observed annotation),
T-rec, H-rec (positions of hidden goal entities replaced at random: unchanged), H-src (ST1: the producer's choice redone from
the remembered positions with observability_audit.lib_select, as the v5 audit does for A1-A3; RP2: the goal-progress rule of
audit_ladder_formats.py: a goal with a hidden entity must carry the predicate it had when that entity was last visible; the
only violations allowed are the documented boundary case of v5's L5 (libero-000034), reported as such).
Writes --out (totals, examples) and --rows (observability_audit result rows, mergeable with its `report`).
  audit_ladder_objinfo.py --release datasets/ladder-20260926-v6-objinfo --records DIR ... --objinfo DIR [--per-task 1000]
                          [--selftest 24] --out R.json
"""
import argparse
import bisect
import collections
import copy
import gzip
import json
import math
from pathlib import Path
import random
import re
import sys

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "audit"))
import numpy as np  # noqa: E402
import ladder_text as lt  # noqa: E402
import ladder_text_objinfo as LT  # noqa: E402
import ladder_text_stepplan as SP  # noqa: E402
import objinfo_obs as OB  # noqa: E402
import w8_libero_obs as O  # noqa: E402
import objinfo_tasks as OT  # noqa: E402
import w8_libero_text as T  # noqa: E402
import observability_audit as A  # noqa: E402

LEVELS = LT.LEVELS
STEP_LEVELS = SP.LEVELS
ALL = LEVELS + STEP_LEVELS
GEN = "ladder-text-objinfo-v1 (objinfo-observed-v1) + ladder-text-stepplan-v1 (w8-libero-observed-annotation-v1)"
KNOWN_PROGRESS_BOUNDARY = {"libero-000034"}      # v5's L5 / UPM: the cup pushed into the microwave (project notes 4.2)
# an independent list of what the added object text must never contain (not the module's own SPATIAL_WORDS)
FORBIDDEN_PHRASES = ("left of", "right of", "above", "below", "near", "outside", "front image", "front of", "top of",
                     "next to", "between", "behind", "region", "compartment of", "area", "in the ", "on the ", "of the ")
FORBIDDEN_IDS = tuple(sorted(set(lt.NAMES) | set(OT.ENTITY_REF) | set(OT.REFS)))
DETAILS = sorted(LT.DETAIL_WORDS, key=len, reverse=True)
# an info counter, not a violation (r1 called it "H-rec:perturbed values" and the summary listed it as one): the hidden-now task-object
# values H-rec:obj replaces at random, i.e. the entries OB4 writes without a detail BY DESIGN (dynamic attributes are never remembered)
HIDDEN_VALUES = "info: hidden-now task-object values replaced in H-rec:obj (listed without detail by design)"


def texts(instruction, records):
    """{level: [text per frame]} and the observed objects per frame (the release builder's path)."""
    mem = OB.ObjectMemory(instruction)
    out = {lv: [] for lv in LEVELS}
    objs = []
    for f in records:
        mem.update(f)
        o = mem.objects()
        objs.append(o)
        for lv in LEVELS:
            out[lv].append(LT.render(lv, instruction, o))
    return out, objs


def step_texts(instruction, records, eef_rows):
    """{level: [text per frame]} and the facts per frame of ST1 / RP2, from the observed annotation (v5's path)."""
    mem = O.ObservedMemory(instruction)
    out = {lv: [] for lv in STEP_LEVELS}
    fxs = []
    for k, f in enumerate(records):
        mem.update(f)
        ann = mem.annotation(f, eef_rows[k], f.get("eef_world"))
        fx = SP.facts(instruction, ann)
        fxs.append(fx)
        for lv in STEP_LEVELS:
            out[lv].append(SP.render_facts(lv, fx))
    return out, fxs


def perturb_positions(ep, rng):
    out = []
    for k, f in enumerate(ep.records):
        g = copy.deepcopy(f)
        ann = g["ann"]
        for e in ep.entities:
            if ep.vis[k][e]:
                continue
            ann["world_xyz"][e] = [ann["world_xyz"][e][0] + rng.uniform(-0.2, 0.2),
                                   ann["world_xyz"][e][1] + rng.uniform(-0.2, 0.2), ann["world_xyz"][e][2]]
            ann["policy_uv"][e] = [rng.uniform(-0.2, 1.2), rng.uniform(-0.2, 1.2)]
        out.append(g)
    return out


def random_rotation(rng):
    q = [rng.gauss(0, 1) for _ in range(4)]
    n = math.sqrt(sum(x * x for x in q))
    w, x, y, z = [v / n for v in q]
    r = [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
         2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
         2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]
    return [round(v, 6) for v in r]


def perturb_obj(ep, rng, counter=None):
    """Copy of the records with every unobserved task object's value replaced at random."""
    ins = ep.instruction
    ent = OT.VIS_ENTITY[ins]
    out = []
    for k, f in enumerate(ep.records):
        g = copy.copy(f)
        g["obj"] = dict(f["obj"])
        for ref in OT.TASK_REFS[ins]:
            if ep.vis[k][ent[ref]]:
                continue
            asset, kind, src = OT.REFS[ref]
            if kind == "object":
                g["obj"][ref] = random_rotation(rng)
            elif kind == "state":
                g["obj"][ref] = rng.choice(OT.STATE_VALUES[src[1]])
            else:
                continue
            if counter is not None:
                counter[HIDDEN_VALUES] += 1
        out.append(g)
    return out


def expected(ep, lv, k, seen_frames):
    """The entries of frame k from the visibility rows alone: [(phrase, detail)] in task order. An object enters the list at
    the first frame it was visible (static attributes: history); its detail (orientation / state) is read from the record of
    frame k ONLY when it is visible at frame k, and is None otherwise (dynamic attributes: nothing remembered)."""
    ins = ep.instruction
    out = []
    for ref in OT.TASK_REFS[ins]:
        fr = seen_frames[ref]
        i = bisect.bisect_right(fr, k)
        if i == 0:
            continue                       # never visible up to frame k: not mentioned
        now = fr[i - 1] == k               # visible at frame k itself
        out.append((LT.phrase(lv, OT.REFS[ref][0]), LT.detail(lv, ref, ep.records[k]["obj"][ref] if now else None)))
    return out


def subsequence(a, b):
    it = iter(b.split(" "))
    return all(w in it for w in a.split(" "))


def nested(dd):
    """L2 / L3 / L4 of one frame: same objects, same order, each level only adds its fields."""
    d2, d3, d4 = dd["OB2"], dd["OB3"], dd["OB4"]
    if not (d2["instruction"] == d3["instruction"] == d4["instruction"] and d2["refs"] == d3["refs"] == d4["refs"]):
        return False
    if any(d is not None for _, d in d2["entries"] + d3["entries"]):
        return False
    return all(subsequence(p2, p3) and p3 == p4 for (p2, _), (p3, _), (p4, _) in zip(d2["entries"], d3["entries"],
                                                                                        d4["entries"]))


def frame_check(rng, n=4000):
    """The orientation rule is relative to gravity (the world vertical): invariant under a turn about the vertical and equal to
    an independent angle computation; returns (checked, violations)."""
    bad = checked = 0
    for _ in range(n):
        asset = rng.choice(sorted(LT.UP_AXIS))
        r = random_rotation(rng)
        yaw = rng.uniform(0, 2 * math.pi)
        c, s_ = math.cos(yaw), math.sin(yaw)
        rz = [c, -s_, 0.0, s_, c, 0.0, 0.0, 0.0, 1.0]
        r2 = [round(sum(rz[3 * i + k] * r[3 * k + j] for k in range(3)), 6) for i in range(3) for j in range(3)]
        j = LT.UP_AXIS[asset]
        up_z = sum(r[3 * 2 + k] * (1.0 if k == j else 0.0) for k in range(3))     # (R e_j)_z, the world-vertical component
        ang = math.degrees(math.acos(max(-1.0, min(1.0, up_z))))
        if abs(ang - 45.0) < 0.05 or abs(ang - 135.0) < 0.05:
            continue                                                              # the boundary band is not compared
        want = "upright" if ang < 45 else ("upside down" if ang > 135 else "lying on its side")
        checked += 1
        if LT.orientation(asset, r) != want or LT.orientation(asset, r2) != want:
            bad += 1
    return checked, bad


def added_text(text, ins):
    """The text ADDED to the instruction: everything from ". Objects: " on, with the exact detail words the module writes at L4
    (", upright;" ...) removed. The instruction is never part of it. None when the text is not the instruction byte for byte
    (= C[0]) followed by nothing or by the object field."""
    if not text.startswith(ins):
        return None
    body = text[len(ins):]
    if body and not body.startswith(LT.PREFIX):
        return None
    for det in DETAILS:
        body = body.replace(", " + det + ";", ";").replace(", " + det + ".", ".")
    return body


def forbidden(body):
    """The independent lists on an added text: FORBIDDEN_PHRASES, FORBIDDEN_IDS, a digit or an underscore."""
    low = body.lower()
    hits = [p for p in FORBIDDEN_PHRASES if p in low]
    hits += [i for i in FORBIDDEN_IDS if i in low]
    hits += re.findall(r"[\d_]", low)[:1]
    return hits


def spatial_hits(text, ins):
    """Every spatial hit of a text, scanning ONLY the text added to the instruction ins: the module's own SPATIAL_WORDS (and a
    digit / underscore, LT.spatial_violations), FORBIDDEN_PHRASES and FORBIDDEN_IDS. [] = clean. A text that is not the
    instruction byte for byte followed by the object field is a hit of its own."""
    body = added_text(text, ins)
    if body is None:
        return ["text is not the instruction + the object field"]
    return list(LT.spatial_violations(body)) + forbidden(body)


def occluded_copy(rec):
    """The records of an episode with every task object hidden for windows of frames (some with a few pixels only), so that
    the dynamic attributes of a hidden object and the unlocking threshold are exercised on every episode:
      early window  the last object is first observed at frame 12; the others are hidden for a while after the first frames
      late window   (r2) every object (also the only object of a single-object task) is hidden again after it has been seen,
                    frames 20 + 9i .. 27 + 9i: seen-but-hidden-now frames, where a live read of the occluded object or a
                    remembered last-seen pose / state would change a text"""
    ins = rec["instruction"]
    out = dict(rec)
    recs = [dict(f, vis=dict(f["vis"])) for f in rec["records"]]
    refs = OT.TASK_REFS[ins]
    for i, ref in enumerate(refs):
        ent = OT.VIS_ENTITY[ins][ref]
        early = range(0, min(len(recs), 12)) if i == len(refs) - 1 else range(3 + 2 * i, min(len(recs), 11 + 2 * i))
        late = range(20 + 9 * i, min(len(recs), 28 + 9 * i))
        for k in list(early) + list(late):
            recs[k]["vis"][ent] = [0, 0] if k % 2 == 0 else [7, 9]          # hidden, or a few pixels only (< 20)
    out["records"] = recs
    return out


def hidden_now(ep):
    """(frames, entries) of an episode: the (frame, task object) entries at which an object that carries an orientation / state
    ('object' / 'state' refs) was observed at an earlier frame and is NOT observed now -- the entries OB4 writes without a
    detail -- and the number of frames with at least one. These are the frames at which a live read of the occluded object or a
    remembered last-seen value changes a text (summed over the corpus: the manifest's entries_written_without_a_detail_at_OB4)."""
    ins = ep.instruction
    ent = OT.VIS_ENTITY[ins]
    frames, entries = set(), 0
    for ref in OT.TASK_REFS[ins]:
        if OT.REFS[ref][1] not in ("object", "state"):
            continue
        seen = False
        for k in range(ep.n):
            if ep.vis[k][ent[ref]]:
                seen = True
            elif seen:
                frames.add(k)
                entries += 1
    return len(frames), entries


def consider_selftest_row(cand, ep, rec, order):
    """Self-test candidates: per task the episode with the most natural seen-but-hidden-now entries (ties: the earlier one)."""
    score = hidden_now(ep)[1]
    best = cand.get(ep.instruction)
    if best is None or score > best[0]:
        cand[ep.instruction] = (score, order, rec)


def pick_selftest_rows(cand, n):
    """The n tasks with the most natural seen-but-hidden-now entries (ties: corpus order), one episode each."""
    return [c[2] for c in sorted(cand.values(), key=lambda c: (-c[0], c[1]))[:n]]


def mutated_memories():
    """Wrong generators the audit must catch: name -> (memory class, render patch or None)."""
    class Live(OB.ObjectMemory):        # reads the live value of an occluded object
        def update(self, frame):
            super().update(frame)
            self.now = {r: OB._copy(frame["obj"][r]) for r in self.refs if r in self.seen}

    class LastSeen(OB.ObjectMemory):    # remembers the last observed pose / state (history instead of now)
        def update(self, frame):
            last = dict(getattr(self, "last", {}))
            super().update(frame)
            last.update(self.now)
            self.last = last
            self.now = {r: OB._copy(last[r]) for r in self.refs if r in self.seen and r in last}

    class Early(OB.ObjectMemory):       # unlocks the whole entry before the object has been observed
        def update(self, frame):
            super().update(frame)
            self.seen = set(self.refs)

    class Few(OB.ObjectMemory):         # unlocks with a few pixels (>= 1 px instead of >= 20)
        def update(self, frame):
            self.k += 1
            self.now = {}
            for ref in self.refs:
                if max(frame["vis"][self.entity[ref]]) >= 1:
                    self.seen.add(ref)
                    self.first_k.setdefault(ref, self.k)
                    self.now[ref] = OB._copy(frame["obj"][ref])
    return {"live read of an occluded object": Live, "last-seen pose / state kept as history": LastSeen,
            "entry unlocked before the object is observed": Early, "entry unlocked with a few pixels": Few}


def selftest(rows, rng):
    """Every mutation must be caught by the checks of this audit (H-src expectations from the visibility rows, H-rec value
    perturbation, spatial words), the correct generator must pass them. rows: [exact w8 records with 'obj']."""
    res = {}
    caught = collections.Counter()
    base_bad = 0
    good = OB.ObjectMemory
    render_entries = LT.render_entries
    used = collections.Counter()          # what the rows offer the mutations: seen-but-hidden-now frames / entries
    for rec in rows:
        rec2 = occluded_copy(rec)
        ep = A.LIBEpisode(rec2, lt, T)
        ins = ep.instruction
        used["frames"] += ep.n
        hn = hidden_now(ep)                                    # after the synthetic windows (what the mutations are run on)
        used["hidden_now_frames"] += hn[0]
        used["hidden_now_entries"] += hn[1]
        nat = hidden_now(A.LIBEpisode(rec, lt, T))             # the unmodified records
        used["natural_hidden_now_frames"] += nat[0]
        used["natural_hidden_now_entries"] += nat[1]
        ent = OT.VIS_ENTITY[ins]
        seen_frames = {ref: [k for k in range(ep.n) if ep.vis[k][ent[ref]]] for ref in OT.TASK_REFS[ins]}
        for name, cls in [("correct generator", good)] + sorted(mutated_memories().items()):
            OB.ObjectMemory = cls
            try:
                full, _ = texts(ins, ep.records)
                pert, _ = texts(ins, perturb_obj(ep, rng))
            finally:
                OB.ObjectMemory = good
            src = sum(1 for lv in LEVELS for k in range(ep.n)
                      if list(LT.check_text(lv, full[lv][k])["entries"]) != expected(ep, lv, k, seen_frames))
            rec_diff = sum(1 for lv in LEVELS for k in range(ep.n) if pert[lv][k] != full[lv][k])
            if name == "correct generator":
                base_bad += src + rec_diff
            else:
                caught[name] += src + rec_diff
        # text-level mutations: a relation word / a region name in the added text
        for name, patch in (("relation word in the added text", " near the plate"), ("region name in the added text",
                                                                                      " flat_stove_1_cook_region")):
            LT.render_entries = lambda i, es, _p=patch: render_entries(i, es)[:-1] + _p + "." if es else i
            try:
                t = LT.render("L3", ins, OB.episode_objects(ins, ep.records)[ep.n - 1])
                try:
                    LT.check_text("L3", t)
                    flagged_module = False
                except LT.DecodeError:
                    flagged_module = True
                body = added_text(t, ins)
                flagged_indep = body is None or bool(forbidden(body))
            finally:
                LT.render_entries = render_entries
            caught[name] += int(flagged_module and flagged_indep)
    res["correct generator violations"] = base_bad
    res["caught"] = dict(caught)
    # what the rows offered: seen-but-hidden-now frames (after the synthetic windows) and the same in the unmodified records
    res["rows"] = len(rows)
    res["tasks"] = len({r["instruction"] for r in rows})
    res.update({k: used[k] for k in ("frames", "hidden_now_frames", "hidden_now_entries", "natural_hidden_now_frames",
                                     "natural_hidden_now_entries")})
    # a mutation must be caught at least once; the live-read / last-seen mutations can only differ at hidden-now entries
    res["ok"] = base_bad == 0 and used["hidden_now_entries"] > 0 and all(caught[n] > 0 for n in list(mutated_memories()) + [
        "relation word in the added text", "region name in the added text"])
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--records", type=Path, nargs="+", required=True, help="w8 replay record directories (preference order)")
    p.add_argument("--objinfo", type=Path, required=True, help="objinfo replay record directory")
    p.add_argument("--per-task", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rows", type=Path, help="observability_audit-style result rows (default: <out>.rows.json)")
    p.add_argument("--episodes", default="", help="comma list of corpus episode indices (tests)")
    p.add_argument("--selftest", type=int, default=0, metavar="N",
                   help="also run the audit on N episodes with deliberately wrong generators (live read, last-seen history, "
                        "early unlock, few-pixel unlock, relation word, region name): each must be caught")
    p.add_argument("--skip-release", action="store_true", help="tests only: no release tables (--release may be the source "
                   "release); the release-rows and table-string checks are skipped")
    a = p.parse_args()
    rng = random.Random(a.seed)
    rel = a.release
    m = json.loads((rel / "manifest.json").read_text())
    episodes = sorted(json.loads((rel / "episodes.json").read_text()), key=lambda e: e["start"])
    tables = {} if a.skip_release else {lv: (json.loads((rel / ("prompts-%s.json" % lv)).read_text()),
                                             np.load(rel / ("prompts-%s.npy" % lv), mmap_mode="r")) for lv in ALL}
    state = np.load(rel / "state.npy", mmap_mode="r")
    per, picked = collections.Counter(), []
    want = {int(x) for x in a.episodes.split(",") if x}
    for e in episodes:
        if want and e["episode_index"] not in want:
            continue
        if per[e["instruction"]] < a.per_task:
            per[e["instruction"]] += 1
            picked.append(e)
    tot = collections.Counter()
    examples = []
    agg = A.Agg()
    cand = {}              # self-test rows: instruction -> (natural hidden-now entries, corpus order, record)

    def ex(item):
        if len(examples) < 30:
            examples.append(item)

    chk, bad_frame = frame_check(random.Random(a.seed + 1))
    tot["frame: rotations checked"] = chk
    tot["frame:violations"] = bad_frame
    tot["table:problems"] = len(LT.check_table())
    # the violation counters exist at 0 from the start, so that a result shows that the scans ran
    for lv in LEVELS:
        for kind in ("module", "independent", "episode"):
            tot["spatial:%s:%s" % (kind, lv)] += 0
    # spatial scan of every table string: the module's check (decode + its SPATIAL_WORDS) and spatial_hits on the ADDED text only
    for lv in (LEVELS if tables else ()):
        for s in tables[lv][0]:
            try:
                d = LT.check_text(lv, s)
            except LT.DecodeError as err:
                tot["spatial:module:" + lv] += 1
                ex({"check": "spatial module", "level": lv, "text": s, "error": str(err)})
                continue
            bad = spatial_hits(s, d["instruction"])
            if bad:
                tot["spatial:independent:" + lv] += 1
                ex({"check": "spatial independent", "level": lv, "text": s, "hits": bad})
        tot["info: table strings scanned for spatial words (added text only), " + lv] = len(tables[lv][0])   # a count, not a violation
    for lv in (STEP_LEVELS if tables else ()):
        for s in tables[lv][0]:
            try:
                SP.decode(lv, s)
            except SP.DecodeError as err:
                tot["facts:table:" + lv] += 1
                ex({"check": "table decode", "level": lv, "text": s, "error": str(err)})
    for e in picked:
        rec = None
        for d in a.records:
            p_ = d / ("episode_%06d.w8.json.gz" % e["episode_index"])
            if p_.is_file():
                r = json.loads(gzip.decompress(p_.read_bytes()))
                if all(r.get(k, "0/1").split("/")[0] == r.get(k, "0/1").split("/")[1]
                       for k in ("ann_match", "state_match", "image_match")):
                    rec = r
                    break
        new = json.loads(gzip.decompress((a.objinfo / ("episode_%06d.obj.json.gz" % e["episode_index"])).read_bytes()))
        if rec is None or new.get("error") or new["frames"] != rec["frames"]:
            tot["no_exact_record"] += 1
            continue
        for k, f in enumerate(rec["records"]):
            f["obj"] = new["obj"][k]
        ep = A.LIBEpisode(rec, lt, T)
        ins = ep.instruction
        ent = OT.VIS_ENTITY[ins]
        if a.selftest:
            consider_selftest_row(cand, ep, rec, e["start"])
        tot["info: seen-but-hidden-now task-object entries with an orientation / state (all episodes)"] += hidden_now(ep)[1]
        tot["episodes"] += 1
        tot["frames"] += ep.n
        bad = collections.Counter()
        full, objs = texts(ins, ep.records)
        seen_frames = {ref: [k for k in range(ep.n) if ep.vis[k][ent[ref]]] for ref in OT.TASK_REFS[ins]}
        # release rows
        for lv in (LEVELS if tables else ()):
            s, ix = tables[lv]
            d = sum(full[lv][k] != s[int(ix[e["start"] + k])] for k in range(ep.n))
            bad["release:" + lv] += d
            agg.add("LIBERO", GEN, lv, "all", ep.suite, "release rows", ep.id, frames=ep.n, units=ep.n, violations=d)
        # facts + H-src + spatial per episode text
        src_bad = collections.Counter()
        for k in range(ep.n):
            dd = {}
            for lv in LEVELS:
                t = full[lv][k]
                try:
                    d = LT.check_text(lv, t)
                    dd[lv] = d
                except LT.DecodeError as err:
                    bad["facts:" + lv] += 1
                    ex({"check": "facts", "episode": ep.id, "frame": k, "level": lv, "text": t, "error": str(err)})
                    continue
                if d["entries"] != tuple(LT.entries(lv, ins, objs[k])):
                    bad["facts:" + lv] += 1
                    ex({"check": "facts", "episode": ep.id, "frame": k, "level": lv, "text": t})
                want_e = expected(ep, lv, k, seen_frames)
                if list(d["entries"]) != want_e:
                    src_bad[lv] += 1
                    if src_bad[lv] <= 1:
                        ex({"check": "H-src", "episode": ep.id, "frame": k, "level": lv, "text": t, "expected": want_e})
                    first_seen_wrong = [r for r in d["refs"] if not seen_frames[r] or seen_frames[r][0] > k]
                    if first_seen_wrong:
                        src_bad["listed_before_observed:" + lv] += 1
                if spatial_hits(t, ins):             # the added text only; the text must start with the instruction (C[0])
                    bad["spatial:episode:" + lv] += 1
            if len(dd) == 3 and not nested(dd):
                bad["nested"] += 1
                ex({"check": "nested", "episode": ep.id, "frame": k, "texts": [full[lv][k] for lv in LEVELS]})
        for lv in LEVELS:
            agg.add("LIBERO", GEN, lv, "all (decoded entries == record objects)", ep.suite, "facts", ep.id, frames=ep.n,
                    units=ep.n, violations=bad["facts:" + lv])
            agg.add("LIBERO", GEN, lv, "objects observed so far (visibility rows, bisect)", ep.suite, "H-src", ep.id,
                    frames=ep.n, units=ep.n, violations=src_bad[lv])
            agg.add("LIBERO", GEN, lv, "no relation / region word in the added text", ep.suite, "spatial", ep.id,
                    frames=ep.n, units=ep.n, violations=bad["spatial:episode:" + lv])
            bad["H-src:" + lv] += src_bad[lv]
            bad["H-src:listed_before_observed:" + lv] += src_bad["listed_before_observed:" + lv]
        tot["H-src units"] += ep.n * len(LEVELS)
        # ST1 / RP2: the observed annotation path of v5
        eef = [[float(v) for v in state[e["start"] + k, :3]] for k in range(ep.n)]
        sfull, sfx = step_texts(ins, ep.records, eef)
        sbad = collections.Counter()
        for lv in STEP_LEVELS:
            if tables:
                s_, ix = tables[lv]
                d = sum(sfull[lv][k] != s_[int(ix[e["start"] + k])] for k in range(ep.n))
                sbad["release:" + lv] += d
                agg.add("LIBERO", GEN, lv, "all", ep.suite, "release rows", ep.id, frames=ep.n, units=ep.n, violations=d)
        held_boundary = []
        for k, f in enumerate(ep.records):
            for lv in STEP_LEVELS:
                try:
                    d = SP.decode(lv, sfull[lv][k])
                except SP.DecodeError as err:
                    sbad["facts:" + lv] += 1
                    ex({"check": "facts", "episode": ep.id, "frame": k, "level": lv, "text": sfull[lv][k], "error": str(err)})
                    continue
                if (lv == "ST1" and d["step"] != sfx[k]["step"]) or (lv == "RP2" and d["remaining"] != sfx[k]["remaining"]):
                    sbad["facts:" + lv] += 1
            # H-src ST1: the producer's choice from remembered positions (the v5 audit's reference for A1-A3)
            rem, never = A.lib_remembered_ann(ep, k)
            sel, sub = A.lib_select(lt, ins, rem, f["eef_world"])
            if not (sel is not None and lt.TASKS[ins][3][sel][1] in never):
                g = lt.TASKS[ins][3]
                verb = ((sub.split(" ", 1)[0] if len(g[sel]) == 3 else SP.UNARY_VERB[g[sel][0].lower()])
                        if sel is not None else "release")
                tot["H-src:ST1 units"] += 1
                if sfx[k]["step"] != (sel, verb):
                    sbad["H-src:ST1"] += 1
                    ex({"check": "H-src step", "episode": ep.id, "frame": k, "want": [sel, verb], "text": sfull["ST1"][k]})
            # H-src RP2: goals with a hidden entity carry the predicate they had when last visible (audit_ladder_formats)
            for i, goal in enumerate(ep.goals):
                ents = [x for x in goal[1:] if x in ep.vis[k]]
                if all(ep.vis[k][x] for x in ents):
                    continue
                tot["H-src:RP2 units"] += 1
                lvs = [ep.last_visible(x, k) for x in ents]
                k0 = None if any(v is None for v in lvs) else min(v for v, x in zip(lvs, ents) if not ep.vis[k][x])
                done_now = i not in sfx[k]["remaining"]
                if k0 is None or ep.records[k0]["ann"]["current_predicates"][i] != done_now:
                    held_boundary.append(k)
        if held_boundary:
            tot["H-src:RP2 boundary frames"] += len(held_boundary)
            tot["H-src:RP2 boundary episodes"] += 1
            if ep.id not in KNOWN_PROGRESS_BOUNDARY:
                sbad["H-src:RP2"] += len(held_boundary)
                ex({"check": "H-src plan", "episode": ep.id, "frames": held_boundary[:8]})
            else:
                ex({"check": "known boundary (as v5 L5)", "episode": ep.id, "frames": held_boundary})
        for lv in STEP_LEVELS:
            agg.add("LIBERO", GEN, lv, "all (decoded facts == observed annotation facts)", ep.suite, "facts", ep.id,
                    frames=ep.n, units=ep.n, violations=sbad["facts:" + lv])
            agg.add("LIBERO", GEN, lv, "step: producer choice from remembered positions" if lv == "ST1" else
                    "plan: goal progress of hidden entities (as L5)", ep.suite, "H-src", ep.id, frames=ep.n, units=ep.n,
                    violations=sbad["H-src:" + lv])
        # T-rec
        cuts = sorted({0, ep.n - 1} | {rng.randrange(0, ep.n) for _ in range(5)})
        trec = collections.Counter()
        for t_ in cuts:
            part, _ = texts(ins, ep.records[:t_ + 1])
            spart, _ = step_texts(ins, ep.records[:t_ + 1], eef[:t_ + 1])
            for lv in LEVELS:
                trec[lv] += sum(1 for k in range(t_ + 1) if part[lv][k] != full[lv][k])
            for lv in STEP_LEVELS:
                trec[lv] += sum(1 for k in range(t_ + 1) if spart[lv][k] != sfull[lv][k])
        for lv in ALL:
            bad["T-rec:" + lv] += trec[lv]
            agg.add("LIBERO", GEN, lv, "all", ep.suite, "T-rec", ep.id, frames=ep.n, units=len(cuts), violations=trec[lv])
        # H-rec: hidden goal-entity positions replaced at random (the producer's choice is NOT recomputed from them)
        spert, _ = step_texts(ins, perturb_positions(ep, rng), eef)
        for lv in STEP_LEVELS:
            diff = [k for k in range(ep.n) if spert[lv][k] != sfull[lv][k]]
            bad["H-rec:pos:" + lv] += len(diff)
            agg.add("LIBERO", GEN, lv, "all", ep.suite, "H-rec:hidden positions", ep.id, frames=ep.n, units=ep.n,
                    violations=len(diff), example={"episode": ep.id, "frame": diff[0], "a": sfull[lv][diff[0]],
                                                   "b": spert[lv][diff[0]]} if diff else None)
        for key, v in sbad.items():
            bad[key] += v
        # H-rec: unobserved values
        pert, _ = texts(ins, perturb_obj(ep, rng, tot))
        for lv in LEVELS:
            diff = [k for k in range(ep.n) if pert[lv][k] != full[lv][k]]
            bad["H-rec:obj:" + lv] += len(diff)
            agg.add("LIBERO", GEN, lv, "all", ep.suite, "H-rec:unobserved object values", ep.id, frames=ep.n, units=ep.n,
                    violations=len(diff), example={"episode": ep.id, "frame": diff[0], "a": full[lv][diff[0]],
                                                   "b": pert[lv][diff[0]]} if diff else None)
        # info: what the observed-so-far rule does
        tot["info: frames with fewer objects listed than task objects"] += sum(
            len(o) < len(OT.TASK_REFS[ins]) for o in objs)
        tot["info: frames without a listed object"] += sum(not o for o in objs)
        tot.update(bad)
    self_rows = pick_selftest_rows(cand, a.selftest)
    self_res = selftest(self_rows, random.Random(a.seed + 2)) if a.selftest else None
    if self_res is not None:
        tot["selftest:failed"] = int(not self_res["ok"])
        tot["info: self-test rows"] = self_res["rows"]
        tot["info: self-test frames with a seen-but-hidden-now task object (after the synthetic windows)"] = self_res[
            "hidden_now_frames"]
        tot["info: self-test seen-but-hidden-now entries (after the synthetic windows)"] = self_res["hidden_now_entries"]
        tot["info: self-test seen-but-hidden-now entries in the unmodified records"] = self_res["natural_hidden_now_entries"]
        print("LADDER_OBJINFO_SELFTEST " + json.dumps(self_res))
    zero = [k for k in tot if k.startswith(("release:", "facts:", "T-rec:", "H-rec:obj:", "H-rec:pos:", "H-src:", "spatial:",
                                            "nested", "frame:violations", "table:problems", "selftest:failed"))
            and not k.startswith(("H-src units", "H-src:ST1 units", "H-src:RP2 units", "H-src:RP2 boundary"))]
    ok = all(tot[k] == 0 for k in zero) and tot["episodes"] > 0 and tot["no_exact_record"] == 0
    out = {"release": str(rel), "release_gate": m.get("release_gate"), "ok": ok, "totals": dict(tot), "examples": examples,
           "selftest": self_res,
           "levels": list(ALL),
           "code_sha256": {"ladder_text_objinfo.py": LT.module_sha256(), "ladder_text_stepplan.py": SP.module_sha256(), "objinfo_obs.py": OB.module_sha256(),
                           "objinfo_tasks.py": OT.module_sha256(), "libero_appearance.json": LT.table_sha256(),
                           "audit_ladder_objinfo.py": A.sha_file(__file__),
                           "observability_audit.py": A.sha_file(SCRIPTS / "audit" / "observability_audit.py")}}
    a.out.write_text(json.dumps(out, indent=1))
    A.write_result(a.rows or a.out.with_suffix(".rows.json"), {"version": A.VERSION, "subcommand": "audit_ladder_objinfo",
                                                              "release": str(rel), "episodes": tot["episodes"]}, agg)
    print(("LADDER_OBJINFO_AUDIT_PASS " if ok else "LADDER_OBJINFO_AUDIT_FAIL ") + json.dumps(dict(tot)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
