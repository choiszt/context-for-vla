#!/usr/bin/env python3
"""Observability checks of the LIBERO intrinsic-property level PROP = C[0,9] (ladder_text_prop: PropMemory over the visibility
rows, then render), with the episode helpers of scripts/audit/observability_audit.py (Context-for-VLA, 2026-11-16;
project notes; the checks of audit_ladder_objinfo.py for a text that has static attributes only).

Per episode (the w8 records equal to the corpus on every frame; the generator reads their 'vis' rows only):
  release   the release rows equal the texts rendered here
  facts     check_text(text) (template, the task's own entries in task order, canonical form, wording rules) returns the
            entries of the observed objects, on every frame
  T-rec     truncation: the texts of records[:t+1] equal the first t+1 texts of the whole episode (7 cut points)
  H-rec     everything the cameras did not observe replaced at random: at every frame where a goal entity is not visible its
            world position and image position (ann world_xyz / policy_uv), an invented rotation / state record frame['obj']
            for every task object hidden at that frame, and the visibility rows of the goal entities that belong to no task
            object (table regions): every text unchanged
  H-src     an independent re-derivation from the raw visibility rows (>= 20 px recomputed from the pixel counts, bisect over
            the frames each task object was visible, no memory object) and an independent read of the lookup file (json, not
            the module's cache; the classes of ladder_text_objinfo.CATEGORY): the text lists exactly the task objects visible
            at some frame <= t, in task order, each "the <class> <p1>, <p2>"; listed_before_observed counts the frames with an
            entry before its object's first visible frame
  spatial   no relation / position / region word, digit or underscore in the text ADDED to the instruction (the text must
            start with the instruction byte for byte, i.e. with C[0]): the module's check and independent lists
            (FORBIDDEN_PHRASES / FORBIDDEN_IDS of audit_ladder_objinfo.py, copied; colour and material words of C[0,8] in
            the property phrases), on every string of the table and on every episode text
  ob2       the entries name the same task objects, in the same order, as OB2 of the gated ladder-20260926-v6-objinfo on the
            same row (the C[0,8] text written from the same visibility rule)
Self-test (--selftest N): deliberately wrong generators must each be caught at least once, the correct generator never:
  listed before the object is observed (every task object from frame 0), unlocked with a few pixels (>= 1 px instead of
  >= 20), listed from the projected position (simulator state: the object's image position inside the image, segmentation
  ignored), forgotten when hidden (only the objects visible now), a wrong table lookup (every class given the properties of
  another class), a relation word and a region name in the added text. Rows: the first episode of each of the first N tasks,
  with synthetic occlusion windows (occluded_copy of audit_ladder_objinfo.py: the last task object is first observed at frame
  12, every object hidden again after it was seen; hidden = 0 px or a few pixels < 20), so that every mutation has frames to
  differ on.
Writes --out (totals, examples, self-test) and --rows (observability_audit result rows).
  audit_ladder_prop.py --release datasets/ladder-20260926-v8-prop --records DIR ... [--per-task 1000] [--selftest 40] --out R.json
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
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
import ladder_text_objinfo as LO  # noqa: E402  (read only: CATEGORY, the gated OB2 decoder, the C[0,8] word lists)
import ladder_text_prop as LP  # noqa: E402
import objinfo_tasks as OT  # noqa: E402
import w8_libero_text as T  # noqa: E402
import observability_audit as A  # noqa: E402

LEVEL = "PROP"
GEN = "ladder-text-prop-v1 (PropMemory: visibility rows only)"
V6 = Path(("$CVLA_ROOT/datasets/ladder-20260926-v6-objinfo").replace("$CVLA_ROOT", CVLA_ROOT))
MIN_PX = 20
# independent lists of what the added text must never contain (audit_ladder_objinfo.py's, copied)
FORBIDDEN_PHRASES = ("left of", "right of", "above", "below", "near", "outside", "front image", "front of", "top of",
                     "next to", "between", "behind", "region", "compartment of", "area", "in the ", "on the ", "of the ")
FORBIDDEN_IDS = tuple(sorted(set(lt.NAMES) | set(OT.ENTITY_REF) | set(OT.REFS)))
APPEARANCE_WORDS = frozenset(LO.COLOR_BASES) | frozenset(LO.MATERIALS)
ALLOWED = ("turned on and off", "switched on and off")
CLASS_NAMES = sorted(set(LO.CATEGORY.values()), key=len, reverse=True)


def raw_visible(v):
    """The visibility rule recomputed from the pixel counts of one row (independent of w8_libero_text.visible)."""
    return v[0] < 0 or max(v[0], v[1]) >= MIN_PX


def independent_table():
    data = json.loads(LP.TABLE.read_text())
    return {c: tuple(e["properties"]) for c, e in data["classes"].items()}


def texts(instruction, records):
    """[text per frame] and [observed refs per frame] (the release builder's path)."""
    mem = LP.PropMemory(instruction)
    out, objs = [], []
    for f in records:
        mem.update(f)
        o = mem.objects()
        objs.append(o)
        out.append(LP.render(LEVEL, instruction, o))
    return out, objs


def seen_frames_of(ep):
    ins = ep.instruction
    ent = OT.VIS_ENTITY[ins]
    return {ref: [k for k in range(ep.n) if raw_visible(ep.records[k]["vis"][ent[ref]])] for ref in OT.TASK_REFS[ins]}


def expected(ins, k, seen_frames, tab):
    out = []
    for ref in OT.TASK_REFS[ins]:
        if bisect.bisect_right(seen_frames[ref], k) == 0:
            continue                                   # never visible up to frame k: not mentioned
        cls = LO.CATEGORY[OT.REFS[ref][0]]
        p1, p2 = tab[cls]
        out.append("the %s %s, %s" % (cls, p1, p2))
    return out


def added_text(text, ins):
    """The text ADDED to the instruction (from ". Properties: " on), or None when the text is not the instruction byte for
    byte followed by nothing or by the property field."""
    if not text.startswith(ins):
        return None
    body = text[len(ins):]
    if body and not body.startswith(LP.PREFIX):
        return None
    return body


def forbidden(body):
    """The independent lists on an added text: FORBIDDEN_PHRASES, FORBIDDEN_IDS, a digit or an underscore, and the colour /
    material words of C[0,8] in the property phrases (the class names, e.g. "orange juice", are not property phrases)."""
    low = body.lower()
    for p in ALLOWED:
        low = low.replace(p, " ")
    hits = [p for p in FORBIDDEN_PHRASES if p in low]
    hits += [i for i in FORBIDDEN_IDS if i in low]
    hits += re.findall(r"[\d_]", low)[:1]
    inner = low[len(LP.PREFIX):].rstrip(".") if low.startswith(LP.PREFIX.lower()) else low
    for item in (inner.split("; ") if inner else []):
        head = next((c for c in CLASS_NAMES if item.startswith("the %s " % c)), None)
        rest = item[len("the %s " % head):] if head else item
        hits += sorted({w for w in re.findall(r"[a-z]+", rest) if w in APPEARANCE_WORDS or w in LO.SPATIAL_WORDS})
    return hits


def spatial_hits(text, ins):
    body = added_text(text, ins)
    if body is None:
        return ["text is not the instruction + the property field"]
    return list(LP.spatial_violations(body)) + forbidden(body)


def perturb_hidden(ep, rng, counter=None):
    """Copy of the records with everything the cameras did not observe at a frame replaced at random: the positions of hidden
    goal entities, an invented 'obj' record for every hidden task object, and the visibility rows of the entities that belong
    to no task object."""
    ins = ep.instruction
    ent = OT.VIS_ENTITY[ins]
    loose = [e for e in ep.entities if OT.ENTITY_REF.get(e, "?") is None]
    out = []
    for k, f in enumerate(ep.records):
        g = copy.copy(f)
        ann = copy.deepcopy(f["ann"])
        for e in ep.entities:
            if ep.vis[k][e]:
                continue
            ann["world_xyz"][e] = [ann["world_xyz"][e][0] + rng.uniform(-0.2, 0.2),
                                   ann["world_xyz"][e][1] + rng.uniform(-0.2, 0.2), ann["world_xyz"][e][2]]
            ann["policy_uv"][e] = [rng.uniform(-0.2, 1.2), rng.uniform(-0.2, 1.2)]
            if counter is not None:
                counter["info: hidden goal-entity positions replaced in H-rec"] += 1
        g["ann"] = ann
        obj = dict(f.get("obj") or {})
        for ref in OT.TASK_REFS[ins]:
            if not ep.vis[k][ent[ref]]:
                asset, kind, src = OT.REFS[ref]
                obj[ref] = (rng.choice(OT.STATE_VALUES[src[1]]) if kind == "state" else
                            [round(rng.uniform(-1, 1), 6) for _ in range(9)])
        g["obj"] = obj
        if loose:
            g["vis"] = dict(f["vis"])
            for e in loose:
                g["vis"][e] = [rng.choice([0, 3, 25, 400]), rng.choice([0, 7, 40])]
        out.append(g)
    return out


def occluded_copy(rec):
    """audit_ladder_objinfo.occluded_copy: every task object hidden for windows of frames (hidden = 0 px or a few pixels):
    early window  the last object is first observed at frame 12; the others are hidden for a while after the first frames
    late window   every object hidden again after it was seen, frames 20 + 9i .. 27 + 9i"""
    ins = rec["instruction"]
    out = dict(rec)
    recs = [dict(f, vis=dict(f["vis"])) for f in rec["records"]]
    refs = OT.TASK_REFS[ins]
    for i, ref in enumerate(refs):
        ent = OT.VIS_ENTITY[ins][ref]
        early = range(0, min(len(recs), 12)) if i == len(refs) - 1 else range(3 + 2 * i, min(len(recs), 11 + 2 * i))
        late = range(20 + 9 * i, min(len(recs), 28 + 9 * i))
        for k in list(early) + list(late):
            recs[k]["vis"][ent] = [0, 0] if k % 2 == 0 else [7, 9]
    out["records"] = recs
    return out


def mutated_memories():
    """Wrong generators the audit must catch: name -> memory class."""
    class Early(LP.PropMemory):          # every task object listed from frame 0, before it is observed
        def update(self, frame):
            super().update(frame)
            for r in self.refs:
                self.seen.add(r)
                self.first_k.setdefault(r, self.k)

    class Few(LP.PropMemory):            # unlocked with a few pixels (>= 1 px instead of >= 20)
        def update(self, frame):
            self.k += 1
            for ref in self.refs:
                if ref not in self.seen and max(frame["vis"][self.entity[ref]]) >= 1:
                    self.seen.add(ref)
                    self.first_k[ref] = self.k

    class Projected(LP.PropMemory):      # listed from the simulator's image position, segmentation ignored
        def update(self, frame):
            self.k += 1
            for ref in self.refs:
                uv = frame["ann"]["policy_uv"][self.entity[ref]]
                if ref not in self.seen and all(0 <= float(x) <= 1 for x in uv):
                    self.seen.add(ref)
                    self.first_k[ref] = self.k

    class Forget(LP.PropMemory):         # only the objects visible now (no history)
        def update(self, frame):
            self.k += 1
            self.seen = {r for r in self.refs if T.visible(frame, self.entity[r])}
            for r in self.seen:
                self.first_k.setdefault(r, self.k)
    return {"listed before the object is observed": Early, "unlocked with a few pixels": Few,
            "listed from the projected position (simulator state)": Projected, "forgotten when hidden (no history)": Forget}


def rotated_table():
    """Every class given the properties of the next class (a wrong table lookup)."""
    t = LP.table()
    names = sorted(t)
    return {c: dict(t[c], properties=list(t[names[(i + 1) % len(names)]]["properties"])) for i, c in enumerate(names)}


def episode_violations(ep, rng, tab):
    """(H-src violations, H-rec differing frames) of the current generator on one episode."""
    ins = ep.instruction
    sf = seen_frames_of(ep)
    full, _ = texts(ins, ep.records)
    pert, _ = texts(ins, perturb_hidden(ep, rng))
    src = 0
    for k in range(ep.n):
        try:
            got = list(LP.check_text(LEVEL, full[k])["entries"])
        except LP.DecodeError:
            src += 1
            continue
        src += got != expected(ins, k, sf, tab)
    return src, sum(1 for k in range(ep.n) if pert[k] != full[k])


def selftest(rows, rng):
    res, caught, used = {}, collections.Counter(), collections.Counter()
    base_bad = 0
    tab = independent_table()
    good = LP.PropMemory
    for rec in rows:
        ep = A.LIBEpisode(occluded_copy(rec), lt, T)
        ins = ep.instruction
        used["frames"] += ep.n
        used["frames_with_a_task_object_not_yet_observed"] += sum(
            1 for k in range(ep.n) if len(LP.episode_objects(ins, ep.records)[k]) < len(OT.TASK_REFS[ins]))
        for name, cls in [("correct generator", good)] + sorted(mutated_memories().items()):
            LP.PropMemory = cls
            try:
                src, recd = episode_violations(ep, rng, tab)
            finally:
                LP.PropMemory = good
            if name == "correct generator":
                base_bad += src + recd
            else:
                caught[name] += src + recd
        # a wrong table lookup: the module's own decoder reads the same wrong table, the independent H-src does not
        saved = dict(LP._TABLE)
        LP._TABLE.clear()
        LP._TABLE.update(rotated_table())
        try:
            src, recd = episode_violations(ep, rng, tab)
        finally:
            LP._TABLE.clear()
            LP._TABLE.update(saved)
        caught["wrong table lookup (another class's properties)"] += src + recd
        # text-level mutations: a relation word / a region name in the added text
        render_entries = LP.render_entries
        for name, patch in (("relation word in the added text", " near the plate"),
                            ("region name in the added text", " flat_stove_1_cook_region")):
            LP.render_entries = lambda i, es, _p=patch: render_entries(i, es)[:-1] + _p + "." if es else i
            try:
                t = LP.render(LEVEL, ins, LP.episode_objects(ins, ep.records)[ep.n - 1])
                try:
                    LP.check_text(LEVEL, t)
                    flagged_module = False
                except LP.DecodeError:
                    flagged_module = True
                body = added_text(t, ins)
                flagged_indep = body is None or bool(forbidden(body))
            finally:
                LP.render_entries = render_entries
            caught[name] += int(flagged_module and flagged_indep)
    names = list(mutated_memories()) + ["wrong table lookup (another class's properties)", "relation word in the added text",
                                        "region name in the added text"]
    res["correct generator violations"] = base_bad
    res["caught"] = {n: caught[n] for n in names}
    res["rows"] = len(rows)
    res["tasks"] = len({r["instruction"] for r in rows})
    res.update(dict(used))
    res["ok"] = base_bad == 0 and used["frames_with_a_task_object_not_yet_observed"] > 0 and all(caught[n] > 0 for n in names)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--records", type=Path, nargs="+", required=True, help="w8 replay record directories (preference order)")
    p.add_argument("--per-task", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rows", type=Path, help="observability_audit-style result rows (default: <out>.rows.json)")
    p.add_argument("--episodes", default="", help="comma list of corpus episode indices (tests)")
    p.add_argument("--selftest", type=int, default=0, metavar="N", help="also run the mutation self-test on N tasks")
    p.add_argument("--skip-release", action="store_true", help="tests only: no release table (--release may be v5)")
    a = p.parse_args()
    rng = random.Random(a.seed)
    rel = a.release
    m = json.loads((rel / "manifest.json").read_text())
    episodes = sorted(json.loads((rel / "episodes.json").read_text()), key=lambda e: e["start"])
    table = None if a.skip_release else (json.loads((rel / "prompts-PROP.json").read_text()),
                                         np.load(rel / "prompts-PROP.npy", mmap_mode="r"))
    ob2 = (json.loads((V6 / "prompts-OB2.json").read_text()), np.load(V6 / "prompts-OB2.npy", mmap_mode="r"))
    if A.sha_file(V6 / "episodes.json") != A.sha_file(rel / "episodes.json"):
        raise SystemExit("ladder-20260926-v6-objinfo has other rows")
    tab = independent_table()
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
    first_of_task = {}

    def ex(item):
        if len(examples) < 30:
            examples.append(item)

    tot["table:problems"] = len(LP.check_table())
    tot["table:classes differ from ladder_text_objinfo.CATEGORY"] = int(LP.CLASS != LO.CATEGORY)
    for kind in ("module", "independent", "episode"):
        tot["spatial:%s:%s" % (kind, LEVEL)] += 0
    for kind in ("release", "facts", "T-rec", "H-rec", "H-src", "H-src:listed_before_observed", "ob2"):
        tot["%s:%s" % (kind, LEVEL)] += 0           # the violation counters exist at 0, so a result shows the checks ran
    tot["info: hidden goal-entity positions replaced in H-rec"] += 0
    for s in (table[0] if table else ()):
        try:
            d = LP.check_text(LEVEL, s)
        except LP.DecodeError as err:
            tot["spatial:module:" + LEVEL] += 1
            ex({"check": "spatial module", "text": s, "error": str(err)})
            continue
        bad = spatial_hits(s, d["instruction"])
        if bad:
            tot["spatial:independent:" + LEVEL] += 1
            ex({"check": "spatial independent", "text": s, "hits": bad})
    if table:
        tot["info: table strings scanned (added text only)"] = len(table[0])
    dec_ob2 = {}
    for e in picked:
        rec = None
        for d in a.records:
            p_ = d / ("episode_%06d.w8.json.gz" % e["episode_index"])
            if p_.is_file():
                r = json.loads(gzip.decompress(p_.read_bytes()))
                if r.get("error") is None and all(r.get(k, "0/1").split("/")[0] == r.get(k, "0/1").split("/")[1]
                                                  for k in ("ann_match", "state_match", "image_match")):
                    rec = r
                    break
        if rec is None or rec["frames"] != e["frames"]:
            tot["no_exact_record"] += 1
            continue
        first_of_task.setdefault(rec["instruction"], rec)
        ep = A.LIBEpisode(rec, lt, T)
        ins = ep.instruction
        tot["episodes"] += 1
        tot["frames"] += ep.n
        bad = collections.Counter()
        full, objs = texts(ins, ep.records)
        sf = seen_frames_of(ep)
        # release rows
        if table:
            s_, ix = table
            d = sum(full[k] != s_[int(ix[e["start"] + k])] for k in range(ep.n))
            bad["release:" + LEVEL] += d
            agg.add("LIBERO", GEN, LEVEL, "all", ep.suite, "release rows", ep.id, frames=ep.n, units=ep.n, violations=d)
        # facts + H-src + spatial + ob2 per frame
        src_bad = collections.Counter()
        for k in range(ep.n):
            t = full[k]
            try:
                d = LP.check_text(LEVEL, t)
            except LP.DecodeError as err:
                bad["facts:" + LEVEL] += 1
                ex({"check": "facts", "episode": ep.id, "frame": k, "text": t, "error": str(err)})
                continue
            if d["entries"] != tuple(LP.entries(ins, objs[k])):
                bad["facts:" + LEVEL] += 1
                ex({"check": "facts", "episode": ep.id, "frame": k, "text": t})
            want_e = expected(ins, k, sf, tab)
            if list(d["entries"]) != want_e:
                src_bad[LEVEL] += 1
                if src_bad[LEVEL] <= 1:
                    ex({"check": "H-src", "episode": ep.id, "frame": k, "text": t, "expected": want_e})
            if [r for r in d["refs"] if not sf[r] or sf[r][0] > k]:
                src_bad["listed_before_observed"] += 1
            if spatial_hits(t, ins):
                bad["spatial:episode:" + LEVEL] += 1
            o2 = ob2[0][int(ob2[1][e["start"] + k])]
            if o2 not in dec_ob2:
                dec_ob2[o2] = LO.check_text("OB2", o2)
            if dec_ob2[o2]["instruction"] != ins or dec_ob2[o2]["refs"] != d["refs"]:
                bad["ob2:" + LEVEL] += 1
                ex({"check": "ob2", "episode": ep.id, "frame": k, "prop": t, "ob2": o2})
        bad["H-src:" + LEVEL] += src_bad[LEVEL]
        bad["H-src:listed_before_observed:" + LEVEL] += src_bad["listed_before_observed"]
        for check, v in (("facts", bad["facts:" + LEVEL]), ("H-src", src_bad[LEVEL]),
                         ("spatial", bad["spatial:episode:" + LEVEL]), ("ob2 objects", bad["ob2:" + LEVEL])):
            agg.add("LIBERO", GEN, LEVEL, "all", ep.suite, check, ep.id, frames=ep.n, units=ep.n, violations=v)
        tot["H-src units"] += ep.n
        # T-rec
        cuts = sorted({0, ep.n - 1} | {rng.randrange(0, ep.n) for _ in range(5)})
        trec = 0
        for t_ in cuts:
            part, _ = texts(ins, ep.records[:t_ + 1])
            trec += sum(1 for k in range(t_ + 1) if part[k] != full[k])
        bad["T-rec:" + LEVEL] += trec
        agg.add("LIBERO", GEN, LEVEL, "all", ep.suite, "T-rec", ep.id, frames=ep.n, units=len(cuts), violations=trec)
        # H-rec
        pert, _ = texts(ins, perturb_hidden(ep, rng, tot))
        diff = [k for k in range(ep.n) if pert[k] != full[k]]
        bad["H-rec:" + LEVEL] += len(diff)
        agg.add("LIBERO", GEN, LEVEL, "all", ep.suite, "H-rec:unobserved values", ep.id, frames=ep.n, units=ep.n,
                violations=len(diff), example={"episode": ep.id, "frame": diff[0], "a": full[diff[0]], "b": pert[diff[0]]}
                if diff else None)
        tot["info: frames with fewer objects listed than task objects"] += sum(
            len(o) < len(OT.TASK_REFS[ins]) for o in objs)
        tot["info: frames without a listed object"] += sum(not o for o in objs)
        tot.update(bad)
    self_rows = [first_of_task[i] for i in sorted(first_of_task)][:a.selftest]
    self_res = selftest(self_rows, random.Random(a.seed + 2)) if a.selftest else None
    if self_res is not None:
        tot["selftest:failed"] = int(not self_res["ok"])
        tot["info: self-test rows"] = self_res["rows"]
        print("LADDER_PROP_SELFTEST " + json.dumps(self_res))
    zero = [k for k in tot if k.startswith(("release:", "facts:", "T-rec:", "H-rec:", "H-src:", "spatial:", "ob2:",
                                            "table:", "selftest:failed"))]
    ok = all(tot[k] == 0 for k in zero) and tot["episodes"] > 0 and tot["no_exact_record"] == 0 and (
        not a.selftest or self_res["ok"])
    out = {"release": str(rel), "release_gate": m.get("release_gate"), "ok": ok, "totals": dict(tot), "examples": examples,
           "selftest": self_res, "levels": [LEVEL],
           "code_sha256": {"ladder_text_prop.py": LP.module_sha256(), "libero_properties.json": LP.table_sha256(),
                           "objinfo_tasks.py": OT.module_sha256(), "w8_libero_text.py": T.module_sha256(),
                           "audit_ladder_prop.py": A.sha_file(__file__),
                           "observability_audit.py": A.sha_file(SCRIPTS / "audit" / "observability_audit.py")}}
    a.out.write_text(json.dumps(out, indent=1))
    A.write_result(a.rows or a.out.with_suffix(".rows.json"), {"version": A.VERSION, "subcommand": "audit_ladder_prop",
                                                              "release": str(rel), "episodes": tot["episodes"]}, agg)
    print(("LADDER_PROP_AUDIT_PASS " if ok else "LADDER_PROP_AUDIT_FAIL ") + json.dumps(dict(tot)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
