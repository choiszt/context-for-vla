#!/usr/bin/env python3
"""Observability checks of the LIBERO format levels L5J / L5B / L3J / L3B (ladder_text_formats, rendered from the
w8_libero_obs observed annotations as v5's L5), with the episode / visibility / perturbation helpers of
scripts/audit/observability_audit.py (Context-for-VLA, 2026-10-26; the experiment record; the checks of
audit_ladder_v5.py, with its substring H-src test replaced by the decoders). v5's L5 (plain text) runs through every
check beside them as the reference.

Per episode (records equal to the corpus on every frame; gripper rows from the release's state.npy):
  release     the release holds exactly these texts (L5 = v5's table, the format levels = the new tables)
  T-rec       truncation: the texts of records[:t+1] equal the first t+1 texts of the whole episode (7 cut points)
  H-rec:pos   the current position / projection of every hidden goal entity replaced at random (the producer's choice NOT
              recomputed from them): every text unchanged
  H-rec:strict observability_audit.lib_perturb (hidden entities also dropped from 'held', fixture states flipped, the
              choice recomputed): v5 reads held objects and fixture states from the corpus annotation, so L5 may change;
              the check is that every format still decodes to the facts of the perturbed L5 on every frame (violations)
              and how many frames change (info, equal for every level)
  H-src       decode every text (ladder_text_formats.decode) and compare each stated fact with the record:
                relation  a goal pair with a hidden entity: the fact equals the one computed from remembered positions
                          (observability_audit.lib_remembered_ann; never seen -> 'outside the front image')
                fixture / progress / holding  observability_audit.lib_check_ladder's effective rules on the decoded
                          facts; the counts must equal L5's (the gated v5 release: fixture 0, progress the 4.2 boundary
                          case, holding 0) -- the formats state the same facts
  facts       decode(L5) == decode(L5J) == decode(L5B) == ladder_text_formats.facts(record) on every frame; L3J / L3B
              decode to the instruction
Writes --out (totals, examples) and --rows (observability_audit result rows, mergeable with its `report`).
  audit_ladder_formats.py --release datasets/ladder-20260926-v6-formats --records DIR ... [--per-task 1000] --out R.json
"""
import argparse
import collections
import copy
import gzip
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "audit"))
import numpy as np  # noqa: E402
import ladder_text as lt  # noqa: E402
import ladder_text_formats as F  # noqa: E402
import w8_libero_obs as O  # noqa: E402
import w8_libero_text as T  # noqa: E402
import observability_audit as A  # noqa: E402

LEVELS = ("L5",) + F.LEVELS
STATE = ("L5",) + F.STATE_LEVELS
GEN = "ladder-text-formats-v1 (w8-libero-observed-annotation-v1)"


def texts(instruction, records, eef_rows):
    """{level: [text per frame]} and the facts per frame, from the observed annotation (the release builder's path)."""
    mem = O.ObservedMemory(instruction)
    out = {lv: [] for lv in LEVELS}
    fx = []
    task = {lv: F.render(lv, instruction) for lv in F.TASK_LEVELS}
    for k, f in enumerate(records):
        mem.update(f)
        ann = mem.annotation(f, eef_rows[k], f.get("eef_world"))
        facts = F.facts(instruction, ann)
        fx.append(facts)
        out["L5"].append(lt.render("L5", instruction, ann))
        for lv in F.STATE_LEVELS:
            out[lv].append(F.render_facts(lv, facts))
        for lv in F.TASK_LEVELS:
            out[lv].append(task[lv])
    return out, fx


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


class Dec:
    def __init__(self):
        self.cache = {}

    def __call__(self, level, text):
        key = (level, text)
        if key not in self.cache:
            self.cache[key] = F.decode(level, text)
        return self.cache[key]


def scene_fact(facts, a, b):
    hit = [x for x in facts["scene"] if x[0] in ("rel", "out") and x[1:3] == (a, b)]
    return hit[0] if len(hit) == 1 else None


def unary_fact(facts, e):
    hit = [x for x in facts["scene"] if x[0] == "state" and x[1] == e]
    return hit[0][2] if len(hit) == 1 else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--records", type=Path, nargs="+", required=True)
    p.add_argument("--per-task", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rows", type=Path, help="observability_audit-style result rows (default: <out>.rows.json)")
    a = p.parse_args()
    rng = random.Random(a.seed)
    rel = a.release
    m = json.loads((rel / "manifest.json").read_text())
    episodes = sorted(json.loads((rel / "episodes.json").read_text()), key=lambda e: e["start"])
    state = np.load(rel / "state.npy", mmap_mode="r")
    tables = {lv: (json.loads((rel / ("prompts-%s.json" % lv)).read_text()), np.load(rel / ("prompts-%s.npy" % lv),
                                                                                    mmap_mode="r")) for lv in LEVELS}
    per, picked = collections.Counter(), []
    for e in episodes:
        if per[e["instruction"]] < a.per_task:
            per[e["instruction"]] += 1
            picked.append(e)
    tot = collections.Counter()
    examples = []
    agg = A.Agg()
    dec = Dec()

    def ex(item):
        if len(examples) < 30:
            examples.append(item)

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
        if rec is None:
            tot["no_exact_record"] += 1
            continue
        ep = A.LIBEpisode(rec, lt, T)
        ins = ep.instruction
        eef = [[float(v) for v in state[e["start"] + k, :3]] for k in range(ep.n)]
        full, fx = texts(ins, ep.records, eef)
        tot["episodes"] += 1
        tot["frames"] += ep.n
        bad = collections.Counter()
        # release rows and facts
        for lv in LEVELS:
            s, ix = tables[lv]
            d = sum(full[lv][k] != s[int(ix[e["start"] + k])] for k in range(ep.n))
            bad["release:" + lv] += d
            agg.add("LIBERO", GEN, lv, "all", ep.suite, "release rows", ep.id, frames=ep.n, units=ep.n, violations=d)
        for k in range(ep.n):
            for lv in STATE:
                if dec(lv, full[lv][k]) != fx[k]:
                    bad["facts:" + lv] += 1
                    ex({"check": "facts", "episode": ep.id, "frame": k, "level": lv, "text": full[lv][k]})
            for lv in F.TASK_LEVELS:
                if dec(lv, full[lv][k]) != {"instruction": ins}:
                    bad["facts:" + lv] += 1
        for lv in LEVELS:
            agg.add("LIBERO", GEN, lv, "all (decoded facts == record facts)", ep.suite, "facts", ep.id, frames=ep.n,
                    units=ep.n, violations=bad["facts:" + lv])
        # T-rec
        cuts = sorted({0, ep.n - 1} | {rng.randrange(0, ep.n) for _ in range(5)})
        trec = collections.Counter()
        for t in cuts:
            part, _ = texts(ins, ep.records[:t + 1], eef[:t + 1])
            for lv in LEVELS:
                trec[lv] += sum(1 for k in range(t + 1) if part[lv][k] != full[lv][k])
        for lv in LEVELS:
            bad["T-rec:" + lv] += trec[lv]
            agg.add("LIBERO", GEN, lv, "all", ep.suite, "T-rec", ep.id, frames=ep.n, units=len(cuts), violations=trec[lv])
        # H-rec: hidden positions
        pert, _ = texts(ins, perturb_positions(ep, rng), eef)
        for lv in LEVELS:
            diff = [k for k in range(ep.n) if pert[lv][k] != full[lv][k]]
            bad["H-rec:pos:" + lv] += len(diff)
            agg.add("LIBERO", GEN, lv, "all", ep.suite, "H-rec:hidden positions", ep.id, frames=ep.n, units=ep.n,
                    violations=len(diff), example={"episode": ep.id, "frame": diff[0], "a": full[lv][diff[0]],
                                                   "b": pert[lv][diff[0]]} if diff else None)
        # H-rec: strict (lib_perturb): format-independence of what changes
        strict, sfx = texts(ins, A.lib_perturb(ep, lt, rng), eef)
        for lv in LEVELS:
            tot["H-rec:strict changed frames (info):" + lv] += sum(strict[lv][k] != full[lv][k] for k in range(ep.n))
        for k in range(ep.n):
            want = dec("L5", strict["L5"][k])
            if want != sfx[k]:
                bad["H-rec:strict:L5 facts"] += 1
            for lv in F.STATE_LEVELS:
                if dec(lv, strict[lv][k]) != want:
                    bad["H-rec:strict:" + lv] += 1
                    ex({"check": "H-rec:strict facts", "episode": ep.id, "frame": k, "level": lv})
        for lv in F.STATE_LEVELS:
            agg.add("LIBERO", GEN, lv, "all (decoded facts == perturbed L5 facts)", ep.suite, "H-rec:strict", ep.id,
                    frames=ep.n, units=ep.n, violations=bad["H-rec:strict:" + lv])
        # H-src on decoded facts
        held_since = {}
        units = collections.Counter()
        for k, f in enumerate(ep.records):
            rem, never = A.lib_remembered_ann(ep, k)
            decoded = {lv: dec(lv, full[lv][k]) for lv in STATE}
            ann = f["ann"]
            for i, goal in enumerate(ep.goals):
                if len(goal) == 3:
                    a_, b_ = goal[1:]
                    if ep.vis[k][a_] and ep.vis[k][b_]:
                        continue
                    units["relation"] += 1
                    if a_ in never or b_ in never:
                        want = ("out", a_, b_)
                    else:
                        uv = rem["policy_uv"]
                        want = (("rel", a_, b_, lt.relation(uv[a_], uv[b_]))
                                if all(0 <= v <= 1 for v in list(uv[a_]) + list(uv[b_])) else ("out", a_, b_))
                    for lv in STATE:
                        if scene_fact(decoded[lv], a_, b_) != want:
                            bad["H-src:relation:" + lv] += 1
                            ex({"check": "H-src relation", "episode": ep.id, "frame": k, "level": lv, "want": want,
                                "text": full[lv][k]})
                else:
                    e_ = goal[1]
                    if ep.vis[k][e_]:
                        continue
                    units["fixture"] += 1
                    lv0 = ep.last_visible(e_, k)
                    seen = None if lv0 is None else lt._unary_value(ep.records[lv0]["ann"], e_)
                    for lv in STATE:
                        if seen is None or unary_fact(decoded[lv], e_) != seen:
                            bad["H-src:fixture:" + lv] += 1
            for i, goal in enumerate(ep.goals):
                ents = [x for x in goal[1:] if x in ep.vis[k]]
                if all(ep.vis[k][x] for x in ents):
                    continue
                units["progress"] += 1
                lvs = [ep.last_visible(x, k) for x in ents]
                k0 = None if any(v is None for v in lvs) else min(v for v, x in zip(lvs, ents) if not ep.vis[k][x])
                for lv in STATE:
                    now = tuple(goal) in decoded[lv]["done"]
                    if k0 is None or ep.records[k0]["ann"]["current_predicates"][i] != now:
                        bad["H-src:progress:" + lv] += 1
                        if lv == "L5J":
                            ex({"check": "H-src progress (as L5)", "episode": ep.id, "frame": k, "goal": goal,
                                "last_seen_frame": k0})
            for h in ann["held"]:
                if h not in held_since or held_since[h][1] != k - 1:
                    held_since[h] = (k, k)
                else:
                    held_since[h] = (held_since[h][0], k)
            for lv in STATE:
                for h in decoded[lv]["holding"]:
                    if lv == "L5":
                        units["holding"] += 1
                    if ep.vis[k].get(h, True):
                        continue
                    k0 = held_since.get(h, (k, k))[0]
                    if not any(ep.vis[j].get(h, True) for j in range(max(0, k0 - 10), k + 1)):
                        bad["H-src:holding:" + lv] += 1
            held_since = {h: v for h, v in held_since.items() if h in ann["held"]}
        for field in ("relation", "fixture", "progress", "holding"):
            tot["H-src:%s units" % field] += units[field]
            for lv in STATE:
                agg.add("LIBERO", GEN, lv, field + " (decoded)", ep.suite, "H-src", ep.id, frames=ep.n,
                        units=units[field], violations=bad["H-src:%s:%s" % (field, lv)])
        tot.update(bad)
    zero = [k for k in tot if k.startswith(("release:", "facts:", "T-rec:", "H-rec:pos:", "H-src:relation:"))
            or k.startswith("H-rec:strict:")]
    same_as_l5 = {f: {lv: tot["H-src:%s:%s" % (f, lv)] for lv in STATE} for f in ("fixture", "progress", "holding")}
    ok = (all(tot[k] == 0 for k in zero) and tot["episodes"] > 0 and tot["no_exact_record"] == 0
          and all(len(set(v.values())) == 1 for v in same_as_l5.values())
          and len({tot["H-rec:strict changed frames (info):" + lv] for lv in STATE}) == 1)
    out = {"release": str(rel), "release_gate": m.get("release_gate"), "ok": ok, "totals": dict(tot),
           "same_as_L5": same_as_l5, "examples": examples, "levels": list(LEVELS),
           "code_sha256": {"ladder_text_formats.py": F.module_sha256(), "w8_libero_obs.py": O.module_sha256(),
                           "audit_ladder_formats.py": A.sha_file(__file__),
                           "observability_audit.py": A.sha_file(SCRIPTS / "audit" / "observability_audit.py")}}
    a.out.write_text(json.dumps(out, indent=1))
    A.write_result(a.rows or a.out.with_suffix(".rows.json"), {"version": A.VERSION, "subcommand":
                   "audit_ladder_formats", "release": str(rel), "episodes": tot["episodes"]}, agg)
    print(("LADDER_FORMATS_AUDIT_PASS " if ok else "LADDER_FORMATS_AUDIT_FAIL ") + json.dumps(dict(tot)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
