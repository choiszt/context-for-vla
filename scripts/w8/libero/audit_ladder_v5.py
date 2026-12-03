#!/usr/bin/env python3
"""Observability checks of the ladder v5 texts (L4 / L5 / UPM / A1-A3 from w8_libero_obs observed annotations), with the
episode / visibility / perturbation helpers of scripts/audit/observability_audit.py (Context-for-VLA, 2026-10-18).

Per episode (records equal to the corpus on every frame; gripper rows from the release's state.npy):
  T-rec       truncation: the texts of records[:t+1] equal the first t+1 texts of the whole episode (7 cut points)
  H-rec:pos   the current position / projection of every hidden goal entity replaced at random (lib_perturb's position
              part, the producer's choice NOT recomputed from them -- v5 must not read them): every text unchanged
  H-src       every stated relation / action hint equals the one computed from remembered positions
              (observability_audit.lib_remembered_ann + lib_select) -- the audit's effective-violation rule
  v4-equal    on frames where every goal entity is visible, v5 equals the v4 text
Fixture states, goal predicates and held objects are the corpus annotation's in v5 as in v4 (the audit found 0 / 6 / 0
effective violations there); they are not perturbed here.
  audit_ladder_v5.py --release datasets/ladder-20260926-v5 --records DIR ... [--per-task 4] --out result.json
"""
import argparse
import collections
import copy
import gzip
import json
import random
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "audit"))
import numpy as np  # noqa: E402
import ladder_text as lt  # noqa: E402
import w8_libero_obs as O  # noqa: E402
import w8_libero_text as T  # noqa: E402
import observability_audit as A  # noqa: E402

LEVELS = O.LEVELS


def texts(instruction, records, eef_rows):
    return O.episode_texts(instruction, records, eef_rows, levels=LEVELS)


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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--records", type=Path, nargs="+", required=True)
    p.add_argument("--per-task", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rng = random.Random(a.seed)
    rel = a.release
    episodes = sorted(json.loads((rel / "episodes.json").read_text()), key=lambda e: e["start"])
    state = np.load(rel / "state.npy", mmap_mode="r")
    tables = {lv: (json.loads((rel / ("prompts-%s.json" % lv)).read_text()), np.load(rel / ("prompts-%s.npy" % lv),
                                                                                    mmap_mode="r")) for lv in LEVELS}
    v4 = Path(json.loads((rel / "manifest.json").read_text())["extends"]["release"])
    v4 = rel.parent / v4.name
    v4t = {lv: (json.loads((v4 / ("prompts-%s.json" % lv)).read_text()), np.load(v4 / ("prompts-%s.npy" % lv),
                                                                                 mmap_mode="r")) for lv in LEVELS}
    per, picked = collections.Counter(), []
    for e in episodes:
        if per[e["instruction"]] < a.per_task:
            per[e["instruction"]] += 1
            picked.append(e)
    tot = collections.Counter()
    examples = []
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
        full = texts(ins, ep.records, eef)
        tot["episodes"] += 1
        tot["frames"] += ep.n
        # the release holds exactly these texts
        for lv in LEVELS:
            s, ix = tables[lv]
            tot["release_rows_differ"] += sum(full[lv][k] != s[int(ix[e["start"] + k])] for k in range(ep.n))
        # T-rec
        cuts = sorted({0, ep.n - 1} | {rng.randrange(0, ep.n) for _ in range(5)})
        for t in cuts:
            part = texts(ins, ep.records[:t + 1], eef[:t + 1])
            for lv in LEVELS:
                bad = sum(1 for k in range(t + 1) if part[lv][k] != full[lv][k])
                tot["T-rec:" + lv] += bad
        # H-rec (positions of hidden entities)
        pert = texts(ins, perturb_positions(ep, rng), eef)
        for lv in LEVELS:
            bad = [k for k in range(ep.n) if pert[lv][k] != full[lv][k]]
            tot["H-rec:" + lv] += len(bad)
            if bad and len(examples) < 5:
                examples.append({"check": "H-rec", "episode": ep.id, "level": lv, "frame": bad[0],
                                 "a": full[lv][bad[0]], "b": pert[lv][bad[0]]})
        # H-src (the audit's effective rule) and v4-equal
        for k, f in enumerate(ep.records):
            rem, never = A.lib_remembered_ann(ep, k)
            all_vis = all(ep.vis[k][x] for x in ep.entities)
            for lv in LEVELS:
                if all_vis and full[lv][k] != v4t[lv][0][int(v4t[lv][1][e["start"] + k])]:
                    tot["v4-equal:" + lv] += 1
            for goal in ep.goals:
                if len(goal) != 3:
                    continue
                a_, b_ = goal[1:]
                if ep.vis[k][a_] and ep.vis[k][b_]:
                    continue
                tot["H-src:relation units"] += 1
                if a_ in never or b_ in never:
                    want = "%s or %s is outside the front image" % (lt.name(ins, a_), lt.name(ins, b_))
                else:
                    want = A.lib_pair_fact(lt, ins, rem, a_, b_)
                if want not in full["L4"][k]:
                    tot["H-src:relation"] += 1
                    if len(examples) < 10:
                        examples.append({"check": "H-src relation", "episode": ep.id, "frame": k, "want": want,
                                         "text": full["L4"][k]})
            sel, sub = A.lib_select(lt, ins, rem, f["eef_world"])
            if sel is not None and lt.TASKS[ins][3][sel][1] in never:
                continue   # the audit's reference would pick a never-seen target; v5 excludes it by design
            for lv in ("A1", "A2", "A3"):
                tot["H-src:hint units"] += 1
                ref = lt.render(lv, ins, dict(rem, selected_goal=sel, subtask=sub, eef_pos=eef[k]))
                if ref != full[lv][k]:
                    tot["H-src:hint"] += 1
                    if len(examples) < 12:
                        examples.append({"check": "H-src hint", "episode": ep.id, "frame": k, "level": lv,
                                         "ref": ref, "v5": full[lv][k]})
    bad_keys = [k for k in tot if k.split(":")[0] in ("T-rec", "H-rec", "v4-equal") or k in ("H-src:relation",
                                                                                            "H-src:hint",
                                                                                            "release_rows_differ")]
    ok = all(tot[k] == 0 for k in bad_keys) and tot["episodes"] > 0 and tot["no_exact_record"] == 0
    out = {"release": str(rel), "ok": ok, "totals": dict(tot), "examples": examples,
           "w8_libero_obs_sha256": O.module_sha256()}
    a.out.write_text(json.dumps(out, indent=1))
    print(("LADDER_V5_AUDIT_PASS " if ok else "LADDER_V5_AUDIT_FAIL ") + json.dumps(dict(tot)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
