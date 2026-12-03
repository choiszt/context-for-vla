#!/usr/bin/env python3
"""How much of the RoboCasa I+PM - I difference can the fixture-naming defect explain? (read-only, 2026-10-11)

Complete-basis episodes (alias_effect.cells_complete).  Three views, seeds as the replication unit:
  1. per-task I+PM - I (pooled over seeds) for every family: where do the affected tasks rank?
  2. pooled difference-in-differences over the six (family, data) cells: per seed (I+PM - I on affected7) -
     (I+PM - I on other9); t interval over all seed pairs, plus the cell-wise numbers.
  3. post-event attribution: the defect can only act on I+PM episodes that showed it, and only after it appeared.
     If, after the aliased event, the I+PM model would have done as well as the I model of the same seed did after
     the same event (P_I(success | event)), the defect cost exposed * (P_I - P_I+PM) successes; expressed in points
     of the 16-task success rate per seed (t interval over seeds).  Negative = the defect may have lowered I+PM.

usage: alias_attrib.py --episodes E.jsonl --rbbt R.jsonl --units-dir D --out OUT.json
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alias_effect as AE  # noqa: E402

CELLS = [("pi05", "d100"), ("pi05", "d025"), ("gr00t", "d100"), ("gr00t", "d025"), ("hy", "d100"), ("hy", "d025")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--rbbt", required=True)
    ap.add_argument("--units-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rbbt = {}
    for line in open(a.rbbt):
        x = json.loads(line)
        rbbt[(x["shard"], x["episode"])] = x
    data, _ = AE.cells_complete(a.units_dir, AE.load_rows(a.episodes, rbbt))
    out = {"per_task": {}, "did": {}, "attribution": {}}
    affected7 = set(AE.ALIAS_TASKS) | {AE.RBBT}
    pooled_did = []
    pooled_attr = []
    for fam, subset in CELLS:
        ipm, i_ = data.get((fam, subset, "I+PM"), {}), data.get((fam, subset, "I"), {})
        if not ipm or not i_:
            continue
        seeds = sorted(set(ipm) & set(i_))
        # 1. per task, pooled over common seeds
        per = {}
        for t in sorted({k[0] for s in seeds for k in ipm[s]}):
            n = sum(1 for s in seeds for k in ipm[s] if k[0] == t)
            si = sum(bool(r["success"]) for s in seeds for k, r in i_[s].items() if k[0] == t)
            sp = sum(bool(r["success"]) for s in seeds for k, r in ipm[s].items() if k[0] == t)
            per[t] = {"n": n, "I": 100.0 * si / n, "I+PM": 100.0 * sp / n, "diff": 100.0 * (sp - si) / n,
                      "affected": t in affected7}
        ranked = sorted(per, key=lambda t: per[t]["diff"])
        out["per_task"]["%s %s" % (fam, subset)] = {"seeds": seeds, "tasks": per, "rank_low_to_high": ranked}
        # 2. DiD per seed
        dids = []
        for s in seeds:
            def rate(cells, group):
                xs = [bool(r["success"]) for k, r in cells.items() if (k[0] in affected7) == group]
                return 100.0 * sum(xs) / len(xs)
            dids.append((rate(ipm[s], True) - rate(i_[s], True)) - (rate(ipm[s], False) - rate(i_[s], False)))
        pooled_did += dids
        out["did"]["%s %s" % (fam, subset)] = AE.tci(dids)
        # 3. post-event attribution per seed
        attrs, detail = [], collections.defaultdict(lambda: collections.Counter())
        for s in seeds:
            total = len(ipm[s])
            cost = 0.0
            for t in affected7:
                ev_i = [r for k, r in i_[s].items() if k[0] == t and (r.get("alias_field_chunks") or 0) > 0]
                ex_p = [r for k, r in ipm[s].items() if k[0] == t and (r.get("alias_prompt_chunks") or 0) > 0]
                if not ex_p:
                    continue
                p_i = (sum(bool(r["success"]) for r in ev_i) / len(ev_i)) if ev_i else None
                p_p = sum(bool(r["success"]) for r in ex_p) / len(ex_p)
                d = detail[t]
                d["exposed"] += len(ex_p)
                d["exposed_success"] += sum(bool(r["success"]) for r in ex_p)
                d["I_event"] += len(ev_i)
                d["I_event_success"] += sum(bool(r["success"]) for r in ev_i)
                if p_i is not None:
                    cost += len(ex_p) * (p_p - p_i)
            attrs.append(100.0 * cost / total)
        pooled_attr += attrs
        out["attribution"]["%s %s" % (fam, subset)] = {"points_of_16task_rate": AE.tci(attrs),
                                                       "per_task": {t: dict(v) for t, v in detail.items()}}
        print("== %s %s seeds %s" % (fam, subset, seeds))
        print("  per-task I+PM - I, lowest first: " + ", ".join(
            "%s%s %+.0f" % ("*" if per[t]["affected"] else "", t[:14], per[t]["diff"]) for t in ranked))
        print("  DiD affected7 - other9: %s" % AE.fmt(out["did"]["%s %s" % (fam, subset)]))
        print("  post-event attribution (points of the 16-task rate): %s" % AE.fmt(
            out["attribution"]["%s %s" % (fam, subset)]["points_of_16task_rate"]))
        for t, v in sorted(detail.items()):
            print("    %-20s I+PM exposed %3d (success %3d) | I reached event %3d (success %3d)" % (
                t, v["exposed"], v["exposed_success"], v["I_event"], v["I_event_success"]))
    out["pooled_did_all_cells"] = AE.tci(pooled_did)
    out["pooled_attribution_all_cells"] = AE.tci(pooled_attr)
    print("\npooled over cells: DiD %s | attribution %s" % (AE.fmt(out["pooled_did_all_cells"]),
                                                           AE.fmt(out["pooled_attribution_all_cells"])))
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
