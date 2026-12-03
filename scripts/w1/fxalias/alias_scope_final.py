#!/usr/bin/env python3
"""Exposure in the final own units (complete basis): per family x data x condition, episodes and policy queries whose
served prompt carried a defective fixture name (alias6: "init robot base ref"; RecycleBottlesByType: bare "counter").
usage: alias_scope_final.py --episodes E --rbbt R --units-dir D --out JSON"""
import argparse, collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alias_effect as AE
ap = argparse.ArgumentParser()
for k in ("--episodes", "--rbbt", "--units-dir", "--out"):
    ap.add_argument(k, required=True)
a = ap.parse_args()
rbbt = {}
for line in open(a.rbbt):
    x = json.loads(line); rbbt[(x["shard"], x["episode"])] = x
data, _ = AE.cells_complete(a.units_dir, AE.load_rows(a.episodes, rbbt))
out = {}
print("%-12s %-5s %5s %6s %6s %7s %8s %7s | per task (episodes with defect / episodes)" % (
    "family", "cond", "seeds", "eps", "eps_def", "%eps", "chunks", "%chunks"))
for (fam, sub, cond), seeds in sorted(data.items()):
    n = nd = ch = chd = 0
    per = collections.defaultdict(lambda: [0, 0])
    firsts = []
    for s, cells in seeds.items():
        for (t, e), r in cells.items():
            n += 1
            c = r.get("n_prompt_chunks") or 0
            d = r.get("alias_prompt_chunks") or 0
            ch += c; chd += d
            if d:
                nd += 1
                if r.get("alias_prompt_first") is not None and c:
                    firsts.append(r["alias_prompt_first"] / c)
            if t in AE.ALIAS_TASKS or t == AE.RBBT:
                per[t][0] += bool(d); per[t][1] += 1
    key = "%s %s %s" % (fam, sub, cond)
    out[key] = {"seeds": sorted(seeds), "episodes": n, "episodes_defect": nd, "chunks": ch, "chunks_defect": chd,
                "first_defect_chunk_frac_median": sorted(firsts)[len(firsts) // 2] if firsts else None,
                "min_first_frac": min(firsts) if firsts else None,
                "per_task": {t: v for t, v in per.items()}}
    if nd:
        print("%-12s %-5s %5d %6d %6d %6.1f%% %8d %6.1f%% | %s | first at %.0f%% of episode (median), earliest %.0f%%" % (
            fam + " " + sub, cond, len(seeds), n, nd, 100.0 * nd / n, ch, 100.0 * chd / ch,
            " ".join("%s %d/%d" % (t[:6], v[0], v[1]) for t, v in sorted(per.items())),
            100 * out[key]["first_defect_chunk_frac_median"], 100 * out[key]["min_first_frac"]))
json.dump(out, open(a.out, "w"), indent=1)
