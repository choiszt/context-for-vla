#!/usr/bin/env python3
"""Summary numbers for the asset-label report (Mac; python3 only).

  analyze_labels.py --merge DIR --labels DIR [--superseded DIR] --out FILE

Reads asset_labels.jsonl (merge output) and the raw per-pass replies; writes label_counts.json with: calls per pass
(valid / failed / attempts / retries), latency and token statistics, statuses, review counts, final colour and
material distributions, policy-view legibility by visible-pixel bin, and the evaluation-relevant subset coverage.
"""
import argparse
import collections
import glob
import json
import os
import statistics


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(a.merge, "asset_labels.jsonl"))]
    out = {"rows": len(rows), "status": collections.Counter(r["status"] for r in rows)}
    calls = {}
    for sub in ("pass1", "pass2", "pass1_superseded"):
        d = os.path.join(a.labels, sub)
        if not os.path.isdir(d):
            continue
        ok = [json.load(open(f)) for f in glob.glob(os.path.join(d, "*.json"))]
        failed = [json.load(open(f)) for f in glob.glob(os.path.join(d, "_failed", "*.json"))]
        att = sum(len(x["attempts"]) for x in ok) + sum(len(x["attempts"]) for x in failed)
        lat = [x["attempts"][-1]["latency_s"] for x in ok]
        tok = [x["attempts"][-1]["usage"].get("tokens_used") for x in ok if x["attempts"][-1]["usage"].get("tokens_used")]
        times = sorted(x["labeled_at"] for x in ok)
        calls[sub] = {"valid": len(ok), "failed_assets": len(failed), "calls_total": att,
                      "retries": att - len(ok) - len(failed), "normalized": sum(any(t.get("normalized") for t in x["attempts"]) for x in ok),
                      "latency_median_s": statistics.median(lat) if lat else None, "latency_p90_s": pct(lat, 0.9),
                      "tokens_used_median": statistics.median(tok) if tok else None, "tokens_used_sum": sum(tok),
                      "first": times[0] if times else None, "last": times[-1] if times else None}
    out["calls"] = calls
    out["review"] = {"assets": sum(1 for r in rows if r.get("human_review")),
                     "reasons": collections.Counter(x.split(":")[0] if not x.startswith("persistent") else x
                                                    for r in rows for x in (r.get("human_review") or []))}
    fin = [r["final"] for r in rows if r.get("final")]
    out["final_primary_colour"] = collections.Counter(f["dominant_colors"][0] for f in fin)
    out["final_primary_material"] = collections.Counter(f["materials"][0] for f in fin)
    out["phrase_missing"] = sum(1 for f in fin if not f.get("phrase"))
    bins = [(0, 50), (50, 100), (100, 200), (200, 400), (400, 10 ** 9)]
    leg = {}
    for lo, hi in bins:
        sel = [r for r in rows if r.get("final", {}).get("policy_view") and r["render"].get("scene_visible_px") is not None
               and lo <= r["render"]["scene_visible_px"] < hi]
        if sel:
            leg["%d-%s" % (lo, hi if hi < 10 ** 9 else "")] = {
                "n": len(sel),
                "category_clear": round(sum(r["final"]["policy_view"]["category"] == "clear" for r in sel) / len(sel), 3),
                "colour_clear": round(sum(r["final"]["policy_view"]["dominant_color"] == "clear" for r in sel) / len(sel), 3),
                "category_unrecognizable": round(sum(r["final"]["policy_view"]["category"] == "unrecognizable"
                                                     for r in sel) / len(sel), 3)}
    out["policy_view_by_visible_px"] = leg
    by_env = collections.defaultdict(collections.Counter)
    for r in rows:
        by_env["%s/%s" % (r["env"], r["kind"])][r["status"]] += 1
    out["status_by_env_kind"] = by_env
    ev = [r for r in rows if r["env"] == "libero" or (r["env"] == "robocasa" and r["kind"] == "object"
                                                       and r.get("eval_task_category"))]
    out["eval_relevant_subset"] = {"assets": len(ev), "labeled": sum(1 for r in ev if r.get("final")),
                                   "status": collections.Counter(r["status"] for r in ev)}
    json.dump(out, open(a.out, "w"), indent=1, default=dict)
    print(json.dumps(out, indent=1, default=dict)[:6000])


if __name__ == "__main__":
    main()
