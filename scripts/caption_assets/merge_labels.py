#!/usr/bin/env python3
"""Pass-2 selection, pass-1/pass-2 agreement and the final asset-label table (caption pipeline, the labelling LLM-only design).

  merge_labels.py select --labels DIR --assets A.jsonl[,...] --renders DIR --out DIR [--sample 0.2]
      -> OUT/pass1_checks.jsonl (simulator checks of every pass-1 label), OUT/pass2_ids.txt (asset + reasons):
         a deterministic 20 % random sample (sha256 of the asset id) plus every asset whose pass-1 label is
         low-confidence or has a 'conflict:*' flag against simulator facts (label_spec.sim_checks).
  merge_labels.py agree  --labels DIR --assets ... --renders DIR --out DIR
      -> OUT/agreement.json (field-level pass-1 vs pass-2 agreement: all / random sample / flagged, per env/kind,
         per category with >= 3 assets), OUT/human_review.jsonl
  merge_labels.py final  --labels DIR --assets ... --renders DIR --out DIR --render-manifests DIR
      -> OUT/asset_labels.jsonl (one row per asset), OUT/asset_labels.sha256

Colour agreement is strict (same words) and lenient (families gray~silver, yellow~gold, brown~beige, white~clear).
A pass-2 disagreement = the primary dominant colours differ even at family level and the dominant sets do not overlap,
or the material lists do not overlap. Disagreements and conflicts that persist in both passes go to human review.
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_spec as LS  # noqa: E402

FAMILY = {"silver": "gray", "gray": "gray", "gold": "yellow", "yellow": "yellow", "beige": "brown",
          "brown": "brown", "clear": "white", "white": "white"}
LEG_ORDER = {"clear": 2, "ambiguous": 1, "unrecognizable": 0}
SAMPLE_SALT = "pass2-sample-v1"


def fam(c):
    return FAMILY.get(c, c)


def jacc(a, b):
    a, b = set(a), set(b)
    return 1.0 if not a and not b else len(a & b) / float(len(a | b))


def in_sample(asset_id, frac):
    u = int(hashlib.sha256(("%s|%s" % (SAMPLE_SALT, asset_id)).encode()).hexdigest()[:12], 16) / float(16 ** 12)
    return u < frac


def load_assets(spec):
    rows = []
    for f in spec.split(","):
        rows += [json.loads(l) for l in open(f) if l.strip()]
    return rows


def load_label(labels, pass_no, aid):
    f = os.path.join(labels, "pass%d" % pass_no, aid + ".json")
    return json.load(open(f)) if os.path.exists(f) else None


def render_info(renders, r):
    adir = os.path.join(renders, r["env"], r["asset_id"])
    meta = json.load(open(os.path.join(adir, "meta.json"))) if os.path.exists(os.path.join(adir, "meta.json")) else {}
    scene = None
    if os.path.exists(os.path.join(adir, "scene.json")):
        scene = json.load(open(os.path.join(adir, "scene.json")))
    elif meta.get("scene"):
        scene = meta["scene"]
    return meta, scene


def compare(a, b):
    da, db = a["dominant_colors"], b["dominant_colors"]
    ma, mb = a["materials"], b["materials"]
    r = {"dominant_primary_strict": da[0] == db[0],
         "dominant_primary_family": fam(da[0]) == fam(db[0]),
         "dominant_set_strict": set(da) == set(db),
         "dominant_overlap_strict": bool(set(da) & set(db)),
         "material_primary": ma[0] == mb[0],
         "material_overlap": bool(set(ma) & set(mb)),
         "material_set": set(ma) == set(mb),
         "secondary_jaccard": jacc(a["secondary_colors"], b["secondary_colors"]),
         "shape_jaccard": jacc(a["shape"], b["shape"]),
         "shape_overlap": bool(set(a["shape"]) & set(b["shape"])),
         "parts_jaccard": jacc(a["parts"], b["parts"]),
         "matches_category": a["matches_category"] == b["matches_category"],
         "confidence": a["confidence"] == b["confidence"]}
    if "crop_legibility" in a and "crop_legibility" in b:
        ca, cb = a["crop_legibility"], b["crop_legibility"]
        r["crop_visible"] = ca["object_visible"] == cb["object_visible"]
        r["crop_category"] = ca["category"] == cb["category"]
        r["crop_color"] = ca["dominant_color"] == cb["dominant_color"]
    r["disagree_color"] = not (r["dominant_primary_family"] or r["dominant_overlap_strict"])
    r["disagree_material"] = not r["material_overlap"]
    r["agree_color_material"] = not (r["disagree_color"] or r["disagree_material"])
    return r


def summarize(rows):
    out = {"n": len(rows)}
    if not rows:
        return out
    keys = sorted({k for r in rows for k in r if not k.startswith("disagree_")})
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r]
        out[k] = round(sum(vals) / len(vals), 4) if vals else None
    out["n_disagree_color"] = sum(r["disagree_color"] for r in rows)
    out["n_disagree_material"] = sum(r["disagree_material"] for r in rows)
    out["n_disagree_any"] = sum(not r["agree_color_material"] for r in rows)
    return out


def oi(a, b):
    return [x for x in a if x in b]


def merge_pair(a, b):
    dom = oi(a["dominant_colors"], b["dominant_colors"]) or [a["dominant_colors"][0]]
    m = {"dominant_colors": dom,
         "secondary_colors": [c for c in oi(a["secondary_colors"], b["secondary_colors"]) if c not in dom],
         "materials": oi(a["materials"], b["materials"]) or [a["materials"][0]],
         "shape": oi(a["shape"], b["shape"]) or list(a["shape"]),
         "parts": oi(a["parts"], b["parts"]),
         "secondary_colors_any": sorted((set(a["secondary_colors"]) | set(b["secondary_colors"])) - set(dom)),
         "parts_any": sorted(set(a["parts"]) | set(b["parts"])),
         "matches_category": a["matches_category"] if a["matches_category"] == b["matches_category"] else "disputed"}
    if "crop_legibility" in a and "crop_legibility" in b:
        ca, cb = a["crop_legibility"], b["crop_legibility"]
        m["policy_view"] = {"object_visible": ca["object_visible"] and cb["object_visible"],
                            "category": min(ca["category"], cb["category"], key=LEG_ORDER.get),
                            "dominant_color": min(ca["dominant_color"], cb["dominant_color"], key=LEG_ORDER.get),
                            "rule": "less legible of the two passes"}
    return m


def single(a):
    m = {"dominant_colors": list(a["dominant_colors"]), "secondary_colors": list(a["secondary_colors"]),
         "materials": list(a["materials"]), "shape": list(a["shape"]), "parts": list(a["parts"]),
         "matches_category": a["matches_category"]}
    if "crop_legibility" in a:
        c = a["crop_legibility"]
        m["policy_view"] = {"object_visible": c["object_visible"], "category": c["category"],
                            "dominant_color": c["dominant_color"], "rule": "pass 1 only"}
    return m


def phrase_ok(phrase, colors):
    """A phrase may only use colour words present in the final colour lists, and no size words."""
    words = set(phrase.replace(",", " ").replace("-", " ").split())
    return (words & set(LS.COLORS)) <= set(colors) and not (words & set(LS.SIZE_WORDS))


def backend_map(manifest_dir):
    """asset -> render backend of its neutral views: dev-host shards (k of 2) = osmesa, job shards (k of 4) = egl."""
    out = {}
    for f in glob.glob(os.path.join(manifest_dir, "robocasa", "manifest-*.jsonl")):
        name = os.path.basename(f)
        if "scene" in name:
            continue
        be = "egl" if "of4" in name else "osmesa"
        for l in open(f):
            r = json.loads(l)
            if r.get("ok"):
                out[r["asset_id"]] = be
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["select", "agree", "final"])
    ap.add_argument("--labels", required=True)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--renders", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", type=float, default=0.2)
    ap.add_argument("--render-manifests", default="", help="dir with <env>/manifest-*.jsonl (render backends)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    assets = load_assets(a.assets)
    by_id = {r["asset_id"]: r for r in assets}

    if a.mode == "select":
        n_p1, sel = 0, []
        with open(os.path.join(a.out, "pass1_checks.jsonl"), "w") as f:
            for r in sorted(assets, key=lambda x: x["asset_id"]):
                p1 = load_label(a.labels, 1, r["asset_id"])
                if not p1:
                    continue
                n_p1 += 1
                meta, scene = render_info(a.renders, r)
                flags = LS.sim_checks(r, meta, p1["label"], scene)
                samp = in_sample(r["asset_id"], a.sample)
                conflicts = [x for x in flags if x.startswith("conflict:")]
                f.write(json.dumps({"asset_id": r["asset_id"], "flags": flags, "random_sample": samp}) + "\n")
                if samp or conflicts:
                    sel.append((r["asset_id"], (["sample"] if samp else []) + conflicts))
        with open(os.path.join(a.out, "pass2_ids.txt"), "w") as f:
            f.write("# asset_id reasons (pass-2 selection, %s, sample=%.2f)\n" % (SAMPLE_SALT, a.sample))
            for aid, why in sel:
                f.write("%s %s\n" % (aid, ",".join(why)))
        c = collections.Counter(w.split(":")[1] if ":" in w else w for _, why in sel for w in why)
        print(json.dumps({"pass1_labels": n_p1, "pass2_selected": len(sel),
                          "random_sample": sum("sample" in why for _, why in sel),
                          "flagged_only": sum("sample" not in why for _, why in sel), "reasons": c}, indent=1))
        return

    pairs, groups = {}, collections.defaultdict(list)
    sample_ids = set()
    for r in assets:
        p1, p2 = load_label(a.labels, 1, r["asset_id"]), load_label(a.labels, 2, r["asset_id"])
        if p1 and p2:
            c = compare(p1["label"], p2["label"])
            pairs[r["asset_id"]] = c
            groups["all"].append(c)
            if in_sample(r["asset_id"], a.sample):
                groups["random_sample"].append(c)
                sample_ids.add(r["asset_id"])
            else:
                groups["flagged_only"].append(c)
            groups["env:" + r["env"]].append(c)
            groups["kind:%s/%s" % (r["env"], r["kind"])].append(c)
            groups["cat:%s/%s" % (r["env"], r["category"])].append(c)

    # conflicts strong enough for human review when both passes show them; the shape heuristics (bbox_vs_*,
    # category_vs_shape) only route an asset to pass 2: an axis-aligned bbox misjudges diagonal objects (bananas)
    # and category shape priors have exceptions (lemon wedges, square syrup bottles)
    strong = ("category_match_no", "category_match_unsure", "not_visible_in_views", "name_color_missing",
              "size_word_vs_bbox", "crop_says_invisible")

    def persistent_conflicts(r, p1, p2):
        meta, scene = render_info(a.renders, r)
        f1 = {x.split(":")[1] for x in LS.sim_checks(r, meta, p1["label"], scene) if x.startswith("conflict:")}
        f2 = {x.split(":")[1] for x in LS.sim_checks(r, meta, p2["label"], scene) if x.startswith("conflict:")}
        both = {x for x in f1 & f2 if x.startswith(strong)}
        # a category flag counts when both passes doubt the category, even if one says no and the other unsure
        if any(x.startswith("category_match") for x in f1) and any(x.startswith("category_match") for x in f2):
            both.add("category_match_doubted")
            both = {x for x in both if not x.startswith("category_match_") or x == "category_match_doubted"}
        return sorted(both)

    if a.mode == "agree":
        summ = {k: summarize(v) for k, v in sorted(groups.items()) if not k.startswith("cat:") or len(v) >= 3}
        counts = {"assets": len(assets),
                  "pass1": sum(1 for r in assets if load_label(a.labels, 1, r["asset_id"])),
                  "pass2": sum(1 for r in assets if load_label(a.labels, 2, r["asset_id"])), "both": len(pairs)}
        n_rev = 0
        with open(os.path.join(a.out, "human_review.jsonl"), "w") as f:
            for aid in sorted(pairs):
                r = by_id[aid]
                p1, p2 = load_label(a.labels, 1, aid), load_label(a.labels, 2, aid)
                c = pairs[aid]
                why = []
                if c["disagree_color"]:
                    why.append("pass1_vs_pass2_colour")
                if c["disagree_material"]:
                    why.append("pass1_vs_pass2_material")
                why += ["persistent:" + x for x in persistent_conflicts(r, p1, p2)]
                if why:
                    n_rev += 1
                    f.write(json.dumps({"asset_id": aid, "env": r["env"], "kind": r["kind"], "category": r["category"],
                                        "reasons": why,
                                        "pass1": {k: p1["label"][k] for k in ("dominant_colors", "secondary_colors",
                                                                              "materials", "shape", "matches_category",
                                                                              "distinguishing_phrase", "confidence")},
                                        "pass2": {k: p2["label"][k] for k in ("dominant_colors", "secondary_colors",
                                                                              "materials", "shape", "matches_category",
                                                                              "distinguishing_phrase", "confidence")}})
                            + "\n")
        counts["human_review"] = n_rev
        json.dump({"counts": counts, "agreement": summ, "family": FAMILY, "sample_salt": SAMPLE_SALT,
                   "sample_fraction": a.sample}, open(os.path.join(a.out, "agreement.json"), "w"), indent=1)
        print(json.dumps({"counts": counts, "all": summ.get("all"), "random_sample": summ.get("random_sample")},
                         indent=1))
        return

    # ---- final table
    review = {}
    rp = os.path.join(a.out, "human_review.jsonl")
    if os.path.exists(rp):
        for l in open(rp):
            d = json.loads(l)
            review[d["asset_id"]] = d["reasons"]
    backends = backend_map(a.render_manifests) if a.render_manifests else {}
    n_status = collections.Counter()
    out_p = os.path.join(a.out, "asset_labels.jsonl")
    with open(out_p + ".tmp", "w") as f:
        for r in sorted(assets, key=lambda x: x["asset_id"]):
            aid = r["asset_id"]
            meta, scene = render_info(a.renders, r)
            p1, p2 = load_label(a.labels, 1, aid), load_label(a.labels, 2, aid)
            rec = {"asset_id": aid, "env": r["env"], "kind": r["kind"], "category": r["category"],
                   "categories": r.get("categories", [r["category"]]), "label_noun": LS.noun(r),
                   "model_id": r.get("model_id"), "fixture_types": r.get("fixture_types"),
                   "source_file": r.get("mjcf_rel") or ((r.get("xml_rel") + "/model.xml") if r.get("xml_rel") else None)
                   or r.get("asset_dir"), "source_sha256": r.get("mjcf_sha256"),
                   "bbox_size_m": meta.get("bbox_size_m"), "size_class": meta.get("size_class"),
                   "priority": r.get("priority"), "eval_task_category": r.get("eval_task_category"),
                   "train_uses": (r.get("train_uses_task", 0) or 0) + (r.get("train_uses_distractor", 0) or 0)
                   if r["env"] == "robocasa" and r["kind"] == "object" else None,
                   "render": {"neutral_backend": backends.get(aid, "osmesa" if r["env"] == "libero" else None),
                              "scene_visible_px": (scene or {}).get("visible_px"),
                              "scene_camera": (scene or {}).get("camera"),
                              "scene_backend": (scene or {}).get("render_backend") or ("egl" if scene and r["env"] ==
                                                                                       "robocasa" else
                                                                                       ("osmesa" if scene else None))},
                   "spec_version": LS.SPEC_VERSION}
            if r["env"] == "libero" and r["category"] in LS.LIBERO_NAME_COLOR:
                rec["name_colors"] = LS.LIBERO_NAME_COLOR[r["category"]]
            if not p1:
                rec["status"] = "unlabeled"
                n_status["unlabeled"] += 1
                f.write(json.dumps(rec, sort_keys=True) + "\n")
                continue
            rec["pass1"] = p1["label"]
            rec["pass1_meta"] = {k: p1[k] for k in ("model", "effort", "prompt_variant", "labeled_at", "prompt_sha256")}
            crop_p = os.path.join(a.renders, r["env"], aid, "scene_crop.png")
            used = [im["sha256"] for im in p1.get("images", []) if im.get("role") == "crop"]
            if used and os.path.exists(crop_p):
                cur = hashlib.sha256(open(crop_p, "rb").read()).hexdigest()
                # v1-equivalent: labeled on the first render's crop, whose re-render kept the same window and pixels
                rec["pass1_meta"]["crop"] = "current" if used[0] == cur else "v1_equivalent"
            rec["checks_pass1"] = LS.sim_checks(r, meta, p1["label"], scene)
            if p2:
                rec["pass2"] = p2["label"]
                rec["pass2_meta"] = {k: p2[k] for k in ("model", "effort", "prompt_variant", "labeled_at",
                                                         "prompt_sha256", "image_roles")}
                rec["checks_pass2"] = LS.sim_checks(r, meta, p2["label"], scene)
                cmpv = compare(p1["label"], p2["label"])
                rec["pass_agreement"] = cmpv
                fin = merge_pair(p1["label"], p2["label"])
                status = "confirmed" if cmpv["agree_color_material"] else "disputed"
                cands = [p1["label"]["distinguishing_phrase"], p2["label"]["distinguishing_phrase"]]
            else:
                fin = single(p1["label"])
                status = "single_pass"
                cands = [p1["label"]["distinguishing_phrase"]]
            allowed = fin["dominant_colors"] + fin["secondary_colors"] + fin.get("secondary_colors_any", [])
            ok = [c for c in cands if phrase_ok(c, allowed)]
            fin["phrase"] = ok[0] if ok else None
            fin["phrases_all"] = cands
            fin["size_class"] = meta.get("size_class")
            rec["final"] = fin
            rec["status"] = status
            rec["human_review"] = review.get(aid, [])
            if status == "single_pass" and any(x.startswith("conflict:") for x in rec["checks_pass1"]):
                rec["human_review"] = rec["human_review"] or ["pass2_missing_for_flagged"]
            n_status[status] += 1
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    os.replace(out_p + ".tmp", out_p)
    h = hashlib.sha256(open(out_p, "rb").read()).hexdigest()
    open(os.path.join(a.out, "asset_labels.sha256"), "w").write("%s  asset_labels.jsonl\n" % h)
    print(json.dumps({"rows": sum(n_status.values()), "status": n_status, "sha256": h,
                      "human_review": sum(1 for _ in open(rp)) if os.path.exists(rp) else None}))


if __name__ == "__main__":
    main()
