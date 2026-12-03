#!/usr/bin/env python3
"""Decide which pass-1 labels must be redone after the in-scene crops were re-rendered (render job v2).

  plan_relabel.py --labels DIR --renders DIR --out FILE [--max-diff 3.0]

For every RoboCasa object with a pass-1 label: the label used the v1 crop (now in <asset>/v1/); the current crop
is the v2 render. Keep the label when the crop window is the same and the native crops differ by a mean absolute
pixel difference <= --max-diff (out of 255); otherwise list the asset for relabeling (and move its old label to
DIR/pass1_superseded/ when --apply is given).  Mac-side, PIL only.
"""
import argparse
import json
import os
import shutil

from PIL import Image, ImageChops, ImageStat


def mean_abs(a, b):
    if a.size != b.size:
        return None
    st = ImageStat.Stat(ImageChops.difference(a.convert("RGB"), b.convert("RGB")))
    return sum(st.mean) / 3.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--renders", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-diff", type=float, default=3.0)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    p1 = os.path.join(a.labels, "pass1")
    rows, n_keep, n_redo = [], 0, 0
    for fn in sorted(os.listdir(p1)):
        if not fn.startswith("rc_obj") or not fn.endswith(".json"):
            continue
        aid = fn[:-5]
        adir = os.path.join(a.renders, "robocasa", aid)
        new_j, old_j = os.path.join(adir, "scene.json"), os.path.join(adir, "v1", "scene.json")
        rec = {"asset_id": aid}
        if not os.path.exists(new_j) or not json.load(open(new_j)).get("pass_v2"):
            rec["decision"] = "pending_v2"
            rows.append(rec)
            continue
        new = json.load(open(new_j))
        if not os.path.exists(old_j):
            rec["decision"] = "relabel"
            rec["why"] = "no v1 render"
        else:
            old = json.load(open(old_j))
            same_box = old.get("crop_box") == new.get("crop_box") and old.get("camera") == new.get("camera")
            d = None
            if same_box:
                d = mean_abs(Image.open(os.path.join(adir, "v1", "scene_crop_native.png")),
                             Image.open(os.path.join(adir, "scene_crop_native.png")))
            rec.update({"same_box": same_box, "mean_abs_diff": None if d is None else round(d, 2),
                        "v1_box": old.get("crop_box"), "v2_box": new.get("crop_box"),
                        "v1_px": old.get("visible_px"), "v2_px": new.get("visible_px")})
            ok = same_box and d is not None and d <= a.max_diff
            rec["decision"] = "keep" if ok else "relabel"
        if rec["decision"] == "keep":
            n_keep += 1
        else:
            n_redo += 1
            if a.apply:
                os.makedirs(os.path.join(a.labels, "pass1_superseded"), exist_ok=True)
                shutil.move(os.path.join(p1, fn), os.path.join(a.labels, "pass1_superseded", fn))
        rows.append(rec)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"keep": n_keep, "relabel": n_redo, "pending": sum(r["decision"] == "pending_v2" for r in rows),
                      "applied": a.apply}))


if __name__ == "__main__":
    main()
