#!/usr/bin/env python3
"""In-scene crops of RoboCasa model-class fixtures (caption pipeline, 2026-10-11).

For each of the 10 target kitchens (layout k = style k) take frame 0 of up to --per-kitchen recorded demos from
different tasks (the robot starts at different spots), render both policy agentview cameras at 256x256 (the dataset's
camera config, visual geoms only) with a single-sample segmentation pass, attribute every visible mesh geom to the
fixture model it comes from (mesh file path .../fixtures/<type>/<ModelID>/... or .../objects/lightwheel/<cat>/<ModelID>/
...), and keep, per model, the view with the most visible pixels: DIR/<asset_id>/scene_full.png, scene_crop.png
(nearest-neighbour enlarged), scene_crop_native.png, scene.json.  Fixtures never seen by a policy camera at frame 0
get no crop (recorded in DIR/fixture-scene-summary.json).

  render_rc_fixture_scene.py --fixtures rc_fixtures.jsonl --rc-meta rc_meta.jsonl --data-root ROOT --out DIR
"""
import argparse
import collections
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_rc as RR  # noqa: E402

PX = 256
MODEL_RE = re.compile(r"/(?:fixtures/[^/]+|objects/lightwheel/[^/]+)/([A-Za-z][A-Za-z_]*\d+[A-Za-z_\d]*)/")


def main():
    import mujoco
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--rc-meta", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-kitchen", type=int, default=6)
    ap.add_argument("--cams", default="robot0_agentview_left,robot0_agentview_right")
    ap.add_argument("--kitchens", default="", help="comma list of layout ids (test); default all")
    a = ap.parse_args()
    fx = [json.loads(l) for l in open(a.fixtures) if l.strip()]
    by_model = {f["model_id"]: f["asset_id"] for f in fx}
    eps = collections.defaultdict(list)
    for line in open(a.rc_meta):
        r = json.loads(line)
        if "layout_id" in r and r.get("role") == "train":
            eps[r["layout_id"]].append(r)
    best = {}   # model -> (px, kitchen, episode, cam, img, mask)
    log = []
    cams = a.cams.split(",")
    only = {int(x) for x in a.kitchens.split(",") if x}
    for k in sorted(eps):
        if only and k not in only:
            continue
        seen_tasks, chosen = set(), []
        for r in sorted(eps[k], key=lambda x: (x["task"], x["idx"])):
            if r["task"] not in seen_tasks:
                seen_tasks.add(r["task"])
                chosen.append(r)
            if len(chosen) >= a.per_kitchen:
                break
        for r in chosen:
            t0 = time.time()
            task_dir = os.path.join(a.data_root, r["dataset"])
            try:
                xml, states, meta = RR.load_episode(task_dir, r["idx"])
                root = RR.fix_kitchen_paths(xml)
                RR.add_cameras(root, meta.get("cam_configs") or {})
                mesh_file = {m_.get("name"): m_.get("file") for m_ in root.find("asset").iter("mesh")}
                m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
                d = mujoco.MjData(m)
                if states.shape[1] != 1 + m.nq + m.nv + m.na:
                    raise RuntimeError("state layout mismatch")
                d.qpos[:] = states[0][1:1 + m.nq]
                mujoco.mj_forward(m, d)
                geom_model = np.full(m.ngeom, -1, dtype=np.int64)
                models = []
                for g in range(m.ngeom):
                    if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                        continue
                    mname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, m.geom_dataid[g])
                    mm = MODEL_RE.search(mesh_file.get(mname) or "")
                    if mm and mm.group(1) in by_model:
                        if mm.group(1) not in models:
                            models.append(mm.group(1))
                        geom_model[g] = models.index(mm.group(1))
                rr = mujoco.Renderer(m, PX, PX)
                ms = int(m.vis.quality.offsamples)
                m.vis.quality.offsamples = 0
                rs = mujoco.Renderer(m, PX, PX)
                rs.enable_segmentation_rendering()
                m.vis.quality.offsamples = ms
                opt = RR.policy_option()
                for cam in cams:
                    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
                    rr.update_scene(d, camera=cid, scene_option=opt)
                    img = rr.render().copy()
                    rs.update_scene(d, camera=cid, scene_option=opt)
                    seg = rs.render().copy()
                    gid = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
                    lab = np.where(gid >= 0, geom_model[np.clip(gid, 0, m.ngeom - 1)], -1)
                    for mi, model in enumerate(models):
                        mask = lab == mi
                        n = int(mask.sum())
                        if n and (model not in best or n > best[model][0]):
                            best[model] = (n, k, "%s:%d" % (r["dataset"], r["idx"]), cam, img, mask)
                rr.close()
                rs.close()
                log.append({"kitchen": k, "episode": "%s:%d" % (r["dataset"], r["idx"]), "models": len(models),
                            "s": round(time.time() - t0, 1)})
                print(json.dumps(log[-1]), flush=True)
                del m, d
            except Exception as e:  # noqa: BLE001
                log.append({"kitchen": k, "episode": "%s:%d" % (r["dataset"], r["idx"]), "error": repr(e)[:300]})
                print(json.dumps(log[-1]), flush=True)
    n_ok = 0
    for model, (n, k, ep, cam, img, mask) in sorted(best.items()):
        aid = by_model[model]
        adir = os.path.join(a.out, aid)
        os.makedirs(adir, exist_ok=True)
        Image.fromarray(img).save(os.path.join(adir, "scene_full.png"))
        ys, xs = np.nonzero(mask)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        side = int(min(PX, max(48, 1.3 * max(x1 - x0 + 1, y1 - y0 + 1))))
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        sx = int(min(max(cx - side // 2, 0), PX - side))
        sy = int(min(max(cy - side // 2, 0), PX - side))
        crop = img[sy:sy + side, sx:sx + side]
        Image.fromarray(crop).save(os.path.join(adir, "scene_crop_native.png"))
        up = max(1, int(round(288 / side)))
        Image.fromarray(crop).resize((side * up, side * up), Image.NEAREST).save(os.path.join(adir, "scene_crop.png"))
        json.dump({"asset_id": aid, "model_id": model, "camera": cam, "visible_px": n, "policy_px": PX,
                   "kitchen_layout_style": k, "episode_frame0": ep, "mask_bbox": [int(x0), int(y0), int(x1), int(y1)],
                   "crop_box": [sx, sy, side, side], "crop_upscale": up, "render_backend": os.environ.get("MUJOCO_GL"),
                   "max_tex": 0, "seg_offsamples": 0, "source": "recorded demo frame 0, fixture in its kitchen"},
                  open(os.path.join(adir, "scene.json"), "w"), indent=1)
        n_ok += 1
    missing = sorted(f["asset_id"] for f in fx if f["model_id"] not in best)
    json.dump({"with_crop": n_ok, "without_crop": len(missing), "missing": missing, "episodes": log},
              open(os.path.join(a.out, "fixture-scene-summary.json"), "w"), indent=1)
    print(json.dumps({"with_crop": n_ok, "without_crop": len(missing)}), flush=True)


if __name__ == "__main__":
    main()
