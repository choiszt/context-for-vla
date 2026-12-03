#!/usr/bin/env python3
"""LIBERO asset renders for the appearance-label table (caption pipeline, 2026-10-11).

LIBERO sim venv (python 3.8, robosuite 1.4.1, MuJoCo 3.2.3), MUJOCO_GL=osmesa or egl, LIBERO_CONFIG_PATH set.
  render_libero.py --assets libero.jsonl --out DIR

Every asset is rendered from the first evaluation task that contains it, at that task's init state 0, so objects
keep the pose they have in the tasks (LIBERO rotates many models at placement):
  neutral views: only the asset's own geoms drawn (others moved to a hidden geom group), scene lights off, camera
                 headlight only, composited on the same grey as the RoboCasa renders; 4 azimuths + top;
                 articulated fixtures also open (LIBERO's default_open_ranges midpoint) from 2 views;
  in-scene crop: agentview camera at 256x256 (the policy resolution before the models' 224 resize), cropped by
                 segmentation.  Shown upright: OpenPI flips LIBERO frames on both axes, i.e. the policy sees this
                 image mirrored left-right, which does not change what is legible.
  surfaces (table types, floor): no neutral views; the agentview frame at 256 and at 512.
"""
import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_common as RC  # noqa: E402

POLICY_PX = 256
HIDDEN_GROUP = 5


def task_env(suite, bddl_file):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    bm = benchmark.get_benchmark_dict()[suite]()
    idx = next(i for i in range(bm.n_tasks) if bm.get_task(i).bddl_file == bddl_file)
    task = bm.get_task(idx)
    path = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=path, camera_heights=POLICY_PX, camera_widths=POLICY_PX)
    env.seed(0)
    env.reset()
    init = bm.get_task_init_states(idx)
    env.set_init_state(init[0])
    return env, {"suite": suite, "task_index": idx, "bddl": bddl_file, "init_state": 0}


def instance_names(bddl_path, category):
    """Instance names declared for a class in a BDDL file (objects or fixtures)."""
    txt = open(bddl_path).read()
    out = []
    for line in txt.splitlines():
        line = line.strip()
        if " - " in line:
            names, cls = line.split(" - ", 1)
            if cls.strip() == category:
                out += names.split()
    return out


def neutral_views(m, d, geoms, adir, prefix="", views=None):
    """Render only `geoms` with neutral lighting; composite on the standard grey."""
    import mujoco
    from PIL import Image
    save_group = m.geom_group.copy()
    save_light = m.light_active.copy()
    save_head = (m.vis.headlight.ambient.copy(), m.vis.headlight.diffuse.copy(), m.vis.headlight.specular.copy(),
                 m.vis.headlight.active)
    save_fovy = m.vis.global_.fovy
    gset = set(int(g) for g in geoms)
    try:
        keep_groups = sorted({int(m.geom_group[g]) for g in geoms})
        for g in range(m.ngeom):
            if g not in gset:
                m.geom_group[g] = HIDDEN_GROUP
        m.light_active[:] = 0
        m.vis.headlight.active = 1
        m.vis.headlight.ambient[:] = 0.42
        m.vis.headlight.diffuse[:] = 0.45
        m.vis.headlight.specular[:] = 0.03
        m.vis.global_.fovy = RC.FOVY
        pts = RC.mesh_world_vertices(m, d, geoms)
        renderer = mujoco.Renderer(m, RC.VIEW_PX, RC.VIEW_PX)
        opt = RC.make_option(tuple(keep_groups))
        views = views or [("az%03d" % a, a, RC.ELEV) for a in RC.AZIMUTHS] + [("top", 90.0, RC.TOP_ELEV)]
        bg = np.array([int(round(255 * c)) for c in RC.BG_RGB], dtype=np.uint8)
        recs = []
        for name, az, el in views:
            lookat, dist = RC.fit_free_camera(pts, az, el, RC.FOVY, RC.VIEW_PX)
            img = RC.render_free(renderer, m, d, opt, lookat, dist, az, el)
            seg = RC.render_free(renderer, m, d, opt, lookat, dist, az, el, seg=True)
            mask = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[..., 0], list(gset))
            out = img.copy()
            out[~mask] = bg
            fn = "%s%s.png" % (prefix, name)
            Image.fromarray(out).save(os.path.join(adir, fn))
            ys, xs = np.nonzero(mask)
            recs.append({"file": fn, "azimuth": az, "elevation": el, "fovy": RC.FOVY, "px": RC.VIEW_PX,
                         "distance": round(float(dist), 5), "mask_px": int(mask.sum()),
                         "mask_bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None})
        renderer.close()
        return recs, RC.bbox_record(pts)
    finally:
        m.geom_group[:] = save_group
        m.light_active[:] = save_light
        m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:], m.vis.headlight.specular[:] = save_head[:3]
        m.vis.headlight.active = save_head[3]
        m.vis.global_.fovy = save_fovy


def scene_crop(m, d, geoms, adir, cam="agentview"):
    import mujoco
    from PIL import Image
    r = mujoco.Renderer(m, POLICY_PX, POLICY_PX)
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
    r.update_scene(d, camera=cid, scene_option=opt)
    img = r.render().copy()
    r.enable_segmentation_rendering()
    r.update_scene(d, camera=cid, scene_option=opt)
    seg = r.render().copy()
    r.disable_segmentation_rendering()
    r.close()
    Image.fromarray(img).save(os.path.join(adir, "scene_full.png"))
    rec = {"camera": cam, "policy_px": POLICY_PX}
    if geoms is None:
        return rec, img
    gset = set(int(g) for g in geoms)
    mask = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[..., 0], list(gset))
    n = int(mask.sum())
    rec["visible_px"] = n
    if n:
        ys, xs = np.nonzero(mask)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        side = int(min(POLICY_PX, max(48, 1.6 * max(x1 - x0 + 1, y1 - y0 + 1))))
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        sx = int(min(max(cx - side // 2, 0), POLICY_PX - side))
        sy = int(min(max(cy - side // 2, 0), POLICY_PX - side))
        crop = img[sy:sy + side, sx:sx + side]
        Image.fromarray(crop).save(os.path.join(adir, "scene_crop_native.png"))
        up = max(1, int(round(288 / side)))
        Image.fromarray(crop).resize((side * up, side * up), Image.NEAREST).save(os.path.join(adir, "scene_crop.png"))
        rec.update({"mask_bbox": [int(x0), int(y0), int(x1), int(y1)], "crop_box": [sx, sy, side, side],
                    "crop_upscale": up})
    return rec, img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default="", help="only assets whose first task is this (one process per task)")
    ap.add_argument("--list-tasks", action="store_true")
    a = ap.parse_args()
    if a.list_tasks:
        rows = [json.loads(l) for l in open(a.assets) if l.strip()]
        for t in sorted({r["tasks"][0] for r in rows}):
            print(t)
        return
    import mujoco
    from libero.libero import get_libero_path
    rows = [json.loads(l) for l in open(a.assets) if l.strip()]
    os.makedirs(a.out, exist_ok=True)
    man = os.path.join(a.out, "manifest-libero.jsonl")
    by_task = {}
    for r in rows:
        if os.path.exists(os.path.join(a.out, r["asset_id"], "meta.json")):
            continue
        if a.task and r["tasks"][0] != a.task:
            continue
        by_task.setdefault(r["tasks"][0], []).append(r)
    for task, specs in sorted(by_task.items()):
        suite, bddl = task.split("/", 1)
        t0 = time.time()
        try:
            env, tinfo = task_env(suite, bddl)
        except Exception as e:  # noqa: BLE001
            for s in specs:
                RC.append_jsonl(man, {"asset_id": s["asset_id"], "ok": False, "error": "env: %r" % e})
            print(json.dumps({"task": task, "error": repr(e)[:300]}), flush=True)
            continue
        m, d = env.sim.model._model, env.sim.data._data
        m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), 1024)
        m.vis.global_.offheight = max(int(m.vis.global_.offheight), 1024)
        bddl_path = os.path.join(get_libero_path("bddl_files"), suite, bddl)
        for s in specs:
            adir = os.path.join(a.out, s["asset_id"])
            os.makedirs(adir, exist_ok=True)
            try:
                rec = dict(s)
                rec["source_task"] = tinfo
                if s["kind"] == "surface":
                    srec, img = scene_crop(m, d, None, adir)
                    from PIL import Image
                    r = mujoco.Renderer(m, 512, 512)
                    opt = mujoco.MjvOption()
                    opt.sitegroup[:] = 0
                    r.update_scene(d, camera=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "agentview"),
                                   scene_option=opt)
                    Image.fromarray(r.render()).save(os.path.join(adir, "scene_full_512.png"))
                    r.close()
                    rec["scene"] = srec
                else:
                    inst = instance_names(bddl_path, s["category"])
                    if not inst:
                        raise RuntimeError("no instance of %s in %s" % (s["category"], bddl))
                    rec["instance"] = inst[0]
                    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, inst[0] + "_main")
                    if bid < 0:
                        raise RuntimeError("body %s_main not found" % inst[0])
                    bodies = RC.subtree_bodies(m, bid)
                    geoms = RC.visible_geoms(m, groups=(1,), body_ids=bodies)
                    if not geoms:
                        geoms = RC.visible_geoms(m, groups=(0, 1, 2), body_ids=bodies)
                    mujoco.mj_forward(m, d)
                    rec["views"], bb = neutral_views(m, d, geoms, adir)
                    rec.update(bb)
                    srec, _ = scene_crop(m, d, geoms, adir)
                    rec["scene"] = srec
                    # articulated fixtures: open state (LIBERO's own default_open_ranges), then restore
                    obj = env.env.objects_dict.get(inst[0]) if hasattr(env.env, "objects_dict") else None
                    if obj is None and hasattr(env.env, "fixtures_dict"):
                        obj = env.env.fixtures_dict.get(inst[0])
                    art = (getattr(obj, "object_properties", {}) or {}).get("articulation") if obj is not None else None
                    if art and art.get("default_open_ranges"):
                        jids = [j for j in range(m.njnt) if m.jnt_bodyid[j] in bodies
                                and m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)]
                        save = d.qpos.copy()
                        tgt = float(np.mean(art["default_open_ranges"]))
                        for j in jids:
                            d.qpos[m.jnt_qposadr[j]] = tgt
                        mujoco.mj_forward(m, d)
                        rec["views_open"], _ = neutral_views(m, d, geoms, adir, prefix="open_",
                                                             views=[("az045", 45.0, RC.ELEV), ("az315", 315.0, RC.ELEV)])
                        rec["open_state"] = {"joints": [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in jids],
                                             "qpos": tgt}
                        d.qpos[:] = save
                        mujoco.mj_forward(m, d)
                rec["rendered_at"] = RC.now_utc()
                json.dump(rec, open(os.path.join(adir, "meta.json"), "w"), indent=1)
                RC.append_jsonl(man, {"asset_id": s["asset_id"], "ok": True, "task": task})
                print(json.dumps({"asset_id": s["asset_id"], "ok": True, "visible_px": rec.get("scene", {}).get("visible_px")}), flush=True)
            except Exception as e:  # noqa: BLE001
                RC.append_jsonl(man, {"asset_id": s["asset_id"], "ok": False, "error": repr(e)[:500],
                                      "tb": traceback.format_exc()[-1500:]})
                print(json.dumps({"asset_id": s["asset_id"], "error": repr(e)[:300]}), flush=True)
        env.close()
        print(json.dumps({"task": task, "n": len(specs), "s": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
