#!/usr/bin/env python3
"""RoboCasa365 asset renders for the appearance-label table (caption pipeline, 2026-10-11).

Modes (RoboCasa runtime venv, robosuite 1.5.2 / MuJoCo 3.3.1; MUJOCO_GL=egl or osmesa):
  objects   --assets A.jsonl --out DIR [--shard k/N]   neutral renders of object models (5 views each)
  fixtures  --assets A.jsonl --out DIR [--shard k/N]   neutral renders of fixture models (5 views; articulated:
                                                       + open state from 2 views)
  scene     --assets A.jsonl --out DIR --episode TASKDIR:EP [--shard k/N]
            in-scene crops at policy resolution: the kitchen of a recorded target demo (model.xml.gz + states[0]),
            the demo's reference object hidden, each candidate placed in turn at the reference object's spot on the
            counter, rendered from the policy camera (256x256, the dataset's camera config) and cropped by
            segmentation.  Candidates are injected in batches into one compiled model (parked far below the floor).

Each asset gets DIR/<asset_id>/ with PNGs and meta.json; DIR/manifest-<mode>-<shard>.jsonl gets one row per asset
(ok or error).  Assets whose meta.json already exists are skipped (resume).
"""
import argparse
import copy
import gzip
import json
import os
import sys
import time
import traceback
import xml.etree.ElementTree as ET

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_common as RC  # noqa: E402

RUNTIME = "/tmp/context-vla-runtime-20260929/robocasa"
POLICY_PX = 256
MAX_TEX = 0           # scene pass: cap texture size (0 = full resolution)
TEXCACHE = "/tmp/capasset-dev/texcache"


def assets_root():
    import robocasa
    return os.path.join(os.path.dirname(robocasa.__file__), "models", "assets")


def load_assets(path, shard):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if shard:
        k, n = (int(x) for x in shard.split("/"))
        rows = [r for i, r in enumerate(rows) if i % n == k]
    return rows


def strip_collision(root):
    """Drop group-0 (collision) geoms and meshes nobody references any more; neutral renders need visuals only."""
    removed = 0
    for parent in root.iter():
        for g in list(parent):
            if g.tag == "geom" and g.get("group") == "0":
                parent.remove(g)
                removed += 1
    used = {g.get("mesh") for g in root.iter("geom") if g.get("mesh")}
    asset = root.find("asset")
    if asset is not None:
        for msh in list(asset.findall("mesh")):
            if msh.get("name") not in used:
                asset.remove(msh)
    return removed


def drop_joints(root):
    """Neutral renders are static: no joints (collision geoms are stripped, so free bodies would have no mass)."""
    wb = root.find("worldbody")
    for parent in wb.iter():
        for j in list(parent):
            if j.tag in ("joint", "freejoint"):
                parent.remove(j)


def add_inertial(body):
    """Candidate bodies keep their free joint but lose the collision geoms that carried their mass."""
    for x in list(body):
        if x.tag == "inertial":
            body.remove(x)
    body.insert(0, ET.Element("inertial", pos="0 0 0", mass="0.1", diaginertia="1e-4 1e-4 1e-4"))


def neutralize_world(xml):
    root = ET.fromstring(xml)
    for v in root.findall("visual"):
        root.remove(v)
    root.insert(1, ET.fromstring(RC.NEUTRAL_VISUAL))
    asset = root.find("asset")
    asset.append(ET.fromstring(RC.SKYBOX))
    wb = root.find("worldbody")
    wb.insert(0, ET.fromstring(RC.NEUTRAL_LIGHTS))
    return root


def object_world(spec):
    from robocasa.models.objects.objects import MJCFObject
    from robosuite.models.world import MujocoWorldBase
    kw = dict(spec["mjcf_kwargs"])
    kw = {k: (tuple(v) if isinstance(v, list) and k != "scale" else v) for k, v in kw.items()}
    if isinstance(kw.get("scale"), list):
        kw["scale"] = tuple(kw["scale"])
    obj = MJCFObject(name="obj", mjcf_path=os.path.join(assets_root(), spec["mjcf_rel"]), **kw)
    w = MujocoWorldBase()
    w.merge_assets(obj)
    w.worldbody.append(obj.get_obj())
    root = neutralize_world(w.get_xml())
    strip_collision(root)
    drop_joints(root)
    info = {"horizontal_radius_m": round(float(obj.horizontal_radius), 4)}
    try:
        pts = np.array(obj.get_bbox_points())
        info["reg_bbox_size_m"] = [round(float(v), 4) for v in (pts.max(0) - pts.min(0))]
    except Exception:  # noqa: BLE001 - some models have no reg_bbox
        pass
    return ET.tostring(root, encoding="unicode"), info


def joint_states(m, joint_ids):
    """closed = qpos0; open = the range end farthest from qpos0 (hinge/slide joints with a range)."""
    import mujoco
    out = []
    for j in joint_ids:
        if m.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            continue
        lo, hi = m.jnt_range[j]
        if not m.jnt_limited[j] or hi - lo <= 1e-6:
            continue
        q0 = m.qpos0[m.jnt_qposadr[j]]
        tgt = lo if abs(lo - q0) > abs(hi - q0) else hi
        out.append((j, float(q0), float(tgt)))
    return out


def fixture_world(spec):
    """A fixture model loaded as a plain MJCF object (the fixture's own model.xml, as authored)."""
    from robosuite.models.objects import MujocoXMLObject
    from robosuite.models.world import MujocoWorldBase
    path = os.path.join(assets_root(), spec["xml_rel"], "model.xml")
    obj = MujocoXMLObject(fname=path, name="fx", joints=None, obj_type="all", duplicate_collision_geoms=False)
    w = MujocoWorldBase()
    w.merge_assets(obj)
    w.worldbody.append(obj.get_obj())
    root = neutralize_world(w.get_xml())
    strip_collision(root)
    # fixtures keep their joints (open/closed states); give every jointed body a token mass
    for b in root.find("worldbody").iter("body"):
        if any(c.tag in ("joint", "freejoint") for c in b):
            add_inertial(b)
    return ET.tostring(root, encoding="unicode"), {}


def render_neutral(spec, out_root, mode):
    import mujoco
    adir = os.path.join(out_root, spec["asset_id"])
    os.makedirs(adir, exist_ok=True)
    t0 = time.time()
    xml, info = object_world(spec) if mode == "objects" else fixture_world(spec)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    geoms = RC.visible_geoms(m, groups=(1,))
    if not geoms:  # some fixture models put visuals in other groups
        geoms = RC.visible_geoms(m, groups=(0, 1, 2))
    groups = tuple(sorted({int(m.geom_group[g]) for g in geoms}))
    pts = RC.mesh_world_vertices(m, d, geoms)
    rec = dict(spec)
    rec.update(info)
    rec.update(RC.bbox_record(pts))
    renderer = mujoco.Renderer(m, RC.VIEW_PX, RC.VIEW_PX)
    rec["views"] = RC.render_views(m, d, geoms, adir, groups=groups, renderer=renderer)
    if mode == "fixtures":
        js = joint_states(m, range(m.njnt))
        rec["articulated_joints"] = len(js)
        if js:
            for j, q0, tgt in js:
                d.qpos[m.jnt_qposadr[j]] = tgt
            mujoco.mj_forward(m, d)
            geoms_open = geoms
            rec["views_open"] = RC.render_views(m, d, geoms_open, adir, prefix="open_", groups=groups, renderer=renderer,
                                                views=[("az045", 45.0, RC.ELEV), ("az315", 315.0, RC.ELEV)])
            rec["open_state"] = [{"joint": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j), "closed": q0,
                                  "open": tgt} for j, q0, tgt in js]
    renderer.close()
    rec["render_groups"] = list(groups)
    rec["n_geoms"] = len(geoms)
    rec["render_s"] = round(time.time() - t0, 2)
    rec["rendered_at"] = RC.now_utc()
    return rec


# ------------------------------------------------------------------------------------------------ scene crops
def fix_kitchen_paths(xml):
    """Rewrite absolute robosuite/robocasa asset paths recorded on the data-collection machine to this runtime."""
    import robocasa
    import robosuite
    rc_root = os.path.dirname(robocasa.__file__)
    rs_root = os.path.dirname(robosuite.__file__)
    root = ET.fromstring(xml)
    for el in root.iter():
        f = el.get("file")
        if not f or not f.startswith("/"):
            continue
        parts = f.split("/")
        if "models" in parts and "assets" in parts:
            # last occurrence of the package directory name decides the package
            if "robocasa" in parts and ("objects" in parts or "fixtures" in parts or "textures" in parts
                                        or "generative_textures" in parts or "scenes" in parts) and \
                    max(i for i, p in enumerate(parts) if p == "robocasa") > max([i for i, p in enumerate(parts) if p == "robosuite"] or [-1]):
                i = max(i for i, p in enumerate(parts) if p == "robocasa")
                el.set("file", "/".join([rc_root] + parts[i + 1:]))
            elif "robosuite" in parts:
                i = max(i for i, p in enumerate(parts) if p == "robosuite")
                el.set("file", "/".join([rs_root] + parts[i + 1:]))
    return root


def add_cameras(root, cam_configs):
    """The recorded model has no agentview cameras: robocasa's Kitchen.edit_model_xml adds them from ep_meta."""
    wb = root.find("worldbody")
    for name, cfg in cam_configs.items():
        parent = wb
        if cfg.get("parent_body"):
            parent = next((b for b in wb.iter("body") if b.get("name") == cfg["parent_body"]), None)
            if parent is None:
                continue
        cam = next((c for c in parent.findall("camera") if c.get("name") == name), None)
        if cam is None:
            cam = ET.SubElement(parent, "camera", mode="fixed", name=name)
        cam.set("pos", " ".join(repr(float(v)) for v in cfg["pos"]))
        cam.set("quat", " ".join(repr(float(v)) for v in cfg["quat"]))
        for k, v in (cfg.get("camera_attribs") or {}).items():
            cam.set(k, str(v))


def placeholder_textures(root, png):
    """Logic test on the memory-capped dev host only: every texture file -> one tiny PNG (renders look wrong)."""
    for t in root.iter("texture"):
        if t.get("file"):
            t.set("file", png)


def downscale_textures(root, cache_dir, factor):
    """Dev-host check only: textures resized by 1/factor (the 256 px policy view minifies them anyway)."""
    from PIL import Image
    os.makedirs(cache_dir, exist_ok=True)
    for t in root.iter("texture"):
        f = t.get("file")
        if not f:
            continue
        out = os.path.join(cache_dir, "%s_%d.png" % (abs(hash(f)) % 10 ** 12, factor))
        if not os.path.exists(out):
            im = Image.open(f)
            im = im.resize((max(1, im.width // factor), max(1, im.height // factor)), Image.LANCZOS)
            im.save(out)
        t.set("file", out)


def cap_textures(elements, cache_dir, max_px):
    """Scene pass on the memory-capped dev host: 2-D textures larger than max_px are resampled to max_px (long
    side). In a 256x256 policy frame an object spans < 100 px, so its texture is minified far below max_px anyway.
    Cube/skybox textures and builtin textures are left alone."""
    import hashlib as _h
    from PIL import Image
    os.makedirs(cache_dir, exist_ok=True)
    n = 0
    for el in elements:
        for t in ([el] if el.tag == "texture" else list(el.iter("texture"))):
            f = t.get("file")
            if not f or (t.get("type") not in (None, "2d")):
                continue
            try:
                with Image.open(f) as im:
                    w, h = im.size
                    if max(w, h) <= max_px:
                        continue
                    key = _h.sha1(("%s|%d" % (f, max_px)).encode()).hexdigest()[:20]
                    out = os.path.join(cache_dir, key + ".png")
                    if not os.path.exists(out):
                        s = max_px / float(max(w, h))
                        im2 = im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB").resize(
                            (max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.LANCZOS)
                        im2.save(out + ".tmp.png")
                        os.replace(out + ".tmp.png", out)
                t.set("file", out)
                n += 1
            except Exception:  # noqa: BLE001 - leave unreadable textures to MuJoCo's own error
                continue
    return n


def policy_option():
    """What the recorded policy frames show: visual geoms only (no collision group 0, no sites)."""
    import mujoco
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[1] = 1
    opt.geomgroup[2] = 1
    opt.sitegroup[:] = 0
    return opt


def load_episode(task_dir, ep):
    ed = os.path.join(task_dir, "extras", "episode_%06d" % ep)
    with gzip.open(os.path.join(ed, "model.xml.gz"), "rb") as f:
        xml = f.read().decode("utf-8")
    states = np.load(os.path.join(ed, "states.npz"))["states"]
    meta = json.load(open(os.path.join(ed, "ep_meta.json")))
    return xml, states, meta


def candidate_elements(spec, idx):
    """(asset elements, body element) for one candidate, names prefixed cand<idx>_, collision stripped."""
    from robocasa.models.objects.objects import MJCFObject
    kw = dict(spec["mjcf_kwargs"])
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in kw.items()}
    obj = MJCFObject(name="cand%d" % idx, mjcf_path=os.path.join(assets_root(), spec["mjcf_rel"]), **kw)
    body = copy.deepcopy(obj.get_obj())
    assets = [copy.deepcopy(a) for a in obj.asset]
    tmp = ET.Element("mujoco")
    a = ET.SubElement(tmp, "asset")
    for x in assets:
        a.append(x)
    wb = ET.SubElement(tmp, "worldbody")
    wb.append(body)
    strip_collision(tmp)
    for b in body.iter("body"):
        if b is body or any(c.tag in ("joint", "freejoint") for c in b):
            add_inertial(b)
    return list(tmp.find("asset")), body


def scene_batch(specs, kitchen_root, states0, ref, cams, out_root, log):
    """Inject a batch of candidates into the kitchen, render each at the reference spot from the policy cameras."""
    import mujoco
    from PIL import Image
    root = copy.deepcopy(kitchen_root)
    asset = root.find("asset")
    wb = root.find("worldbody")
    names = []
    for i, spec in enumerate(specs):
        try:
            els, body = candidate_elements(spec, i)
        except Exception as e:  # noqa: BLE001
            log({"asset_id": spec["asset_id"], "error": "candidate build: %r" % e})
            names.append(None)
            continue
        body.set("pos", "%g %g -30" % (40.0 + 3.0 * (i % 20), 3.0 * (i // 20)))
        if MAX_TEX:
            cap_textures(els, TEXCACHE, MAX_TEX)
        for x in els:
            asset.append(x)
        wb.append(body)
        names.append("cand%d_" % i)
    t0 = time.time()
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    t_compile = time.time() - t0
    d = mujoco.MjData(m)
    nq0 = ref["nq"]
    d.qpos[:nq0] = states0[1:1 + nq0]
    mujoco.mj_forward(m, d)
    ref_jnt = m.body_jntadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, ref["body"])]
    ref_adr = m.jnt_qposadr[ref_jnt]
    d.qpos[ref_adr:ref_adr + 3] = [60.0, 60.0, -40.0]   # hide the demo's own object
    renderer = mujoco.Renderer(m, POLICY_PX, POLICY_PX)
    # segmentation needs a single-sample framebuffer: with multisampling, edge pixels blend the id colours and
    # mujoco.Renderer's id lookup fails (IndexError) or returns wrong ids (render job capasset-render-01, 18 assets)
    _ms = int(m.vis.quality.offsamples)
    m.vis.quality.offsamples = 0
    seg_renderer = mujoco.Renderer(m, POLICY_PX, POLICY_PX)
    seg_renderer.enable_segmentation_rendering()
    m.vis.quality.offsamples = _ms
    opt = policy_option()
    rows = []
    for i, (spec, pre) in enumerate(zip(specs, names)):
        if pre is None:
            continue
        adir = os.path.join(out_root, spec["asset_id"])
        os.makedirs(adir, exist_ok=True)
        try:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pre + "main")
            if bid < 0:
                raise RuntimeError("candidate body not found")
            jadr = m.jnt_qposadr[m.body_jntadr[bid]]
            parked = d.qpos[jadr:jadr + 7].copy()
            bodies = RC.subtree_bodies(m, bid)
            geoms = RC.visible_geoms(m, groups=(1,), body_ids=bodies)
            # candidate geometry in its own body frame (identity orientation) -> bottom offset
            d.qpos[jadr:jadr + 3] = [0, 0, 0]
            d.qpos[jadr + 3:jadr + 7] = [1, 0, 0, 0]
            mujoco.mj_forward(m, d)
            pts = RC.mesh_world_vertices(m, d, geoms)
            lo, hi = pts.min(0), pts.max(0)
            center_xy = 0.5 * (lo[:2] + hi[:2])
            pos = np.array([ref["xy"][0] - center_xy[0], ref["xy"][1] - center_xy[1], ref["bottom_z"] - lo[2] + 0.002])
            d.qpos[jadr:jadr + 3] = pos
            d.qpos[jadr + 3:jadr + 7] = ref["quat"] if ref.get("keep_quat") else [1, 0, 0, 0]
            mujoco.mj_forward(m, d)
            gset = set(int(g) for g in geoms)
            best = None
            for cam in cams:
                cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
                renderer.update_scene(d, camera=cid, scene_option=opt)
                img = renderer.render().copy()
                seg_renderer.update_scene(d, camera=cid, scene_option=opt)
                seg = seg_renderer.render().copy()
                mask = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[..., 0], list(gset))
                n = int(mask.sum())
                if best is None or n > best[1]:
                    best = (cam, n, img, mask)
            cam, n, img, mask = best
            rec = {"asset_id": spec["asset_id"], "camera": cam, "visible_px": n, "policy_px": POLICY_PX,
                   "placed_pos": [round(float(v), 4) for v in pos], "render_backend": os.environ.get("MUJOCO_GL"),
                   "max_tex": MAX_TEX, "seg_offsamples": 0, "pass_v2": True}
            Image.fromarray(img).save(os.path.join(adir, "scene_full.png"))
            if n > 0:
                ys, xs = np.nonzero(mask)
                x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
                side = int(max(48, 1.6 * max(x1 - x0 + 1, y1 - y0 + 1)))
                side = min(side, POLICY_PX)
                cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                sx = int(min(max(cx - side // 2, 0), POLICY_PX - side))
                sy = int(min(max(cy - side // 2, 0), POLICY_PX - side))
                crop = img[sy:sy + side, sx:sx + side]
                Image.fromarray(crop).save(os.path.join(adir, "scene_crop_native.png"))
                up = max(1, int(round(288 / side)))
                Image.fromarray(crop).resize((side * up, side * up), Image.NEAREST).save(
                    os.path.join(adir, "scene_crop.png"))
                rec.update({"mask_bbox": [int(x0), int(y0), int(x1), int(y1)], "crop_box": [sx, sy, side, side],
                            "crop_upscale": up})
            rec["scene_at"] = RC.now_utc()
            json.dump(rec, open(os.path.join(adir, "scene.json"), "w"), indent=1)
            rows.append(rec)
            log(rec)
        except Exception as e:  # noqa: BLE001
            log({"asset_id": spec["asset_id"], "error": "scene render: %r" % e, "tb": traceback.format_exc()[-800:]})
        finally:
            try:
                d.qpos[jadr:jadr + 7] = parked
            except Exception:  # noqa: BLE001
                pass
    renderer.close()
    seg_renderer.close()
    return rows, t_compile


def reseg_batch(specs, kitchen_root, states0, ref, out_root, log):
    """Re-segmentation of crops made with the multisampled segmentation pass (capasset-render-01): same kitchen,
    same deterministic placement, same recorded camera; a single-sample segmentation gives the correct mask, and
    the crop is cut again from the saved scene_full.png (the job's EGL frame), so crop pixels stay EGL renders.
    Old crop files move to <asset>/v1_msaa/; scene.json keeps the old numbers under "v1_msaa"."""
    import shutil as _sh
    import mujoco
    from PIL import Image
    root = copy.deepcopy(kitchen_root)
    asset = root.find("asset")
    wb = root.find("worldbody")
    names = []
    for i, spec in enumerate(specs):
        try:
            els, body = candidate_elements(spec, i)
        except Exception as e:  # noqa: BLE001
            log({"asset_id": spec["asset_id"], "error": "candidate build: %r" % e})
            names.append(None)
            continue
        body.set("pos", "%g %g -30" % (40.0 + 3.0 * (i % 20), 3.0 * (i // 20)))
        if MAX_TEX:
            cap_textures(els, TEXCACHE, MAX_TEX)
        for x in els:
            asset.append(x)
        wb.append(body)
        names.append("cand%d_" % i)
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mujoco.MjData(m)
    nq0 = ref["nq"]
    d.qpos[:nq0] = states0[1:1 + nq0]
    mujoco.mj_forward(m, d)
    ref_jnt = m.body_jntadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, ref["body"])]
    ref_adr = m.jnt_qposadr[ref_jnt]
    d.qpos[ref_adr:ref_adr + 3] = [60.0, 60.0, -40.0]
    m.vis.quality.offsamples = 0
    seg_renderer = mujoco.Renderer(m, POLICY_PX, POLICY_PX)
    seg_renderer.enable_segmentation_rendering()
    opt = policy_option()
    for spec, pre in zip(specs, names):
        if pre is None:
            continue
        adir = os.path.join(out_root, spec["asset_id"])
        sj = os.path.join(adir, "scene.json")
        jadr = None
        try:
            old = json.load(open(sj))
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pre + "main")
            jadr = m.jnt_qposadr[m.body_jntadr[bid]]
            parked = d.qpos[jadr:jadr + 7].copy()
            geoms = RC.visible_geoms(m, groups=(1,), body_ids=RC.subtree_bodies(m, bid))
            d.qpos[jadr:jadr + 3] = [0, 0, 0]
            d.qpos[jadr + 3:jadr + 7] = [1, 0, 0, 0]
            mujoco.mj_forward(m, d)
            pts = RC.mesh_world_vertices(m, d, geoms)
            lo, hi = pts.min(0), pts.max(0)
            cxy = 0.5 * (lo[:2] + hi[:2])
            pos = np.array([ref["xy"][0] - cxy[0], ref["xy"][1] - cxy[1], ref["bottom_z"] - lo[2] + 0.002])
            d.qpos[jadr:jadr + 3] = pos
            d.qpos[jadr + 3:jadr + 7] = [1, 0, 0, 0]
            mujoco.mj_forward(m, d)
            if old.get("placed_pos") and np.abs(np.array(old["placed_pos"]) - pos).max() > 2e-3:
                raise RuntimeError("placement differs from the original render: %s vs %s" % (old["placed_pos"], pos))
            cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, old["camera"])
            seg_renderer.update_scene(d, camera=cid, scene_option=opt)
            seg = seg_renderer.render().copy()
            mask = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[..., 0], [int(g) for g in geoms])
            n = int(mask.sum())
            img = np.array(Image.open(os.path.join(adir, "scene_full.png")).convert("RGB"))
            v1 = {k: old.get(k) for k in ("visible_px", "mask_bbox", "crop_box", "crop_upscale")}
            new = dict(old)
            new["v1_msaa"] = v1
            new["visible_px"] = n
            new["seg_fix"] = "single-sample segmentation (offsamples=0) on the dev host, crop recut from the job frame"
            new["seg_offsamples"] = 0
            if n > 0:
                ys, xs = np.nonzero(mask)
                x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
                side = int(min(POLICY_PX, max(48, 1.6 * max(x1 - x0 + 1, y1 - y0 + 1))))
                cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                sx = int(min(max(cx - side // 2, 0), POLICY_PX - side))
                sy = int(min(max(cy - side // 2, 0), POLICY_PX - side))
                ob = v1.get("crop_box") or [0, 0, 0, 0]
                changed = (abs(side - ob[2]) > 0.15 * max(ob[2], 1)) or abs((sx + side / 2) - (ob[0] + ob[2] / 2)) > 8 \
                    or abs((sy + side / 2) - (ob[1] + ob[3] / 2)) > 8
                new.update({"mask_bbox": [int(x0), int(y0), int(x1), int(y1)], "crop_box": [sx, sy, side, side],
                            "crop_upscale": max(1, int(round(288 / side))), "crop_changed": bool(changed)})
                if changed:
                    vdir = os.path.join(adir, "v1_msaa")
                    os.makedirs(vdir, exist_ok=True)
                    for fn in ("scene_crop.png", "scene_crop_native.png"):
                        if os.path.exists(os.path.join(adir, fn)):
                            _sh.move(os.path.join(adir, fn), os.path.join(vdir, fn))
                    crop = img[sy:sy + side, sx:sx + side]
                    Image.fromarray(crop).save(os.path.join(adir, "scene_crop_native.png"))
                    up = new["crop_upscale"]
                    Image.fromarray(crop).resize((side * up, side * up), Image.NEAREST).save(
                        os.path.join(adir, "scene_crop.png"))
                else:
                    new["crop_box"], new["crop_upscale"] = v1["crop_box"], v1["crop_upscale"]  # files unchanged
            new["reseg_at"] = RC.now_utc()
            json.dump(new, open(sj + ".tmp", "w"), indent=1)
            os.replace(sj + ".tmp", sj)
            log({"asset_id": spec["asset_id"], "visible_px": n, "v1_visible_px": v1["visible_px"],
                 "crop_changed": new.get("crop_changed")})
        except Exception as e:  # noqa: BLE001
            log({"asset_id": spec["asset_id"], "error": "reseg: %r" % e, "tb": traceback.format_exc()[-800:]})
        finally:
            if jadr is not None:
                d.qpos[jadr:jadr + 7] = parked
    seg_renderer.close()


def scene_mode(a):
    import mujoco
    task_dir, ep = a.episode.rsplit(":", 1)
    xml, states, meta = load_episode(task_dir, int(ep))
    kroot = fix_kitchen_paths(xml)
    add_cameras(kroot, meta.get("cam_configs") or {})
    if a.test_textures:
        from PIL import Image
        png = os.path.join(a.out, "_placeholder_tex.png")
        os.makedirs(a.out, exist_ok=True)
        Image.new("RGB", (8, 8), (180, 160, 140)).save(png)
        placeholder_textures(kroot, png)
    elif a.downscale_textures > 1:
        downscale_textures(kroot, a.texcache, a.downscale_textures)
    if a.max_tex:
        global MAX_TEX, TEXCACHE
        MAX_TEX, TEXCACHE = a.max_tex, a.texcache
        print(json.dumps({"kitchen_textures_capped": cap_textures([kroot.find("asset")], a.texcache, a.max_tex),
                          "max_tex": a.max_tex}), flush=True)
    # reference object: the demo's first object (task object) unless --ref names one
    m0 = mujoco.MjModel.from_xml_string(ET.tostring(kroot, encoding="unicode"))
    d0 = mujoco.MjData(m0)
    if states.shape[1] != 1 + m0.nq + m0.nv + m0.na:
        raise RuntimeError("state layout mismatch: %d vs 1+%d+%d+%d" % (states.shape[1], m0.nq, m0.nv, m0.na))
    d0.qpos[:] = states[0][1:1 + m0.nq]
    mujoco.mj_forward(m0, d0)
    ref_name = a.ref or meta["object_cfgs"][0]["name"]
    bid = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, ref_name + "_main")
    geoms = RC.visible_geoms(m0, groups=(1,), body_ids=RC.subtree_bodies(m0, bid))
    pts = RC.mesh_world_vertices(m0, d0, geoms)
    ref = {"name": ref_name, "body": ref_name + "_main", "nq": int(m0.nq),
           "xy": [float(v) for v in 0.5 * (pts.min(0)[:2] + pts.max(0)[:2])], "bottom_z": float(pts.min(0)[2]),
           "quat": [float(v) for v in d0.xquat[bid]]}
    cams = a.cams.split(",")
    # sanity render of the untouched demo frame 0 for comparison with the dataset video
    os.makedirs(a.out, exist_ok=True)
    from PIL import Image
    r0 = mujoco.Renderer(m0, POLICY_PX, POLICY_PX)
    lead = not a.reseg and (not a.shard or a.shard.startswith("0/"))   # one writer for the shared reference files
    for cam in (cams if lead else []):
        r0.update_scene(d0, camera=mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_CAMERA, cam), scene_option=policy_option())
        Image.fromarray(r0.render()).save(os.path.join(a.out, "_reference_frame0_%s.png" % cam))
    r0.close()
    del m0, d0
    kinfo = {"episode": a.episode, "layout_id": meta.get("layout_id"), "style_id": meta.get("style_id"), "ref": ref,
             "cams": cams, "policy_px": POLICY_PX, "max_tex": a.max_tex, "render_backend": os.environ.get("MUJOCO_GL")}
    if lead:
        json.dump(kinfo, open(os.path.join(a.out, "_scene_episode.json"), "w"), indent=1)
    if a.reseg:
        def needs(s_):
            p_ = os.path.join(a.out, s_["asset_id"], "scene.json")
            if not os.path.exists(p_):
                return False
            return "seg_offsamples" not in json.load(open(p_))
        specs = [s for s in load_assets(a.assets, a.shard) if needs(s)]
    elif a.redo_all:
        def needs2(s_):
            p_ = os.path.join(a.out, s_["asset_id"], "scene.json")
            return not (os.path.exists(p_) and json.load(open(p_)).get("pass_v2"))
        specs = [s for s in load_assets(a.assets, a.shard) if needs2(s)]
    else:
        specs = [s for s in load_assets(a.assets, a.shard)
                 if not os.path.exists(os.path.join(a.out, s["asset_id"], "scene.json"))]
    if a.reverse:
        specs = specs[::-1]
    man = os.path.join(a.out, "manifest-%s-%s.jsonl" % ("reseg" if a.reseg else ("scene2" if a.redo_all else "scene"),
                                                         (a.shard or "all").replace("/", "of")))

    def log(r):
        r = dict(r)
        r["mode"] = "scene"
        RC.append_jsonl(man, r)
        print(json.dumps({k: r[k] for k in r if k in ("asset_id", "visible_px", "camera", "error")}), flush=True)
    for i in range(0, len(specs), a.batch):
        t0 = time.time()
        if a.reseg:
            reseg_batch(specs[i:i + a.batch], kroot, states[0], ref, a.out, log)
            print(json.dumps({"reseg_batch": i // a.batch, "batch_s": round(time.time() - t0, 1)}), flush=True)
            continue
        if a.redo_all:   # keep the previous render of each asset under <asset>/v1/
            import shutil as _sh
            for s_ in specs[i:i + a.batch]:
                adir_ = os.path.join(a.out, s_["asset_id"])
                vdir_ = os.path.join(adir_, "v1")
                for fn_ in ("scene.json", "scene_full.png", "scene_crop.png", "scene_crop_native.png", "v1_msaa"):
                    src_ = os.path.join(adir_, fn_)
                    if os.path.exists(src_) and not os.path.exists(os.path.join(vdir_, fn_)):
                        os.makedirs(vdir_, exist_ok=True)
                        _sh.move(src_, os.path.join(vdir_, fn_))
        rows, tc = scene_batch(specs[i:i + a.batch], kroot, states[0], ref, cams, a.out, log)
        print(json.dumps({"batch": i // a.batch, "n": len(rows), "compile_s": round(tc, 1),
                          "batch_s": round(time.time() - t0, 1)}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["objects", "fixtures", "scene"])
    ap.add_argument("--assets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="")
    ap.add_argument("--episode", default="")
    ap.add_argument("--ref", default="")
    ap.add_argument("--cams", default="robot0_agentview_left,robot0_agentview_right")
    ap.add_argument("--batch", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reverse", action="store_true", help="process the list from the end (a second worker)")
    ap.add_argument("--reseg", action="store_true", help="scene: redo segmentation of crops made with MSAA seg")
    ap.add_argument("--redo-all", action="store_true", help="scene: re-render every asset not yet rendered by the "
                    "fixed code (pass_v2); previous files move to <asset>/v1/")
    ap.add_argument("--test-textures", action="store_true", help="dev-host logic test: tiny placeholder textures")
    ap.add_argument("--downscale-textures", type=int, default=1, help="dev-host check: shrink kitchen textures")
    ap.add_argument("--texcache", default="/tmp/capasset-dev/texcache")
    ap.add_argument("--max-tex", type=int, default=0, help="scene pass: cap 2-D textures at this many px (long side)")
    a = ap.parse_args()
    if a.mode == "scene":
        return scene_mode(a)
    os.makedirs(a.out, exist_ok=True)
    man = os.path.join(a.out, "manifest-%s-%s.jsonl" % (a.mode, (a.shard or "all").replace("/", "of")))
    specs = load_assets(a.assets, a.shard)
    if a.reverse:
        specs = specs[::-1]
    if a.limit:
        specs = specs[:a.limit]
    n_ok = n_err = 0
    for spec in specs:
        meta_p = os.path.join(a.out, spec["asset_id"], "meta.json")
        if os.path.exists(meta_p):
            continue
        try:
            rec = render_neutral(spec, a.out, a.mode)
            json.dump(rec, open(meta_p + ".tmp", "w"), indent=1)
            os.replace(meta_p + ".tmp", meta_p)
            RC.append_jsonl(man, {"asset_id": spec["asset_id"], "mode": a.mode, "ok": True,
                                  "render_s": rec["render_s"], "size_class": rec["size_class"]})
            n_ok += 1
            print(json.dumps({"asset_id": spec["asset_id"], "s": rec["render_s"], "size": rec["bbox_size_m"]}), flush=True)
        except Exception as e:  # noqa: BLE001
            n_err += 1
            RC.append_jsonl(man, {"asset_id": spec["asset_id"], "mode": a.mode, "ok": False, "error": repr(e)[:500],
                                  "tb": traceback.format_exc()[-1500:]})
            print(json.dumps({"asset_id": spec["asset_id"], "error": repr(e)[:300]}), flush=True)
    print(json.dumps({"done": a.mode, "ok": n_ok, "errors": n_err}), flush=True)


if __name__ == "__main__":
    main()
