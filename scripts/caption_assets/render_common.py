"""Shared helpers for the per-asset appearance renders (caption pipeline, 2026-10-11).

Pure MuJoCo (mujoco.Renderer); works under MUJOCO_GL=osmesa or egl. Used by render_rc.py (RoboCasa, robosuite 1.5)
and render_libero.py (LIBERO, robosuite 1.4). Nothing here touches project state: callers write to their own out dir.
"""
import hashlib
import json
import math
import os
import time

import numpy as np

VIEW_PX = 512          # neutral renders
FOVY = 30.0            # free-camera vertical field of view for neutral renders (low perspective distortion)
FILL = 0.86            # target fraction of the frame covered by the object's projected extent
ELEV = -30.0           # 4 azimuth views look down 30 degrees
AZIMUTHS = (45.0, 135.0, 225.0, 315.0)
TOP_ELEV = -89.0
BG_RGB = (0.62, 0.62, 0.62)   # neutral mid-light grey skybox (unlit)

# neutral lighting: camera headlight + one soft key light from above; no shadows; values chosen so a surface facing
# both the camera and the key light stays below saturation for a white texture
NEUTRAL_VISUAL = ('<visual><headlight ambient="0.42 0.42 0.42" diffuse="0.33 0.33 0.33" specular="0.03 0.03 0.03"/>'
                  '<global offwidth="1024" offheight="1024" fovy="%g"/><quality shadowsize="0"/>'
                  '<map znear="0.001" zfar="200"/></visual>' % FOVY)
NEUTRAL_LIGHTS = ('<light name="cap_key" directional="true" pos="0 0 5" dir="0.2 0.25 -1" diffuse="0.22 0.22 0.22" '
                  'specular="0.05 0.05 0.05" castshadow="false"/>')
SKYBOX = ('<texture name="cap_sky" type="skybox" builtin="flat" rgb1="%g %g %g" rgb2="%g %g %g" width="8" height="8"/>'
          % (BG_RGB + BG_RGB))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_tree(files):
    """sha256 over (relative name, file sha256) of a list of (name, path)."""
    h = hashlib.sha256()
    for name, path in sorted(files):
        h.update(name.encode() + b"\0" + sha256_file(path).encode() + b"\n")
    return h.hexdigest()


def cam_axes(azimuth, elevation):
    """MuJoCo free-camera frame (mjv_updateCamera): forward, up, right for azimuth/elevation in degrees."""
    a, e = math.radians(azimuth), math.radians(elevation)
    fwd = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    up = np.array([-math.sin(e) * math.cos(a), -math.sin(e) * math.sin(a), math.cos(e)])
    right = np.cross(fwd, up)
    return fwd, up, right


def project_free(points, lookat, distance, azimuth, elevation, fovy, px):
    """Pixel coords (x right, y down) of world points for a MuJoCo free camera, square image of px."""
    fwd, up, right = cam_axes(azimuth, elevation)
    eye = np.asarray(lookat) - distance * fwd
    d = points - eye
    z = d @ fwd
    f = (px / 2.0) / math.tan(math.radians(fovy) / 2.0)
    x = px / 2.0 + f * (d @ right) / z
    y = px / 2.0 - f * (d @ up) / z
    return np.stack([x, y], 1), z


def fit_free_camera(points, azimuth, elevation, fovy=FOVY, px=VIEW_PX, fill=FILL, iters=4):
    """Choose lookat/distance so the projected points are centred and span about `fill` of the frame.

    Scans distances (log grid) and keeps the closest one whose recentred projection fits inside fill*px while every
    point stays in front of the camera by at least 20% of the distance (tall objects seen from the top cannot fill
    the frame without the camera entering them)."""
    center = 0.5 * (points.min(0) + points.max(0))
    radius = max(1e-3, 0.5 * float(np.linalg.norm(points.max(0) - points.min(0))))
    _, up, right = cam_axes(azimuth, elevation)
    f = (px / 2.0) / math.tan(math.radians(fovy) / 2.0)

    def centred(dist):
        lookat = center.copy()
        for _ in range(iters):
            uv, z = project_free(points, lookat, dist, azimuth, elevation, fovy, px)
            if (z <= 0.2 * dist).any():
                return None, None
            lo, hi = uv.min(0), uv.max(0)
            cx, cy = 0.5 * (lo + hi)
            lookat = lookat + right * (cx - px / 2.0) * dist / f - up * (cy - px / 2.0) * dist / f
        uv, z = project_free(points, lookat, dist, azimuth, elevation, fovy, px)
        if (z <= 0.2 * dist).any():
            return None, None
        return lookat, float(max(uv.max(0) - uv.min(0)))

    d_far = 4.0 * radius / math.sin(math.radians(fovy) / 2.0)
    best = None
    for k in range(60):
        dist = d_far * (0.93 ** k)
        lookat, ext = centred(dist)
        if lookat is None:
            break
        if ext <= fill * px:
            best = (lookat, dist)
        else:
            break
    if best is None:
        lookat, _ = centred(d_far)
        best = (lookat if lookat is not None else center, d_far)
    return best


def mesh_world_vertices(m, d, geom_ids, max_points=6000, rng_seed=0):
    """World-frame vertices of mesh geoms (and box/sphere/cylinder corners for primitives) among geom_ids."""
    import mujoco
    pts = []
    for g in geom_ids:
        pos, mat = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            v = m.mesh_vert[a:a + n]
            pts.append(v @ mat.T + pos)
        else:
            s = m.geom_size[g]
            t = m.geom_type[g]
            if t == mujoco.mjtGeom.mjGEOM_BOX:
                h = s[:3]
            elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
                h = np.array([s[0]] * 3)
            elif t in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
                h = np.array([s[0], s[0], s[1] + (s[0] if t == mujoco.mjtGeom.mjGEOM_CAPSULE else 0)])
            elif t == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                h = s[:3]
            else:
                continue
            c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
            pts.append(c @ mat.T + pos)
    if not pts:
        return np.zeros((0, 3))
    p = np.concatenate(pts, 0)
    if len(p) > max_points:
        idx = np.random.default_rng(rng_seed).choice(len(p), max_points, replace=False)
        # always keep the extreme points so the fit is exact
        ext = np.concatenate([p.argmin(0), p.argmax(0)])
        p = p[np.unique(np.concatenate([idx, ext]))]
    return p


def visible_geoms(m, groups=(1,), body_ids=None, include_invisible=False):
    """Geoms in the given groups that are actually drawn (alpha > 0 or material), optionally under some bodies."""
    import mujoco
    out = []
    for g in range(m.ngeom):
        if m.geom_group[g] not in groups:
            continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if "reg_" in name and not include_invisible:
            continue
        mat = m.geom_matid[g]
        alpha = m.mat_rgba[mat][3] if mat >= 0 else m.geom_rgba[g][3]
        if alpha <= 0.01 and not include_invisible:
            continue
        if body_ids is not None and m.geom_bodyid[g] not in body_ids:
            continue
        out.append(g)
    return out


def subtree_bodies(m, root_body):
    out = {root_body}
    changed = True
    while changed:
        changed = False
        for b in range(m.nbody):
            if b not in out and m.body_parentid[b] in out:
                out.add(b)
                changed = True
    return out


def make_option(groups=(1,)):
    import mujoco
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    for g in groups:
        opt.geomgroup[g] = 1
    opt.sitegroup[:] = 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_STATIC] = 1
    return opt


def render_free(renderer, m, d, opt, lookat, distance, azimuth, elevation, seg=False):
    import mujoco
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    if seg:
        renderer.enable_segmentation_rendering()
    renderer.update_scene(d, camera=cam, scene_option=opt)
    img = renderer.render().copy()
    if seg:
        renderer.disable_segmentation_rendering()
    return img


def render_views(m, d, geom_ids, out_dir, prefix="", groups=(1,), px=VIEW_PX, views=None, renderer=None):
    """Neutral renders of the given geoms: 4 azimuths at -30 deg + top. Returns list of view records."""
    import mujoco
    from PIL import Image
    m.vis.global_.fovy = FOVY
    pts = mesh_world_vertices(m, d, geom_ids)
    if len(pts) == 0:
        raise RuntimeError("no visible geometry")
    own = renderer is None
    if own:
        renderer = mujoco.Renderer(m, px, px)
    opt = make_option(groups)
    views = views or [("az%03d" % a, a, ELEV) for a in AZIMUTHS] + [("top", 90.0, TOP_ELEV)]
    geom_set = set(int(g) for g in geom_ids)
    recs = []
    for name, az, el in views:
        lookat, dist = fit_free_camera(pts, az, el, FOVY, px)
        img = render_free(renderer, m, d, opt, lookat, dist, az, el)
        segimg = render_free(renderer, m, d, opt, lookat, dist, az, el, seg=True)
        mask = (segimg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(segimg[..., 0], list(geom_set))
        fn = "%s%s.png" % (prefix, name)
        Image.fromarray(img).save(os.path.join(out_dir, fn))
        ys, xs = np.nonzero(mask)
        recs.append({"file": fn, "azimuth": az, "elevation": el, "fovy": FOVY, "px": px,
                     "lookat": [round(float(v), 5) for v in lookat], "distance": round(float(dist), 5),
                     "mask_px": int(mask.sum()),
                     "mask_bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None})
    if own:
        renderer.close()
    return recs


def size_class(max_dim_m):
    """Size class from the simulator bbox (largest dimension, metres). Thresholds documented in the ops note."""
    if max_dim_m < 0.05:
        return "tiny"
    if max_dim_m < 0.12:
        return "small"
    if max_dim_m < 0.25:
        return "medium"
    if max_dim_m < 0.50:
        return "large"
    return "very_large"


def bbox_record(pts):
    lo, hi = pts.min(0), pts.max(0)
    ext = hi - lo
    return {"bbox_min_m": [round(float(v), 4) for v in lo], "bbox_max_m": [round(float(v), 4) for v in hi],
            "bbox_size_m": [round(float(v), 4) for v in ext], "max_dim_m": round(float(ext.max()), 4),
            "size_class": size_class(float(ext.max()))}


def append_jsonl(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
