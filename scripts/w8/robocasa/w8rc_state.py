"""RoboCasa365 per-frame state records (Context-for-VLA).

The one code path that feeds w8rc_text's renderers, offline (the offline replay of every release demo
restored with the evaluation runner's own restore_dataset_episode in the evaluation env -- the path that rendered the clean
training images -- and every recorded state put back, exactly as the W1 training text was made) and online (the evaluation
runner through the evaluation overlay of robocasa_context.py, at every action-chunk start).

Observability (the project notes): an entity -- a task object or a task fixture of
robocasa_context.SceneSpec (spec.objects, spec.fixtures; v2.2 order) -- is VISIBLE at a frame iff its segmentation mask
covers >= VIS_MIN_PX pixels of at least one of the three policy cameras (robot0_agentview_left = the policy's base image,
robot0_eye_in_hand = wrist, robot0_agentview_right = right), rendered at 256 x 256 (the policy images' cameras and
resolution) from that frame's simulator state:
  * masks: MuJoCo's segmentation pass (mjRND_SEGMENT | mjRND_IDCOLOR, as robosuite's
    MjRenderContext.render(segmentation=True)) rendered in a dedicated MjrContext made WITHOUT multisampling inside the
    env's GL context (SEG_METHOD 'nomsaa-context'; the env's own offscreen buffer is multisampled, and on NVIDIA EGL its
    resolve averages neighbouring IDs into wrong ones), read back with mjr_readPixels and decoded per scene geom (colour =
    scene-geom index + 1, the same decoding as robosuite's read_pixels); the render options are the env's own (geom groups
    1 and 2, i.e. exactly the geoms the RGB images draw), except that sites are not drawn in this pass (sitegroup
    cleared): robosuite's visualisation sites (the grip-site cylinder) are fully transparent in the policy images but would
    be painted opaque by the ID-colour pass. Transparent geoms (glass, water) occlude like opaque ones
    (conservative: what is seen only through tinted glass counts as hidden). Robot geoms belong to no entity but occlude;
  * ownership: a geom belongs to the entity whose root body (env.objects[o].root_body, fixture.root_body) is the geom's
    body or its nearest ancestor among the entity roots (body subtree; visual and collision geoms alike);
  * the camera frustum is never used for visibility; the base-camera projection below only writes WHERE a visible
    object is.
frame_record(env, ctx, extract) -> dict (JSON-serialisable; env = the robosuite env, ctx = the live
robocasa_context.EpisodeContext after its observe() of this frame, extract = that module's extract):
  px    [[base_px, wrist_px, right_px]] per entity (scene 'entities' order: objects, then fixtures)
  obj   {object: [row, col, inside, loc, held]}: <row, col> = floor of the base-image projection (row 0 at the top,
        as the policy image; camera fovy from the model) of the object's body position, inside = 1 when that
        projection lies in the 256 x 256 image in front of the camera; loc = extract()'s location ('obj:<name>',
        'fx:<ref>', 'gripper' or None) as the W1 tracker holds it (stable for LOC_STABLE = 3 frames); held =
        EpisodeContext's held flag
  fx    {fixture ref: {feature: value}}: extract()'s fixture predicates as the W1 tracker holds them (stable for
        FIXTURE_STABLE = 2 frames), for the fixtures with dynamic features
  fing  [q1, q2] finger joint positions (m, 5 decimals); eef [x, y, z] end-effector site in the mobile base's centre
        site frame (m, 5 decimals; = robot0_base_to_eef_pos, the policy state's first three numbers)
scene_info(env, ctx) -> per-episode constants (entities, object names / categories, fixture words / classes / features /
rack words, renderer). Reads simulator state only; the segmentation pass draws into its own framebuffer, so the policy
images are unchanged (checked bit-exact on the first frame of every replayed demo and by the replay's RGB gate).
Projections and frames are computed in plain Python floats (no BLAS) so that the text does not depend on the CPU's
vector unit. numpy + mujoco (+ robosuite / robocasa through the env).
"""
from __future__ import annotations

import contextlib
import hashlib
import math
import os

VERSION = "w8-robocasa-state-v4"   # v2: debounced fixture / location states; v3: segmentation in a dedicated
                                   # non-multisampled MjrContext (MuJoCo calls only); v4: names from robocasa_context
                                   # v2.3 (given when first seen), pixels shared with its observe()
CAMERAS = ("robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right")   # policy image order
BASE_CAMERA = CAMERAS[0]
IMAGE = 256
VIS_MIN_PX = 20          # pixels of one 256 x 256 camera image for an entity to count as visible
ROUND = 5
# How the ID-colour segmentation pass is rendered. The env's offscreen context is multisampled (offsamples 4): on NVIDIA
# EGL the resolve averages IDs at edges into wrong / out-of-scene IDs (v1 replays); OSMesa (llvmpipe) gives the
# exact IDs either way. 'env-context' = v1 (the env's own context); 'multisample-off' = the env's context with
# GL_MULTISAMPLE disabled through PyOpenGL (v2; unusable on the EGL runtime, whose PyOpenGL GL entry points are
# misaligned: glGetError returns garbage); 'nomsaa-context' = a dedicated context made without multisampling, MuJoCo
# calls only (v3).
SEG_METHOD = os.environ.get("W8RC_SEG_METHOD_TEST") or "nomsaa-context"   # the env override is for tests only


def _np():
    import numpy as np
    return np


# ------------------------------------------------------------------------------------------------- entities
class EntityMap:
    """geom id -> entity index for one compiled model (objects then fixtures, SceneSpec order)."""

    def __init__(self, env, spec):
        np = _np()
        m = env.sim.model
        self.entities = ["obj:" + o for o in spec.objects] + ["fx:" + r for r in spec.fixtures]
        roots = [getattr(env.objects[o], "root_body", None) for o in spec.objects] + \
                [getattr(fx, "root_body", None) for fx in spec.fixtures.values()]
        nb = int(m.nbody)
        owner = np.full(nb, -1, np.int64)
        self.missing, self.shared = [], []
        for i, rb in enumerate(roots):
            try:
                bid = int(m.body_name2id(rb))
            except Exception:  # noqa: BLE001  (no such body: the entity is never visible)
                self.missing.append(self.entities[i])
                continue
            if owner[bid] >= 0:
                self.shared.append([self.entities[int(owner[bid])], self.entities[i]])
                continue
            owner[bid] = i
        explicit = owner >= 0
        parent = np.asarray(m.body_parentid, dtype=np.int64)
        if nb > 1 and not bool((parent[1:] < np.arange(1, nb)).all()):
            raise RuntimeError("w8rc: body tree not in parent-first order")
        for b in range(1, nb):          # nearest entity root among the ancestors
            if not explicit[b] and owner[parent[b]] >= 0:
                owner[b] = owner[parent[b]]
        self.geom_entity = owner[np.asarray(m.geom_bodyid, dtype=np.int64)]
        self.cam_ids = [int(m.camera_name2id(c)) for c in CAMERAS]
        self.key = (int(m.nbody), int(m.ngeom), int(m.ncam))
        self.n = len(self.entities)


GL_MULTISAMPLE = 0x809D


def _raw_gl():
    """glGetError / glEnable / glDisable without PyOpenGL's error checking (on EGL a pending MuJoCo error makes even
    PyOpenGL's checked glGetError raise)."""
    from OpenGL.raw.GL.VERSION.GL_1_0 import glDisable, glEnable, glGetError
    return glGetError, glEnable, glDisable


def _drain_gl_errors():
    get_error = _raw_gl()[0]
    for _ in range(64):      # MuJoCo can leave an error pending
        if get_error() == 0:
            return


def _seg_context(ctxr):
    """SEG_METHOD 'nomsaa-context': a dedicated MjrContext without multisampling, made in the env's GL context and
    owned by the env's render context (freed by its patched __del__ while that GL context is current)."""
    import mujoco
    m = ctxr.model._model
    key = (id(m), int(m.nbody), int(m.ngeom), int(m.nmesh), int(m.ntex))
    con = getattr(ctxr, "_w8rc_seg_con", None)
    if con is not None and getattr(ctxr, "_w8rc_seg_key", None) == key:
        return con
    _patch_render_context_del(type(ctxr))
    ctxr.gl_ctx.make_current()
    if con is not None:     # the render context now draws another model: its context is rebuilt for that model
        con.free()
        ctxr._w8rc_seg_con = None
    old = int(m.vis.quality.offsamples)
    m.vis.quality.offsamples = 0
    try:
        con = mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_150)
    finally:
        m.vis.quality.offsamples = old
    mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, ctxr.con)
    ctxr._w8rc_seg_con = con
    ctxr._w8rc_seg_key = key
    ctxr._w8rc_seg_scene = mujoco.MjvScene(m, maxgeom=10000)
    return con


def _patch_render_context_del(cls):
    if getattr(cls, "_w8rc_del_patched", False):
        return
    orig = cls.__del__

    def __del__(self):
        con = self.__dict__.pop("_w8rc_seg_con", None)
        if con is not None:
            try:
                self.gl_ctx.make_current()
                con.free()
            except Exception:  # noqa: BLE001
                pass
            del con
        orig(self)

    cls.__del__ = __del__
    cls._w8rc_del_patched = True


def entity_pixels(env, emap):
    """(n_entities x 3) pixel counts of every entity in the three cameras' segmentation renders of the current state."""
    np = _np()
    import mujoco
    from robosuite.utils import binding_utils as bu
    sim = env.sim
    ctxr = sim._render_context_offscreen     # fetched per call: a context object must never outlive its sim
    if ctxr is None:
        raise RuntimeError("w8rc: the env has no offscreen render context")
    out = np.zeros((emap.n, len(CAMERAS)), np.int64)
    buf = np.empty((IMAGE, IMAGE, 3), np.uint8)
    geom_t = int(mujoco.mjtObj.mjOBJ_GEOM)
    vp = mujoco.MjrRect(0, 0, IMAGE, IMAGE)
    lock = getattr(bu, "_MjSim_render_lock", None) or contextlib.nullcontext()
    with lock:
        if SEG_METHOD == "nomsaa-context":
            con = _seg_context(ctxr)
            scn = ctxr._w8rc_seg_scene
            vopt = mujoco.MjvOption()
            vopt.geomgroup[:] = ctxr.vopt.geomgroup
            vopt.flags[:] = ctxr.vopt.flags
            vopt.sitegroup[:] = 0
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            pert = mujoco.MjvPerturb()
        saved = np.array(ctxr.vopt.sitegroup, copy=True)
        try:
            ctxr.vopt.sitegroup[:] = 0
            for j, cid in enumerate(emap.cam_ids):
                if SEG_METHOD == "nomsaa-context":
                    ctxr.gl_ctx.make_current()
                    cam.fixedcamid = cid
                    mujoco.mjv_updateScene(ctxr.model._model, ctxr.data._data, vopt, pert, cam,
                                           mujoco.mjtCatBit.mjCAT_ALL, scn)
                    scn.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = 1
                    scn.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = 1
                    mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, con)
                    try:
                        mujoco.mjr_render(vp, scn, con)
                        mujoco.mjr_readPixels(rgb=buf, depth=None, viewport=vp, con=con)
                    finally:
                        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, ctxr.con)
                elif SEG_METHOD == "multisample-off":
                    _, gl_enable, gl_disable = _raw_gl()
                    ctxr.gl_ctx.make_current()
                    _drain_gl_errors()
                    gl_disable(GL_MULTISAMPLE)
                    try:
                        ctxr.render(IMAGE, IMAGE, camera_id=cid, segmentation=True)
                        mujoco.mjr_readPixels(rgb=buf, depth=None, viewport=vp, con=ctxr.con)
                    finally:
                        _drain_gl_errors()
                        gl_enable(GL_MULTISAMPLE)
                else:   # 'env-context' (v1): the env's own multisampled context
                    ctxr.render(IMAGE, IMAGE, camera_id=cid, segmentation=True)
                    mujoco.mjr_readPixels(rgb=buf, depth=None, viewport=vp, con=ctxr.con)
                sid = buf[..., 0].astype(np.int64) | (buf[..., 1].astype(np.int64) << 8) | \
                    (buf[..., 2].astype(np.int64) << 16)
                geoms = scn if SEG_METHOD == "nomsaa-context" else ctxr.scn
                nscn = int(geoms.ngeom)
                counts = np.bincount(sid.ravel(), minlength=nscn + 1)
                if len(counts) > nscn + 1 and int(counts[nscn + 1:].sum()):
                    raise RuntimeError("w8rc: %d segmentation pixels outside the %d scene geoms (render context state?)"
                                       % (int(counts[nscn + 1:].sum()), nscn))
                for s_ in np.nonzero(counts[1:nscn + 1])[0].tolist():
                    g = geoms.geoms[s_]
                    if int(g.objtype) != geom_t:
                        continue
                    gid = int(g.objid)
                    if 0 <= gid < len(emap.geom_entity):
                        e = int(emap.geom_entity[gid])
                        if e >= 0:
                            out[e, j] += int(counts[s_ + 1])
        finally:
            ctxr.vopt.sitegroup[:] = saved
    return out


# ------------------------------------------------------------------------------------------------- geometry
def _floats(a):
    return [float(x) for x in _np().asarray(a, dtype="float64").reshape(-1)]


def _rel(R9, origin, p):
    """R^T (p - origin) for a row-major 3 x 3 rotation R9 (plain floats, fixed evaluation order)."""
    d0, d1, d2 = p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]
    return (R9[0] * d0 + R9[3] * d1 + R9[6] * d2,
            R9[1] * d0 + R9[4] * d1 + R9[7] * d2,
            R9[2] * d0 + R9[5] * d1 + R9[8] * d2)


def base_pixel(sim, cam_id, p):
    """(row, col, inside) of world point p in the base camera image (OpenCV orientation: row 0 at the top)."""
    c = _rel(_floats(sim.data.cam_xmat[cam_id]), _floats(sim.data.cam_xpos[cam_id]), p)
    depth = -c[2]
    if depth <= 1e-9:
        return None, None, 0
    f = (IMAGE / 2.0) / math.tan(math.radians(float(sim.model.cam_fovy[cam_id])) / 2.0)
    col = int(math.floor(IMAGE / 2.0 + f * c[0] / depth))
    row = int(math.floor(IMAGE / 2.0 - f * c[1] / depth))
    return row, col, int(0 <= row < IMAGE and 0 <= col < IMAGE)


def eef_in_base(env, spec):
    sim = env.sim
    site = env.robots[0].robot_model.base.correct_naming("center")
    sid = int(sim.model.site_name2id(site))
    rel = _rel(_floats(sim.data.site_xmat[sid]), _floats(sim.data.site_xpos[sid]),
               _floats(sim.data.site_xpos[spec.eef_site]))
    return [round(v, ROUND) for v in rel]


# ------------------------------------------------------------------------------------------------- records
def scene_info(env, ctx, emap):
    spec = ctx.spec
    fx_out = []
    for ref, fx in spec.fixtures.items():
        fx_out.append({"key": ref, "word": spec.fx_lang[ref], "cls": type(fx).__name__,
                       "features": list(spec.features.get(ref, [])),
                       "rack_words": {feat: word for (r, feat), word in spec.rack_word.items() if r == ref}})
    base = emap.cam_ids[0]
    return {"version": VERSION, "instruction": ctx.instruction, "entities": list(emap.entities),
            "objects": [{"key": o, "lang": spec.lang.get(o), "cat": spec.cat[o],
                         "named_at": getattr(ctx, "named_at", {}).get(o), "forced": getattr(ctx, "forced", {}).get(o)}
                        for o in spec.objects],
            "group_style": dict(getattr(ctx, "group_style", {})),
            "containers": sorted(str(r) for r in (getattr(spec, "containers", None) or {})),
            "fixtures": fx_out, "missing_roots": list(emap.missing), "shared_roots": list(emap.shared),
            "cameras": list(CAMERAS), "base_camera": BASE_CAMERA, "image": IMAGE, "vis_min_px": VIS_MIN_PX,
            "base_fovy": float(env.sim.model.cam_fovy[base]), "mujoco_gl": os.environ.get("MUJOCO_GL"),
            "seg_method": SEG_METHOD}


def _plain(v):
    return bool(v) if isinstance(v, bool) or type(v).__name__ == "bool_" else v


def frame_record(env, ctx, extract, emap, px=None):
    """See the module docstring. Called right after ctx.observe() of this frame (the replay after every frame, the
    runner at a chunk start): object locations and fixture states are the W1 tracker's own stable values of extract()'s
    predicates (ctx.obj[o]['loc'] after LOC_STABLE = 3 frames, ctx.fx[(ref, feat)] after FIXTURE_STABLE = 2 frames), so
    a one-frame contact flicker (a finger brushing the microwave's stop button) neither flickers the text nor makes the
    closed loop differ from the replay. extract is kept in the signature (the overlay passes it) but not called: observe()
    has just run it on this state."""
    spec = ctx.spec
    sim = env.sim
    if px is None:          # robocasa_context v2.3 passes the pixels its observe() of this frame rendered
        px = entity_pixels(env, emap)
    objs = {}
    for o in spec.objects:
        r, c, inside = base_pixel(sim, emap.cam_ids[0], _floats(sim.data.body_xpos[spec.body_id[o]]))
        objs[o] = [r, c, inside, ctx.obj[o]["loc"].value, int(bool(ctx.obj[o]["held"]))]
    fx = {}
    for (ref, feat), deb in sorted(ctx.fx.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        if not isinstance(ref, str) or not hasattr(deb, "value") or ref not in spec.features or not spec.features[ref]:
            continue
        if deb.value is not None:
            fx.setdefault(ref, {})[feat] = _plain(deb.value)
    fing = [round(float(sim.data.qpos[a]), ROUND) for a in spec.finger_qpos]
    return {"px": px.tolist(), "obj": objs, "fx": fx, "fing": fing, "eef": eef_in_base(env, spec)}


def scene_frame(env, ctx, extract):
    """(scene constants, frame record) of the env's current state; the EntityMap and scene are cached on the ctx (one
    episode) and rebuilt if the compiled model changed. A robocasa_context v2.3 context renders its own (its names
    change while the episode runs; its observe() has the pixels of this frame)."""
    if hasattr(ctx, "w8rc_scene_frame"):
        return ctx.w8rc_scene_frame(env)
    m = env.sim.model
    cache = getattr(ctx, "_w8rc_cache", None)
    key = (int(m.nbody), int(m.ngeom), int(m.ncam))
    if cache is None or cache[0].key != key:
        emap = EntityMap(env, ctx.spec)
        cache = (emap, scene_info(env, ctx, emap))
        ctx._w8rc_cache = cache
    emap, scene = cache
    return scene, frame_record(env, ctx, extract, emap)


def set_recorded(env, state):
    """= scripts/w1/robocasa_replay.set_recorded (the W1 training-text replay): recorded state -> fixture hooks ->
    recorded state again."""
    env.sim.set_state_from_flattened(state)
    env.sim.forward()
    env.update_state()
    env.sim.set_state_from_flattened(state)
    env.sim.forward()


# ------------------------------------------------------------------------------------------------- online audit
class Audit:
    """Audit only (the evaluation overlay runner's --w8-audit-states, with --dataset-dir against the mock replay server): the
    demo's recorded states are put back -- s_0 after the restore, s_{t+1} after every env.step -- so the runner's
    EpisodeContext and the w8 texts see exactly the states the offline replay saw; with every_step the record and every
    w8 text of every frame are kept (frame index = demo frame)."""

    def __init__(self, dataset_dir, episode, every_step, texts_module, extract):
        import pathlib
        import robocasa.utils.lerobot_utils as LU
        self.states = LU.get_episode_states(pathlib.Path(dataset_dir), int(episode))
        self.every_step, self.tx, self.extract = bool(every_step), texts_module, extract
        self.frames, self.forced, self.beyond = {}, 0, 0
        self.scene = None

    def begin(self, env):
        env.sim.set_state_from_flattened(self.states[0])
        env.sim.forward()

    def force(self, env, frame):
        if frame < len(self.states):
            set_recorded(env, self.states[frame])
            self.forced += 1
        else:
            self.beyond += 1

    def record(self, ctx, env, frame, ext=None):
        if not self.every_step or frame in self.frames or frame >= len(self.states):
            return
        scene, rec = scene_frame(env, ctx, self.extract)
        self.scene = scene
        self.frames[frame] = {"record": rec, "fields": ctx.fields(),
                              "subtask": ext.subtask.text if ext is not None else None,
                              "texts": {c: self.tx.w8rc_prompt(c, ctx.instruction, scene, rec)
                                        for c in self.tx.W8RC_CONDITIONS}}

    def result(self):
        return {"version": VERSION, "text_version": self.tx.VERSION, "states": len(self.states), "forced": self.forced,
                "beyond_states": self.beyond, "scene": self.scene,
                "frames": {str(k): v for k, v in sorted(self.frames.items())}}


def module_sha256() -> str:
    with open(__file__, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
