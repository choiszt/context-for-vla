"""Per-frame state records from the RoboMME simulator (Context-for-VLA). The one code path that feeds w8_text's renderers,
offline (the replay script w8_replay.py: every release demo replayed with its own recorded actions) and
online (the eval runner through an overlay of robomme_context.py).

Observability (a context may only contain what has been observed): an object is VISIBLE at a frame iff its segmentation mask covers at least
VIS_MIN_PX pixels in the front (base_camera) or the wrist (hand_camera) image of THAT frame -- the two 256 x 256 images the
policy receives. The masks are the per-actor segmentation ManiSkill renders with the images (obs_mode
rgb+depth+segmentation in evaluation, rgb+segmentation in the offline replay); install_hooks() makes the RoboMME
DemonstrationWrapper keep the latest masks on the unwrapped env (u._w8_seg) without changing what it returns. Nothing
here uses the camera frustum for visibility; projections are used only to write positions of objects that are visible.

frame_record(ctx, info) -> dict (JSON-serialisable; ctx = the live robomme_context.EpisodeContext, after its update() of
the current step; info = the step's info dict):
  objs   {key: [front_px, wrist_px, row, col, on_image, x_cm, y_cm, z_cm, grasped]} for EVERY task object (visible or not;
         renderers must test visibility): front-image projection <row, col> of the object's reference point
         (robomme_context.FrontCamera, clamped to the image; on_image = 1 when the unclamped
         projection is inside), position in the robot base frame (x forward, y left, z up; cm, 2 decimals), grasped =
         agent.is_grasping(object) (0 for the stick robot)
  st     {key: value} kind-specific dynamic state: button -> joint position (m, <= 0, pressed is negative);
         cube in PickHighlight -> [is_highlighted, disk_front_px, disk_wrist_px] (the highlight disk under it)
  tcp    [x_cm, y_cm, z_cm] of the tool centre point in the robot base frame
  fing   [q7, q8] finger joint positions (m; panda gripper) or None (stick robot)
  sub    the C text (info['simple_subgoal_online'] = robomme_context.current_subgoal)
  tmpl   env.current_subgoal_segment (the benchmark's grounded template, '<>' slots) or None
  seg    [key | None, ...] env.current_segment mapped to object keys (None: not a task object)
  tk     env.timestep (the online checker's pointer into task_list = number of completed task_list entries)
  progress, memory   the causal tracker's fields (ctx.fields()), cross-checked against the release
scene_info(ctx) -> per-episode constants: objects [{key, kind, colour, name}] (stable order), task_list [[name, demo,
template]], robot ('panda' | 'stick'), button_travel (m).
Reads simulator state and the stored masks only; never steps, renders or changes the env (frame 0 of the offline replay
renders through render_now()). numpy (+ torch tensors via .cpu()).
"""
from __future__ import annotations

import hashlib
import math
import re

VERSION = "w8-robomme-state-v1"
CAMERAS = ("base_camera", "hand_camera")
VIS_MIN_PX = 20          # pixels of a 256 x 256 camera image (any camera) for an object to count as visible
COLOURS = ("red", "green", "blue", "yellow", "purple", "orange", "white", "black")
SKIP_NAMES = ("table-workspace", "ground")
SKIP_PREFIX = ("panda_", "camera_")

# kind of an object from its actor / articulation name; first match wins. Task-specific overrides first.
TASK_KIND = {("VideoRepick", re.compile(r"^bin_\d+$")): "cube",       # VideoRepick's cubes are actors named bin_<k>
             ("RouteStick", re.compile(r"^target_cube_\d+$")): "stick"}  # RouteStick's upright sticks on targets
KIND_RULES = (
    (re.compile(r"^(?:target_)?cube(?:_(?:%s))?(?:_\d+)?$" % "|".join(COLOURS)), "cube"),
    (re.compile(r"^target_cube_(?:%s)$" % "|".join(COLOURS)), "cube"),
    (re.compile(r"^fixed_cube(?:_\d+)?$"), "cube"),
    (re.compile(r"^bin_\d+$"), "container"),
    (re.compile(r"^board_with_hole$"), "bin"),
    (re.compile(r"^button(?:_\w+)?$"), "button"),
    (re.compile(r"^(?:temp_)?target(?:_\d+)?$"), "target"),
    (re.compile(r"^goal_site(?:_\d+)?$"), "target"),
    (re.compile(r"^peg(?:_\d+)?(?:_(?:head|tail))?$"), "peg"),
    (re.compile(r"^box_with_hole$"), "box"),
)


def _np(x):
    import numpy as np
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


# ------------------------------------------------------------------------------------------------- hooks
_DUMMY = None


def stash_obs(u, obs):
    """Keep the segmentation masks of a raw ManiSkill observation on the unwrapped env: u._w8_seg = {camera: HxW int32
    array} (None when the observation carries no sensor data, e.g. the offline replay's skipped reset renders)."""
    import numpy as np
    seg = None
    if isinstance(obs, dict) and "sensor_data" in obs:
        seg = {}
        for cam in CAMERAS:
            s = (obs["sensor_data"].get(cam) or {}).get("segmentation")
            if s is not None:
                a = _np(s)
                while a.ndim > 2:
                    a = a[0] if a.shape[0] == 1 else a[..., 0]
                seg[cam] = np.ascontiguousarray(a.astype(np.int32))
    u._w8_seg = seg


def install_hooks():
    """Idempotent. (1) DemonstrationWrapper._augment_obs_and_info first stores the step's masks on the unwrapped env
    (stash_obs); an observation without sensor data (offline reset with rendering skipped) is replaced by a 1 x 1 dummy
    picture, as the release builder does. (2) BaseEnv.get_obs returns {} while
    u._w8_skip_render is true (set only by the offline replay around env.reset(), whose video-demonstration frames are
    never shown to the policy as a current frame)."""
    global _DUMMY
    import importlib
    import torch
    DW = importlib.import_module("robomme.env_record_wrapper.DemonstrationWrapper").DemonstrationWrapper
    if not getattr(DW, "_w8_hooked", False):
        cam = {"rgb": torch.zeros((1, 1, 1, 3), dtype=torch.uint8)}
        _DUMMY = {"sensor_data": {"base_camera": cam, "hand_camera": cam}, "sensor_param": {}}
        orig_aug = DW._augment_obs_and_info

        def aug(self, obs, info, action):
            stash_obs(self.unwrapped, obs)
            if not isinstance(obs, dict) or "sensor_data" not in obs:
                obs = _DUMMY
            return orig_aug(self, obs, info, action)

        DW._augment_obs_and_info = aug
        DW._w8_hooked = True
    from mani_skill.envs.sapien_env import BaseEnv
    if not getattr(BaseEnv, "_w8_hooked", False):
        orig_get_obs = BaseEnv.get_obs

        def get_obs(self, info=None, unflattened=False):
            if getattr(self, "_w8_skip_render", False):
                return {}
            return orig_get_obs(self, info, unflattened)

        BaseEnv.get_obs = get_obs
        BaseEnv._w8_hooked = True


def render_now(u):
    """Render the current state's sensors once and keep the masks (offline replay, frame 0 after a skipped reset)."""
    u._w8_skip_render = False
    stash_obs(u, u.get_obs(unflattened=True))


# ------------------------------------------------------------------------------------------------- objects
def colour_of(name: str):
    for c in COLOURS:
        if c in (name or ""):
            return c
    return None


def kind_of(task: str, name: str):
    for (t, rx), kind in TASK_KIND.items():
        if t == task and rx.match(name):
            return kind
    for rx, kind in KIND_RULES:
        if rx.match(name):
            return kind
    return None


def _group_name(obj) -> str:
    """Object key of a segmentation entry: an articulation link belongs to its articulation (the two links of a button);
    a peg's head / tail actors belong to the peg (peg_<k>_head -> peg_<k>, peg_head -> peg)."""
    art = getattr(obj, "articulation", None)
    if art is not None and getattr(art, "name", None):
        return str(art.name)
    name = str(getattr(obj, "name", "") or "")
    m = re.match(r"^(peg(?:_\d+)?)_(?:head|tail)$", name)
    return m.group(1) if m else name


def _seg_id(actor):
    """Segmentation id of an actor created after scene loading (not in u.segmentation_id_map): its per_scene_id."""
    sid = getattr(actor, "per_scene_id", None)
    if sid is None:
        return None
    try:
        return int(_np(sid).reshape(-1)[0])
    except Exception:  # noqa: BLE001
        return None


def highlight_disks(u):
    """PickHighlight: [(cube name, disk segmentation id, is_highlighted)] from the env's highlight cache, matched through
    the cube lists the env keeps (target_cubes / all_cubes; the cache is keyed by id(cube actor)). Empty elsewhere."""
    cache = getattr(u, "_highlight_cache", None) or {}
    if not cache:
        return []
    out, seen = [], set()
    for attr in ("target_cubes", "all_cubes"):
        for c in list(getattr(u, attr, None) or []):
            entry = cache.get(id(c))
            if entry is None or id(c) in seen:
                continue
            seen.add(id(c))
            disk = entry.get("highlight_disk")
            sid = _seg_id(disk) if disk is not None else None
            out.append((_group_name(c), sid, bool(entry.get("is_highlighted", False))))
    return sorted(out, key=lambda x: x[0])


class Scene:
    """The task objects of the current env state, rebuilt from u.segmentation_id_map at every query (the map can grow,
    e.g. PickHighlight's highlight disks): {key: {'kind', 'colour', 'ids', 'members'}}; highlight disks are kept apart
    (disk segmentation ids -> cube key). Deterministic: depends only on the env state, never on when it is queried."""

    def __init__(self, task, u):
        self.task = task
        self.objects = {}
        for sid, obj in sorted(u.segmentation_id_map.items(), key=lambda kv: int(kv[0])):
            name = str(getattr(obj, "name", "") or "")
            if name in SKIP_NAMES or name.startswith(SKIP_PREFIX):
                continue
            key = _group_name(obj)
            kind = kind_of(task, key)
            if kind is None:
                continue
            o = self.objects.setdefault(key, {"kind": kind, "colour": colour_of(key), "ids": [], "members": []})
            o["ids"].append(int(sid))
            o["members"].append(obj)
        self.order = sorted(self.objects)   # stable key order
        # PickHighlight's highlight disks (created after scene loading): [(cube key, disk seg id, highlighted)]
        self.disks = [d for d in highlight_disks(u) if d[0] in self.objects]

    def key_of(self, actor):
        """Object key of an env object (current_segment entries), or None."""
        if actor is None:
            return None
        for key, o in self.objects.items():
            for m in o["members"]:
                if m is actor:
                    return key
        name = _group_name(actor)
        return name if name in self.objects else None


def robot_frame(u):
    """(R, t) of the robot base (world <- base); R from the wxyz quaternion (= w7_spatial.robot_frame)."""
    import numpy as np
    pose = u.agent.robot.pose
    t = _np(pose.p).reshape(-1)[:3].astype("float64")
    w, x, y, z = _np(pose.q).reshape(-1)[:4].astype("float64")
    n = (w * w + x * x + y * y + z * z) ** 0.5
    w, x, y, z = w / n, x / n, y / n, z / n
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R, t


def base_cm(R, t, xyz):
    import numpy as np
    p = R.T @ (np.asarray(xyz, dtype="float64").reshape(3) - t)
    return [round(float(v) * 100.0, 2) for v in p]


def _pose_xyz(obj):
    return _np(obj.pose.p).reshape(-1)[:3].astype("float64")


def object_xyz(key, o):
    """World position of an object's reference point: a button's cap link (its moving top); otherwise the mean of the
    member poses (one member except the peg's head + tail)."""
    import numpy as np
    members = o["members"]
    if o["kind"] == "button":
        caps = [m for m in members if str(getattr(m, "name", "")).endswith("cap")]
        members = caps or members
    pts = [_pose_xyz(m) for m in members]
    pts = [p for p in pts if all(math.isfinite(float(v)) for v in p)]
    if not pts:
        return None
    return np.mean(np.stack(pts), axis=0)


def _on_image_pixel(cam, xyz):
    """(row, col) clamped like FrontCamera.pixel, and whether the unclamped projection lies inside the image."""
    import numpy as np
    p = np.asarray(xyz, dtype="float64").reshape(3)
    c = cam.E[:, :3] @ p + cam.E[:, 3]
    uvw = cam.K @ c
    z = uvw[2] if abs(uvw[2]) > 1e-9 else 1e-9
    col = int(round(float(uvw[0] / z)))
    row = int(round(float(uvw[1] / z)))
    inside = uvw[2] > 0 and 0 <= row < cam.h and 0 <= col < cam.w
    return min(max(row, 0), cam.h - 1), min(max(col, 0), cam.w - 1), int(bool(inside))


def _counts(seg):
    import numpy as np
    if seg is None:
        return None
    flat = seg.reshape(-1)
    flat = flat[flat >= 0]
    return np.bincount(flat) if flat.size else np.zeros(1, dtype=np.int64)


def _px(counts, ids):
    if counts is None:
        return -1
    return int(sum(int(counts[i]) for i in ids if 0 <= i < len(counts)))


def _button_qpos(o):
    """Joint position of a button articulation (m; 0 = up, negative = pressed), or None."""
    for m in o["members"]:
        art = getattr(m, "articulation", None)
        if art is not None:
            try:
                q = _np(art.qpos).reshape(-1)
                return round(float(q[0]), 5) if q.size else None
            except Exception:  # noqa: BLE001
                return None
    return None


def _grasped(u, o):
    agent = u.agent
    fn = getattr(agent, "is_grasping", None)
    if fn is None:
        return 0
    if o["kind"] == "button":
        return 0
    for m in o["members"]:
        try:
            if bool(_np(fn(m)).reshape(-1)[0]):
                return 1
        except Exception:  # noqa: BLE001  (the stick robot / an object the check cannot handle)
            return 0
    return 0


def is_stick(u) -> bool:
    return "stick" in str(getattr(u.agent, "uid", "") or getattr(u, "robot_uids", "")).lower()


def scene_info(ctx) -> dict:
    u = ctx.u
    scene = Scene(ctx.task, u)
    tl = []
    for t in list(getattr(u, "task_list", []) or []):
        tl.append([str(t.get("name", "")), bool(t.get("demonstration", False)),
                   None if t.get("subgoal_segment") is None else str(t.get("subgoal_segment"))])
    return {"version": VERSION, "task": ctx.task,
            "objects": [{"key": k, "kind": scene.objects[k]["kind"], "colour": scene.objects[k]["colour"]}
                        for k in scene.order],
            "task_list": tl, "robot": "stick" if is_stick(u) else "panda",
            "button_travel": round(float(getattr(u, "button_travel", 0.0) or 0.0), 5),
            "vis_min_px": VIS_MIN_PX}


def frame_record(ctx, info) -> dict:
    """See the module docstring. Requires the masks of the current frame on u._w8_seg (install_hooks / render_now)."""
    u = ctx.u
    scene = Scene(ctx.task, u)
    seg = getattr(u, "_w8_seg", None)
    if not seg or any(c not in seg for c in CAMERAS):
        raise RuntimeError("w8: no segmentation masks for the current frame (install_hooks() before env creation; "
                           "obs_mode must include segmentation)")
    cnt = {c: _counts(seg[c]) for c in CAMERAS}
    R, t = robot_frame(u)
    objs, st = {}, {}
    for key in scene.order:
        o = scene.objects[key]
        xyz = object_xyz(key, o)
        fpx, wpx = _px(cnt["base_camera"], o["ids"]), _px(cnt["hand_camera"], o["ids"])
        if xyz is None:
            objs[key] = [fpx, wpx, None, None, 0, None, None, None, 0]
            continue
        r, c, inside = _on_image_pixel(ctx.cam, xyz)
        objs[key] = [fpx, wpx, r, c, inside] + base_cm(R, t, xyz) + [_grasped(u, o)]
        if o["kind"] == "button":
            st[key] = _button_qpos(o)
    for key, sid, on in scene.disks:
        f = _px(cnt["base_camera"], [sid]) if sid is not None else -1
        w = _px(cnt["hand_camera"], [sid]) if sid is not None else -1
        st[key] = [int(on), f, w]
    tcp = base_cm(R, t, _pose_xyz(u.agent.tcp))
    fing = None
    if not is_stick(u):
        q = _np(u.agent.robot.qpos).reshape(-1)
        fing = [round(float(q[7]), 5), round(float(q[8]), 5)] if q.size >= 9 else None
    cur = getattr(u, "current_segment", None)
    segs = list(cur) if isinstance(cur, (list, tuple)) else ([] if cur is None else [cur])
    sub = (info or {}).get("simple_subgoal_online")
    sub = "" if sub is None else str(sub).strip()
    tmpl = getattr(u, "current_subgoal_segment", None)
    progress, memory = ctx.fields()
    return {"objs": objs, "st": st, "tcp": tcp, "fing": fing, "sub": sub or "none",
            "tmpl": None if tmpl is None else str(tmpl), "seg": [scene.key_of(s) for s in segs],
            "tk": int(getattr(u, "timestep", 0) or 0), "progress": progress, "memory": memory}


def module_sha256() -> str:
    with open(__file__, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
