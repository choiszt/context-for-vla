"""Frame records from the RoboMME simulator (Context-for-VLA): the one code path that feeds
w7_text's SP-1 / PL-1 renderers, offline (the release demos replayed with obs_mode 'state') and
online (the eval runner through the evaluation overlay of robomme_context.py).

frame_record(ctx, info) takes a live robomme_context.EpisodeContext `ctx` (after its update() for the current step) and
the step's info dict and returns the JSON-serialisable record w7_text documents:
  memory/progress  ctx.fields() -- the W1 texts, unchanged; while it runs, ctx._at is wrapped (instance attribute, removed
                   afterwards) to record which actor each 'at <row, col>' span names, in text order
  cands            every candidate of the task's referent kind: containers (spawned_bins) in the four unmask tasks, all cubes
                   in PickHighlight (all_cubes) and VideoRepick (spawned_cubes), targets in VideoPlaceButton/Order
                   (targets), pegs in InsertPeg (pegs); [row, col] = ctx.cam.pixel (FrontCamera, the W1 projection),
                   [x_cm, y_cm] = the actor's position in the robot base frame (agent.robot.pose; x forward, y left), colour
  refs             [candidate index, row, col] per span (identity match, then actor name)
  subgoal          the C text (robomme_context.current_subgoal(info) = info['simple_subgoal_online'])
  template, seg_pix  env.current_subgoal_segment and the pixel of each env.current_segment object (PL-1)
Only reads simulator state; never steps, renders or changes the env. numpy (+ torch tensors via .cpu()) only.
"""
from __future__ import annotations

import hashlib
import math

VERSION = "w7-robomme-spatial-v2"  # v2: a candidate without a finite pose is recorded as absent
CANDIDATES = {
    "ButtonUnmask": "spawned_bins", "VideoUnmask": "spawned_bins", "VideoUnmaskSwap": "spawned_bins",
    "ButtonUnmaskSwap": "spawned_bins", "PickHighlight": "all_cubes", "VideoRepick": "spawned_cubes",
    "VideoPlaceButton": "targets", "VideoPlaceOrder": "targets", "InsertPeg": "pegs",
}
COLOURS = ("red", "green", "blue", "yellow", "purple", "orange", "white", "black")


def _np(x):
    import numpy as np
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def actor_xyz(actor):  # = robomme_context.actor_xyz
    return _np(actor.pose.p).reshape(-1)[:3]


def colour_of(actor):  # = robomme_context.colour_of
    name = getattr(actor, "name", "") or ""
    for c in COLOURS:
        if c in name:
            return c
    return ""


def robot_frame(u):
    """(R, t) of the robot base (world <- base); R from the wxyz quaternion."""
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


def robot_cm(R, t, xyz):
    import numpy as np
    p = R.T @ (np.asarray(xyz, dtype="float64").reshape(3) - t)
    return [round(float(p[0]) * 100.0, 2), round(float(p[1]) * 100.0, 2)]


def candidates(task, u):
    attr = CANDIDATES.get(task)
    if attr is None:
        return []
    return list(getattr(u, attr, None) or [])


def _index(actor, cands):
    for i, c in enumerate(cands):
        if c is actor:
            return i
    name = getattr(actor, "name", None)
    hits = [i for i, c in enumerate(cands) if name is not None and getattr(c, "name", None) == name]
    if len(hits) == 1:
        return hits[0]
    raise ValueError("referenced actor %r is not a candidate of this task" % (name,))


def _segments(u):
    seg = getattr(u, "current_segment", None)
    if seg is None:
        return []
    return list(seg) if isinstance(seg, (list, tuple)) else [seg]


def frame_record(ctx, info):
    """See the module docstring. Raises if a memory span names an actor that is not a candidate."""
    actors = []
    original = ctx._at

    def recording_at(actor):
        actors.append(actor)
        return original(actor)

    ctx._at = recording_at
    try:
        progress, memory = ctx.fields()
    finally:
        del ctx._at
    u = ctx.u
    task = ctx.task
    cands = candidates(task, u)
    R, t = robot_frame(u)
    rows = []
    for a in cands:
        xyz = actor_xyz(a)
        if not all(math.isfinite(float(v)) for v in xyz):
            # a candidate whose simulator pose is not finite (seen once: InsertPeg train ep034, peg_1 NaN from reset on;
            # not rendered, never referenced): recorded as absent, so it is never ranked, compared or projected
            rows.append([None, None, None, None, colour_of(a)])
            continue
        r, c = ctx.cam.pixel(xyz)
        rows.append([int(r), int(c)] + robot_cm(R, t, xyz) + [colour_of(a)])
    refs = []
    for a in actors:
        r, c = ctx.cam.pixel(actor_xyz(a))
        refs.append([_index(a, cands), int(r), int(c)])
    sub = (info or {}).get("simple_subgoal_online")
    sub = "" if sub is None else str(sub).strip()
    seg_pix = []
    for s in _segments(u):
        try:
            r, c = ctx.cam.pixel(actor_xyz(s))
            seg_pix.append([int(r), int(c)])
        except Exception:  # noqa: BLE001  (a segment without a pose: the benchmark's own fallback applies)
            seg_pix.append(None)
    tmpl = getattr(u, "current_subgoal_segment", None)
    return {"task": task, "progress": progress, "memory": memory, "refs": refs, "cands": rows,
            "subgoal": sub or "none", "template": None if tmpl is None else str(tmpl), "seg_pix": seg_pix}


def module_sha256() -> str:
    with open(__file__, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
