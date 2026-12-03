"""LIBERO frame records (Context-for-VLA): the one code
path that feeds w8_libero_text, offline (the corpus demos replayed exactly as the corpus generator made them) and online (the LIBERO eval runner overlay, at chunk starts).
Python 3.8 (the LIBERO sim runtime).

Observability (the project notes; context may contain only what the system has observed so far): a goal entity is VISIBLE iff the segmentation mask of its object covers
>= VIS_MIN_PX pixels of the front ('agentview') or the wrist ('robot0_eye_in_hand') 256 x 256 render of the current
state -- the two cameras the policy sees. A goal region ('wooden_cabinet_1_top_region', 'basket_1_contain_region', ...)
counts with the object it belongs to; a region of the table itself ('main_table_stove_front_region',
'living_room_table_plate_right_region') is part of the always-visible table. A bowl in a closed drawer or a mug in a
closed microwave is therefore not visible. Masks: robosuite MjSim.render(..., segmentation=True) (geom ids; the RGB
render flags are restored by robosuite after the call, so the policy's images are unchanged).

frame_record(env, obs, emap) -> {
  'ann'   posttrain_context.produce(env, obs): the current-oracle-v1 annotation every LIBERO text level renders from
  'vis'   {entity: [front_px, wrist_px]}
  'fing'  obs['robot0_gripper_qpos'] (2 finger joints, m)
  'eef'   the gripper (eef site) in the robot base frame, cm (x forward, y left, z up)
  'eef_world'  obs['robot0_eef_pos'] (world, m; the frame of ann['world_xyz'])
  'base'  [world position (m), 3x3 rotation] of the robot base (displacement vectors are rotated into it)}
"""
import hashlib
import math

VERSION = "w8-libero-state-v1"
CAMERAS = ("agentview", "robot0_eye_in_hand")
SIZE = 256
VIS_MIN_PX = 20
TABLE_PARENTS = ("main_table", "living_room_table", "kitchen_table", "study_table", "table", "floor")
MJOBJ_GEOM = 5


def _objects(domain):
    out = {}
    for attr in ("objects_dict", "fixtures_dict"):
        out.update(getattr(domain, attr, None) or {})
    return out


class EntityMap:
    """Goal entities of the task -> geom ids of the object each belongs to (None: part of the table)."""

    def __init__(self, env):
        import numpy as np
        domain = env.env
        sim = env.sim
        model = sim.model
        goals = domain.parsed_problem["goal_state"]
        self.entities = sorted({x for g in goals for x in g[1:]})
        objects = _objects(domain)
        names = sorted(objects, key=len, reverse=True)
        self.parent = {}
        for ent in self.entities:
            if ent in objects:
                self.parent[ent] = ent
                continue
            hit = next((n for n in names if ent.startswith(n + "_")), None)
            self.parent[ent] = hit
        parent_of_body = np.asarray(model.body_parentid)
        geom_body = np.asarray(model.geom_bodyid)
        self.geoms = {}
        for ent, par in self.parent.items():
            if par is None:
                self.geoms[ent] = None
                continue
            root = model.body_name2id(objects[par].root_body)
            bodies = set()
            for b in range(model.nbody):
                c = b
                while c > 0 and c != root:
                    c = int(parent_of_body[c])
                if c == root:
                    bodies.add(b)
            self.geoms[ent] = sorted(int(g) for g in range(model.ngeom) if int(geom_body[g]) in bodies)
        self.ngeom = int(model.ngeom)

    def counts(self, sim):
        import numpy as np
        per_cam = []
        for cam in CAMERAS:
            seg = sim.render(width=SIZE, height=SIZE, camera_name=cam, segmentation=True)
            objtype, objid = seg[..., 0].reshape(-1), seg[..., 1].reshape(-1)
            ids = objid[(objtype == MJOBJ_GEOM) & (objid >= 0)]
            per_cam.append(np.bincount(ids, minlength=self.ngeom) if ids.size else np.zeros(self.ngeom, dtype=np.int64))
        out = {}
        for ent in self.entities:
            gs = self.geoms[ent]
            if gs is None:
                out[ent] = [-1, -1]     # the table: always visible
            else:
                out[ent] = [int(c[gs].sum()) for c in per_cam]
        return out


def visible(vis_row) -> bool:
    return vis_row[0] < 0 or max(vis_row) >= VIS_MIN_PX


def base_frame(env):
    import numpy as np
    robot = env.env.robots[0]
    body = robot.robot_model.root_body
    bid = env.sim.model.body_name2id(body)
    t = np.asarray(env.sim.data.body_xpos[bid], dtype="float64").copy()
    R = np.asarray(env.sim.data.body_xmat[bid], dtype="float64").reshape(3, 3).copy()
    return t, R


def frame_record(env, obs, emap):
    import numpy as np
    from posttrain_context import produce
    ann = produce(env, obs)
    t, R = base_frame(env)
    eef = np.asarray(obs["robot0_eef_pos"], dtype="float64")
    p = R.T @ (eef - t)
    return {"ann": ann, "vis": emap.counts(env.sim),
            "fing": [round(float(v), 5) for v in np.asarray(obs["robot0_gripper_qpos"]).reshape(-1)],
            "eef": [round(float(v) * 100.0, 2) for v in p],
            "eef_world": [float(v) for v in eef],
            "base": [[float(v) for v in t], [[float(v) for v in row] for row in R]]}


def module_sha256() -> str:
    with open(__file__, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
