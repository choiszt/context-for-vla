"""LIBERO-Mem frame records (Context-for-VLA): the one code path
that feeds lmem_text, offline (a corpus builder: the raw demos replayed) and online (the evaluation runner). Python 3.8, the
LIBERO sim runtime with the LIBERO-Mem package (lmem_common.setup()).

observe(env, obs, emap) is called exactly once per env step, on the observation the policy acts on, before the action:
  1. the benchmark's subgoal tracker ticks: domain._check_success(inc=True) -- the call the authors' replay and evaluation
     make once per step (scripts/mem_3_refine_demonstration.py, mem_6_run_evaluation_env_pred.py); a Sequence subgoal is
     appended once its predicate has been false for > 15 ticks and then true for > 5 ticks;
  2. the record of the current state is returned:
     'xyz'  {object: world position (m)} of every movable task object (bowls, bottle, plates, baskets, cream cheese)
     'uv'   {object: [u, v]} its projection into the policy's 256 x 256 front image (OpenPI [::-1, ::-1] convention,
            libero_conditions.opencv_to_policy_uv; outside [0, 1] = outside the image)
     'vis'  {object: [front_px, wrist_px]} pixels of its segmentation mask in the agentview / wrist render of this state
            (robosuite MjSim.render(segmentation=True), geom ids of the object's body subtree; the LIBERO rule:
            visible iff >= VIS_MIN_PX = 20 in either camera)
     'held' objects grasped now (domain._check_grasp with the object's contact geoms, as posttrain_context)
     'rel'  the true relations among REL: every leaf predicate of the goal tree, On(movable, each plate), In(cream
            cheese, each basket's contain region), On(basket, the centre region)
     'sat'  the tracker's satisfied subgoals so far ([pred, a, b] each), 'overshot' its overshoot flag
     'eef'  gripper position (world, m), 'fing' the two finger joints (m)
Simulator ground truth is recorded here in full; what a text may use of it is decided by lmem_text (observability).
"""
import hashlib
import json

VERSION = 'lmem-state-v1'
CAMERAS = ('agentview', 'robot0_eye_in_hand')
SIZE = 256
VIS_MIN_PX = 20
MJOBJ_GEOM = 5
ROUND = 5


def _leaves(node, out):
    if isinstance(node, (list, tuple)) and node and isinstance(node[0], str):
        if node[0].lower() in ('and', 'or', 'sequence'):
            for x in node[1:]:
                _leaves(x, out)
        else:
            out.append(tuple([node[0].lower()] + list(node[1:])))
    elif isinstance(node, (list, tuple)):
        for x in node:
            _leaves(x, out)
    return out


class EntityMap:
    """Movable task objects -> geom ids of their body subtree, and the relation list REL of the task."""

    def __init__(self, env):
        import numpy as np
        domain = env.env
        model = env.sim.model
        objects = dict(domain.objects_dict)
        self.objects = sorted(objects)
        parent = np.asarray(model.body_parentid)
        geom_body = np.asarray(model.geom_bodyid)
        self.geoms = {}
        for name in self.objects:
            root = model.body_name2id(objects[name].root_body)
            bodies = set()
            for b in range(model.nbody):
                c = b
                while c > 0 and c != root:
                    c = int(parent[c])
                if c == root:
                    bodies.add(b)
            self.geoms[name] = sorted(int(g) for g in range(model.ngeom) if int(geom_body[g]) in bodies)
        self.ngeom = int(model.ngeom)
        goal = domain.parsed_problem['goal_state']
        rel = set(_leaves(goal, []))
        plates = [o for o in self.objects if o.startswith('plate_')]
        baskets = [o for o in self.objects if o.startswith('basket_')]
        for o in self.objects:
            if o.startswith(('akita_black_bowl_', 'wine_bottle_')):
                rel.update(('on', o, p) for p in plates)
            if o.startswith('cream_cheese_'):
                rel.update(('in', o, b + '_contain_region') for b in baskets)
        for b in baskets:
            rel.add(('on', b, 'kitchen_table_the_center'))
        self.rel = sorted(r for r in rel if all(x in domain.object_states_dict for x in r[1:]))
        self.plates, self.baskets = plates, baskets

    def counts(self, sim):
        import numpy as np
        per_cam = []
        for cam in CAMERAS:
            seg = sim.render(width=SIZE, height=SIZE, camera_name=cam, segmentation=True)
            objtype, objid = seg[..., 0].reshape(-1), seg[..., 1].reshape(-1)
            ids = objid[(objtype == MJOBJ_GEOM) & (objid >= 0)]
            per_cam.append(np.bincount(ids, minlength=self.ngeom) if ids.size else np.zeros(self.ngeom, dtype=np.int64))
        return {o: [int(c[self.geoms[o]].sum()) for c in per_cam] for o in self.objects}


def tick(env):
    """The benchmark tracker's once-per-step update (see the module docstring)."""
    env.env._check_success(inc=True)


def record(env, obs, emap):
    import numpy as np
    from libero_conditions import opencv_to_policy_uv
    from robosuite import macros
    from robosuite.utils.camera_utils import get_camera_transform_matrix
    domain = env.env
    cam = get_camera_transform_matrix(env.sim, 'agentview', SIZE, SIZE)
    xyz, uv = {}, {}
    for o in emap.objects:
        pos = np.asarray(domain.object_states_dict[o].get_geom_state()['pos'], dtype='float64')
        p = cam @ np.r_[pos, 1.0]
        if not np.isfinite(p).all() or p[2] <= 0:
            raise ValueError('Invalid projected object: ' + o)
        xyz[o] = [round(float(v), ROUND) for v in pos]
        uv[o] = [round(float(v), ROUND) for v in opencv_to_policy_uv(*(p[:2] / p[2]), SIZE, SIZE, macros.IMAGE_CONVENTION)]
    gripper = domain.robots[0].gripper
    held = [o for o in emap.objects if domain._check_grasp(gripper, domain.get_object(o).contact_geoms)]
    rel = [list(r) for r in emap.rel if bool(domain._eval_predicate(list(r)))]
    sat = [list(g[1]) for g in domain._satisfied_subgoals]
    return {'xyz': xyz, 'uv': uv, 'vis': emap.counts(env.sim), 'held': held, 'rel': rel, 'sat': sat,
            'overshot': bool(domain._overshot),
            'eef': [round(float(v), ROUND) for v in np.asarray(obs['robot0_eef_pos']).reshape(-1)],
            'fing': [round(float(v), ROUND) for v in np.asarray(obs['robot0_gripper_qpos']).reshape(-1)]}


def observe(env, obs, emap):
    tick(env)
    return record(env, obs, emap)


def scene(env, emap):
    """Static facts of the episode's scene (object list, plates, baskets, relations checked), stored once per episode."""
    domain = env.env
    return {'objects': emap.objects, 'plates': emap.plates, 'baskets': emap.baskets, 'rel': [list(r) for r in emap.rel],
            'instruction': env.language_instruction, 'goal': domain.parsed_problem['goal_state'],
            'init': domain.parsed_problem.get('initial_state'), 'version': VERSION}


def dumps(rec):
    return json.dumps(rec, separators=(',', ':'), sort_keys=True)


def module_sha256():
    with open(__file__, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()
