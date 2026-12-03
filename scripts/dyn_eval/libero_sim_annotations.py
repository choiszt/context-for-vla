"""Simulator annotations of every LIBERO closed-loop frame (+dyn LIBERO evaluation), used next to the runner.

Read-only views of the simulator after each env step (and of the settled start, frame 0), for every condition; they are
written to the episode trace and summarized in episodes.jsonl and are never sent to the policy:
  * goal predicates of the task, in the parsed BDDL order (identity checked against ladder_text.TASKS), with the
    first frame each one holds and the first frame all hold;
  * extra goals evaluated on the same state (libero_goal: the goals of all ten libero_goal tasks, one shared scene;
    GSWAP: the swapped-in goal), each with its first-satisfied frames;
  * held objects: every movable object of the scene (not only goal objects) for which the robot's gripper passes
    robosuite's _check_grasp (both finger pads touching it; the rule posttrain_context.produce applies to goal objects);
  * fixture joints (drawers, doors, knobs: every slide / hinge joint of the scene), the gripper position and finger
    joints, and the movable objects the robot touches without holding;
  * first interactions: first grasp of any object, first drawer / door articulation change (|q - q0| > SLIDE_M or
    HINGE_RAD), first knob / switch change (joint of an object with a turn-on affordance), first push contact (the
    robot touches a never-grasped object displaced by > PUSH_M in the table plane since frame 0), and the earliest of
    the four.
Predicates are evaluated through the domain's own _eval_predicate (the success check of env.step); the turn-on
predicate re-derives the stove's burner flag from the same joint position, as every env step already does, and no
turn-off predicate is called. Python 3.8.
"""
import ladder_text

VERSION = 'libero-sim-annotations-v1'
SLIDE_M = 0.01
HINGE_RAD = 0.05
PUSH_M = 0.01
JNT_SLIDE, JNT_HINGE = 2, 3
INTERACTIONS = ('grasp', 'articulation', 'knob', 'push')


def _bits(values):
    return ''.join('1' if v else '0' for v in values)


class EpisodeAnnotator:
    def __init__(self, env, instruction, extra_goals=None):
        domain, sim = env.env, env.sim
        model = sim.model
        self.domain, self.sim, self.instruction = domain, sim, instruction
        self.goal_state = [list(g) for g in domain.parsed_problem['goal_state']]
        ladder_text.check_goal_identity(instruction, self.goal_state)
        self.goals = ladder_text.goal_identity(self.goal_state)
        self.extra, self.unreachable = {}, {}
        for key, goals in sorted((extra_goals or {}).items()):
            goals = [tuple(g) for g in goals]
            missing = sorted({x for g in goals for x in g[1:]} - set(domain.object_states_dict))
            if missing:
                self.unreachable[key] = missing
            else:
                self.extra[key] = goals
        self.objects = sorted(domain.objects_dict)
        self.gripper = domain.robots[0].gripper
        parent = [int(x) for x in model.body_parentid]
        geom_body = [int(x) for x in model.geom_bodyid]

        def subtree(root_name):
            root = model.body_name2id(root_name)
            out = set()
            for b in range(model.nbody):
                c = b
                while c > 0 and c != root:
                    c = parent[c]
                if c == root:
                    out.add(b)
            return out
        robot = domain.robots[0]
        robot_bodies = subtree(robot.robot_model.root_body) | subtree(self.gripper.root_body)
        self.robot_geoms = {g for g in range(model.ngeom) if geom_body[g] in robot_bodies}
        self.geom_object = {}
        for name in self.objects:
            for b in subtree(domain.objects_dict[name].root_body):
                for g in range(model.ngeom):
                    if geom_body[g] == b and g not in self.robot_geoms:
                        self.geom_object[g] = name
        self.body = {name: domain.obj_body_id[name] for name in self.objects}
        self.joints = []
        owners = [(n, o) for n, o in sorted(domain.fixtures_dict.items())] + [(n, o) for n, o in
                                                                             sorted(domain.objects_dict.items())]
        for owner, obj in owners:
            for joint in list(getattr(obj, 'joints', None) or []):
                try:
                    jid = model.joint_name2id(joint)
                except Exception:
                    continue
                jtype = int(model.jnt_type[jid])
                if jtype not in (JNT_SLIDE, JNT_HINGE):
                    continue
                kind = 'knob' if hasattr(obj, 'turn_on') else 'articulation'
                self.joints.append({'owner': owner, 'joint': joint, 'type': 'slide' if jtype == JNT_SLIDE else 'hinge',
                                    'kind': kind, 'addr': int(model.jnt_qposadr[jid])})
        self.frames = 0
        self.first = [None] * len(self.goals)
        self.all_first = None
        self.extra_first = {k: [None] * len(v) for k, v in self.extra.items()}
        self.extra_all_first = {k: None for k in self.extra}
        self.held_first, self.held_frames = {}, {}
        self.q0 = self.xy0 = None
        self.joint_first = [None] * len(self.joints)
        self.events = {k: None for k in INTERACTIONS}
        self.first_contact = None
        self.last = None

    # ------------------------------------------------------------------------------------------------ one frame
    def _eval(self, goal):
        return bool(self.domain._eval_predicate(list(goal)))

    def observe(self, frame, obs):
        """Annotate frame `frame` (0 = the settled start; t + 1 after the t-th policy action); returns its record."""
        d, data = self.domain, self.sim.data
        pred = [self._eval(g) for g in self.goals]
        for i, ok in enumerate(pred):
            if ok and self.first[i] is None:
                self.first[i] = frame
        if all(pred) and self.all_first is None:
            self.all_first = frame
        extra = {}
        for key, goals in self.extra.items():
            vals = [self._eval(g) for g in goals]
            for i, ok in enumerate(vals):
                if ok and self.extra_first[key][i] is None:
                    self.extra_first[key][i] = frame
            if all(vals) and self.extra_all_first[key] is None:
                self.extra_all_first[key] = frame
            extra[key] = _bits(vals)
        held = [n for n in self.objects if d._check_grasp(self.gripper, d.objects_dict[n].contact_geoms)]
        for n in held:
            self.held_first.setdefault(n, frame)
            self.held_frames[n] = self.held_frames.get(n, 0) + 1
            if self.events['grasp'] is None:
                self.events['grasp'] = {'object': n, 'frame': frame}
        q = [float(data.qpos[j['addr']]) for j in self.joints]
        xy = {n: [float(data.body_xpos[b][0]), float(data.body_xpos[b][1])] for n, b in self.body.items()}
        if self.q0 is None:
            self.q0, self.xy0 = list(q), dict(xy)
        for i, j in enumerate(self.joints):
            delta = q[i] - self.q0[i]
            if self.joint_first[i] is None and abs(delta) > (SLIDE_M if j['type'] == 'slide' else HINGE_RAD):
                self.joint_first[i] = frame
                if self.events[j['kind']] is None:
                    self.events[j['kind']] = {'object': j['owner'], 'joint': j['joint'], 'frame': frame,
                                              'delta': round(delta, 4)}
        touched = set()
        for c in data.contact[:data.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self.robot_geoms and g2 in self.geom_object:
                touched.add(self.geom_object[g2])
            elif g2 in self.robot_geoms and g1 in self.geom_object:
                touched.add(self.geom_object[g1])
        touched -= set(held)
        if touched and self.first_contact is None:
            self.first_contact = {'object': sorted(touched)[0], 'objects': sorted(touched), 'frame': frame}
        if self.events['push'] is None:
            for n in sorted(touched):
                if n in self.held_first:
                    continue
                moved = ((xy[n][0] - self.xy0[n][0]) ** 2 + (xy[n][1] - self.xy0[n][1]) ** 2) ** 0.5
                if moved > PUSH_M:
                    self.events['push'] = {'object': n, 'frame': frame, 'displacement_m': round(moved, 4)}
                    break
        self.frames += 1
        eef = [round(float(v), 4) for v in obs['robot0_eef_pos']]
        fingers = [round(float(v), 4) for v in obs['robot0_gripper_qpos']]
        rec = {'f': frame, 'p': _bits(pred), 'h': held, 'q': [round(v, 4) for v in q], 'c': sorted(touched),
               'e': eef, 'g': fingers}
        if extra:
            rec['x'] = extra
        self.last = rec
        return rec

    # ------------------------------------------------------------------------------------------------ episode
    def first_interaction(self):
        found = [dict(e, kind=k) for k, e in self.events.items() if e is not None]
        return min(found, key=lambda e: (e['frame'], INTERACTIONS.index(e['kind']))) if found else None

    def entity_owner(self, entity):
        """Scene object / fixture an entity belongs to (a region -> its parent; a table region -> the table)."""
        d = self.domain
        if entity in d.objects_dict or entity in d.fixtures_dict:
            return entity
        site = d.object_sites_dict.get(entity)
        return getattr(site, 'parent_name', None) if site is not None else None

    def relates_to(self, interaction, goals):
        if not interaction:
            return False
        owners = {self.entity_owner(x) for g in goals for x in g[1:]}
        return interaction['object'] in owners

    def summary(self):
        ladder_text.UNMAPPED.clear()
        named = set(self.held_first) | {x for g in self.goals for x in g[1:]}
        if self.first_contact:
            named |= set(self.first_contact['objects'])
        first = self.first_interaction()
        if first:
            named.add(first['object'])
        names = {n: ladder_text.name(self.instruction, n) for n in sorted(named)}
        out = {'version': VERSION, 'frames': self.frames, 'goals': [list(g) for g in self.goals],
               'first_satisfied': self.first, 'all_satisfied_first': self.all_first,
               'final': [c == '1' for c in self.last['p']] if self.last else None,
               'held_first': self.held_first, 'held_frames': self.held_frames,
               'joints': [{'owner': j['owner'], 'joint': j['joint'], 'kind': j['kind'], 'type': j['type'],
                           'initial': round(self.q0[i], 4) if self.q0 else None,
                           'final': self.last['q'][i] if self.last else None, 'first_change': self.joint_first[i]}
                          for i, j in enumerate(self.joints)],
               'first_grasp': self.events['grasp'], 'first_articulation': self.events['articulation'],
               'first_knob': self.events['knob'], 'first_push': self.events['push'],
               'first_contact': self.first_contact, 'first_interaction': first,
               'first_interaction_goal': self.relates_to(first, self.goals),
               'names': names, 'unmapped': sorted(ladder_text.UNMAPPED)}
        if self.extra or self.unreachable:
            out['extra'] = {k: {'goals': [list(g) for g in self.extra[k]], 'first_satisfied': self.extra_first[k],
                                'all_satisfied_first': self.extra_all_first[k],
                                'first_interaction_relates': self.relates_to(first, self.extra[k])}
                            for k in self.extra}
            out['extra_unreachable'] = self.unreachable
        return out
