"""Per-step ground truth of the 32 RoboCasa365 composite tasks (Context-for-VLA).

Which steps of a composite task are done at every frame, computed by program from simulator state only: no dataset
annotation, no language model, no future frame, no action or step index.  A new module; robocasa_context.py and
robocasa_context_v23.py are untouched.  One code path for the training replay and the closed-loop evaluation:
StepTracker(env) right after an episode's scene exists, observe(env) on every simulator frame in order
  * replay: frame 0 = states[0] put back, frame t >= 1 = set_recorded(states[t]) (set_state, forward,
    env.update_state, set_state, forward; scripts/w1/robocasa_replay.py), the same sim state and fixture hooks the
    live env has after that step;
  * evaluation: after env.reset() and after every env.step().

Two layers:
  signals  simulator -> per-frame values (TaskDef.read).  Each task registers the values its steps need: the task's
           own predicates with the thresholds of its _check_success (object_utils, fixture methods), door / drawer
           opening fractions, fixture states (water, spout, burners, start buttons, toaster), and the history counters
           some success checks keep (re-implemented causally, one update per frame).  Generic: `held` (the object the
           gripper squeezes, at most one) and `touch:<o>` (gripper contact) for every step's object.
  stages   per-frame values -> labels (StageMachine, a pure function of the frames 0..t).  A task is an ordered list
           of steps (the instruction's order) and its success condition.  Each step has
             cond      its own completion condition (a function of this frame's values);
             placed    optional, the "object is at its target" part of cond (phase only);
             requires  steps that must be done first (physical or logical order only; earlier in the list);
             persistent  part of the success condition: undone again when cond fails for UNDO frames before the task
                       is complete (transient steps, e.g. "open the cabinet", stay done);
             subject   the object the step moves or uses (or a tuple: any of them); release=True: the step needs it
                       let go (no gripper contact), or a function of the frame's values that says so;
             moved     (default: steps with a subject and a release) the step also needs its subject to have been held
                       since the step was last not done: a placement is an action, so an object whose condition the
                       task's predicate already accepts in the initial scene (PreSoakPan's obj_inside_of on a sponge
                       lying next to the basin) is not done until it was picked and placed.
           success   the task's _check_success re-written over the signals (same conjuncts and thresholds).
           A step is done on the frame its cond (and the release) has held for STABLE frames with all required steps
           done (and its subject held before, for `moved` steps).  The task is complete on the first frame the success condition holds while every step is done or
           satisfied on that frame (cond, release and requirements; those steps are done on that frame too), so
           completion coincides with the task's success unless a step definition disagrees with it.  Per frame: done
           steps, available steps (not done, requirements done), the current step (the available step whose subject
           the gripper holds, else the first available step in list order) and its phase: pick (subject not held, not
           at the target), hold (held), release (at the target, not held, not done yet), act (a step without
           subject), finish (every step done, success not yet: e.g. the gripper still near the object), done.

Records (replay output, one per frame): the signal values (rounded floats), the per-step cond / placed / release bits
and the label; StageMachine re-runs on the bits alone (truncation and perturbation audits need no simulator).
"""
try:
    import numpy as np          # the simulator side; StageMachine and the record helpers need only the standard library
except ImportError:  # pragma: no cover
    np = None

VERSION = "robocasa-steps-v1"
STABLE = 3                 # frames a step's condition (and release) must hold before the step is done
UNDO = 10                  # frames a done persistent step's condition must fail before the step is undone
SQUEEZE_COS = -0.3         # left / right finger contact normals must oppose (robocasa_context_v23's grasp rule)
PHASES = ("pick", "hold", "release", "act", "finish", "done")
ROUND = 4                  # decimals of float signals in the records (the stages use the exact values)
OPEN_FRAC = 0.30           # "open the X" steps the success check does not define: some door of X at least this open,
                           # and the gripper off X (the opening is over once the hand has let go; _open_step)
CLOSE_FRAC = 0.05          # "close the X" steps the success check does not define: every door of X at most this open

TASKS = {}                 # task name -> builder(env, B); filled by @task below


def task(name):
    def deco(fn):
        TASKS[name] = fn
        return fn
    return deco


# ================================================================================================== scene helpers
def collect_fixtures(env):
    """ref name -> Fixture, the same in a live scene and in a scene restored from ep_meta (robocasa_context_v23's
    collect_fixtures: register_fixture_ref stores (fixture, region) tuples in a live scene; fixtures fetched with
    get_fixture() and kept as task attributes, e.g. RinseSinkBasin.sink, come from vars(env))."""
    from robocasa.models.fixtures import Fixture
    fixtures = {}
    for ref, fx in (getattr(env, "fixture_refs", None) or {}).items():
        if isinstance(fx, tuple):
            fx = fx[0] if fx else None
        if fx is not None and ref not in fixtures:
            fixtures[ref] = fx
    seen = {id(fx) for fx in fixtures.values()}
    for attr, value in sorted(vars(env).items()):
        if isinstance(value, Fixture) and id(value) not in seen and not attr.startswith("_"):
            fixtures[attr] = value
            seen.add(id(value))
    return fixtures


def _geom_ids(sim, names):
    out = []
    for name in names or []:
        try:
            out.append(sim.model.geom_name2id(name))
        except Exception:  # noqa: BLE001
            pass
    return out


def _body_geom_names(sim, body_id):
    """The geom names of one body, as the fixture methods list them (check_rack_contact, check_slot_contact)."""
    return [sim.model.geom_id2name(g) for g in range(sim.model.ngeom) if sim.model.geom_bodyid[g] == body_id]


class _Grip:
    """One pass over the contacts per frame: gripper contact with every tracked object and the held object.
    Held (robocasa_context_v23's grasp rules): both finger pads touch the object (robosuite _check_grasp); or a
    left-finger and a right-finger contact whose normals oppose (dot < SQUEEZE_COS); or two touching objects pinched
    together, one finger on each with opposing normals (a nested stack of bowls, a bowl and the food in it): the lower
    one is held.  Several candidates: in that order, then the one nearest the grip site."""

    def __init__(self, env, objects):
        sim = env.sim
        self.objects = list(objects)
        self.geom_obj = np.full(sim.model.ngeom, -1, dtype=np.int32)
        for i, o in enumerate(self.objects):
            for g in _geom_ids(sim, env.objects[o].contact_geoms):
                self.geom_obj[g] = i
        gripper = env.robots[0].gripper["right"]
        self.gripper_geom = np.zeros(sim.model.ngeom, dtype=bool)
        self.gripper_geom[_geom_ids(sim, gripper.contact_geoms)] = True
        imp = getattr(gripper, "important_geoms", {}) or {}
        self.masks = {}
        for key in ("left_finger", "right_finger", "left_fingerpad", "right_fingerpad"):
            m = np.zeros(sim.model.ngeom, dtype=bool)
            names = imp.get(key, [])
            ids = _geom_ids(sim, names) or _geom_ids(sim, [getattr(gripper, "naming_prefix", "") + n for n in names])
            m[ids] = True
            self.masks[key] = m
        self.eef_site = env.robots[0].eef_site_id["right"]
        self.body_id = [env.obj_body_id[o] for o in self.objects]

    def read(self, env):
        sim = env.sim
        n = len(self.objects)
        touch = [False] * n
        ncon = sim.data.ncon
        if ncon == 0 or n == 0:
            return touch, None
        con = sim.data.contact[:ncon]
        g1, g2 = np.asarray(con.geom1), np.asarray(con.geom2)
        o1, o2 = self.geom_obj[g1], self.geom_obj[g2]
        grip1, grip2 = self.gripper_geom[g1], self.gripper_geom[g2]
        for k in np.nonzero((grip1 & (o2 >= 0)) | (grip2 & (o1 >= 0)))[0]:
            touch[int(o2[k] if grip1[k] else o1[k])] = True
        pads = {}
        for key in ("left_fingerpad", "right_fingerpad"):
            m = self.masks[key]
            pads[key] = set(o2[m[g1]].tolist()) | set(o1[m[g2]].tolist())
        both = (pads["left_fingerpad"] & pads["right_fingerpad"]) - {-1}
        normal = np.asarray(con.frame)[:, :3]          # from geom1 to geom2

        def side(mask):
            out = {}
            for k in np.nonzero(mask[g1] | mask[g2])[0]:
                if mask[g1[k]]:
                    obj, nv = int(o2[k]), normal[k]
                else:
                    obj, nv = int(o1[k]), -normal[k]
                if obj >= 0:
                    out.setdefault(obj, []).append(nv)
            return out

        lefts, rights = side(self.masks["left_finger"]), side(self.masks["right_finger"])
        squeezed = {o for o in set(lefts) & set(rights)
                    if any(float(np.dot(a, b)) < SQUEEZE_COS for a in lefts[o] for b in rights[o])}
        pinched = set()
        if not (both or squeezed):
            ok = (o1 >= 0) & (o2 >= 0) & (o1 != o2)
            pairs = {(int(min(a, b)), int(max(a, b))) for a, b in zip(o1[ok], o2[ok])}
            for a in lefts:
                for b in rights:
                    if a != b and (min(a, b), max(a, b)) in pairs and \
                            any(float(np.dot(x, y)) < SQUEEZE_COS for x in lefts[a] for y in rights[b]):
                        za = float(sim.data.body_xpos[self.body_id[a]][2])
                        zb = float(sim.data.body_xpos[self.body_id[b]][2])
                        pinched.add(a if za <= zb else b)
        cand = both | squeezed | pinched
        if not cand:
            return touch, None
        eef = np.asarray(sim.data.site_xpos[self.eef_site])
        best = min(cand, key=lambda i: (i not in both, i not in squeezed,
                                        float(np.linalg.norm(np.asarray(sim.data.body_xpos[self.body_id[i]]) - eef)), i))
        return touch, self.objects[best]


# ================================================================================================== builder
class Builder:
    """Registers a task's signals and steps (the @task functions below).  Every primitive returns the name of its
    signal; a step's cond / placed are functions of the dict of this frame's values (s[name]).  Primitives call the
    same object_utils / fixture functions as the tasks' _check_success, with the same thresholds."""

    def __init__(self, env):
        import robocasa.utils.object_utils as OU
        self.OU = OU
        self.env = env
        self.fixtures = collect_fixtures(env)
        self.signals = []           # (name, fn(env) -> value, entities)
        self._names = set()
        self.stages = []
        self.success_def = None
        self.subjects = []
        self.meta = {}              # task-specific facts recorded with the labels (e.g. the correct tool)
        self.checks = []            # (signal name, fn(env)): the original fixture method of a cached signal (selfcheck)
        self._cache = {}

    # ---------------------------------------------------------------- lookups
    def canon(self, ref):
        """The fixture's ref name in collect_fixtures (= the w8rc / robocasa_context_v23 entity name): `ref` itself, or
        the first ref of the same fixture when `ref` is another task attribute holding it (RinseSinkBasin.sink is
        also init_robot_base_ref)."""
        if ref in self.fixtures:
            return ref
        val = getattr(self.env, ref, None)
        for r, fx in self.fixtures.items():
            if val is not None and fx is val:
                return r
        raise KeyError("fixture ref %r not in %s" % (ref, sorted(self.fixtures)))

    def fx(self, ref):
        """The fixture registered (or kept as a task attribute) under `ref`."""
        return self.fixtures[self.canon(ref)]

    def has_obj(self, name):
        return name in self.env.objects

    def lang(self, obj):
        """The object's category words, as the task's instruction uses them (object_utils.get_obj_lang)."""
        return self.OU.get_obj_lang(self.env, obj)

    def sig(self, name, fn, entities=()):
        """A custom signal: fn(env) -> bool / int / float / str, called exactly once per frame in registration order
        (stateful closures are allowed; they must only use the current and earlier frames)."""
        if name in self._names:
            return name
        ents = []
        for e in entities:          # fixture entities by their collect_fixtures ref (the segmentation records' names)
            if e.startswith("fx:"):
                try:
                    e = "fx:" + self.canon(e[3:])
                except KeyError:
                    pass
            ents.append(e)
        self._names.add(name)
        self.signals.append((name, fn, tuple(ents)))
        return name

    # ---------------------------------------------------------------- object predicates
    def in_recep(self, obj, recep, th=None):
        """object_utils.check_obj_in_receptacle(env, obj, recep, th): contact and xy distance < th (default 0.7 x the
        receptacle's horizontal radius)."""
        OU = self.OU
        name = "in:%s>%s" % (obj, recep) + ("" if th is None else "@%g" % th)
        return self.sig(name, lambda env: bool(OU.check_obj_in_receptacle(env, obj, recep, th=th)),
                        ("obj:" + obj, "obj:" + recep))

    def inside(self, obj, ref, partial=False, th=0.05):
        """object_utils.obj_inside_of(env, obj, fixture, partial_check, th): the object's bounding box (or centre,
        partial=True) inside one of the fixture's interior regions."""
        OU, fx = self.OU, self.fx(ref)
        name = "inside:%s>%s" % (obj, ref) + (":partial" if partial else "") + ("" if th == 0.05 else "@%g" % th)
        return self.sig(name, lambda env: bool(OU.obj_inside_of(env, obj, fx, partial_check=partial, th=th)),
                        ("obj:" + obj, "fx:" + self.canon(ref)))

    def fx_contact(self, obj, ref):
        """object_utils.check_obj_fixture_contact(env, obj, fixture)."""
        OU, fx = self.OU, self.fx(ref)
        return self.sig("on:%s>%s" % (obj, ref), lambda env: bool(OU.check_obj_fixture_contact(env, obj, fx)),
                        ("obj:" + obj, "fx:" + self.canon(ref)))

    def fx_touch(self, ref):
        """Gripper contact with the fixture: any geom of the robot's gripper against any geom of the fixture (both by
        their MJCF naming prefixes), e.g. the hand on a door or its handle."""
        fx = self.fx(ref)
        key = self.canon(ref)
        masks = {}

        def fn(env):
            sim = env.sim
            if not masks:
                names = [sim.model.geom_id2name(g) or "" for g in range(sim.model.ngeom)]
                grip = env.robots[0].gripper["right"].naming_prefix
                masks["fx"] = np.array([n.startswith(fx.naming_prefix) for n in names], dtype=bool)
                masks["grip"] = np.array([n.startswith(grip) for n in names], dtype=bool)
                if not masks["fx"].any() or not masks["grip"].any():
                    raise ValueError("fx_touch(%r): no geoms with prefix %r / %r" % (ref, fx.naming_prefix, grip))
            ncon = sim.data.ncon
            if ncon == 0:
                return False
            con = sim.data.contact[:ncon]
            g1, g2 = np.asarray(con.geom1), np.asarray(con.geom2)
            F, G = masks["fx"], masks["grip"]
            return bool(np.any((F[g1] & G[g2]) | (F[g2] & G[g1])))
        return self.sig("grip_on:" + key, fn, ("fx:" + key,))

    def obj_contact(self, a, b):
        """env.check_contact(objects[a], objects[b])."""
        return self.sig("touch:%s>%s" % (a, b),
                        lambda env: bool(env.check_contact(env.objects[a], env.objects[b])), ("obj:" + a, "obj:" + b))

    def dist(self, obj):
        """Distance from the gripper site to the object's body (object_utils.gripper_obj_far is dist > th, default
        th 0.25)."""
        def fn(env):
            p = env.sim.data.body_xpos[env.obj_body_id[obj]]
            g = env.sim.data.site_xpos[env.robots[0].eef_site_id["right"]]
            return float(np.linalg.norm(g - p))
        return self.sig("dist:%s" % obj, fn, ("obj:" + obj,))

    def xy(self, a, b):
        """xy distance between two objects' bodies."""
        def fn(env):
            pa = env.sim.data.body_xpos[env.obj_body_id[a]][:2]
            pb = env.sim.data.body_xpos[env.obj_body_id[b]][:2]
            return float(np.linalg.norm(pa - pb))
        return self.sig("xy:%s>%s" % (a, b), fn, ("obj:" + a, "obj:" + b))

    def upright(self, obj, th=15):
        """object_utils.check_obj_upright(env, obj, th)."""
        OU = self.OU
        return self.sig("upright:%s" % obj, lambda env: bool(OU.check_obj_upright(env, obj, th=th)), ("obj:" + obj,))

    def grasped(self, obj):
        """object_utils.check_obj_grasped(env, obj): gripper contact and both finger joints < 0.035 (the tasks' own
        grasp test, e.g. StirVegetables, ScrubCuttingBoard)."""
        OU = self.OU
        return self.sig("grasped:%s" % obj, lambda env: bool(OU.check_obj_grasped(env, obj)), ("obj:" + obj,))

    # ---------------------------------------------------------------- fixture states
    def door(self, ref, compartment=None):
        """Opening fractions of the fixture's doors: returns (min name, max name).  is_open(th) == min >= th and
        is_closed(th) == max <= th for every door type: hinged doors and microwaves through Fixture.get_joint_state of
        door_joint_names (what is_open / is_closed read), fridges through the compartment's door joints
        (compartment "fridge" / "freezer"), drawers through Drawer.get_door_state (the atomic Open/CloseDrawer
        tasks' reading)."""
        fx = self.fx(ref)
        kind = type(fx).__name__
        key = "%s%s" % (ref, ":" + compartment if compartment else "")

        def values(env):
            if kind == "Drawer":
                return [float(v) for v in fx.get_door_state(env).values()]
            if compartment is not None:
                names = fx._fridge_door_joint_names if compartment == "fridge" else fx._freezer_door_joint_names
            else:
                names = fx.door_joint_names
            js = fx.get_joint_state(env, names)
            return [float(js[j]) for j in names]

        def lo(env):
            v = values(env)
            return min(v) if v else 0.0

        def hi(env):
            v = values(env)
            return max(v) if v else 0.0

        ent = ("fx:" + self.canon(ref),)
        return self.sig("door_min:" + key, lo, ent), self.sig("door_max:" + key, hi, ent)

    def is_open(self, ref, th=None, **kw):
        """The fixture's own is_open(env, th=th, **kw) (default thresholds of the fixture class when th is None)."""
        fx = self.fx(ref)
        args = dict(kw)
        if th is not None:
            args["th"] = th
        name = "is_open:%s%s%s" % (ref, "" if th is None else "@%g" % th,
                                   "".join(":%s=%s" % kv for kv in sorted(kw.items())))
        return self.sig(name, lambda env: bool(fx.is_open(env, **args)), ("fx:" + self.canon(ref),))

    def is_closed(self, ref, th=None, **kw):
        """The fixture's own is_closed(env, th=th, **kw)."""
        fx = self.fx(ref)
        args = dict(kw)
        if th is not None:
            args["th"] = th
        name = "is_closed:%s%s%s" % (ref, "" if th is None else "@%g" % th,
                                     "".join(":%s=%s" % kv for kv in sorted(kw.items())))
        return self.sig(name, lambda env: bool(fx.is_closed(env, **args)), ("fx:" + self.canon(ref),))

    def rack(self, ref, obj, **kw):
        """The fixture's check_rack_contact(env, obj, **kw) (Dishwasher: top rack; Fridge: rack_index, compartment,
        reg_type; ToasterOven: rack_level).  Dishwasher / ToasterOven: the same geom lists, computed once."""
        fx = self.fx(ref)
        kind = type(fx).__name__
        name = "rack:%s>%s%s" % (obj, ref, "".join(":%s=%s" % kv for kv in sorted(kw.items())))
        if kind == "Dishwasher":
            def fn(env):
                c = self._cache.get(name)
                if c is None:
                    sim = env.sim
                    body = sim.model.jnt_bodyid[sim.model.joint_name2id(fx._joint_names["rack"])]
                    c = self._cache[name] = (_body_geom_names(sim, body), _body_geom_names(sim, env.obj_body_id[obj]))
                return bool(env.check_contact(c[0], c[1]))
        elif kind == "ToasterOven":
            level = kw.get("rack_level", 0)

            def fn(env):
                c = self._cache.get(name)
                if c is None:
                    sim = env.sim
                    prefix = fx._get_joint_prefix()
                    contact_name = None
                    for kind_ in ("rack", "tray"):
                        for lv in (level, 0):
                            joint = "%s%s%d_joint" % (prefix, kind_, lv)
                            if joint in sim.model.joint_names:
                                contact_name = joint.replace("_joint", "")
                                break
                        if contact_name:
                            break
                    if contact_name is None:
                        raise RuntimeError("no rack or tray at level %d in %s" % (level, ref))
                    body = sim.model.body_name2id(contact_name)
                    c = self._cache[name] = (_body_geom_names(sim, body), _body_geom_names(sim, env.obj_body_id[obj]))
                return bool(env.check_contact(c[0], c[1]))
        else:
            def fn(env):
                return bool(fx.check_rack_contact(env, obj, **kw))
        if kind in ("Dishwasher", "ToasterOven") and name not in self._names:
            self.checks.append((name, lambda env: bool(fx.check_rack_contact(env, obj, **kw))))
        return self.sig(name, fn, ("obj:" + obj, "fx:" + self.canon(ref)))

    def burner_on(self, ref, loc, th=0.35):
        """Stove.is_burner_on(env, loc, th)."""
        fx = self.fx(ref)
        return self.sig("burner:%s:%s" % (ref, loc), lambda env: bool(fx.is_burner_on(env, burner_loc=loc, th=th)),
                        ("fx:" + self.canon(ref),))

    def burners(self, ref):
        """The stove's burner locations that have a knob and a burner site (Stove.get_knobs_state keys)."""
        fx = self.fx(ref)
        return sorted(fx.get_knobs_state(self.env).keys())

    def water(self, ref):
        """Sink.get_handle_state(env)['water_on']."""
        fx = self.fx(ref)
        return self.sig("water:%s" % ref, lambda env: bool(fx.get_handle_state(env).get("water_on", False)),
                        ("fx:" + self.canon(ref),))

    def spout(self, ref):
        """Sink.get_handle_state(env)['spout_ori'] ('left' / 'center' / 'right')."""
        fx = self.fx(ref)
        return self.sig("spout:%s" % ref, lambda env: str(fx.get_handle_state(env).get("spout_ori", "")),
                        ("fx:" + self.canon(ref),))

    def under_water(self, ref, obj, xy_thresh=None):
        """Sink.check_obj_under_water(env, obj, xy_thresh) (includes water_on)."""
        fx = self.fx(ref)
        return self.sig("under:%s>%s" % (obj, ref) + ("" if xy_thresh is None else "@%g" % xy_thresh),
                        lambda env: bool(fx.check_obj_under_water(env, obj, xy_thresh=xy_thresh)),
                        ("obj:" + obj, "fx:" + self.canon(ref)))

    def turned_on(self, ref):
        """The fixture's python-side on flag that its update_state keeps (Microwave / CoffeeMachine get_state()
        ['turned_on'])."""
        fx = self.fx(ref)
        return self.sig("turned_on:%s" % ref, lambda env: bool(fx.get_state()["turned_on"]), ("fx:" + self.canon(ref),))

    def joint(self, ref, joint_key):
        """A normalized fixture joint value (Fixture.get_joint_state) for the joint fx._joint_names[joint_key], e.g.
        the toaster oven's 'time' knob or a toaster lever."""
        fx = self.fx(ref)
        jn = fx._joint_names[joint_key]
        return self.sig("joint:%s:%s" % (ref, joint_key), lambda env: float(fx.get_joint_state(env, [jn])[jn]),
                        ("fx:" + self.canon(ref),))

    # ---------------------------------------------------------------- steps
    def stage(self, key, text, cond, requires=(), persistent=True, subject=None, release=False, placed=None,
              pick_text=None, moved=None):
        """One step (see the module docstring).
        text       the step as an imperative ('put the bread in the basket');
        pick_text  the pick phase of a step with a subject ('pick up the bread');
        subject    the object the step moves or uses, or a tuple of objects any of which can serve ('one ice cube');
        release    False; True = completion needs no gripper contact with the subject (any member of a tuple); or a
                   function of this frame's values (s) that says whether the object was let go;
        moved      completion needs the subject held since the step was last not done (default: subject and release)."""
        if any(st["key"] == key for st in self.stages):
            raise ValueError("duplicate step %r" % key)
        keys = [st["key"] for st in self.stages]
        for r in requires:
            if r not in keys:
                raise ValueError("step %r requires %r, which is not an earlier step" % (key, r))
        subj = () if subject is None else ((subject,) if isinstance(subject, str) else tuple(subject))
        for o in subj:
            if o not in self.env.objects:
                raise ValueError("step %r: subject %r is not a task object" % (key, o))
        if moved is None:
            moved = bool(subj) and (callable(release) or bool(release))
        self.stages.append({"key": key, "text": text, "pick_text": pick_text, "cond": cond, "placed": placed,
                            "requires": tuple(requires), "persistent": bool(persistent), "subject": subj,
                            "release": release, "moved": bool(moved)})
        for o in subj:
            if o not in self.subjects:
                self.subjects.append(o)
        return key

    def success(self, cond, text="finish the task"):
        """The task's success condition: its _check_success over the signals (every conjunct, the same thresholds,
        gripper distances and history counters).  text: what remains once every step is done and the success does
        not hold yet ('move the gripper away from the basket')."""
        if self.success_def is not None:
            raise ValueError("success defined twice")
        self.success_def = {"cond": cond, "text": text}


class _Probe(dict):
    """Records the signal names a cond reads (build-time check; every value truthy, then every value falsy)."""

    def __init__(self, names, value):
        super().__init__()
        self.names, self.value, self.used = names, value, set()

    def __getitem__(self, k):
        if k not in self.names:
            raise KeyError("unknown signal %r" % (k,))
        self.used.add(k)
        return self.value

    def get(self, k, default=None):
        return self[k]


class TaskDef:
    """A built task: its signals (in order), steps and the signals / entities every step reads."""

    def __init__(self, task_name, builder):
        self.task = task_name
        self.B = builder
        self.signal_names = [n for n, _, _ in builder.signals]
        self.signal_entities = {n: e for n, _, e in builder.signals}
        self.stages = builder.stages
        self.success = builder.success_def
        if not self.stages or self.success is None:
            raise ValueError("%s: needs at least one step and a success condition" % task_name)
        self.grip = _Grip(builder.env, builder.subjects)
        names = set(self.signal_names) | {"held"} | {"touch:" + o for o in builder.subjects}
        self.success["uses"] = self._uses(names, [self.success["cond"]])
        self.success["entities"] = sorted({e for n in self.success["uses"] for e in self.signal_entities.get(n, ())})
        for st in self.stages:
            st["uses"] = self._uses(names, [st["cond"], st["placed"],
                                            st["release"] if callable(st["release"]) else None])
            used = set(st["uses"])
            ents = set()
            for n in used:
                ents |= set(self.signal_entities.get(n, ()))
            ents |= {"obj:" + o for o in st["subject"]}
            st["entities"] = sorted(ents)

    @staticmethod
    def _uses(names, fns):
        used = set()
        for fn in fns:
            if fn is None:
                continue
            for v in (10.0 ** 9, 0):
                p = _Probe(names, v)
                try:
                    fn(p)
                except (TypeError, ValueError):
                    pass
                used |= p.used
        return sorted(used)

    def read(self, env):
        """This frame's values: every registered signal once, in order, then held / touch."""
        s = {}
        for name, fn, _ in self.B.signals:
            s[name] = fn(env)
        touch, held = self.grip.read(env)
        s["held"] = held or ""
        for o, v in zip(self.grip.objects, touch):
            s["touch:" + o] = bool(v)
        return s

    def selfcheck(self, env, s):
        """Signals computed from cached geom lists vs the fixture's own method on this frame: the mismatching names."""
        return [n for n, fn in self.B.checks if bool(fn(env)) != bool(s[n])]

    def success_meta(self):
        return {k: self.success[k] for k in ("text", "uses", "entities")}

    def plan(self):
        out = []
        for st in self.stages:
            d = {k: st[k] for k in ("key", "text", "pick_text", "requires", "persistent", "moved", "uses",
                                    "entities")}
            d["subject"] = list(st["subject"])
            d["release"] = "custom" if callable(st["release"]) else bool(st["release"])
            out.append(d)
        return out


def build(env, task_name=None):
    task_name = task_name or type(env).__name__
    if task_name not in TASKS:
        raise KeyError("no step definition for task %r" % task_name)
    B = Builder(env)
    TASKS[task_name](env, B)
    return TaskDef(task_name, B)


# ================================================================================================== stage machine
class StageMachine:
    """Causal step labels from the per-frame step bits (module docstring).  step() takes, for every step k,
    cond[k] (its completion condition this frame), placed[k] (its object at the target; cond when not given) and
    free[k] (its subject not touched by the gripper, or True when the step needs no release), the success bit and the
    held object; it returns this frame's label.  Uses nothing but these bits and its own state."""

    def __init__(self, plan):
        self.plan = plan
        self.n = len(plan)
        self.idx = {st["key"]: i for i, st in enumerate(plan)}
        self.req = [[self.idx[r] for r in st["requires"]] for st in plan]
        self.done = [False] * self.n
        self.run = [0] * self.n
        self.off = [0] * self.n
        self.held_ok = [False] * self.n      # subject held since the step was last not done (`moved` steps)
        self.complete = False
        self.t = -1
        self.events = []        # (frame, "done" / "undone" / "complete", step index or -1)

    def step(self, cond, placed, free, success, held):
        self.t += 1
        n, plan = self.n, self.plan
        for k in range(n):
            ok = bool(cond[k]) and bool(free[k])
            self.run[k] = self.run[k] + 1 if ok else 0
            self.off[k] = 0 if cond[k] else self.off[k] + 1
            if held and not self.done[k] and held in plan[k]["subject"]:
                self.held_ok[k] = True
        if not self.complete:
            for k in range(n):
                if not self.done[k]:
                    if self.run[k] >= STABLE and all(self.done[j] for j in self.req[k]) and (
                            self.held_ok[k] or not plan[k].get("moved")):
                        self.done[k] = True
                        self.events.append((self.t, "done", k))
                elif plan[k]["persistent"] and self.off[k] >= UNDO:
                    self.done[k] = False
                    self.held_ok[k] = False
                    self.events.append((self.t, "undone", k))
            if success:
                # success completes the task when every step is done or satisfied now (in list order)
                sat = list(self.done)
                for k in range(n):
                    if not sat[k] and self.run[k] >= 1 and all(sat[j] for j in self.req[k]):
                        sat[k] = True
                if all(sat):
                    for k in range(n):
                        if not self.done[k]:
                            self.done[k] = True
                            self.events.append((self.t, "done", k))
                    self.complete = True
                    self.events.append((self.t, "complete", -1))
        avail = [k for k in range(n) if not self.done[k] and all(self.done[j] for j in self.req[k])]
        if self.complete:
            cur, phase = -1, "done"
        elif not avail:
            cur, phase = -1, "finish"
        else:
            active = next((k for k in avail if held and held in plan[k]["subject"]), None)
            cur = active if active is not None else avail[0]
            st = plan[cur]
            if not st["subject"]:
                phase = "act"
            elif held and held in st["subject"]:
                phase = "hold"
            elif placed[cur]:
                phase = "release"
            else:
                phase = "pick"
        return {"t": self.t, "done": [k for k in range(n) if self.done[k]], "avail": avail, "cur": cur,
                "phase": phase, "complete": self.complete}


def bits(values):
    return "".join("1" if v else "0" for v in values)


def unbits(text):
    return [c == "1" for c in text]


def replay_bits(plan, frames):
    """StageMachine over stored per-frame bits: frames = [(cond bits, placed bits, free bits, success bit, held)]."""
    m = StageMachine(plan)
    return [m.step(unbits(c), unbits(p), unbits(f), s == "1", h) for c, p, f, s, h in frames], m.events


# ================================================================================================== tracker
class StepTracker:
    """Build once per episode after the scene exists; observe(env) on every frame (module docstring)."""

    def __init__(self, env, task_name=None):
        self.task_def = build(env, task_name)
        self.task = self.task_def.task
        self.plan = self.task_def.plan()
        self.machine = StageMachine(self.plan)
        self.signals = None
        self.label = None
        self.frame_bits = None

    def observe(self, env):
        s = self.task_def.read(env)
        stages = self.task_def.stages
        cond = [bool(st["cond"](s)) for st in stages]
        placed = [bool(st["placed"](s)) if st["placed"] is not None else c for st, c in zip(stages, cond)]
        free = []
        for st in stages:
            r = st["release"]
            if callable(r):
                free.append(bool(r(s)))
            elif r and st["subject"]:
                free.append(not any(s["touch:" + o] for o in st["subject"]))
            else:
                free.append(True)
        success = bool(self.task_def.success["cond"](s))
        self.signals = s
        self.frame_bits = (bits(cond), bits(placed), bits(free), "1" if success else "0", s["held"])
        self.label = self.machine.step(cond, placed, free, success, s["held"])
        return self.label

    def record(self):
        """This frame's compact record: signal values (floats rounded), bits, label."""
        vals = []
        for n in self.task_def.signal_names:
            v = self.signals[n]
            vals.append(round(v, ROUND) if isinstance(v, float) else v)
        c, p, f, ok, h = self.frame_bits
        lab = self.label
        return {"v": vals, "c": c, "p": p, "f": f, "s": ok, "h": h,
                "d": bits(k in lab["done"] for k in range(len(self.plan))), "cur": lab["cur"], "ph": lab["phase"]}

    def meta(self):
        return {"version": VERSION, "task": self.task, "plan": self.plan, "success": self.task_def.success_meta(),
                "signals": self.task_def.signal_names,
                "signal_entities": {n: list(e) for n, e in self.task_def.signal_entities.items()},
                "subjects": list(self.task_def.B.subjects), "task_meta": self.task_def.B.meta,
                "stable": STABLE, "undo": UNDO}

    def current_text(self):
        """The current step as text (pick phase: pick_text when given; finish phase: the success text)."""
        lab = self.label
        if lab is None or lab["phase"] == "done":
            return None
        if lab["phase"] == "finish":
            return self.task_def.success["text"]
        st = self.plan[lab["cur"]]
        if lab["phase"] == "pick" and st["pick_text"]:
            return st["pick_text"]
        return st["text"]

    def remaining_texts(self):
        """The steps not done yet other than the current one, in list order (the remaining plan)."""
        lab = self.label
        if lab is None or lab["complete"]:
            return []
        return [st["text"] for k, st in enumerate(self.plan) if k not in lab["done"] and k != lab["cur"]]


# ================================================================================================== tasks
# Step definitions of the 32 tasks: derived from the task sources (docstring steps, default
# instruction, _setup_scene, update_state / _post_action, _check_success) and checked on the training demos.  Every success condition re-writes
# the task's _check_success over the signals; every value comes from the simulator.

def _open_step(B, key, text, ref, compartment=None):
    """'open the X', which the success check does not define: some door of X at least OPEN_FRAC open, with the gripper
    off the fixture (the release, STABLE frames like the condition): the opening is over once the hand has let go."""
    _, door = B.door(ref, compartment=compartment)
    on = B.fx_touch(ref)
    return B.stage(key, text, lambda s: s[door] >= OPEN_FRAC, persistent=False, release=lambda s: not s[on])


def _portion_predicates(B, groups, targets, unique):
    """Per-object placements and the task's exact per-target count test."""
    objects = tuple(o for group in groups for o in group)
    inside = {(o, t): B.in_recep(o, t) for o in objects for t in targets}
    distance = {o: B.dist(o) for o in objects}

    def count(s, group, target):
        return sum(bool(s[inside[o, target]]) for o in group)

    placed = {}
    for group in groups:
        for obj in group:
            def at_target(s, obj=obj, group=group):
                return (
                    any(s[inside[obj, t]] and count(s, group, t) == 1
                        for t in targets)
                    and (not unique or
                         sum(bool(s[inside[obj, t]]) for t in targets) == 1)
                )
            placed[obj] = at_target

    def success(s):
        counts_ok = all(count(s, group, t) == 1
                        for group in groups for t in targets)
        no_duplicates = (
            not unique or
            all(sum(bool(s[inside[o, t]]) for t in targets) <= 1
                for o in objects)
        )
        # PackIdenticalLunches checks objects appearing in its lists.
        # PortionHotDogs checks all four, including unplaced objects.
        far = all(s[distance[o]] > 0.25 for o in objects
                  if not unique or any(s[inside[o, t]] for t in targets))
        return counts_ok and no_duplicates and far

    return placed, success


@task("ArrangeBreadBasket")
def _arrange_bread_basket(env, B):
    bread = B.in_recep("bread", "basket")
    basket = B.fx_contact("basket", "dining_table")
    far = B.dist("basket")
    has_doors = bool(B.fx("cab").door_joint_names)
    B.meta["cabinet_has_doors"] = has_doors
    opening = ()
    if has_doors:
        opening = (_open_step(B, "open_cabinet", "open the cabinet", "cab"),)
    B.stage("bread_in_basket", f"put the {B.lang('bread')} in the basket",
            lambda s: s[bread], requires=opening,
            subject="bread", release=True,
            pick_text=f"pick up the {B.lang('bread')}")
    B.stage("basket_on_counter", "put the basket on the dining counter",
            lambda s: s[basket], subject="basket", release=True,
            pick_text="pick up the basket")
    B.success(lambda s: s[bread] and s[basket] and s[far] > 0.25,
              text="move the gripper away from the basket")


@task("ArrangeTea")
def _arrange_tea(env, B):
    kettle = B.in_recep("obj2", "container")
    mug = B.in_recep("obj", "container")
    closed = B.is_closed("cab")
    far = B.dist("obj")
    B.stage("kettle_on_tray", "put the kettle on the tray",
            lambda s: s[kettle], subject="obj2", release=True,
            pick_text="pick up the kettle")
    B.stage("mug_on_tray", "put the mug on the tray",
            lambda s: s[mug], subject="obj", release=True,
            pick_text="pick up the mug")
    B.stage("close_cabinet", "close the cabinet doors",
            lambda s: s[closed], requires=("mug_on_tray",))
    B.success(
        lambda s: s[mug] and s[kettle] and s[far] > 0.25 and s[closed],
        text="move the gripper away from the mug")


@task("BreadSelection")
def _bread_selection(env, B):
    croissant = B.in_recep("croissant", "cutting_board")
    jam = B.in_recep("jam", "cutting_board")
    far = B.dist("croissant")
    B.stage("croissant_on_board", "put the croissant on the cutting board",
            lambda s: s[croissant], subject="croissant", release=True,
            pick_text="pick up the croissant")
    B.stage("jam_on_board", "put the jar of jam on the cutting board",
            lambda s: s[jam], subject="jam", release=True,
            pick_text="pick up the jar of jam")
    B.success(lambda s: s[croissant] and s[far] > 0.25 and s[jam],
              text="move the gripper away from the croissant")


@task("CategorizeCondiments")
def _categorize_condiments(env, B):
    bottle = B.inside("obj1", "cab")
    shaker = B.inside("obj2", "cab")
    bottle_xy = B.xy("obj1", "cab_obj1")
    shaker_xy = B.xy("obj2", "cab_obj2")
    bottle_far, shaker_far = B.dist("obj1"), B.dist("obj2")
    shaker_placed = lambda s: s[shaker] and s[shaker_xy] <= 0.15
    bottle_placed = lambda s: s[bottle] and s[bottle_xy] <= 0.15
    B.stage("shaker_in_cabinet",
            "put the shaker next to the shaker in the cabinet",
            shaker_placed, subject="obj2", release=True,
            pick_text="pick up the shaker")
    B.stage("bottle_in_cabinet",
            "put the condiment bottle next to the condiment bottle in the cabinet",
            bottle_placed, subject="obj1", release=True,
            pick_text="pick up the condiment bottle")
    B.success(
        lambda s: (bottle_placed(s) and shaker_placed(s)
                   and s[bottle_far] > 0.25 and s[shaker_far] > 0.25),
        text="move the gripper away from the shaker and condiment bottle")


@task("CuttingToolSelection")
def _cutting_tool_selection(env, B):
    correct = str(env._CUTTING_MAP[env.food])
    other = "peeler" if correct == "knife" else "knife"
    B.meta["food"] = str(env.food)
    B.meta["correct_tool"] = correct
    chosen = B.in_recep(correct, "food_container")
    wrong = B.in_recep(other, "food_container")
    far = B.dist("food_container")
    placed = lambda s: s[chosen] and not s[wrong]
    B.stage("tool_on_board", f"put the {correct} on the cutting board",
            placed, subject=correct, release=True,
            pick_text=f"pick up the {correct}")
    B.success(lambda s: placed(s) and s[far] > 0.25,
              text="move the gripper away from the cutting board")


@task("DeliverStraw")
def _deliver_straw(env, B):
    straw = B.in_recep("straw", "glass_cup", th=0.5)
    far = B.dist("straw")
    _open_step(B, "open_drawer", "open the drawer", "drawer")
    B.stage("straw_in_glass", "put the straw inside the glass cup",
            lambda s: s[straw], requires=("open_drawer",),
            subject="straw", release=True, pick_text="pick up the straw")
    B.success(lambda s: s[straw] and s[far] > 0.25,
              text="move the gripper away from the straw")


@task("GarnishPancake")
def _garnish_pancake(env, B):
    strawberry = B.in_recep("strawberry", "pancake")
    pancake = B.in_recep("pancake", "pancake_container")
    plate = B.fx_contact("pancake_container", "dining_counter")
    far = B.dist("strawberry")
    _open_step(B, "open_fridge", "open the fridge", "fridge", compartment="fridge")
    B.stage("strawberry_on_pancake",
            "put the strawberry on top of the pancake",
            lambda s: s[strawberry], requires=("open_fridge",),
            subject="strawberry", release=True,
            pick_text="pick up the strawberry")
    B.success(
        lambda s: (s[strawberry] and s[pancake] and s[plate]
                   and s[far] > 0.25),
        text=("keep the pancake on its plate on the dining counter "
              "and move the gripper away from the strawberry"))


@task("GatherTableware")
def _gather_tableware(env, B):
    glasses = ("glass1", "glass2", "glass3")
    distances = {}
    for a, b in (
        ("glass1", "glass2"), ("glass2", "glass3"), ("glass3", "glass1"),
        ("bowl", "glass1"), ("bowl", "glass2"), ("bowl", "glass3"),
    ):
        distances[a, b] = B.sig(
            f"distance3d:{a}>{b}",
            lambda e, a=a, b=b: float(e.dist_between_obj(a, b)),
            ("obj:" + a, "obj:" + b))
    far = [B.dist(o) for o in glasses]
    bowl_distances = tuple(distances["bowl", o] for o in glasses)
    glass_distances = tuple(distances[p] for p in (
        ("glass1", "glass2"), ("glass2", "glass3"), ("glass3", "glass1")))

    def separated(s):
        return max(s[n] for n in glass_distances) * 1.5 < max(
            s[n] for n in bowl_distances)

    objects = glasses + ("bowl",)
    cabinets = ("cab1", "cab2")
    inside = {(o, cab): B.inside(o, cab) for o in objects for cab in cabinets}
    B.stage(
        "gather_tableware", "gather all objects into one cabinet",
        lambda s: any(all(s[inside[o, cab]] for o in objects)
                      for cab in cabinets),
        persistent=False, subject=objects, release=True,
        pick_text="pick up a glass or the bowl")
    B.stage("sort_tableware",
            "sort the glasses and the bowl to opposite sides",
            separated, subject=objects, release=True,
            pick_text="pick up a glass or the bowl")
    B.success(lambda s: all(s[n] > 0.25 for n in far) and separated(s),
              text="move the gripper away from the glasses")


@task("GetToastedBread")
def _get_toasted_bread(env, B):
    toaster = B.fx("toaster")
    pairs = tuple(range(len(toaster.get_state(env).keys())))
    cache = {}
    history = {"started": False, "heated_pairs": set(), "lever_up": False, "pair": None}
    lever_up_threshold = 0.05
    B.meta["lever_up_threshold"] = lever_up_threshold

    def slot_contact(e, pair):
        if pair not in cache:
            floors = [f"{toaster.naming_prefix}{slot}_floor"
                      for slot in toaster._slots]
            n_pairs = len(toaster._slot_pairs)
            if n_pairs == 2:
                side = "sideL" if pair == 0 else "sideR"
                floors = [name for name in floors if side in name]
            elif n_pairs != 1:
                raise ValueError("check_slot_contact supports one or two slot pairs")
            cache[pair] = (
                floors, _body_geom_names(e.sim, e.obj_body_id["obj"]))
        floors, geoms = cache[pair]
        return any(e.check_contact(floor, geoms) for floor in floors)

    def update(e):
        # The success latch (toaster_on: the bread's slot pair turned on), with the bread's slot pair kept from its
        # last floor contact: the slot floor rides on the lever carriage, and in a replayed state the bread rests off
        # it while the lever is down, so _check_success's contact on the frame the toaster turns on is a transient of
        # the live step that state injection does not reproduce (the turned_on flags themselves replay exactly).
        # When that contact holds on the frame the toaster turns on: the same pair and frame as the task's own latch.
        for pair in pairs:
            if slot_contact(e, pair):
                history["pair"] = pair
                break
        pair = history["pair"]
        if pair is not None and toaster.get_state(e, slot_pair=pair)["turned_on"]:
            history["started"] = True
            history["heated_pairs"].add(pair)
        history["lever_up"] = False
        for pair in history["heated_pairs"]:
            state = toaster.get_state(e, slot_pair=pair)
            if not state["turned_on"] and state["lever"] <= lever_up_threshold:
                history["lever_up"] = True
        return history["started"]

    started = B.sig("toast_started", update, ("obj:obj", "fx:toaster"))
    lever_up = B.sig("heated_lever_up", lambda e: history["lever_up"],
                     ("obj:obj", "fx:toaster"))
    bread = B.in_recep("obj", "plate")
    far = B.dist("obj")
    B.stage("start_toaster", "start the toaster", lambda s: s[started])
    B.stage("wait_for_toaster", "wait for the toaster lever to pop up",
            lambda s: s[lever_up], requires=("start_toaster",),
            persistent=False)
    B.stage("bread_on_plate", "put the bread on the plate on the dining counter",
            lambda s: s[bread],
            requires=("start_toaster", "wait_for_toaster"),
            subject="obj", release=True, pick_text="pick up the bread")
    # _check_success, with toaster_on from the latch above (the task's own latch where the replay reproduces it)
    B.success(lambda s: s[started] and s[bread] and s[far] > 0.25,
              text="move the gripper away from the bread")


@task("HeatKebabSandwich")
def _heat_kebab_sandwich(env, B):
    kebab = tuple(B.rack("toaster_oven", "kebab", rack_level=i) for i in (0, 1))
    baguette = tuple(
        B.rack("toaster_oven", "baguette", rack_level=i) for i in (0, 1))
    opened = B.is_open("toaster_oven")
    B.door("toaster_oven")          # calibration record only (how far demos close the door); no step reads it
    oven = B.fx("toaster_oven")
    # Preserve the fixture's sampled timer, before its countdown write.
    timer = B.sig("oven_timer", lambda e: float(oven.get_state(e)["time"]),
                  ("fx:toaster_oven",))
    kebab_placed = lambda s: any(s[n] for n in kebab)
    baguette_placed = lambda s: any(s[n] for n in baguette)
    B.stage("kebab_in_oven", "put the kebab skewer inside the toaster oven",
            kebab_placed, subject="kebab", release=True,
            pick_text="pick up the kebab skewer")
    B.stage("baguette_in_oven", "put the baguette bread inside the toaster oven",
            baguette_placed, subject="baguette", release=True,
            pick_text="pick up the baguette bread")
    B.stage("close_oven", "close the toaster oven door",
            lambda s: not s[opened],
            requires=("kebab_in_oven", "baguette_in_oven"))
    B.stage("set_timer", "start the toaster oven by setting the timer",
            lambda s: s[timer] >= 0.1, requires=("close_oven",))
    B.success(
        lambda s: (baguette_placed(s) and kebab_placed(s)
                   and not s[opened] and s[timer] >= 0.1),
        text="keep the food in the closed toaster oven with the timer set")


@task("KettleBoiling")
def _kettle_boiling(env, B):
    stove = B.fx("stove")
    on_stove = B.fx_contact("obj", "stove")
    knobs = set(B.burners("stove"))
    distances, on = {}, {}
    for loc, site in stove.burner_sites.items():
        if site is None:
            continue
        site_name = site.get("name")

        def xy_distance(e, site_name=site_name):
            kettle_pos = np.array(
                e.sim.data.body_xpos[e.obj_body_id[e.objects["obj"].name]])[:2]
            burner_pos = np.array(e.sim.data.get_site_xpos(site_name))[:2]
            return float(np.linalg.norm(burner_pos - kettle_pos))

        distances[loc] = B.sig(
            "kettle_burner_xy:" + loc, xy_distance, ("obj:obj", "fx:stove"))
        if loc in knobs:
            on[loc] = B.burner_on("stove", loc)
    far = B.dist("obj")
    B.stage("kettle_on_burner", "put the kettle on a stove burner",
            lambda s: s[on_stove] and any(s[distances[k]] < 0.15 for k in on),
            subject="obj", release=True, pick_text="pick up the kettle")
    B.stage("turn_on_burner", "turn the burner on",
            lambda s: any(s[distances[k]] < 0.15 and s[on[k]] for k in on),
            requires=("kettle_on_burner",))
    B.success(
        lambda s: (s[on_stove]
                   and any(s[distances[k]] < 0.15 and s[on[k]] for k in on)
                   and s[far] > 0.25),
        text="move the gripper away from the kettle")


@task("LoadDishwasher")
def _load_dishwasher(env, B):
    dishes = [B.rack("dishwasher", obj) for obj in ("dish0", "dish1")]
    closed = B.is_closed("dishwasher", th=0.05)
    for obj, signal in zip(("dish0", "dish1"), dishes):
        B.stage(obj + "_on_rack",
                f"put the {B.lang(obj)} on the dishwasher top rack",
                lambda s, signal=signal: s[signal],
                subject=obj, release=True,
                pick_text=f"pick up the {B.lang(obj)}")
    B.stage("close_dishwasher", "close the dishwasher door",
            lambda s: s[closed],
            requires=("dish0_on_rack", "dish1_on_rack"))
    B.success(lambda s: all(s[n] for n in dishes) and s[closed],
              text="keep both dishes on the top rack and close the dishwasher door")


@task("MakeIceLemonade")
def _make_ice_lemonade(env, B):
    lemon = B.in_recep("lemon_wedge", "glass_cup", th=0.5)
    cubes = ("ice_cube1", "ice_cube2")
    ice = {o: B.in_recep(o, "glass_cup", th=0.5) for o in cubes}
    far = [B.dist(o) for o in ("lemon_wedge",) + cubes]
    _open_step(B, "open_fridge", "open the fridge", "fridge", compartment="fridge")
    B.stage("lemon_in_glass", "put the lemon wedge in the glass of lemonade",
            lambda s: s[lemon], requires=("open_fridge",),
            subject="lemon_wedge", release=True,
            pick_text="pick up the lemon wedge")
    B.stage("ice_in_glass", "put one ice cube in the glass of lemonade",
            lambda s: any(s[n] for n in ice.values()), subject=cubes,
            release=lambda s: any(s[ice[o]] and not s["touch:" + o]
                                  for o in cubes),
            pick_text="pick up one ice cube")
    B.success(
        lambda s: (s[lemon] and any(s[n] for n in ice.values())
                   and all(s[n] > 0.15 for n in far)),
        text="move the gripper away from the lemon wedge and both ice cubes")


@task("PackIdenticalLunches")
def _pack_identical_lunches(env, B):
    placed, success = _portion_predicates(
        B, (("vegetable0", "vegetable1"), ("meat0", "meat1")),
        ("tupperware0", "tupperware1"), unique=True)
    order = ("vegetable0", "meat0", "vegetable1", "meat1")
    for obj in order[:-1]:
        B.stage(obj, f"put one {B.lang(obj)} in a tupperware",
                placed[obj], subject=obj, release=True,
                pick_text=f"pick up one {B.lang(obj)}")
    obj = order[-1]
    B.stage(obj, f"put one {B.lang(obj)} in a tupperware",
            placed[obj], subject=obj, release=True,
            pick_text=f"pick up one {B.lang(obj)}")
    B.success(success,
              text="move the gripper away from the vegetables and meats")


@task("PanTransfer")
def _pan_transfer(env, B):
    touched_food = False

    def update_contact(e):
        nonlocal touched_food
        contact = e.check_contact(
            e.robots[0].gripper["right"], e.objects["vegetable"])
        touched_food = touched_food or bool(contact)
        return touched_food

    touched = B.sig("robot_touched_food", update_contact, ("obj:vegetable",))
    food = B.in_recep("vegetable", "plate")
    pan = B.sig(
        "pan_on_stove",
        lambda e: e._check_obj_location_on_stove("vegetable_container") is not None,
        ("obj:vegetable_container", "fx:stove"))
    far = B.dist("vegetable_container")
    B.stage("dump_vegetables", "dump the vegetables from the pan onto the plate",
            lambda s: s[food], subject="vegetable_container", release=False,
            pick_text="pick up the pan")
    B.stage("return_pan", "put the pan back on the stove",
            lambda s: s[pan], requires=("dump_vegetables",),
            subject="vegetable_container", release=True,
            pick_text="pick up the pan")
    B.success(
        lambda s: s[food] and s[pan] and s[far] > 0.25 and not s[touched],
        text="move the gripper away from the pan")


@task("PortionHotDogs")
def _portion_hot_dogs(env, B):
    placed, success = _portion_predicates(
        B, (("hotdog_bun1", "hotdog_bun2"), ("sausage1", "sausage2")),
        ("plate1", "plate2"), unique=False)
    order = ("hotdog_bun1", "sausage1", "hotdog_bun2", "sausage2")
    for obj in order[:-1]:
        word = "bun" if obj.startswith("hotdog_bun") else "sausage"
        B.stage(obj, f"put one {word} from the bowl on a plate",
                placed[obj], subject=obj, release=True,
                pick_text=f"pick up one {word}")
    B.stage("sausage2", "put one sausage from the bowl on a plate",
            placed["sausage2"], subject="sausage2", release=True,
            pick_text="pick up one sausage")
    B.success(success,
              text="move the gripper away from the buns and sausages")


@task("PreSoakPan")
def _pre_soak_pan(env, B):
    pan, sponge = B.inside("obj1", "sink"), B.inside("obj2", "sink")
    water = B.water("sink")
    pan_far, sponge_far = B.dist("obj1"), B.dist("obj2")
    B.stage("pan_in_sink", "put the pan in the sink",
            lambda s: s[pan], subject="obj1", release=True,
            pick_text="pick up the pan")
    B.stage("sponge_in_sink", "put the sponge in the sink",
            lambda s: s[sponge], subject="obj2", release=True,
            pick_text="pick up the sponge")
    B.stage("turn_on_water", "turn on the water", lambda s: s[water])
    B.success(
        lambda s: (s[water] and s[pan] and s[sponge]
                   and s[pan_far] > 0.25 and s[sponge_far] > 0.25),
        text="move the gripper away from the pan and sponge")


@task("PrepareCoffee")
def _prepare_coffee(env, B):
    coffee = B.fx("coffee_machine")
    mug = B.sig(
        "mug_under_dispenser",
        lambda e: bool(coffee.check_receptacle_placement_for_pouring(e, "obj")),
        ("obj:obj", "fx:coffee_machine"))
    button_far = B.sig(
        "coffee_button_far", lambda e: bool(coffee.gripper_button_far(e)),
        ("fx:coffee_machine",))
    on, far = B.turned_on("coffee_machine"), B.dist("obj")
    B.stage("mug_under_dispenser",
            f"put the {B.lang('obj')} under the coffee machine dispenser",
            lambda s: s[mug], subject="obj", release=True,
            pick_text=f"pick up the {B.lang('obj')}")
    B.stage("start_coffee", "press the start button",
            lambda s: s[on], requires=("mug_under_dispenser",))
    B.success(
        lambda s: s[mug] and s[far] > 0.25 and s[on] and s[button_far],
        text="move the gripper away from the mug and start buttons")


@task("RecycleBottlesByType")
def _recycle_bottles_by_type(env, B):
    choice = getattr(env, "choice", None)
    if choice is None:
        # Restoring object_cfgs can bypass _get_obj_cfgs.
        cfg = next(c for c in env.object_cfgs if c["name"] == "mystery_middle")
        choice = cfg["obj_groups"]
    choice = str(choice)
    B.meta["mystery_choice"] = choice
    B.meta["mystery_type"] = "glass" if choice == "alcohol" else "plastic"
    groups = {
        "plastic": ["bottle_plastic_middle"],
        "glass": ["bottle_glass_middle"],
    }
    groups[B.meta["mystery_type"]].append("mystery_middle")
    samples = {
        "plastic": ("bottle_plastic1", "bottle_plastic2"),
        "glass": ("bottle_glass1", "bottle_glass2"),
    }
    objects = tuple(samples["plastic"]) + tuple(groups["plastic"]) + (
        tuple(samples["glass"]) + tuple(groups["glass"]))
    on_table = {o: B.fx_contact(o, "dining_counter") for o in objects}
    far = {o: B.dist(o) for o in objects}
    placed = {}
    order = []
    for kind in ("plastic", "glass"):
        for obj in groups[kind]:
            distances = tuple(B.xy(obj, sample) for sample in samples[kind])
            placed[obj] = (
                lambda s, obj=obj, distances=distances:
                s[on_table[obj]] and any(s[n] <= 0.30 for n in distances)
            )
            order.append((obj, kind))

    def success(s):
        return (all(fn(s) for fn in placed.values())
                and all(s[n] for n in on_table.values())
                and all(s[n] > 0.25 for n in far.values()))

    for obj, kind in order[:-1]:
        group_word = "plastics" if kind == "plastic" else "glass"
        B.stage(obj, f"put the {kind} bottle with the {group_word} group",
                placed[obj], subject=obj, release=True,
                pick_text=f"pick up the {kind} bottle in the middle")
    obj, kind = order[-1]
    B.stage(obj, "put the glass bottle with the glass group",
            placed[obj], subject=obj, release=True,
            pick_text="pick up the glass bottle in the middle")
    B.success(
        success,
        text="keep all bottles on the dining counter and move the gripper away from them")


@task("RinseSinkBasin")
def _rinse_sink_basin(env, B):
    sink = B.fx("sink")
    water = B.water("sink")
    washed = [False, False, False]

    def update(e):
        handle = sink.get_handle_state(env=e)
        if handle["water_on"]:
            if handle["spout_ori"] == "left":
                washed[0] = True
            elif handle["spout_ori"] == "center":
                washed[1] = True
            elif handle["spout_ori"] == "right":
                washed[2] = True
        return sum((1 << i) for i, value in enumerate(washed) if value)

    coverage = B.sig("washed_locations", update, ("fx:sink",))
    B.meta["washed_location_bits"] = {"left": 1, "center": 2, "right": 4}
    B.stage("turn_on_sink", "turn on the sink",
            lambda s: s[water], persistent=False)
    B.stage("rinse_basin",
            "move the spout to wash all locations of the sink basin",
            lambda s: s[coverage] == 7, requires=("turn_on_sink",))
    B.success(lambda s: s[coverage] == 7,
              text="rinse all locations of the sink basin")


@task("ScrubCuttingBoard")
def _scrub_cutting_board(env, B):
    positions = []
    cache = None
    sweep = 0.0

    def update(e):
        nonlocal cache, sweep
        grasped = B.OU.check_obj_grasped(e, "sponge")
        sponge_body = e.obj_body_id["sponge"]
        if cache is None:
            cache = (
                _body_geom_names(e.sim, sponge_body),
                _body_geom_names(e.sim, e.obj_body_id["cutting_board"]))
        contact = e.check_contact(cache[0], cache[1])
        sponge_pos = np.array(e.sim.data.body_xpos[sponge_body])
        sponge_xy = sponge_pos[:2]
        if contact and grasped:
            new_contact = True
            for recorded_xy in positions:
                if np.linalg.norm(sponge_xy - recorded_xy) < 0.02:
                    new_contact = False
                    break
            if new_contact:
                positions.append(sponge_xy.copy())
                points = np.array(positions)
                sweep = float(np.linalg.norm(
                    points.max(axis=0) - points.min(axis=0)))
        return len(positions)

    entities = ("obj:sponge", "obj:cutting_board")
    count = B.sig("scrub_contact_count", update, entities)
    span = B.sig("scrub_sweep", lambda e: sweep, entities)
    far = B.dist("sponge")
    scrubbed = lambda s: s[count] >= 5 and s[span] >= 0.1
    B.stage("scrub_board", "scrub or press down on the cutting board",
            scrubbed, subject="sponge", release=False,
            pick_text="pick up the sponge")
    B.stage("release_sponge", "release the sponge",
            lambda s: not s["touch:sponge"], requires=("scrub_board",),
            subject="sponge", release=True)
    B.success(lambda s: scrubbed(s) and s[far] > 0.15,
              text="move the gripper away from the sponge")


@task("SearingMeat")
def _searing_meat(env, B):
    knob = str(env.knob)
    B.meta["knob"] = knob
    stove = B.fx("stove")
    # Retain the exact helper, including its knob test, for task success.
    pan = B.sig(
        "pan_on_specified_lit_burner",
        lambda e: stove.check_obj_location_on_stove(e, "pan", threshold=0.15) == knob,
        ("obj:pan", "fx:stove"))
    on_stove = B.fx_contact("pan", "stove")
    site = stove.burner_sites[knob]

    def pan_burner_xy(e):
        if site is None:
            return float("inf")
        pan_pos = np.array(
            e.sim.data.body_xpos[e.obj_body_id[e.objects["pan"].name]])[:2]
        burner_pos = np.array(e.sim.data.get_site_xpos(site.get("name")))[:2]
        return float(np.linalg.norm(burner_pos - pan_pos))

    pan_xy = B.sig("pan_burner_xy", pan_burner_xy, ("obj:pan", "fx:stove"))
    on = B.burner_on("stove", knob)
    meat = B.in_recep("meat", "pan", th=0.07)
    far = B.dist("meat")
    B.stage("pan_on_burner",
            f"put the pan on the {knob.replace('_', ' ')} burner",
            lambda s: s[on_stove] and s[pan_xy] < 0.15,
            subject="pan", release=True, pick_text="pick up the pan")
    B.stage("meat_in_pan", f"put the {B.lang('meat')} in the pan",
            lambda s: s[meat], subject="meat", release=True,
            pick_text=f"pick up the {B.lang('meat')}")
    B.stage("turn_on_burner", "turn the burner on",
            lambda s: s[on], requires=("pan_on_burner",))
    B.success(lambda s: s[far] > 0.25 and s[pan] and s[meat],
              text="move the gripper away from the meat")


@task("SeparateFreezerRack")
def _separate_freezer_rack(env, B):
    meat = B.in_recep("meat", "meat_tupperware")
    veg1 = B.in_recep("vegetable1", "veg_tupperware")
    veg2 = B.in_recep("vegetable2", "veg_tupperware")
    meat_rack = B.rack("fridge", "meat_tupperware",
                       compartment="freezer", rack_index=-2)
    veg_rack = B.rack("fridge", "veg_tupperware",
                      compartment="freezer", rack_index=-1)
    meat_far, veg_far = B.dist("meat_tupperware"), B.dist("veg_tupperware")
    meat_placed = lambda s: s[meat] and s[meat_rack]
    veg_placed = lambda s: s[veg1] and s[veg2] and s[veg_rack]
    B.stage("meat_container",
            "put the meat container on the second highest freezer rack",
            meat_placed, subject="meat_tupperware", release=True,
            pick_text="pick up the meat container")
    B.stage("vegetable_container",
            "put the vegetable container on the highest freezer rack",
            veg_placed, subject="veg_tupperware", release=True,
            pick_text="pick up the vegetable container")
    B.success(
        lambda s: (meat_placed(s) and veg_placed(s)
                   and s[meat_far] > 0.25 and s[veg_far] > 0.25),
        text="move the gripper away from both containers")


@task("SetUpCuttingStation")
def _set_up_cutting_station(env, B):
    knife = B.in_recep("knife", "receptacle")
    meat = B.in_recep("meat", "receptacle")
    knife_far, board_far = B.dist("knife"), B.dist("receptacle")
    B.stage("knife_on_board", "put the knife on the cutting board",
            lambda s: s[knife], subject="knife", release=True,
            pick_text="pick up the knife")
    B.stage("meat_on_board", "put the meat from the plate on the cutting board",
            lambda s: s[meat], subject="meat", release=True,
            pick_text="pick up the meat")
    B.success(
        lambda s: (s[meat] and s[knife]
                   and s[knife_far] > 0.25 and s[board_far] > 0.25),
        text="move the gripper away from the knife and cutting board")


@task("StackBowlsCabinet")
def _stack_bowls_cabinet(env, B):
    bowls = ("bowl1", "bowl2")
    radii = {o: float(env.objects[o].horizontal_radius) for o in bowls}
    smaller, larger = sorted(bowls, key=lambda o: radii[o])
    B.meta["instruction_smaller_bowl"] = smaller
    B.meta["instruction_larger_bowl"] = larger
    B.meta["bowl_horizontal_radii"] = radii
    inside = {o: B.inside(o, "cabinet") for o in bowls}
    bowl1_in_bowl2 = B.in_recep("bowl1", "bowl2")
    bowl2_in_bowl1 = B.in_recep("bowl2", "bowl1")
    far = {o: B.dist(o) for o in bowls}

    def stacked(s):
        return (
            all(s[n] for n in inside.values())
            and (s[bowl1_in_bowl2] or s[bowl2_in_bowl1])
        )

    B.stage("smaller_bowl_in_cabinet", "put the smaller bowl in the cabinet",
            lambda s: s[inside[smaller]], subject=smaller, release=True,
            pick_text="pick up the smaller bowl")
    B.stage("larger_bowl_in_cabinet", "put the larger bowl in the cabinet",
            lambda s: s[inside[larger]], subject=larger, release=True,
            pick_text="pick up the larger bowl")
    B.stage("stack_bowls", "stack the bowls", stacked,
            requires=("smaller_bowl_in_cabinet", "larger_bowl_in_cabinet"),
            subject=bowls, release=True, pick_text="pick up either bowl")
    B.success(
        lambda s: stacked(s) and all(s[n] > 0.25 for n in far.values()),
        text="move the gripper away from the bowls")


@task("SteamInMicrowave")
def _steam_in_microwave(env, B):
    vegetable = B.in_recep("vegetable", "bowl")
    bowl = B.inside("bowl", "microwave")
    closed, on = B.is_closed("microwave"), B.turned_on("microwave")
    B.stage("vegetable_in_bowl", f"put the {B.lang('vegetable')} in the bowl",
            lambda s: s[vegetable], subject="vegetable", release=True,
            pick_text=f"pick up the {B.lang('vegetable')}")
    B.stage("bowl_in_microwave", "put the bowl in the microwave",
            lambda s: s[bowl], subject="bowl", release=True,
            pick_text="pick up the bowl")
    B.stage("close_microwave", "close the microwave door",
            lambda s: s[closed],
            requires=("vegetable_in_bowl", "bowl_in_microwave"))
    B.stage("start_microwave", "press the start button",
            lambda s: s[on], requires=("close_microwave",))
    B.success(
        lambda s: s[vegetable] and s[bowl] and s[closed] and s[on],
        text="keep the vegetable in its bowl in the closed microwave and press start")


@task("StirVegetables")
def _stir_vegetables(env, B):
    knob = str(env.knob)
    B.meta["knob"] = knob
    stove = B.fx("stove")
    vegetables = ("veg1", "veg2")
    inside = {o: B.in_recep(o, "pot") for o in vegetables}
    previous = {}
    success_time = 0

    def update(e):
        nonlocal success_time
        veg1_in_pot = B.OU.check_obj_in_receptacle(e, "veg1", "pot")
        veg2_in_pot = B.OU.check_obj_in_receptacle(e, "veg2", "pot")
        pot_loc = (
            stove.check_obj_location_on_stove(e, "pot", threshold=0.15) == knob)
        spatula_grasped = B.OU.check_obj_grasped(e, "spatula")
        if spatula_grasped:
            all_objects_stirred = True
            contact_with_spatula = False
            spatula = e.objects["spatula"]
            # Preserve object order, accumulated contact and grasp-gated positions.
            for obj_name in vegetables:
                obj = e.objects[obj_name]
                pos = np.array(e.sim.data.body_xpos[e.obj_body_id[obj.name]])
                old = previous.get(obj_name, pos)
                movement = np.linalg.norm((pos - old)[:2]) * 1e2
                moved = movement > 0.05
                in_pot = B.OU.check_obj_in_receptacle(e, obj_name, "pot")
                if not contact_with_spatula:
                    contact_with_spatula = e.check_contact(spatula, obj)
                if not (moved and in_pot and contact_with_spatula):
                    all_objects_stirred = False
                previous[obj_name] = pos
            if pot_loc and veg1_in_pot and veg2_in_pot and all_objects_stirred:
                success_time += 1
        return success_time

    count = B.sig(
        "stir_success_time", update,
        ("obj:veg1", "obj:veg2", "obj:pot", "obj:spatula", "fx:stove"))
    for obj in vegetables:
        B.stage(obj + "_in_pot", f"put the {B.lang(obj)} in the pot",
                lambda s, obj=obj: s[inside[obj]],
                persistent=False, subject=obj, release=True,
                pick_text=f"pick up the {B.lang(obj)}")
    B.stage("stir_vegetables", "lightly stir the vegetables in the pot",
            lambda s: s[count] >= 5,
            requires=("veg1_in_pot", "veg2_in_pot"),
            subject="spatula", release=False,
            pick_text="pick up the spatula")
    B.success(lambda s: s[count] >= 5,
              text="lightly stir the vegetables in the pot")


@task("StoreLeftoversInBowl")
def _store_leftovers_in_bowl(env, B):
    chicken = B.in_recep("chicken_drumstick", "bowl")
    vegetable = B.in_recep("vegetable", "bowl")
    bowl = B.rack("fridge", "bowl")
    far = B.dist("bowl")
    B.stage("chicken_in_bowl", "put the chicken drumstick in the bowl",
            lambda s: s[chicken], subject="chicken_drumstick", release=True,
            pick_text="pick up the chicken drumstick")
    B.stage("vegetable_in_bowl", f"put the {B.lang('vegetable')} in the bowl",
            lambda s: s[vegetable], subject="vegetable", release=True,
            pick_text=f"pick up the {B.lang('vegetable')}")
    B.stage("bowl_in_fridge", "put the bowl in the fridge",
            lambda s: s[bowl], subject="bowl", release=True,
            pick_text="pick up the bowl")
    B.success(
        lambda s: s[chicken] and s[vegetable] and s[bowl] and s[far] > 0.25,
        text="move the gripper away from the bowl")


@task("WaffleReheat")
def _waffle_reheat(env, B):
    _, door = B.door("microwave")
    waffle = B.in_recep("waffle", "waffle_container")
    bowl = B.inside("waffle_container", "microwave")
    on = B.turned_on("microwave")
    _open_step(B, "open_microwave", "open the microwave", "microwave")
    B.stage("bowl_in_microwave", "put the bowl with waffle inside the microwave",
            lambda s: s[waffle] and s[bowl], requires=("open_microwave",),
            subject="waffle_container", release=True,
            pick_text="pick up the bowl with waffle")
    B.stage("close_microwave", "close the microwave door",
            lambda s: s[door] <= CLOSE_FRAC,
            requires=("bowl_in_microwave",), persistent=False)
    B.stage("start_microwave", "turn on the microwave",
            lambda s: s[on], requires=("close_microwave",))
    B.success(lambda s: s[waffle] and s[bowl] and s[on],
              text="keep the waffle in its bowl in the microwave and turn it on")


@task("WashFruitColander")
def _wash_fruit_colander(env, B):
    number = int(env.num_fruit)
    B.meta["num_fruit"] = number
    fruits = tuple(f"fruit{i}" for i in range(number))
    in_sink = B.inside("colander", "sink")
    inside = {o: B.in_recep(o, "colander") for o in fruits}
    water, under = B.water("sink"), B.under_water("sink", "colander")
    # Basin placement is requested but is absent from task success.
    B.stage("colander_in_sink", "put the colander in the sink",
            lambda s: s[in_sink], persistent=False,
            subject="colander", release=True, pick_text="pick up the colander")
    for obj in fruits:
        B.stage(obj + "_in_colander", f"put the {B.lang(obj)} in the colander",
                lambda s, obj=obj: s[inside[obj]],
                subject=obj, release=True,
                pick_text=f"pick up the {B.lang(obj)}")
    B.stage("turn_on_faucet", "turn on the sink faucet", lambda s: s[water])
    B.stage("rinse_colander", "pour water over the colander",
            lambda s: s[under], requires=("turn_on_faucet",))
    B.success(lambda s: s[under] and all(s[n] for n in inside.values()),
              text="keep the fruit in the colander under running water")


@task("WashLettuce")
def _wash_lettuce(env, B):
    sink = B.fx("sink")
    water = B.water("sink")
    washed_time = 0

    def update(e):
        nonlocal washed_time
        if sink.check_obj_under_water(e, "lettuce"):
            washed_time += 1
        return washed_time

    count = B.sig("lettuce_washed_time", update, ("obj:lettuce", "fx:sink"))
    # The lettuce is placed in a container when it fits (_get_obj_cfgs try_to_place_in): the hand carries that.
    carried, pick = ("lettuce",), "pick up the lettuce"
    if B.has_obj("lettuce_container"):
        carried = ("lettuce_container", "lettuce")
        pick = "pick up the %s with the lettuce" % B.lang("lettuce_container")
    B.meta["lettuce_container"] = B.has_obj("lettuce_container")
    B.stage("turn_on_sink", "turn on the sink",
            lambda s: s[water], persistent=False)
    B.stage("wash_lettuce", "wash the lettuce by running water over it",
            lambda s: s[count] >= 25, requires=("turn_on_sink",),
            subject=carried, release=False, pick_text=pick)
    B.success(lambda s: s[count] >= 25,
              text="wash the lettuce under running water")


@task("WeighIngredients")
def _weigh_ingredients(env, B):
    scale = B.in_recep("obj", "digital_scale")
    upright = B.upright("obj")
    closed, far = B.is_closed("cab"), B.dist("obj")
    B.stage("food_on_scale", f"put the {B.lang('obj')} on the digital scale",
            lambda s: s[scale] and s[upright], subject="obj", release=True,
            pick_text=f"pick up the {B.lang('obj')}")
    B.stage("close_cabinet", "close the cabinet",
            lambda s: s[closed], requires=("food_on_scale",))
    B.success(
        lambda s: s[far] > 0.25 and s[scale] and s[closed] and s[upright],
        text="move the gripper away from the food")
