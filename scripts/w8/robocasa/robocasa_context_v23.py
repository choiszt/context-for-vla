"""Causal progress/memory context for RoboCasa365 (Context-for-VLA).

One code path for training and evaluation: EpisodeContext(env) is built right after an episode's scene exists and
observe(env) is called on every simulator frame, in order:
  * evaluation: after env.reset() and after every env.step() of the closed loop;
  * training data: on every replayed demo frame (states.npz -> set_state -> forward -> env.update_state()), which
    is the same sim state (and the same fixture update hooks) the live env has after that step.
The text shown to the policy is rendered at the frame an action chunk starts (updated once per chunk).
Nothing reads the future, the demo's subtask annotation, action labels or step numbers.

Fields (format "<instruction>\\nprogress: ...\\nmemory: ..."):
  progress  completed subtasks only, in order: "picked X", "put X in Y" (pick merged with its place), fixture
            state changes ("opened microwave", "turned on front left burner", ...), and history counters
            (water spout positions used, seconds an object spent under running water, seconds a held tool touched
            another object not carried in/on it; 0.5 s steps capped at "3+ s").  Never the next step.  "none" when nothing is done yet.
  memory    facts observed earlier that are not observable now: the last seen location of task objects that are
            now out of every camera view or inside a closed container ("bowl in microwave (closed)").
  N         same template, every field value an information-free filler ("none none ..."); the token length is
            constant per task (the task's maximum I+PM length in the training release, within 1 token), like
            the LIBERO L5N control, so the length itself carries no progress information.
Event rules (v2):
  grasp     at most one object is held at a time.  An object is grasped when it is squeezed: a contact with the
            left finger group and one with the right finger group (robosuite gripper important_geoms
            left_finger/right_finger, pads included) whose normals oppose (dot < -0.3).  Two touching receptacles
            pinched together (one finger on each, e.g. nested bowl rims) count as grasping the lower one.  Several
            candidates: both-pad contact first (robosuite _check_grasp), then a single-object squeeze, then the
            one nearest the grip site.  A held object stays held while it or an object touching it is grasped.  Plain contact
            with closed fingers (object_utils.check_obj_grasped) is not enough: it fires on bowls, plates and
            neighbours brushed by one finger.
  pick      the first grasped frame of an object that has no pending pick ("picked X"); a regrasp within
            ADJUST_WINDOW frames of placing it is an adjustment and becomes a pick only once the object has moved
            PLACE_MIN_MOVE m.
  place     the held object has not been grasped for RELEASE_OFF frames and rests at a stable location; it is a
            place ("put X in Y", replacing "picked X") if it moved >= PLACE_MIN_SHIFT m and either that location
            differs from where it was picked or it moved >= PLACE_MIN_MOVE m; otherwise (a regrasp, or set back
            down unmoved) the pick stands.
  move      an object not held moves from one receptacle object to another while the source was held within
            MOVE_WINDOW frames (poured/tilted: "X moved in Y").
  doors     "opened" only after the door was seen (nearly) shut (<= 0.10); "closed" once per open/close cycle (a
            bounce does not count twice).  Hinged doors: the fixture's is_open(th=0.75) / is_closed(th=0.05) (looser
            than the atomic 0.90 / 0.005, as the annotations are); drawers: all joints >= 0.95 / <= 0.05 (atomic
            OpenDrawer/CloseDrawer).
            Burners = Stove.is_burner_on; water/spout = Sink.get_handle_state;
            turned_on flags = fixture state; toaster lever = lever joint; toaster oven racks (every level) and timer
            knob = joint states.
            Dishwasher racks produce no events (never a subtask in the target annotations).
Thresholds are calibrated against the dataset's subtask annotations (an agreement audit over the training demos).

Length guard (evaluation only, GUARD_VERSION): EpisodeContext.prompt_guarded / fit_prompt render a condition and,
while the prompt has more tokens than the server's max_token_len, drop whole list items: first the memory facts about
the objects that left the view longest ago, then the oldest progress items (the list is chronological; history
counters come last).  An emptied field renders as "none".  No ellipsis or other new text is introduced, the order of
the kept items is unchanged, and the result is a deterministic function of the fields.  Every training prompt of
the training release has <= 144 tokens (< the RoboCasa / joint max_token_len 152), so the guard is a
no-op on all training text (verified by re-rendering every release row); N is never guarded (its length is the
release's per-task n_target_tokens) and must fit the budget as is.

v2.1: fixture refs of a live scene are read through
collect_fixtures(), which unwraps robocasa's (fixture, full_depth_region) tuples.  v2 named the toaster / microwave /
stove / sink of six evaluation tasks "init robot base ref" in closed-loop text only (the training replay restores
plain fixtures and always used the ref names).  Text of a replayed demo is byte-identical to v2.

v2.3 (this module): every value the text uses was observed (the observability rule of the project notes).  A new module:
v2.2 and scripts/w1/robocasa_context.py are untouched; the evaluation runtime uses this file in place of robocasa_context.py.
  visibility  an entity (task object, task fixture) is visible at a frame iff its segmentation mask covers >= VIS_MIN_PX
              (20) pixels of at least one of the three policy cameras at 256 x 256 (w8rc_state.entity_pixels: the same
              pixels as the w8rc records, one segmentation pass per observed frame, offline after the recorded state is
              put back, online after every env.step).  The camera-frustum test and the "inside a closed container"
              special case of v2 are gone.  Objects: seen / last_seen / vis_now come from it; last_seen is the object's
              stable location (LOC_STABLE) at the last frame it was visible, last_seen_pos its position then.
              Containers: "(closed)" in memory is the container's stable closed state at the last frame the container
              itself was visible (no suffix if it never was).
  names       same-category objects are named among the objects visible when first seen, and a name never changes.
              The first time any member of a category with several members is visible: if every member is visible
              then, v2's style decided at that frame (two members: "smaller / larger" by horizontal radius when the
              ratio is >= 1.15, else "left / right" by the x of their positions in robot0_agentview_left's frame;
              three or more: "<cat> 1..n" left to right); otherwise the category is numbered in order of first sight
              ("<cat> 1", "<cat> 2", ...; members first visible at the same frame left to right).  A category with one
              member is named by the category word when first seen.  An object a text has to name before it was ever
              visible (a progress event, a memory support; never observed in the release demos, counted in
              EpisodeContext.forced) is named at that frame as if first seen then.
  subtask     SubtaskTracker (C / C+PM): candidates are the objects seen so far; "unmoved" compares an object's
              observed location (its stable location while visible, else last_seen) with its location when first
              seen; distance to the gripper uses the observed position (current while visible, else last_seen_pos);
              "place X <where>" names a target only if the held object is visible and the target (object or fixture)
              was seen; no candidate -> "continue the task".  The env's success flag is not read (no "task
              complete"): it is a simulator oracle, and on tasks whose success check keeps history (StirVegetables,
              WashLettuce) the evaluation env (stepped) and the replay (recorded states put back) disagree on it;
              online the episode ends at success anyway, so the line never reached the policy.
  w8rc        I+St / I+St-xy (C[0,10,11,12], _F[P2]) are rendered by w8rc_text from this context's names and pixels
              (EpisodeContext.w8rc_scene_frame / prompt_guarded).
Event detection (grasp, pick, place, move, fixtures, counters), the field formats and every threshold are v2.2's.
"""
import json
import math
import re

import numpy as np

import w8rc_state as _w8rc_state   # staged next to this module (segmentation pixels, w8rc frame records)
import w8rc_text as _w8rc_text     # staged next to this module (I+St / I+St-xy renderer)

VERSION = "w1-robocasa-context-v2.3"      # v2.2 events and formats; v2.3 = observable visibility, names, subtask targets
FIXTURE_REFS_FIX = "unwrap-register-fixture-ref-tuples-v1"   # see collect_fixtures()
OBSERVABILITY_VERSION = "w1-robocasa-observable-v2"          # segmentation visibility, names, subtask pool;
                                                             # v2: the subtask line no longer reads the success flag
VIS_MIN_PX = _w8rc_state.VIS_MIN_PX                          # pixels of one 256 x 256 policy camera image
GUARD_VERSION = "w1-length-guard-v1"      # eval-time length guard (fit_prompt); never fires on the training release
CONDITIONS = ("I", "I+M", "I+P", "I+PM", "N")
TOKEN_CAP = 256
NONE = "none"
CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
FINGER_JOINTS = ("gripper0_right_finger_joint1", "gripper0_right_finger_joint2")
FINGER_CLOSED = 0.035       # object_utils.check_obj_grasped threshold (diagnostics only)
SQUEEZE_COS = -0.3          # left/right finger contact normals must oppose (dot below this)
GRASP_ON = 1                # frames of grasp before "picked"
RELEASE_OFF = 5             # frames without grasp before a held object counts as released (annotation median)
PLACE_MIN_MOVE = 0.10       # m; a release where it was picked counts as a place only if the object moved this far
PLACE_MIN_SHIFT = 0.05      # m; any place needs at least this displacement (nested receptacles swap "locations")
MOVE_WINDOW = 40            # frames; "moved" needs the source receptacle held this recently (pouring/tilting)
ADJUST_WINDOW = 30          # frames; a regrasp this soon after a place is an adjustment until the object moves
COUNTER_STEP = 10           # frames per 0.5 s step of the history counters (20 Hz)
COUNTER_CAP = 60            # frames; counters stop at "3+ s" (the success checks need 5-25 frames; longer counts
                            # only add text churn and online/offline flicker)
LOC_STABLE = 3              # frames a location must persist
FIXTURE_STABLE = 2          # frames a fixture state must persist
DOOR_LOW = 0.10             # door/drawer fraction below which a later full opening counts as "opened"
DOOR_OPEN, DOOR_CLOSED = 0.75, 0.05   # hinged-door fractions for "opened" / "closed" (calibrated, see _extract)
VIS_STABLE = 3              # frames an object must stay out of (or back in) view before memory changes
MAX_PROGRESS_ITEMS = 14
MAX_MEMORY_FACTS = 8
CONTAINER_CLASSES = ("HingeCabinet", "SingleCabinet", "OpenCabinet", "Drawer", "PanelCabinet", "Microwave",
                     "Dishwasher", "ToasterOven", "Oven", "Toaster", "CoffeeMachine", "Sink", "Fridge",
                     "FridgeFrenchDoor", "FridgeSideBySide", "FridgeBottomFreezer")
RECEPTACLE_CATS = ("bowl", "plate", "pan", "pot", "tray", "basket", "tupperware", "colander", "cutting board",
                   "cup", "mug", "glass", "saucepan", "baking sheet", "board", "container", "jar",
                   "wok", "skillet", "dish", "box", "bin", "rack", "scale")


def clean_for_tokenizer(text):
    return text.strip().replace("_", " ").replace("\n", " ")


class PromptTokenizer:
    """Token count of openpi PaligemmaTokenizer without discrete state (the base recipe): BOS + text + "\\n"."""

    def __init__(self, model_path):
        import sentencepiece
        with open(model_path, "rb") as f:
            self.sp = sentencepiece.SentencePieceProcessor(model_proto=f.read())
        self.newline = len(self.sp.encode("\n"))

    def count(self, text):
        return len(self.sp.encode(clean_for_tokenizer(text), add_bos=True)) + self.newline


def fixture_word(ref, fixture):
    word = str(ref).lower()
    word = re.sub(r"\d+$", "", word).replace("_", " ").strip()
    word = {"cab": "cabinet", "fxtr": getattr(fixture, "nat_lang", "fixture"), "coffee machine": "coffee machine"}.get(word, word)
    return word or "fixture"


def _names_to_geom_ids(sim, names):
    out = []
    for name in names or []:
        try:
            out.append(sim.model.geom_name2id(name))
        except Exception:  # noqa: BLE001
            pass
    return out


def collect_fixtures(env):
    """ref name -> Fixture, the same in a live scene and in a scene restored from ep_meta (v2.1).

    Kitchen.register_fixture_ref() stores fixture_refs[ref] = (fixture, full_depth_region) in a live scene, while
    Kitchen._setup_kitchen_references() restores plain Fixture objects from ep_meta (the training replay).  v2 kept
    the tuple as an inert entity and later took the real fixture from vars(env) in sorted attribute order, so a
    fixture also stored as env.init_robot_base_ref was named "init robot base ref" in evaluation only.  The tuple is
    unwrapped here; plain values (every replay) take the unchanged v2 path.  Fixtures that a task fetches with
    get_fixture() without registering them (e.g. RinseSinkBasin.sink) still come from vars(env), as in v2."""
    from robocasa.models.fixtures import Fixture
    fixtures = {}
    for ref, fx in (getattr(env, "fixture_refs", None) or {}).items():
        if isinstance(fx, tuple):           # live scene: (fixture, full_depth_region)
            fx = fx[0] if fx else None
        if fx is not None and ref not in fixtures:
            fixtures[ref] = fx
    # tasks that fetch fixtures with get_fixture() without registering them (e.g. RinseSinkBasin.sink)
    seen = {id(fx) for fx in fixtures.values()}
    for attr, value in sorted(vars(env).items()):
        if isinstance(value, Fixture) and id(value) not in seen and not attr.startswith("_"):
            fixtures[attr] = value
            seen.add(id(value))
    return fixtures


class SceneSpec:
    """Per-episode description of the task-relevant entities, built from the live env (same online and offline)."""

    def __init__(self, env):
        sim = env.sim
        # v2.2: objects in ep_meta / object_cfgs order.
        # A live scene adds an object sampled into a container (try_to_place_in) to env.objects before its
        # <name>_container, while object_cfgs (= ep_meta, what the training replay rebuilds from) lists the
        # container first; a replay already has env.objects in object_cfgs order, so training text is unchanged.
        order = {cfg.get("name"): i for i, cfg in enumerate(getattr(env, "object_cfgs", None) or [])}
        self.objects = sorted((n for n in env.objects if "distr" not in n), key=lambda n: order.get(n, len(order)))
        self.fixtures = collect_fixtures(env)
        # entity ids: 0 = gripper, 1..n objects, n+1.. fixtures
        self.entities = ["gripper"] + ["obj:" + o for o in self.objects] + ["fx:" + r for r in self.fixtures]
        self.geom_entity = np.full(sim.model.ngeom, -1, dtype=np.int32)
        gripper = env.robots[0].gripper["right"]
        for g in _names_to_geom_ids(sim, gripper.contact_geoms):
            self.geom_entity[g] = 0
        # robosuite ManipulationEnv._check_grasp: one geom of each finger pad group touches the object; the finger
        # groups (finger body + pad) are used for the squeeze test
        pads = getattr(gripper, "important_geoms", {}) or {}
        self.pad_left = np.zeros(sim.model.ngeom, dtype=bool)
        self.pad_right = np.zeros(sim.model.ngeom, dtype=bool)
        self.finger_left = np.zeros(sim.model.ngeom, dtype=bool)
        self.finger_right = np.zeros(sim.model.ngeom, dtype=bool)
        for key, mask in (("left_fingerpad", self.pad_left), ("right_fingerpad", self.pad_right),
                          ("left_finger", self.finger_left), ("right_finger", self.finger_right)):
            names = pads.get(key, [])
            ids = _names_to_geom_ids(sim, names) or _names_to_geom_ids(
                sim, [getattr(gripper, "naming_prefix", "") + n for n in names])
            mask[ids] = True
        for i, o in enumerate(self.objects):
            for g in _names_to_geom_ids(sim, env.objects[o].contact_geoms):
                self.geom_entity[g] = 1 + i
        base = 1 + len(self.objects)
        for j, ref in enumerate(self.fixtures):
            fx = self.fixtures[ref]
            try:
                names = fx.contact_geoms
            except Exception:  # noqa: BLE001
                names = []
            for g in _names_to_geom_ids(sim, names):
                if self.geom_entity[g] < 0:
                    self.geom_entity[g] = base + j
        self.finger_qpos = [sim.model.get_joint_qpos_addr(j) for j in FINGER_JOINTS]
        self.eef_site = env.robots[0].eef_site_id["right"]
        self.body_id = {o: env.obj_body_id[o] for o in self.objects}
        self.radius = {o: float(getattr(env.objects[o], "horizontal_radius", 0.05) or 0.05) for o in self.objects}
        self.cams = []
        for c in CAMERAS:
            try:
                self.cams.append(sim.model.camera_name2id(c))
            except Exception:  # noqa: BLE001
                pass
        self._categories(env)
        self.lang = {}          # v2.3: object -> name, filled by EpisodeContext when an object is first seen (live dict)
        self.fx_lang = {ref: fixture_word(ref, fx) for ref, fx in self.fixtures.items()}
        self.receptacles = [o for o in self.objects if any(c in self.cat[o] for c in RECEPTACLE_CATS)]
        self.containers = {}    # refs with doors and an interior
        self.features = {}      # ref -> list of feature kinds available
        for ref, fx in self.fixtures.items():
            kinds = []
            try:
                if fx.door_joint_names:
                    kinds.append("door")
            except Exception:  # noqa: BLE001
                pass
            if hasattr(fx, "is_burner_on") and hasattr(fx, "get_knobs_state"):
                kinds.append("burners")
            if hasattr(fx, "get_handle_state"):
                kinds.append("water")
            if type(fx).__name__ == "Toaster":
                kinds.append("toaster_lever")
            elif hasattr(fx, "_turned_on"):
                kinds.append("turned_on")
            if type(fx).__name__ == "ToasterOven":
                kinds.append("toaster_oven")
            self.features[ref] = kinds
            if "door" in kinds:
                try:
                    if fx.get_int_sites(relative=False):
                        self.containers[ref] = fx
                except Exception:  # noqa: BLE001
                    pass
        # toaster-oven rack/tray joints read directly from sim state (as ToasterOven.update_state does), and their
        # names ("top rack" / "bottom rack" when the oven has two levels, else "rack")
        self.rack_joints, self.rack_word, self.timer_joint = {}, {}, {}
        for ref, fx in self.fixtures.items():
            if type(fx).__name__ != "ToasterOven":
                continue
            joints = {}
            for jn in sim.model.joint_names:
                if fx.name in jn and ("rack" in jn or "tray" in jn):
                    for k in ("rack0", "rack1", "tray0", "tray1"):
                        if jn.replace("_joint", "").endswith(k):
                            joints[k] = jn
            self.rack_joints[ref] = joints
            for k in joints:
                kind, level = k[:-1], k[-1]
                two = (kind + "0") in joints and (kind + "1") in joints
                self.rack_word[(ref, "rack:" + k)] = ("%s %s" % ("top" if level == "1" else "bottom", kind)) if two else kind
            jt = (getattr(fx, "_joint_names", None) or {}).get("time")
            if jt and jt in sim.model.joint_names:
                self.timer_joint[ref] = jt
        # interior regions are static (fixture placement), so object_utils.obj_inside_of is evaluated with cached
        # regions: same math (8 bbox corners, tolerance 0.05 m) without recomputing the regions every frame.
        self.int_regions = {}
        for ref, fx in self.fixtures.items():
            if type(fx).__name__ not in CONTAINER_CLASSES and not type(fx).__name__.startswith("Fridge"):
                continue  # counters/stoves: their "regions" are placement areas on the surface, not interiors
            try:
                regions = [tuple(np.asarray(p, dtype=np.float64) for p in pts)
                           for pts in fx.get_int_sites(relative=False).values()]
            except Exception:  # noqa: BLE001
                regions = []
            if regions:
                self.int_regions[ref] = regions
        self.bbox_obj = {o: env.objects[o] for o in self.objects}

    def _categories(self, env):
        """Category word of every object (v2.2's map) and the same-category groups (members in self.objects order);
        the names themselves are given by EpisodeContext when the objects are first seen (v2.3)."""
        self.cat = {}
        for o in self.objects:
            cat = o
            for cfg in getattr(env, "object_cfgs", []) or []:
                if cfg.get("name") == o:
                    cat = str(cfg.get("info", {}).get("cat", o))
            cat = cat.replace("_", " ")
            cat = {"kettle non electric": "kettle", "kettle electric": "electric kettle", "bread flat": "bread",
                   "oil and vinegar bottle": "oil bottle", "salt and pepper shaker": "shaker",
                   "jug wide opening": "jug"}.get(cat, cat)
            self.cat[o] = cat
        self.groups = {}
        for o in self.objects:
            self.groups.setdefault(self.cat[o], []).append(o)
        self.size_radius = {o: float(getattr(env.objects[o], "horizontal_radius", 0) or 0) for o in self.objects}

    def base_x(self, sim, o):
        """x of the object's position in robot0_agentview_left's camera frame (image right), plain floats (v2.2's
        left-to-right key, evaluated at the frame of naming)."""
        p = [float(v) for v in sim.data.body_xpos[self.body_id[o]]]
        if not self.cams:
            return p[0]
        cam = self.cams[0]
        R = [float(v) for v in np.asarray(sim.data.cam_xmat[cam]).reshape(-1)]
        c = [float(v) for v in sim.data.cam_xpos[cam]]
        d0, d1, d2 = p[0] - c[0], p[1] - c[1], p[2] - c[2]
        return R[0] * d0 + R[3] * d1 + R[6] * d2


def _contact_pairs(sim, spec):
    """Entity contact pairs (robosuite check_contact semantics), objects touched by each finger pad, objects
    squeezed between the fingers (a left-finger and a right-finger contact with opposing normals), and pairs of
    touching objects squeezed together (left finger on one, right finger on the other: nested bowl rims)."""
    ncon = sim.data.ncon
    if ncon == 0:
        return set(), set(), set(), set(), set()
    con = sim.data.contact[:ncon]
    g1, g2 = np.asarray(con.geom1), np.asarray(con.geom2)
    e1, e2 = spec.geom_entity[g1], spec.geom_entity[g2]
    ok = (e1 >= 0) & (e2 >= 0) & (e1 != e2)
    pairs = {(int(min(a, b)), int(max(a, b))) for a, b in zip(e1[ok], e2[ok])}
    left = set(e2[spec.pad_left[g1]].tolist()) | set(e1[spec.pad_left[g2]].tolist())
    right = set(e2[spec.pad_right[g1]].tolist()) | set(e1[spec.pad_right[g2]].tolist())
    squeezed, compound = set(), set()
    fl = spec.finger_left[g1] | spec.finger_left[g2]
    fr = spec.finger_right[g1] | spec.finger_right[g2]
    if fl.any() and fr.any():
        normal = np.asarray(con.frame)[:, :3]          # contact normal points from geom1 to geom2
        n_obj = len(spec.objects)

        def side(mask_geom):
            out = {}
            for k in np.nonzero(mask_geom[g1] | mask_geom[g2])[0]:
                if mask_geom[g1[k]]:
                    obj, n = int(e2[k]), normal[k]
                else:
                    obj, n = int(e1[k]), -normal[k]
                if 1 <= obj <= n_obj:
                    out.setdefault(obj, []).append(n)   # normal from the finger into the object
            return out

        lefts, rights = side(spec.finger_left), side(spec.finger_right)
        for obj in set(lefts) & set(rights):
            if any(float(np.dot(a, b)) < SQUEEZE_COS for a in lefts[obj] for b in rights[obj]):
                squeezed.add(obj)
        for a_ in lefts:
            for b_ in rights:
                if a_ != b_ and (min(a_, b_), max(a_, b_)) in pairs and \
                        any(float(np.dot(x, y)) < SQUEEZE_COS for x in lefts[a_] for y in rights[b_]):
                    compound.add((a_, b_))
    return pairs, left, right, squeezed, compound


def _inside(corners, region, th=0.05):
    """object_utils.obj_inside_of for one interior region (all 8 bbox corners within the box +- th)."""
    p0, px, py, pz = region
    u, v, w = px - p0, py - p0, pz - p0
    for c in corners:
        if not (np.dot(u, p0) - th <= np.dot(u, c) <= np.dot(u, px) + th
                and np.dot(v, p0) - th <= np.dot(v, c) <= np.dot(v, py) + th
                and np.dot(w, p0) - th <= np.dot(w, c) <= np.dot(w, pz) + th):
            return False
    return True


def extract(env, spec):
    """Primitive predicates of the current simulator state (no history)."""
    sim = env.sim
    # Derived quantities (xpos, contacts) of the current qpos/qvel, identical online (after env.step, where they
    # still describe the last physics substep) and offline (after set_state).  mj_forward changes no state, and
    # restoring the solver warm start keeps the next env.step bit-identical to a run without this call.
    warmstart = np.array(sim.data.qacc_warmstart, copy=True)
    sim.forward()
    try:
        return _extract(env, spec)
    finally:
        sim.data.qacc_warmstart[:] = warmstart


def _extract(env, spec):
    import robosuite.utils.transform_utils as T    # v2.3: imported here so that the text-only users need no robosuite
    sim = env.sim
    pairs, pad_l, pad_r, squeezed, compound = _contact_pairs(sim, spec)
    # two touching receptacles pinched together (one finger on each, nested bowl rims): the lower one carries the
    # other (a food item pinched against its plate is not a pair: only the item's own squeeze counts)
    carried = set()
    recs = {1 + spec.objects.index(r) for r in spec.receptacles}
    for a_, b_ in compound:
        if a_ not in squeezed and b_ not in squeezed and a_ in recs and b_ in recs:
            za = sim.data.body_xpos[spec.body_id[spec.objects[a_ - 1]]][2]
            zb = sim.data.body_xpos[spec.body_id[spec.objects[b_ - 1]]][2]
            carried.add(a_ if za <= zb else b_)
    closed = all(sim.data.qpos[a] < FINGER_CLOSED for a in spec.finger_qpos)
    eef = np.asarray(sim.data.site_xpos[spec.eef_site])
    n = len(spec.objects)
    fx_ids = {ref: 1 + n + j for j, ref in enumerate(spec.fixtures)}
    row = {"objects": {}, "fixtures": {}, "eef": np.array(eef, copy=True)}
    door_closed = {}
    for ref, kinds in spec.features.items():
        fx = spec.fixtures[ref]
        state = {}
        if "door" in kinds:
            try:
                if type(fx).__name__ == "Drawer":   # atomic OpenDrawer/CloseDrawer: all joints >= 0.95 / <= 0.05
                    ds = list(fx.get_door_state(env).values())
                    state["open"] = bool(ds) and all(v >= 0.95 for v in ds)
                    state["closed"] = bool(ds) and all(v <= 0.05 for v in ds)
                    state["low"] = bool(ds) and all(v <= DOOR_LOW for v in ds)   # arms "opened" (no event)
                else:   # hinged doors: the fixture's own is_open / is_closed (fridges check the fridge compartment,
                        # microwaves their door) at looser thresholds than the atomic 0.90 / 0.005: the annotations
                        # count a cabinet door left at 0.89, or a double door at 0.77 + 0.87, as opened
                    state["open"] = bool(fx.is_open(env, th=DOOR_OPEN))
                    state["closed"] = bool(fx.is_closed(env, th=DOOR_CLOSED))
                    state["low"] = bool(fx.is_closed(env, th=DOOR_LOW))
            except Exception:  # noqa: BLE001
                pass
            door_closed[ref] = state.get("closed", False)
        if "burners" in kinds:
            try:
                for loc in fx.get_knobs_state(env):
                    state["burner:" + loc] = bool(fx.is_burner_on(env, loc))
            except Exception:  # noqa: BLE001
                pass
        if "water" in kinds:
            try:
                hs = fx.get_handle_state(env)
                state["water"] = bool(hs.get("water_on", False))
                state["spout"] = str(hs.get("spout_ori", ""))
            except Exception:  # noqa: BLE001
                pass
        if "toaster_lever" in kinds:
            # the lever joint is sim state (the timer that releases it is not): read the joint, not _turned_on
            try:
                for sp in fx._slot_pairs:
                    jn = fx._joint_names.get("lever_%s" % sp)
                    if jn and jn in sim.model.joint_names:
                        q = float(fx.get_joint_state(env, [jn])[jn])
                        state["lever:%s" % sp] = "down" if q >= 0.9 else ("up" if q <= 0.7 else "mid")
            except Exception:  # noqa: BLE001
                pass
        if "turned_on" in kinds:
            value = getattr(fx, "_turned_on", None)
            if isinstance(value, dict):
                for k, v in value.items():
                    state["on:%s" % k] = bool(v)
            elif value is not None:
                state["on"] = bool(value)
        if "toaster_oven" in kinds:
            # every rack/tray level (get_state() reports only one level); atomic SlideToasterOvenRack: >= 0.95 out,
            # <= 0.05 in; atomic TurnOnToasterOven: timer knob >= 0.1.  Joint states, not python-side caches.
            try:
                for k, jn in spec.rack_joints.get(ref, {}).items():
                    v = float(fx.get_joint_state(env, [jn])[jn])
                    state["rack:" + k] = "out" if v >= 0.95 else ("in" if v <= 0.05 else "mid")
                jt = spec.timer_joint.get(ref)
                if jt:
                    state["timer"] = bool(float(fx.get_joint_state(env, [jt])[jt]) >= 0.1)
            except Exception:  # noqa: BLE001
                pass
        row["fixtures"][ref] = state
    for i, o in enumerate(spec.objects):
        eid = 1 + i
        p = np.asarray(sim.data.body_xpos[spec.body_id[o]])
        grasp_any = closed and (0, eid) in pairs            # object_utils.check_obj_grasped (diagnostics)
        grasp_pads = eid in pad_l and eid in pad_r         # robosuite _check_grasp (both finger pads)
        grasped = grasp_pads or eid in squeezed or eid in carried   # candidate; EpisodeContext keeps at most one
        loc = None
        if grasped:
            loc = "gripper"
        else:
            touched = []
            for r in spec.receptacles:
                if r == o:
                    continue
                rid = 1 + spec.objects.index(r)
                if (min(eid, rid), max(eid, rid)) in pairs:
                    rp = np.asarray(sim.data.body_xpos[spec.body_id[r]])
                    # object_utils.check_obj_in_receptacle plus "above": nested bowls touch both ways
                    nested = o in spec.receptacles
                    dxy = float(np.linalg.norm(p[:2] - rp[:2]))
                    touched.append((dxy, r))
                    if dxy < 0.7 * spec.radius[r] and (not nested or p[2] > rp[2]):
                        loc = "obj:" + r
                        break
            if loc is None and spec.int_regions:
                quat = T.convert_quat(np.asarray(sim.data.body_xquat[spec.body_id[o]]), to="xyzw")
                corners = spec.bbox_obj[o].get_bbox_points(trans=p, rot=quat)
                for ref, regions in spec.int_regions.items():
                    if any(_inside(corners, reg) for reg in regions):
                        loc = "fx:" + ref
                        break
            if loc is None and touched and not any((min(eid, fid), max(eid, fid)) in pairs for fid in fx_ids.values()):
                loc = "obj:" + min(touched)[1]      # resting on receptacle objects only (off-centre on a tray)
            if loc is None:
                for ref, fid in fx_ids.items():
                    if (min(eid, fid), max(eid, fid)) in pairs:
                        loc = "fx:" + ref
                        break
        support = any((a == eid and b != 0) or (b == eid and a != 0) for a, b in pairs)
        row["objects"][o] = {"grasped": grasped, "grasp_any": grasp_any, "grasp_pads": grasp_pads, "loc": loc,
                             "squeeze": eid in squeezed, "pinched_pair": eid in carried,
                             "pad_l": eid in pad_l, "pad_r": eid in pad_r,
                             "touch_gripper": (0, eid) in pairs, "closed": closed, "support": support,
                             "pos": np.array(p, copy=True), "far": float(np.linalg.norm(eef - p)),
                             "visible": False,     # v2.3: set by EpisodeContext.observe from the segmentation pixels
                             "held_contacts": [spec.objects[j - 1] for (a, j) in pairs if a == eid and 1 <= j <= n]
                             + [spec.objects[a - 1] for (a, j) in pairs if j == eid and 1 <= a <= n]}
    for ref, fx in spec.fixtures.items():
        if "water" in spec.features.get(ref, ()) and row["fixtures"][ref].get("water"):
            for o in spec.objects:
                try:
                    row["objects"][o]["under_water"] = bool(fx.check_obj_under_water(env, o))
                except Exception:  # noqa: BLE001
                    row["objects"][o]["under_water"] = False
    return row


def _seconds(frames):
    if frames >= COUNTER_CAP:
        return "%d+ s" % (COUNTER_CAP // (2 * COUNTER_STEP))
    return "%.1f s" % ((frames // COUNTER_STEP) * 0.5)


class _Debounce:
    def __init__(self, frames):
        self.frames, self.value, self.candidate, self.count = frames, None, None, 0

    def update(self, value):
        """Returns (changed, stable value)."""
        if self.value is None:
            self.value = value
            return False, value
        if value == self.value:
            self.candidate, self.count = None, 0
            return False, self.value
        if value == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = value, 1
        if self.count >= self.frames:
            self.value, self.candidate, self.count = value, None, 0
            return True, value
        return False, self.value


class EpisodeContext:
    """Causal tracker; see module docstring."""

    def __init__(self, env, instruction):
        self.spec = SceneSpec(env)
        self.instruction = str(instruction).strip()
        self.t = -1
        self.events = []             # (frame, kind, subject, detail)
        self.items = []              # progress items: dict(key, text)
        self.obj = {o: {"held": False, "grasp_run": 0, "free_run": 0, "loc": _Debounce(LOC_STABLE), "pending": None,
                        "last_seen": None, "seen": False, "water_steps": 0, "touch": {}, "rest": None,
                        "last_held_t": -10 ** 9, "placed_t": -10 ** 9, "placed_pos": None, "adjust": None,
                        "vis": _Debounce(VIS_STABLE), "vis_now": False, "last_vis_t": -1,
                        "last_seen_pos": None, "first_vis_t": None, "visible": False}
                    for o in self.spec.objects}
        self.fx = {}
        self.door_ext = {}           # ref -> last extreme door state ("open"/"closed"); (ref, rack feat) -> "out"/"in"
        self.door_armed = {}         # ref -> door seen (nearly) shut since the last "opened"
        self.spouts = set()
        self._fields = (NONE, NONE)
        self._progress_items, self._memory_items, self._memory_vis_t = [], [], []   # the fields as item lists
        # v2.3 observability state
        self.named_at = {}           # object -> frame its name was given
        self.forced = {}             # object -> frame it had to be named before it was ever visible (diagnostic)
        self.group_style = {}        # category -> "single" / "size" / "left-right" / "numbered" / "first-seen"
        self.fx_seen = {}            # fixture ref -> first frame it was visible
        self.fx_last_closed = {}     # container ref -> its stable "closed" value at the last frame it was visible
        self.px = None               # this frame's segmentation pixels (entities x 3 cameras), w8rc_state order
        self.entity_visible = {}     # "obj:<o>" / "fx:<ref>" -> visible at this frame
        self._emap = None
        self._env = None

    # ---------------------------------------------------------------- observation
    def observe(self, env):
        self.t += 1
        self._env = env
        row = extract(env, self.spec)
        self._observe_pixels(env, row)      # v2.3: segmentation visibility of every task object and fixture
        self._assign_names(env, row)        # v2.3: names of the objects visible for the first time
        self._update_fixtures(row)
        self._update_fixture_observations(row)
        self._update_objects(row)
        self._fields = (self._render_progress(), self._render_memory(row))
        return row

    # ---------------------------------------------------------------- v2.3: what the cameras show
    def entity_map(self, env):
        m = env.sim.model
        key = (int(m.nbody), int(m.ngeom), int(m.ncam))
        if self._emap is None or self._emap.key != key:
            self._emap = _w8rc_state.EntityMap(env, self.spec)
        return self._emap

    def _observe_pixels(self, env, row):
        emap = self.entity_map(env)
        px = _w8rc_state.entity_pixels(env, emap)
        self.px = px
        vis = {e: int(max(px[i])) >= VIS_MIN_PX for i, e in enumerate(emap.entities)}
        self.entity_visible = vis
        for o in self.spec.objects:
            row["objects"][o]["visible"] = bool(vis.get("obj:" + o, False))
        row["fixtures_visible"] = {ref: bool(vis.get("fx:" + ref, False)) for ref in self.spec.fixtures}
        for ref, v in row["fixtures_visible"].items():
            if v and ref not in self.fx_seen:
                self.fx_seen[ref] = self.t

    def _update_fixture_observations(self, row):
        """The stable closed state of every container at the frames it is visible (memory's "(closed)")."""
        for ref in self.spec.containers:
            if row["fixtures_visible"].get(ref):
                deb = self.fx.get((ref, "closed"))
                self.fx_last_closed[ref] = bool(deb.value) if deb is not None and deb.value is not None else None

    def target_seen(self, loc):
        """A location ("obj:<o>" / "fx:<ref>") whose object or fixture has been visible at some frame so far."""
        if not loc:
            return False
        if loc.startswith("obj:"):
            st = self.obj.get(loc[4:])
            return bool(st and st["seen"])
        if loc.startswith("fx:"):
            return loc[3:] in self.fx_seen
        return False

    # ---------------------------------------------------------------- v2.3: names
    def _assign_names(self, env, row):
        new = [o for o in self.spec.objects if o not in self.spec.lang and row["objects"][o]["visible"]]
        if not new:
            return
        for cat, members in self.spec.groups.items():
            first = [o for o in members if o in new]
            if first:
                self._name_group(cat, first, env.sim, forced=False)

    def _name_group(self, cat, new, sim, forced):
        spec, lang = self.spec, self.spec.lang
        members = spec.groups[cat]
        style = self.group_style.get(cat)
        if style is None:
            if len(members) == 1:
                style = "single"
            elif not forced and set(new) == set(members):
                radii = [spec.size_radius[o] for o in members]
                if len(members) == 2 and min(radii) > 0 and max(radii) / min(radii) >= 1.15:
                    style = "size"
                elif len(members) == 2:
                    style = "left-right"
                else:
                    style = "numbered"
            else:
                style = "first-seen"
            self.group_style[cat] = style
        if style == "single":
            names = {new[0]: cat}
        elif style == "size":
            small = min(new, key=lambda o: (spec.size_radius[o], members.index(o)))
            names = {o: ("smaller " if o == small else "larger ") + cat for o in new}
        else:
            if len(new) > 1:
                keys = {o: spec.base_x(sim, o) for o in new}
                order = sorted(new, key=lambda o: (keys[o], members.index(o)))
            else:
                order = list(new)
            if style == "left-right":
                names = {order[0]: "left " + cat, order[1]: "right " + cat}
            else:   # numbered (all members at once, left to right) or first-seen (next numbers, left to right)
                k = sum(1 for o in members if o in lang)
                names = {o: "%s %d" % (cat, k + j + 1) for j, o in enumerate(order)}
        for o, name in names.items():
            lang[o] = name
            self.named_at[o] = self.t
            if forced:
                self.forced[o] = self.t

    def _name(self, o):
        """The object's name; an object never visible so far is named now as if first seen (EpisodeContext.forced)."""
        name = self.spec.lang.get(o)
        if name is None:
            self._name_group(self.spec.cat[o], [o], self._env.sim if self._env is not None else None, forced=True)
            name = self.spec.lang[o]
        return name

    def _event(self, kind, subject, detail, text, key=None, replace_key=None):
        self.events.append({"t": self.t, "kind": kind, "subject": subject, "detail": detail, "text": text})
        if replace_key is not None:
            for item in reversed(self.items):
                if item["key"] == replace_key:
                    item["key"], item["text"] = key, text
                    return
        self.items.append({"key": key, "text": text})

    def _update_fixtures(self, row):
        for ref, state in row["fixtures"].items():
            word = self.spec.fx_lang[ref]
            for feat, value in state.items():
                deb = self.fx.setdefault((ref, feat), _Debounce(FIXTURE_STABLE))
                before = deb.value
                changed, value = deb.update(value)
                if before is None and feat in ("open", "closed") and value:
                    self.door_ext[ref] = feat           # initial state of the door
                if before is None and feat == "low" and value:
                    self.door_armed[ref] = True
                if before is None and feat.startswith("rack") and value in ("out", "in"):
                    self.door_ext[(ref, feat)] = value
                if not changed:
                    continue
                if feat == "low":
                    if value:
                        self.door_armed[ref] = True     # (nearly) shut again: a full opening is an "opened"
                    continue
                if feat == "open" and value:
                    if self.door_armed.get(ref):
                        self._event("execute", ref, "open", "opened %s" % word, key=("fx", ref, feat, self.t))
                    self.door_armed[ref] = False
                    self.door_ext[ref] = "open"
                elif feat == "closed" and value:
                    if self.door_ext.get(ref) != "closed":
                        self._event("execute", ref, "close", "closed %s" % word, key=("fx", ref, feat, self.t))
                    self.door_ext[ref] = "closed"
                elif feat.startswith("burner:"):
                    loc = feat.split(":", 1)[1].replace("_", " ")
                    self._event("execute", ref, feat + ("=on" if value else "=off"),
                                "turned %s %s burner" % ("on" if value else "off", loc), key=("fx", ref, feat, self.t))
                elif feat == "water":
                    self._event("execute", ref, "water=%s" % value, "turned %s water" % ("on" if value else "off"),
                                key=("fx", ref, feat, self.t))
                elif feat.startswith("on"):
                    what = word if feat == "on" else "%s %s" % (word, feat.split(":", 1)[1].replace("_", " "))
                    self._event("execute", ref, feat + "=%s" % value,
                                ("turned on %s" % what) if value else ("%s turned off" % what), key=("fx", ref, feat, self.t))
                elif feat.startswith("lever:"):
                    if value == "down":
                        self._event("execute", ref, feat + "=down", "pushed down %s lever" % word,
                                    key=("fx", ref, feat, self.t))
                    elif value == "up" and self.fx.get((ref, feat + ":was_down")):
                        self._event("execute", ref, feat + "=popped", "%s lever popped up" % word,
                                    key=("fx", ref, feat, self.t))
                    if value == "down":
                        self.fx[(ref, feat + ":was_down")] = True
                elif feat.startswith("rack") and value in ("out", "in"):
                    if self.door_ext.get((ref, feat)) != value:     # once per out/in cycle (door bumps)
                        self._event("execute", ref, "%s=%s" % (feat, value), "slid %s %s %s" % (
                            word, self.spec.rack_word.get((ref, feat), "rack"), value), key=("fx", ref, feat, self.t))
                    self.door_ext[(ref, feat)] = value
                elif feat == "timer" and value:
                    self._event("execute", ref, "timer", "set %s timer" % word, key=("fx", ref, feat, self.t))
            if state.get("water") and state.get("spout"):
                if state["spout"] not in self.spouts:
                    self.spouts.add(state["spout"])
                    if self.spouts >= {"left", "center", "right"}:
                        self._event("execute", ref, "spout=all", "ran water at every spout position",
                                    key=("spout", ref))

    def _update_objects(self, row):
        objs = row["objects"]
        # at most one object is grasped: the held one while it stays grasped (no other pick until it is released),
        # otherwise the best candidate (both pads first, then nearest the grip site)
        held = [o for o in self.spec.objects if self.obj[o]["held"]]
        cand = [o for o in self.spec.objects if objs[o]["grasped"]]
        if held:
            # the held object stays grasped while it is a candidate, or while a candidate touches it (a nested
            # stack carried by pinching the other bowl): no hand-over between touching objects
            h = held[0]
            touching = set(objs[h]["held_contacts"])
            chosen = h if (h in cand or any(c in touching for c in cand)) else None
        elif cand:
            chosen = min(cand, key=lambda o: (not objs[o]["grasp_pads"], not objs[o]["squeeze"], objs[o]["far"]))
        else:
            chosen = None
        for o in self.spec.objects:
            r, st = objs[o], self.obj[o]
            if o == chosen:
                st["grasp_run"] += 1
                st["free_run"] = 0
                st["last_held_t"] = self.t
            else:
                st["free_run"] += 1
                st["grasp_run"] = 0
            if not st["held"] and st["grasp_run"] >= GRASP_ON:
                st["held"] = True
                if st["pending"] is not None:           # regrasp of an object not placed yet: no new event
                    st["pending"]["settled"] = False
                elif self.t - st["placed_t"] <= ADJUST_WINDOW:
                    st["adjust"] = {"origin": st["loc"].value, "pos": st["placed_pos"]}
                else:
                    self._pick(o, st["loc"].value, r["pos"])
            elif st["held"] and st["free_run"] >= RELEASE_OFF:
                st["held"] = False
                st["adjust"] = None                     # adjustment over: the place stands
            if st["held"] and st["adjust"] is not None and \
                    float(np.linalg.norm(np.asarray(r["pos"]) - st["adjust"]["pos"])) >= PLACE_MIN_MOVE:
                self._pick(o, st["adjust"]["origin"], st["adjust"]["pos"])   # it is being carried away after all
                st["adjust"] = None
            _, loc = st["loc"].update(r["loc"])
            pend = st["pending"]
            if (not st["held"]) and pend is not None and not pend["settled"] and loc not in (None, "gripper") \
                    and r["loc"] == loc:
                shift = float(np.linalg.norm(np.asarray(r["pos"]) - pend["pos"]))
                if shift >= PLACE_MIN_SHIFT and (loc != pend["origin"] or shift >= PLACE_MIN_MOVE):
                    st["pending"] = None
                    self._event("place", o, loc, "put %s %s" % (self._name(o), self._where(o, loc)),
                                key=("obj", o, self.t), replace_key=("obj", o, pend["since"]))
                    st["rest"] = loc
                    st["placed_t"], st["placed_pos"] = self.t, np.array(r["pos"], copy=True)
                else:                                   # set back down unmoved: the pick stands, no place
                    pend["settled"] = True
            elif (not st["held"]) and pend is None and st["loc"].value is not None:
                prev = st["rest"]
                if prev is not None and loc not in (None, "gripper") and loc != prev and loc.startswith("obj:") \
                        and prev.startswith("obj:") \
                        and self.t - self.obj[prev[4:]]["last_held_t"] <= MOVE_WINDOW:
                    self._event("move", o, loc, "%s moved %s" % (self._name(o), self._where(o, loc)),
                                key=("move", o, self.t))
                if loc not in (None, "gripper"):
                    st["rest"] = loc
            if r.get("under_water"):
                st["water_steps"] += 1
            if st["held"]:
                for q in r["held_contacts"]:   # a held tool touching another object (not one carried in/on it)
                    if q != o and not self.obj[q]["held"] and objs[q]["loc"] != "obj:" + o:
                        st["touch"][q] = st["touch"].get(q, 0) + 1
            # v2.3: visibility = segmentation pixels (observe); vis_now debounced as v2 (memory changes after
            # VIS_STABLE frames); last_seen = the stable location at the last visible frame
            vis = bool(r["visible"])
            st["visible"] = vis
            if vis and st["first_vis_t"] is None:   # first sight: in view at once (it was never in memory)
                st["vis"].value, st["vis"].candidate, st["vis"].count = True, None, 0
            _, st["vis_now"] = st["vis"].update(vis)
            if st["vis_now"]:
                st["last_vis_t"] = self.t                              # age of a memory fact (length guard only)
            if vis:
                st["seen"] = True
                st["last_seen"] = st["loc"].value
                st["last_seen_pos"] = np.array(r["pos"], copy=True)
                if st["first_vis_t"] is None:
                    st["first_vis_t"] = self.t

    def _pick(self, o, origin, pos):
        self.obj[o]["pending"] = {"origin": origin, "since": self.t, "pos": np.array(pos, copy=True), "settled": False}
        self._event("pick", o, origin, "picked %s" % self._name(o), key=("obj", o, self.t))

    def _where(self, o, loc):
        if loc.startswith("obj:"):
            r = loc[4:]
            cat = self.spec.cat[r]
            prep = "on" if any(w in cat for w in ("plate", "board", "tray", "pancake", "scale")) else "in"
            return "%s %s" % (prep, self._name(r))
        if loc.startswith("fx:"):
            ref = loc[3:]
            word = self.spec.fx_lang[ref]
            prep = "on" if any(w in word for w in ("counter", "stove", "table", "island", "scale", "burner")) else "in"
            return "%s %s" % (prep, word)
        return "somewhere"

    # ---------------------------------------------------------------- rendering
    def _render_progress(self):
        items = [i["text"] for i in self.items]
        if self.spouts:
            items.append("water ran at spout %s" % ", ".join(s for s in ("left", "center", "right") if s in self.spouts))
        for o, st in self.obj.items():   # 20 Hz frames, reported in 0.5 s steps up to "3+ s"
            if st["water_steps"] >= COUNTER_STEP:
                items.append("%s under water %s" % (self._name(o), _seconds(st["water_steps"])))
            for q, n in st["touch"].items():
                if n >= COUNTER_STEP:
                    items.append("%s touched %s %s" % (self._name(o), self._name(q), _seconds(n)))
        if len(items) > MAX_PROGRESS_ITEMS:
            items = ["%d earlier steps" % (len(items) - MAX_PROGRESS_ITEMS + 1)] + items[-(MAX_PROGRESS_ITEMS - 1):]
        self._progress_items = list(items)
        return "; ".join(items) if items else NONE

    def _render_memory(self, row):
        facts, vis_t = [], []
        for o in self.spec.objects:
            st, r = self.obj[o], row["objects"][o]
            if st["held"] or st["vis_now"] or not st["seen"] or st["last_seen"] in (None, "gripper"):
                continue
            where = self._where(o, st["last_seen"])
            if st["last_seen"].startswith("fx:") and st["last_seen"][3:] in self.spec.containers:
                if self.fx_last_closed.get(st["last_seen"][3:]):    # v2.3: as last observed
                    where += " (closed)"
            facts.append("%s %s" % (self._name(o), where))
            vis_t.append(st["last_vis_t"])
        self._memory_items, self._memory_vis_t = facts[:MAX_MEMORY_FACTS], vis_t[:MAX_MEMORY_FACTS]
        return "; ".join(facts[:MAX_MEMORY_FACTS]) if facts else NONE

    def fields(self):
        return {"progress": self._fields[0], "memory": self._fields[1]}

    def prompt(self, condition, n_tokens=None, tokenizer=None):
        return render_prompt(condition, self.instruction, self._fields[0], self._fields[1], n_tokens, tokenizer)

    # ---------------------------------------------------------------- v2.3: w8rc state texts (I+St / I+St-xy)
    def w8rc_scene_frame(self, env=None):
        """(scene, frame record) of this frame for w8rc_text: the entity pixels of this frame's observe(), the names
        given so far (an object visible now was named at or before this frame), the w8rc base-camera projections,
        stable locations, fixture states, fingers and end effector (w8rc_state.frame_record)."""
        env = env if env is not None else self._env
        emap = self.entity_map(env)
        scene = _w8rc_state.scene_info(env, self, emap)
        rec = _w8rc_state.frame_record(env, self, extract, emap, px=self.px)
        return scene, rec

    def w8rc_prompt(self, condition, env=None):
        scene, rec = self.w8rc_scene_frame(env)
        return _w8rc_text.w8rc_prompt(condition, self.instruction, scene, rec)

    def prompt_guarded(self, condition, max_tokens, tokenizer, n_tokens=None):
        """The prompt for `condition` under the length guard; returns (text, info).  Memory facts are dropped in the
        order their objects left the view (oldest first; ties in list order), then progress items oldest first.
        I+St / I+St-xy: w8rc_text.fit_prompt (drops the last layout items, then status items)."""
        if condition in _w8rc_text.W8RC_CONDITIONS:
            scene, rec = self.w8rc_scene_frame()
            return _w8rc_text.fit_prompt(condition, self.instruction, scene, rec, max_tokens,
                                         tokenizer.count if tokenizer is not None else None)
        if condition == "N":   # fixed length from the release manifest; never shortened
            text = render_prompt("N", self.instruction, NONE, NONE, n_tokens, tokenizer)
            n = tokenizer.count(text)
            if max_tokens and n > max_tokens:
                raise ValueError("N prompt has %d tokens > max_token_len %d" % (n, max_tokens))
            return text, {"fired": False, "dropped_memory": 0, "dropped_progress": 0, "tokens_before": n, "tokens": n}
        order = sorted(range(len(self._memory_items)), key=lambda i: (self._memory_vis_t[i], i))
        return fit_prompt(condition, self.instruction, self._progress_items, self._memory_items, max_tokens,
                          tokenizer, memory_drop_order=order)


def render_prompt(condition, instruction, progress, memory, n_tokens=None, tokenizer=None):
    instruction = instruction.strip()
    if condition == "I":
        return instruction
    if condition == "I+P":
        return "%s\nprogress: %s" % (instruction, progress)
    if condition == "I+M":
        return "%s\nmemory: %s" % (instruction, memory)
    if condition == "I+PM":
        return "%s\nprogress: %s\nmemory: %s" % (instruction, progress, memory)
    if condition == "N":
        if n_tokens is None or tokenizer is None:
            raise ValueError("N needs the task's target token length and the tokenizer")
        return filler_prompt(instruction, n_tokens, tokenizer)
    raise ValueError("unknown condition %r" % condition)


def split_items(field):
    """Item list of a rendered progress / memory field (the inverse of its "; " join; "none" -> [])."""
    return [] if field == NONE else field.split("; ")


def fit_prompt(condition, instruction, progress_items, memory_items, max_tokens, tokenizer, memory_drop_order=None):
    """Deterministic length guard for I, I+M, I+P and I+PM (see the module docstring); returns (text, info).

    Renders the condition from the item lists; while the text has more than `max_tokens` tokens (PaliGemma count as
    trained: BOS + text + newline), removes whole items: memory items in `memory_drop_order` (indices; default list
    order), then progress items from the front (the oldest).  Only fields the condition shows are shortened.  With
    max_tokens falsy the text is returned unchanged.  info = {fired, dropped_memory, dropped_progress,
    tokens_before, tokens}."""
    if condition not in ("I", "I+M", "I+P", "I+PM"):
        raise ValueError("fit_prompt handles I, I+M, I+P, I+PM (got %r)" % (condition,))
    progress_items, memory_items = list(progress_items), list(memory_items)
    keep = [True] * len(memory_items)
    order = list(range(len(memory_items))) if memory_drop_order is None else list(memory_drop_order)
    state = {"prog_from": 0}

    def render():
        prog = progress_items[state["prog_from"]:]
        mem = [m for m, k in zip(memory_items, keep) if k]
        return render_prompt(condition, instruction, "; ".join(prog) if prog else NONE,
                             "; ".join(mem) if mem else NONE)

    text = render()
    if not max_tokens:
        n = tokenizer.count(text) if tokenizer is not None else None
        return text, {"fired": False, "dropped_memory": 0, "dropped_progress": 0, "tokens_before": n, "tokens": n}
    if tokenizer is None:
        raise ValueError("the length guard needs the tokenizer")
    n0 = n = tokenizer.count(text)
    dropped_memory = 0
    if condition in ("I+M", "I+PM"):
        while n > max_tokens and dropped_memory < len(order):
            keep[order[dropped_memory]] = False
            dropped_memory += 1
            text = render()
            n = tokenizer.count(text)
    if condition in ("I+P", "I+PM"):
        while n > max_tokens and state["prog_from"] < len(progress_items):
            state["prog_from"] += 1
            text = render()
            n = tokenizer.count(text)
    if n > max_tokens:
        raise ValueError("prompt has %d tokens > max_token_len %d even with every item dropped" % (n, max_tokens))
    return text, {"fired": n0 > max_tokens, "dropped_memory": dropped_memory, "dropped_progress": state["prog_from"],
                  "tokens_before": n0, "tokens": n}


def filler_prompt(instruction, n_tokens, tokenizer):
    """I+PM template with "none" fillers whose token length equals n_tokens (or the closest, within 1 token)."""
    def make(k):
        a, b = (k + 1) // 2, k // 2
        return "%s\nprogress: %s\nmemory: %s" % (instruction, " ".join([NONE] * max(1, a)), " ".join([NONE] * max(1, b)))
    k = 2
    while tokenizer.count(make(k)) < n_tokens and k < 400:
        k += 1
    best = min((abs(tokenizer.count(make(j)) - n_tokens), j) for j in (max(2, k - 1), k))[1]
    return make(best)


def dumps(obj):
    return json.dumps(obj, sort_keys=True, default=str)


# v2.3: the current-state conditions I+St (C[0,10,11,12]) and I+St-xy (C[0,10,11,12]_F[P2]); EpisodeContext.prompt_guarded
# renders them from this frame's pixels and names (w8rc_text / w8rc_state are staged next to this file).
W8RC_CONDITIONS = tuple(_w8rc_text.W8RC_CONDITIONS)


def w8rc_audit_begin(args, item, env):
    """Audit only (the evaluation runner with --w8-audit-states on a demo episode, --dataset-dir): the demo's
    recorded states are put back (s_0 now, s_{t+1} after every env.step; w8rc_state.Audit) and, with --w8-every-step,
    every frame's record, fields, subtask and state texts are kept; None otherwise (every production run)."""
    if not getattr(args, "w8_audit_states", False) or item.get("dataset_episode") is None:
        return None
    audit = _w8rc_state.Audit(args.dataset_dir, item["dataset_episode"], getattr(args, "w8_every_step", False),
                              _w8rc_text, extract)
    audit.begin(env)
    return audit


# ======================================================================================================
# Second-stage additions: text-only extension conditions.  Nothing above
# this banner is changed; everything below is new code, reachable only through the new condition names, so
# I/I+M/I+P/I+PM/N (CONDITIONS above) render exactly as before.
#
# New conditions:
#   D0, D25, D50, D100  fixed-length information dose.  Item unit: one "; "-separated entry of the ordinary
#                       I+PM progress or memory field (exactly what split_items() already yields -- the same
#                       granularity the rest of this module uses).  Each frame's item list is compared with the
#                       previous frame's (as a multiset) to find newly-appeared occurrences, which are assigned
#                       the next free ordinal (progress: keyed by exact text + occurrence rank, so two objects
#                       that happen to render identical text get different slots; memory: keyed by the object
#                       the fact names, via the episode's own object->language map, so an object keeps the same
#                       slot every time it leaves and re-enters memory).  Whether a slot's real text is shown or
#                       replaced by the marker "unknown" is decided the first time the slot is ever seen, from
#                       (episode_id, field)'s hash and the slot's ordinal alone -- never revisited, and never a
#                       function of anything later in the episode.  D0 hides every slot, D25/D50 hide 3/4 and
#                       1/2 (exactly, in every run of 4 consecutive slots of a field), D100 hides nothing, so its
#                       content is byte-identical to I+PM (masking never removes or reorders an item, only
#                       substitutes its text; padding never shortens real content).  All four are then padded
#                       with trailing "pad" words (outside the "; "-separated item list, so they cannot be
#                       mistaken for a real or hidden item) to the task's D-target length, which reuses the
#                       release's existing n_target_tokens (the task's longest I+PM, the same number the N
#                       condition already targets).
#   C, C+PM             instruction + the current subtask as an imperative command ("subtask: ...").  Offline
#                       (training) text is the dataset's own per-frame annotation.human.subtask sentence looked
#                       up by frame (offline_subtask_lookup); it is never generated by this module.  Online
#                       (evaluation) text is the causal heuristic below (SubtaskTracker, CURRENT_SUBTASK_VERSION),
#                       since the annotation does not exist during a live rollout.  Because the two are genuinely
#                       different estimators (unlike progress/memory, which share one causal detector online and
#                       offline), a separate audit measures how often they agree instead of assuming it.
#   I+PM-KV             same progress/memory content as I+PM, serialized as "position:text" pairs joined by
#                       " | " instead of natural-language sentences joined by "; ".  render_kv_field /
#                       parse_kv_field are exact inverses of each other on every item list split_items() emits.
#
# Known text defect: SceneSpec's RECEPTACLE_CATS test is a plain
# substring match, so "pot" also matches "potato" / "sweet potato" (and "pan" matches "pancake", not always
# wrong).  D0..D100 and I+PM-KV reformat the *existing* progress/memory text (no new simulation: the stored per-frame
# facts are reused instead of re-running the replay), so they reproduce
# the same 39,559 affected frames (0.31%; 146 demos) as I+PM, not more and not fewer.  receptacle_cats_fixed()
# below is a corrected, word-boundary matcher for any *future* fresh replay; it is not applied retroactively
# here because doing so needs the simulator state the affected phrase was built from (which object was actually
# nearest/touching), not just its text -- a re-derivation this module avoids.
# C's offline text is unaffected (it is the dataset's own annotation, not built from RECEPTACLE_CATS); C's
# online text shares SceneSpec with the ordinary conditions and so shares the same defect if a mis-classified
# object is ever the nearest one at a "place" moment (not measured separately; expected rare).
# ======================================================================================================

W2_VERSION = "w1-robocasa-context-w2-additions-v1"
CURRENT_SUBTASK_VERSION = "w2-robocasa-subtask-v1"
DOSE_CONDITIONS = ("D0", "D25", "D50", "D100")
SUBGOAL_CONDITIONS = ("C", "C+PM")
KV_CONDITIONS = ("I+PM-KV",)
CONDITIONS_W2 = DOSE_CONDITIONS + SUBGOAL_CONDITIONS + KV_CONDITIONS
MISSING = "unknown"     # explicit missing-item marker; matches the LIBERO-ladder convention
PAD_WORD = "pad"        # pure length filler outside the item list; never a real or masked item's text
DOSE_THRESH = {"D0": 0, "D25": 1, "D50": 2, "D100": 4}   # of 4: a slot is revealed iff (ordinal+offset)%4 < thresh
RECEPTACLE_WORDS = tuple(sorted(RECEPTACLE_CATS, key=len, reverse=True))   # longest first: "cutting board" before "board"


def receptacle_cats_fixed(cat):
    """Word-boundary version of `any(c in cat for c in RECEPTACLE_CATS)` (see the defect note above): matches a
    receptacle category name only on a whole word/phrase boundary, so "sweet potato" and "potato" no longer
    match "pot", while "pot", "bowl", "cutting board", etc. still match.  Not used to rebuild any existing text
    (see the banner); available for a future fresh replay."""
    words = re.findall(r"[a-z]+", cat.lower())
    joined = " " + " ".join(words) + " "
    return any((" " + w + " ") in joined for w in RECEPTACLE_WORDS)


def _dose_offset(episode_id, field):
    import hashlib
    digest = hashlib.sha256(("w2-robocasa-dose-20260929|%s|%s" % (episode_id, field)).encode()).digest()
    return int.from_bytes(digest[:8], "little") % 4


class DoseTracker:
    """Per-episode-fixed information-dose bookkeeping for D0/D25/D50/D100 (module banner above).  Consumes the
    SAME rendered progress/memory strings render_prompt("I+PM", ...) already produces (online:
    EpisodeContext.fields(); offline: the release's stored per-frame progress/memory text), so its inputs -- and
    therefore its outputs -- agree with I+PM wherever the online/offline text itself already agrees (the
    existing consistency audit).  update() must be called once per frame, in frame order; an item's identity
    (and therefore whether it is ever revealed) is a function of the frames seen so far only.
    """

    def __init__(self, episode_id, lang):
        self.episode_id = episode_id
        self.lang = lang     # v2.3: the context's live name dict (names are given when objects are first seen)
        self._prog_assigned = {}   # text -> [ordinal, ...] consumed by occurrence rank within a frame
        self._prog_next = 0
        self._mem_assigned = {}    # object -> ordinal
        self._mem_next = 0
        self._offset = {f: _dose_offset(episode_id, f) for f in ("progress", "memory")}
        self._last = ([], [], [], [])          # progress items, their ordinals, memory items, their ordinals
        self._mem_vis_age = []                 # age rank aligned with the memory items (guard drop order)

    def _object_of(self, fact_text):
        # v2.3: longest name first ("lemon wedge 1" before "lemon"), ties in name order
        for o, word in sorted(self.lang.items(), key=lambda kv: (-len(kv[1]), kv[1], kv[0])):
            if fact_text == word or fact_text.startswith(word + " "):
                return o
        return fact_text   # defensive fallback; every real fact starts with an object's language word

    def update(self, progress_text, memory_text, mem_vis_age=None):
        """mem_vis_age: optional, one age value per memory item (smaller = left view longer ago), aligned with
        split_items(memory_text); only used to order the length guard's memory drops (fit_subtask_prompt /
        fit_prompt_kv), exactly like EpisodeContext.prompt_guarded's own drop order. Defaults to list order."""
        items = split_items(progress_text)
        used = {}
        prog_ord = []
        for text in items:
            rank = used.get(text, 0)
            bucket = self._prog_assigned.setdefault(text, [])
            if rank == len(bucket):
                bucket.append(self._prog_next)
                self._prog_next += 1
            prog_ord.append(bucket[rank])
            used[text] = rank + 1
        mem_items = split_items(memory_text)
        mem_ord = []
        for text in mem_items:
            obj = self._object_of(text)
            if obj not in self._mem_assigned:
                self._mem_assigned[obj] = self._mem_next
                self._mem_next += 1
            mem_ord.append(self._mem_assigned[obj])
        self._last = (items, prog_ord, mem_items, mem_ord)
        self._mem_vis_age = list(mem_vis_age) if mem_vis_age is not None else list(range(len(mem_items)))
        return self._last

    def current_items(self):
        """(progress_items, memory_items), unmasked, as currently split -- used by C/C+PM/I+PM-KV, which show
        every item (only D0..D100 hide any)."""
        items, _, mem_items, _ = self._last
        return items, mem_items

    def memory_drop_order(self):
        """Memory item indices ordered oldest-out-of-view-first, ties in list order (fit_subtask_prompt /
        fit_prompt_kv's guard drop order)."""
        n = len(self._last[2])
        age = (self._mem_vis_age + list(range(len(self._mem_vis_age), n)))[:n]
        return sorted(range(n), key=lambda i: (age[i], i))

    def reveal(self, field, ordinal, dose):
        return (ordinal + self._offset[field]) % 4 < DOSE_THRESH[dose]

    def masked_fields(self, dose):
        """(progress_text, memory_text) with hidden items shown as MISSING; re-applies the ordinary
        MAX_PROGRESS_ITEMS / MAX_MEMORY_FACTS caps (a no-op in the normal case where the input was already the
        rendered, capped I+PM text), so D100 -- nothing hidden -- equals the ordinary I+PM fields exactly."""
        items, prog_ord, mem_items, mem_ord = self._last
        p = [text if self.reveal("progress", o, dose) else MISSING for text, o in zip(items, prog_ord)]
        if len(p) > MAX_PROGRESS_ITEMS:
            p = ["%d earlier steps" % (len(p) - MAX_PROGRESS_ITEMS + 1)] + p[-(MAX_PROGRESS_ITEMS - 1):]
        m = [text if self.reveal("memory", o, dose) else MISSING for text, o in zip(mem_items, mem_ord)]
        m = m[:MAX_MEMORY_FACTS]
        return ("; ".join(p) if p else NONE, "; ".join(m) if m else NONE)


def _pad_search(make, target_tokens, tokenizer, max_k=512):
    """Smallest-k binary search (make(k) token count is non-decreasing in k): returns the k in {0..max_k} whose
    make(k) token count is closest to target_tokens, and that count."""
    def count(k):
        return tokenizer.count(make(k))
    n0 = count(0)
    if n0 >= target_tokens:
        return 0, n0
    hi = 1
    while count(hi) < target_tokens and hi < max_k:
        hi *= 2
    hi = min(hi, max_k)
    lo = hi // 2
    while lo < hi:
        mid = (lo + hi) // 2
        if count(mid) < target_tokens:
            lo = mid + 1
        else:
            hi = mid
    best = min((abs(count(j) - target_tokens), j) for j in (max(0, lo - 1), lo))
    return best[1], count(best[1])


def render_dose(instruction, masked_progress, masked_memory, target_tokens, tokenizer):
    """D0/D25/D50/D100: the I+PM template with hidden items already substituted by masked_fields(), padded with
    trailing PAD_WORD tokens (outside the item list) to target_tokens (closest achievable, within 1 token in
    every release row, checked by a padding audit).  Never shortens masked_progress/
    masked_memory: a frame already at or above target_tokens (only possible for D100, since D0/D25/D50 are
    never longer than D100 at the same frame) is returned unpadded."""
    instruction = instruction.strip()

    def make(k):
        # always pad AFTER the field's own value (which may be "none"); never replace it, so the reader can
        # always tell "nothing has happened / nothing is hidden" (none) from "this is pure length filler" (pad)
        a, b = (k + 1) // 2, k // 2
        p = masked_progress + (" " + " ".join([PAD_WORD] * a) if a else "")
        m = masked_memory + (" " + " ".join([PAD_WORD] * b) if b else "")
        return "%s\nprogress: %s\nmemory: %s" % (instruction, p, m)

    if target_tokens is None or tokenizer is None:
        text = make(0)
        return text, {"padded": False, "pad_words": 0, "tokens": tokenizer.count(text) if tokenizer else None}
    k, n = _pad_search(make, target_tokens, tokenizer)
    return make(k), {"padded": k > 0, "pad_words": k, "tokens": n}


def render_subtask(instruction, subtask_text, progress=None, memory=None):
    """C (progress/memory None) or C+PM."""
    instruction, subtask_text = instruction.strip(), (subtask_text or NONE).strip()
    if progress is None and memory is None:
        return "%s\nsubtask: %s" % (instruction, subtask_text)
    return "%s\nsubtask: %s\nprogress: %s\nmemory: %s" % (instruction, subtask_text, progress, memory)


def offline_subtask_lookup(segments):
    """frame -> (text, stage) from the dataset's own per-frame subtask annotation ({start, end, stage, skill,
    text}; robocasa_replay.annotation()'s return value, stored verbatim as the release replay JSON's
    "segments").  This is the offline/training text for C and C+PM: read, never generated, by this module."""
    out = {}
    for s in segments:
        for t in range(int(s["start"]), int(s["end"]) + 1):
            out[t] = (s["text"], s["stage"])
    return out


class SubtaskTracker:
    """The online (evaluation) estimate of the 'current subtask' for C/C+PM (module banner above): a causal,
    best-effort heuristic, not a claim of high accuracy -- a separate audit measures how often it agrees with the dataset's own annotation on a replayed sample.
    v2.3 (observable; module docstring), among the objects seen so far:
      * holding a seen object that is touching / inside a seen target (the held object visible) -> "place <object> <where>"
      * holding a seen object otherwise                                     -> "place <object>"
      * otherwise, guess: among the seen objects still at their first-observed location, the one nearest the
        end-effector (observed positions) -> "pick up <object>" (falls back to the nearest seen object if every one
        has moved); no seen candidate -> "continue the task"
    (v2.2's "task complete" on the env's success flag is gone.)  Reads only ctx.spec / ctx.obj / row (extract()'s
    per-frame output with this frame's visibility) and remembered values -- never the future, the annotation or the
    demo's subtask boundaries.
    """

    def __init__(self):
        self.initial_loc = {}
        self.text, self.stage, self.object = "task not started", "other", None
        self.target = None      # v2.3: the location a "place X <where>" names (records / checks only)

    def update(self, ctx, row, success):
        """v2.3 (observable): only objects seen so far are candidates; their locations / positions are the observed
        ones (current while visible, else as last seen); a place target is named only if the held object is visible
        and the target was seen; nothing to suggest -> "continue the task".  `success` is accepted (the runner's and
        W2Extension's call) and not used: see the module docstring."""
        objs = ctx.spec.objects
        self.target = None
        for o in objs:
            st = ctx.obj[o]
            if o not in self.initial_loc and st["seen"] and st["last_seen"] is not None:
                self.initial_loc[o] = st["last_seen"]          # the object's stable location when first seen
        held = [o for o in objs if ctx.obj[o]["held"] and ctx.obj[o]["seen"]]
        if held:
            o = held[0]
            loc = row["objects"][o].get("loc")
            if loc and loc != "gripper" and row["objects"][o]["visible"] and ctx.target_seen(loc):
                self.text = "place %s %s" % (ctx._name(o), ctx._where(o, loc))
                self.target = loc
            else:
                self.text = "place %s" % ctx._name(o)
            self.stage, self.object = "place", o
            return self.text

        def observed_loc(o):
            st = ctx.obj[o]
            return st["loc"].value if row["objects"][o]["visible"] else st["last_seen"]

        def observed_dist(o):
            p = row["objects"][o]["pos"] if row["objects"][o]["visible"] else ctx.obj[o]["last_seen_pos"]
            return float(np.linalg.norm(np.asarray(row["eef"]) - np.asarray(p)))

        cand = [o for o in objs if ctx.obj[o]["seen"] and not ctx.obj[o]["held"]]
        unmoved = [o for o in cand if observed_loc(o) == self.initial_loc.get(o)]
        pool = unmoved or cand
        if not pool:
            self.text, self.stage, self.object = "continue the task", "other", None
        else:
            o = min(pool, key=lambda o: (observed_dist(o), objs.index(o)))
            self.text, self.stage, self.object = "pick up %s" % ctx._name(o), "pick", o
        return self.text


STAGE_OF = {"pick": "pick", "place": "place", "done": "done"}   # annotation stage -> the 3 categories the
                                                                 # heuristic can express; every other annotated
                                                                 # stage (navigate/execute/press/wait/tilt) is
                                                                 # excluded from the agreement metric (by that audit), exactly as
                                                                 # the original progress-vs-annotation audit
                                                                 # excludes navigation segments.


def render_kv_field(field_text):
    items = split_items(field_text)
    if not items:
        return NONE
    return " | ".join("%d:%s" % (i + 1, t) for i, t in enumerate(items))


def parse_kv_field(field_text):
    """Exact inverse of render_kv_field."""
    if field_text == NONE:
        return []
    return [part.partition(":")[2] for part in field_text.split(" | ")]


def render_prompt_kv(instruction, progress, memory):
    return "%s\nprogress: %s\nmemory: %s" % (instruction.strip(), render_kv_field(progress), render_kv_field(memory))


def fit_subtask_prompt(with_pm, instruction, subtask_text, progress_items, memory_items, max_tokens, tokenizer,
                       memory_drop_order=None):
    """Length guard for C (with_pm=False, returned as is: subtask sentences are <=15 tokens in this dataset) and C+PM (drops memory then progress items exactly as
    fit_prompt does for I+PM); same return shape as fit_prompt."""
    progress_items, memory_items = list(progress_items), list(memory_items)
    keep = [True] * len(memory_items)
    order = list(range(len(memory_items))) if memory_drop_order is None else list(memory_drop_order)
    state = {"prog_from": 0}

    def render():
        if not with_pm:
            return render_subtask(instruction, subtask_text)
        prog = progress_items[state["prog_from"]:]
        mem = [m for m, k in zip(memory_items, keep) if k]
        return render_subtask(instruction, subtask_text, "; ".join(prog) if prog else NONE,
                              "; ".join(mem) if mem else NONE)

    text = render()
    if not max_tokens:
        n = tokenizer.count(text) if tokenizer is not None else None
        return text, {"fired": False, "dropped_memory": 0, "dropped_progress": 0, "tokens_before": n, "tokens": n}
    if tokenizer is None:
        raise ValueError("the length guard needs the tokenizer")
    n0 = n = tokenizer.count(text)
    dropped_memory = 0
    if with_pm:
        while n > max_tokens and dropped_memory < len(order):
            keep[order[dropped_memory]] = False
            dropped_memory += 1
            text = render()
            n = tokenizer.count(text)
        while n > max_tokens and state["prog_from"] < len(progress_items):
            state["prog_from"] += 1
            text = render()
            n = tokenizer.count(text)
    if n > max_tokens:
        raise ValueError("prompt has %d tokens > max_token_len %d even with every progress/memory item dropped "
                         "(the subtask line alone is already over budget)" % (n, max_tokens))
    return text, {"fired": n0 > max_tokens, "dropped_memory": dropped_memory, "dropped_progress": state["prog_from"],
                  "tokens_before": n0, "tokens": n}


def fit_prompt_kv(instruction, progress_items, memory_items, max_tokens, tokenizer, memory_drop_order=None):
    """Length guard for I+PM-KV: drops whole KV items (memory then progress, oldest first), exactly like
    fit_prompt does for I+PM; same return shape."""
    progress_items, memory_items = list(progress_items), list(memory_items)
    keep = [True] * len(memory_items)
    order = list(range(len(memory_items))) if memory_drop_order is None else list(memory_drop_order)
    state = {"prog_from": 0}

    def render():
        prog = progress_items[state["prog_from"]:]
        mem = [m for m, k in zip(memory_items, keep) if k]
        return render_prompt_kv(instruction, "; ".join(prog) if prog else NONE, "; ".join(mem) if mem else NONE)

    text = render()
    if not max_tokens:
        n = tokenizer.count(text) if tokenizer is not None else None
        return text, {"fired": False, "dropped_memory": 0, "dropped_progress": 0, "tokens_before": n, "tokens": n}
    if tokenizer is None:
        raise ValueError("the length guard needs the tokenizer")
    n0 = n = tokenizer.count(text)
    dropped_memory = 0
    while n > max_tokens and dropped_memory < len(order):
        keep[order[dropped_memory]] = False
        dropped_memory += 1
        text = render()
        n = tokenizer.count(text)
    while n > max_tokens and state["prog_from"] < len(progress_items):
        state["prog_from"] += 1
        text = render()
        n = tokenizer.count(text)
    if n > max_tokens:
        raise ValueError("prompt has %d tokens > max_token_len %d even with every KV item dropped" % (n, max_tokens))
    return text, {"fired": n0 > max_tokens, "dropped_memory": dropped_memory, "dropped_progress": state["prog_from"],
                  "tokens_before": n0, "tokens": n}


class W2Extension:
    """Wraps one episode's EpisodeContext to add the second-stage conditions without changing it.  Construct once per
    episode (after EpisodeContext.__init__); call update() every frame right after ctx.observe(env) (row is
    observe()'s return value; success is the episode's current success flag, False before it is ever true);
    call prompt_guarded() at each chunk start instead of ctx.prompt_guarded() when the run's --condition is one
    of CONDITIONS_W2.  Used by scripts/w1/robocasa_eval.py."""

    def __init__(self, episode_id, instruction, lang):
        self.instruction = instruction
        self.dose = DoseTracker(episode_id, lang)
        self.subtask = SubtaskTracker()

    def update(self, ctx, row, success):
        f = ctx.fields()
        self.dose.update(f["progress"], f["memory"], mem_vis_age=list(getattr(ctx, "_memory_vis_t", [])) or None)
        self.subtask.update(ctx, row, success)

    def prompt_guarded(self, condition, max_tokens, tokenizer, n_target_tokens=None):
        if condition in DOSE_CONDITIONS:
            p, m = self.dose.masked_fields(condition)
            text, info = render_dose(self.instruction, p, m, n_target_tokens, tokenizer)
            n = info["tokens"]
            if max_tokens and n is not None and n > max_tokens:
                raise ValueError("%s prompt has %d tokens > max_token_len %d" % (condition, n, max_tokens))
            return text, {"fired": False, "dropped_memory": 0, "dropped_progress": 0, "tokens_before": n, "tokens": n,
                          "pad_words": info["pad_words"]}
        items, mem_items = self.dose.current_items()
        order = self.dose.memory_drop_order()
        if condition in SUBGOAL_CONDITIONS:
            return fit_subtask_prompt(condition == "C+PM", self.instruction, self.subtask.text, items, mem_items,
                                      max_tokens, tokenizer, memory_drop_order=order)
        if condition in KV_CONDITIONS:
            return fit_prompt_kv(self.instruction, items, mem_items, max_tokens, tokenizer, memory_drop_order=order)
        raise ValueError("unknown wave-2 condition %r" % (condition,))
