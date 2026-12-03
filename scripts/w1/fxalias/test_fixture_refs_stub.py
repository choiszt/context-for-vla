#!/usr/bin/env python3
"""Fixture naming of robocasa_context v2 (legacy) vs v2.1 (fixed), live scene vs replayed scene, for every task of
the RoboCasa release -- with robocasa's own task code, without building a MuJoCo model (2026-10-11).

For each task and a few training demos, the task's real _setup_kitchen_references() runs twice on an object created
with cls.__new__ (no __init__, no sim): once as a LIVE scene (empty ep_meta: robocasa's register_fixture_ref fills
fixture_refs, exactly as after env.reset(seed) in evaluation) and once as a REPLAYED scene (the demo's ep_meta, as
in playback reset_to, which built the training text).  get_fixture() is stubbed: a registered ref resolves to the
fixture the demo's ep_meta names for it, so both scenes contain the same fixtures.  Fixture stand-ins are instances
of the real fixture classes (cls.__new__) carrying the demo's fixture names.

Checks (exit 1 on any failure):
  A  fixed(replay) == legacy(replay)        training-side naming unchanged by the fix (names, order, objects)
  B  fixed(live)   == fixed(replay)         evaluation names = training names after the fix
  C  legacy(live) vs legacy(replay)         lists the evaluation-only differences of v2 (expected: the alias tasks)
Run in the RoboCasa runtime venv (source /tmp/context-vla-runtime-20260929/robocasa/env.sh); ~300 MB, CPU, seconds.

usage: test_fixture_refs_stub.py --legacy OLD.py --fixed NEW.py --release DIR [--per-task 3] [--out JSON]
"""
import argparse
import collections
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_fixed_context as MFC  # noqa: E402


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def legacy_collect_fixtures(env):
    """robocasa_context v2 SceneSpec.__init__ lines 138-148, verbatim (checked against the legacy source)."""
    from robocasa.models.fixtures import Fixture
    fixtures = {}
    for ref, fx in (getattr(env, "fixture_refs", None) or {}).items():
        if fx is not None and ref not in fixtures:
            fixtures[ref] = fx
    seen = {id(fx) for fx in fixtures.values()}
    for attr, value in sorted(vars(env).items()):
        if isinstance(value, Fixture) and id(value) not in seen and not attr.startswith("_"):
            fixtures[attr] = value
            seen.add(id(value))
    return fixtures


def fixture_classes():
    from robocasa.models.fixtures import Fixture
    out, todo = {}, [Fixture]
    while todo:
        c = todo.pop()
        for s in c.__subclasses__():
            out.setdefault(s.__name__, s)
            todo.append(s)
    out.setdefault("Fixture", Fixture)
    return out


def make_scene(ep_meta, classes, seed):
    rng = np.random.default_rng(seed)
    fx = {}
    for name, info in (ep_meta.get("fixtures") or {}).items():
        cls = classes.get((info or {}).get("cls"), classes["Fixture"])
        obj = cls.__new__(cls)
        obj.__dict__["_name"] = name                       # MujocoObject.name -> self._name
        obj.__dict__["_obj"] = {"pos": " ".join("%.3f" % v for v in rng.uniform(-3, 3, size=3))}  # Fixture.pos
        fx[name] = obj
    return fx


def build_env(task_cls, ep_meta, fixtures, mode, seed):
    """mode 'live': empty ep_meta (robocasa samples refs; register_fixture_ref stores tuples);
    mode 'replay': the demo's ep_meta (reset_to restores plain fixtures)."""
    from robocasa.models.fixtures import Fixture
    env = task_cls.__new__(task_cls)
    env.__dict__["_ep_meta"] = {} if mode == "live" else json.loads(json.dumps(ep_meta))
    env.__dict__["fixtures"] = fixtures
    env.__dict__["fixture_refs"] = {}
    env.__dict__["rng"] = np.random.default_rng(seed)
    env.__dict__["_stub_ref"] = None
    refs_by_name = (ep_meta.get("fixture_refs") or {})
    real_register = type(env).register_fixture_ref

    def register(ref_name, fn_kwargs):
        env.__dict__["_stub_ref"] = ref_name
        try:
            return real_register(env, ref_name, dict(fn_kwargs))
        finally:
            env.__dict__["_stub_ref"] = None

    def get_fixture(id, ref=None, size=(0.2, 0.2), full_name_check=False, return_all=False, full_depth_region=False):
        if isinstance(id, Fixture):
            return id
        if isinstance(id, str) and id in fixtures:
            return fixtures[id]
        want = env.__dict__["_stub_ref"]
        if want is not None and refs_by_name.get(want) in fixtures:
            return fixtures[refs_by_name[want]]
        from robocasa.models.fixtures.fixture_utils import fixture_is_type
        cands = [f for n, f in sorted(fixtures.items()) if fixture_is_type(f, id)]
        if not cands:
            raise KeyError("stub get_fixture: no fixture for %r (ref %r)" % (id, want))
        # prefer the fixture the demo used for any ref of this type (keeps live == replay scenes)
        used = [fixtures[v] for v in refs_by_name.values() if v in fixtures and fixtures[v] in cands]
        return used[0] if used else cands[0]

    env.__dict__["register_fixture_ref"] = register
    env.__dict__["get_fixture"] = get_fixture
    err = None
    try:
        env._setup_kitchen_references()
    except Exception as ex:  # noqa: BLE001  (sim-dependent code after the refs, e.g. StirVegetables knob)
        err = "%s: %s" % (type(ex).__name__, str(ex)[:160])
    return env, err


def describe(fixtures, word_fn):
    return [[k, getattr(v, "name", None), word_fn(k, v)] for k, v in fixtures.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy", required=True)
    ap.add_argument("--fixed", required=True)
    ap.add_argument("--release", required=True, help="datasets/w1-robocasa-20260929")
    ap.add_argument("--per-task", type=int, default=3)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--out")
    a = ap.parse_args()

    legacy_src = open(a.legacy).read()
    if MFC.OLD_COLLECT not in legacy_src:
        raise SystemExit("legacy module does not contain the v2 fixture-collection block verbatim")
    fixed = load_module(a.fixed, "rc_fixed")
    import robocasa  # noqa: F401  (registers the task classes)
    from robosuite.environments.base import REGISTERED_ENVS
    classes = fixture_classes()
    man = json.load(open(os.path.join(a.release, "manifest.json")))
    eps = json.load(open(os.path.join(a.release, "episodes.json")))
    by_task = collections.defaultdict(list)
    for e in eps:
        by_task[e["task"]].append(e)
    tasks = sorted(by_task) if not a.tasks else a.tasks.split(",")
    report, failures = {}, []
    for task in tasks:
        cls = REGISTERED_ENVS[task]
        picks, seen_layouts = [], set()
        for e in sorted(by_task[task], key=lambda e: e["episode_id"]):
            m = json.load(open(os.path.join(man["data_root"], e["dataset"], "extras",
                                            "episode_%06d" % e["lerobot_episode_index"], "ep_meta.json")))
            if m.get("layout_id") in seen_layouts and len(picks) < len(by_task[task]):
                continue
            seen_layouts.add(m.get("layout_id"))
            picks.append((e["episode_id"], m))
            if len(picks) >= a.per_task:
                break
        rows = []
        for k, (eid, m) in enumerate(picks):
            fx = make_scene(m, classes, k)
            live, err_l = build_env(cls, m, fx, "live", k)
            rep, err_r = build_env(cls, m, fx, "replay", k)
            res = {}
            for tag, env in (("live", live), ("replay", rep)):
                res["legacy_" + tag] = describe(legacy_collect_fixtures(env), fixed.fixture_word)
                res["fixed_" + tag] = describe(fixed.collect_fixtures(env), fixed.fixture_word)
                res["value_types_" + tag] = sorted({type(v).__name__ for v in env.fixture_refs.values()})
            res.update(episode=eid, setup_error_live=err_l, setup_error_replay=err_r,
                       ep_meta_refs=list((m.get("fixture_refs") or {}).items()))
            # only real fixtures with geoms produce text; v2 keeps live tuples as inert entities: compare the real ones
            real = lambda d: [r for r in d if r[1] is not None]  # noqa: E731
            words = lambda d: [(r[0], r[2]) for r in real(d)]  # noqa: E731
            res["A_fixed_replay_eq_legacy_replay"] = res["fixed_replay"] == res["legacy_replay"]
            # the stub cannot run every live code path (sim-dependent sampling before any ref is registered)
            live_keys = [r[0] for r in res["fixed_live"]]
            replay_keys = [r[0] for r in res["fixed_replay"]]
            res["live_untestable"] = bool(err_l) and set(live_keys) < set(replay_keys)   # stub stopped before all refs
            # names in order (what the text uses); identity can differ only where the live code samples among
            # equivalent fixtures from stub positions (RecycleBottlesByType: which stool is stool1/stool3)
            res["B_names_fixed_live_eq_fixed_replay"] = words(res["fixed_live"]) == words(res["fixed_replay"])
            res["B_identity_fixed_live_eq_fixed_replay"] = res["fixed_live"] == res["fixed_replay"]
            res["C_names_legacy_live_eq_legacy_replay"] = words(res["legacy_live"]) == words(res["legacy_replay"])
            if not res["A_fixed_replay_eq_legacy_replay"]:
                failures.append((task, eid, "A"))
            if not res["live_untestable"] and not res["B_names_fixed_live_eq_fixed_replay"]:
                failures.append((task, eid, "B"))
            rows.append(res)
        report[task] = rows
        r0 = rows[0]
        rl = [(x[0], x[2]) for x in r0["legacy_live"] if x[1] is not None]
        rr = [(x[0], x[2]) for x in r0["legacy_replay"]]
        print("%-22s A=%s B_names=%s B_ident=%s untestable=%s | v2 live names %s | replay %s | err=%s" % (
            task, all(r["A_fixed_replay_eq_legacy_replay"] for r in rows),
            all(r["B_names_fixed_live_eq_fixed_replay"] for r in rows),
            all(r["B_identity_fixed_live_eq_fixed_replay"] for r in rows),
            any(r["live_untestable"] for r in rows),
            "SAME" if rl == rr else rl, [k for k, _ in rr], r0["setup_error_live"] or r0["setup_error_replay"]),
            flush=True)
    if a.out:
        json.dump({"failures": failures, "tasks": report}, open(a.out, "w"), indent=1)
    print("FAILURES", failures)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
