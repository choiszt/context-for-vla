#!/usr/bin/env python3
"""Online-vs-offline byte check of the LIBERO past-observation level PAST = C[0,6]_F[P2] through its eval overlay
(Context-for-VLA, 2026-11-16; project notes; the protocol of audit_ladder_objinfo_online.py).
Python 3.8 LIBERO sim runtime, CPU (OSMesa, as LIBERO evaluation renders).

The prompt is taken from the overlay runner itself: scripts/w8/libero/eval_overlay_past/run_ladder_eval.py (make_past_overlay.py)
is imported with its staged modules on the path, and at every chunk start the prompt is ITS condition_text('PAST', instruction,
swap, annotation), the call run_episode makes, with the annotation the runner builds: ladder_text_past.PastMemory.entries() of a
memory updated with objinfo_state.frame_record_obj at every env step (the overlay's own code path).
Per episode (a corpus demo): the environment is built as the eval runner builds it (OffScreenRenderEnv(bddl, 256 x 256), seed 0,
reset, set_init_state(the demo's initial state), 10 settle steps), the demo's actions run (5-step chunks); every frame feeds the
live frame record to the memory. Each online prompt must equal the offline text (the same generator over the replay records: the
w8 record + the objinfo record) and the release row byte for byte; the live annotation and state must equal the corpus at the
chunk starts; the live object record must equal the objinfo replay's and the live visibility (>= 20 px) of every goal entity the
w8 record's at EVERY frame (the inputs of the text); the overlay's --help must list PAST.
Writes <work>/past-online-result.json; exit 0 only if every compared chunk agrees.
  MUJOCO_GL=osmesa sim/bin/python audit_ladder_past_online.py --work /tmp/cvla-past-online [--per-task 1 | --episodes ...]
      [--procs 4] [--release datasets/ladder-20260926-v8-past]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import gzip
import hashlib
import importlib.util
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

ROOT = Path(("$CVLA_ROOT").replace("$CVLA_ROOT", CVLA_ROOT))
HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent.parent
INDEX = ROOT / "runs/preparation/posttrain-20260920/annotations-v1/episode-index.json"
RELEASE = ROOT / "datasets/ladder-20260926-v8-past"
OBJINFO = ROOT / "logs/appearance-20261027/replay-obj"
CORPUS = ROOT / "datasets/libero_context_regenerated/20260920-v1"
OVERLAY = HERE / "eval_overlay_past" / "run_ladder_eval.py"
LEVEL = "PAST"


def load_overlay():
    for p in (str(SCRIPTS), str(HERE)):   # the bundle stages the w8 modules next to the runner in scripts/
        if p not in sys.path:
            sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location("run_ladder_eval_past_overlay", str(OVERLAY))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def audit_episode(job):
    row, replay_dir, objinfo_dir, config_dir, release, start, skip_release = job
    os.environ.update(MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa", LP_NUM_THREADS="1",
                      LIBERO_CONFIG_PATH=str(config_dir))
    libero = ROOT / "third_party/openpi/third_party/libero/libero/libero"
    sys.path.insert(0, str(libero.parent.parent))
    out = {"episode_index": row["episode_index"], "instruction": row["instruction"]}
    env = None
    try:
        import h5py
        import numpy as np
        from libero.libero.envs import OffScreenRenderEnv
        from robosuite.utils.transform_utils import quat2axisangle
        overlay = load_overlay()
        import ladder_text_past as LP
        import objinfo_state as ost
        import w8_libero_state as st
        import w8_libero_text as T
        if LEVEL not in overlay.PAST_LEVELS or overlay.condition_text.__module__ != overlay.__name__:
            raise RuntimeError("overlay level set: %s" % (overlay.PAST_LEVELS,))
        ins = row["instruction"]
        with h5py.File(row["raw_file"], "r") as f:
            initial = f["data"][row["raw_demo"]]["states"][0]
            raw = f["data"][row["raw_demo"]]["actions"][()]
        actions = []
        for act in raw:
            previous = actions[-1] if actions else None
            if np.linalg.norm(act[:-1]) < 1e-4 and (previous is None or act[-1] == previous[-1]):
                continue
            actions.append(act)
        with h5py.File(CORPUS / "episodes" / ("episode_%06d.h5" % row["episode_index"]), "r") as f:
            want_ann = [x.decode() if isinstance(x, bytes) else x for x in f["context_json"][()]]
            want_state = f["state"][()]
        rec = json.loads(gzip.decompress((Path(replay_dir) / ("episode_%06d.w8.json.gz" % row["episode_index"]))
                                         .read_bytes()))
        new = json.loads(gzip.decompress((Path(objinfo_dir) / ("episode_%06d.obj.json.gz" % row["episode_index"]))
                                         .read_bytes()))
        if new.get("error") or new["frames"] != rec["frames"] or len(rec["records"]) != len(actions):
            raise RuntimeError("objinfo / w8 record does not match the demo")
        for k, fr in enumerate(rec["records"]):
            fr["obj"] = new["obj"][k]
        off, _ = LP.episode_texts(ins, rec["records"])          # offline: the release builder's path
        rel = Path(release)
        if skip_release:                                        # tests only: the release comparison is vacuous
            rel_t = off
        else:
            strings = json.loads((rel / ("prompts-%s.json" % LEVEL)).read_text())
            index = np.load(rel / ("prompts-%s.npy" % LEVEL), mmap_mode="r")
            rel_t = [strings[int(index[start + k])] for k in range(len(rec["records"]))]
        random.seed(0)
        np.random.seed(0)
        env = OffScreenRenderEnv(bddl_file_name=str(libero / "bddl_files" / row["suite"] / row["bddl"]),
                                 camera_heights=256, camera_widths=256)
        env.seed(0)
        env.reset()
        obs = env.set_init_state(initial)
        for _ in range(10):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
        emap = st.EntityMap(env)
        omap = ost.ObjectMap(env, ins)
        mem = LP.PastMemory(ins)
        compared = mism_text = mism_ann = mism_state = mism_obj = mism_vis = vis_counts_differ = 0
        examples = []
        for i, act in enumerate(actions):
            live = ost.frame_record_obj(env, obs, emap, omap)    # the overlay's per-step record (object record first)
            mem.update(live)
            mism_obj += live["obj"] != new["obj"][i]
            want_v = rec["records"][i]["vis"]
            mism_vis += any(T.visible(live, e) != T.visible(rec["records"][i], e) for e in want_v)
            vis_counts_differ += live["vis"] != want_v
            if i % 5 == 0:   # a chunk start of the runner
                state = np.r_[obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]
                mism_ann += json.dumps(live["ann"]) != want_ann[i]
                mism_state += not np.array_equal(np.asarray(state, dtype=np.float32), want_state[i])
                on = overlay.condition_text(LEVEL, ins, None, mem.entries())
                compared += 1
                if not (on == off[i] == rel_t[i]):
                    mism_text += 1
                    if len(examples) < 3:
                        examples.append({"frame": i, "online": on, "offline": off[i], "release": rel_t[i]})
            obs, _, _, _ = env.step(act.tolist())
        out.update(frames=len(actions), chunks=(len(actions) + 4) // 5, texts_compared=compared,
                   texts_with_an_entry=sum(1 for i in range(0, len(actions), 5) if not off[i].endswith(": none.")),
                   text_mismatches=mism_text, annotation_mismatches=mism_ann, state_mismatches=mism_state,
                   obj_mismatches=mism_obj, visibility_mismatches=mism_vis,
                   info_frames_with_other_mask_counts=vis_counts_differ, examples=examples,
                   ok=(mism_text == 0 and mism_ann == 0 and mism_state == 0 and mism_obj == 0 and mism_vis == 0
                       and compared > 0))
    except Exception as e:  # noqa: BLE001
        out.update(ok=False, error="%s: %s" % (type(e).__name__, e), traceback=traceback.format_exc()[-2000:])
    finally:
        if env is not None:
            env.close()
    return out


def help_lists_level():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(SCRIPTS), str(HERE)]))
    r = subprocess.run([sys.executable, str(OVERLAY), "--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       env=env, universal_newlines=True, timeout=300)
    text = " ".join(r.stdout.split())
    return r.returncode == 0 and LEVEL in text, r.stdout[-600:]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--replay", type=Path, default=ROOT / "logs/w8-20261017/libero/replay-cpu")
    p.add_argument("--objinfo", type=Path, default=OBJINFO)
    p.add_argument("--release", type=Path, default=RELEASE)
    p.add_argument("--per-task", type=int, default=1)
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--skip-release", action="store_true", help="tests only: no release tables (--release may be v5)")
    p.add_argument("--episodes", default="", help="corpus episode indices (tests); default: --per-task demos per task")
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    config = a.work / "libero-config"
    config.mkdir(exist_ok=True)
    lib = ROOT / "third_party/openpi/third_party/libero/libero/libero"
    (config / "config.yaml").write_text(json.dumps({"benchmark_root": str(lib), "bddl_files": str(lib / "bddl_files"),
                                                    "init_states": str(lib / "init_files"), "assets": str(lib / "assets"),
                                                    "datasets": str(a.work)}))
    help_ok, help_tail = help_lists_level()
    rows = {r["episode_index"]: r for r in json.loads(INDEX.read_text())["episodes"]}
    eps = sorted(json.loads((a.release / "episodes.json").read_text()), key=lambda e: e["start"])
    starts = {e["episode_index"]: e["start"] for e in eps}
    picked, per = [], {}
    for e in eps:
        if per.get(e["instruction"], 0) < a.per_task and (a.replay / ("episode_%06d.w8.json.gz" % e["episode_index"])
                                                          ).is_file():
            per[e["instruction"]] = per.get(e["instruction"], 0) + 1
            picked.append(e["episode_index"])
    if a.episodes:
        picked = [int(x) for x in a.episodes.split(",") if x]
    t0 = time.time()
    with ProcessPoolExecutor(a.procs, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [(rows[i], str(a.replay), str(a.objinfo), str(config), str(a.release), starts[i], a.skip_release)
                for i in picked]
        results = list(pool.map(audit_episode, jobs))
    for r in results:
        if not r.get("ok"):
            print("ISSUE", json.dumps({k: r.get(k) for k in ("episode_index", "error", "text_mismatches",
                                                              "annotation_mismatches", "state_mismatches", "obj_mismatches",
                                                              "visibility_mismatches", "examples")}))
    summary = {"level": LEVEL, "episodes": len(results), "tasks": len({r["instruction"] for r in results}),
               "ok": sum(bool(r.get("ok")) for r in results),
               "texts_compared": sum(r.get("texts_compared", 0) for r in results),
               "texts_with_an_entry": sum(r.get("texts_with_an_entry", 0) for r in results),
               "text_mismatches": sum(r.get("text_mismatches", 0) for r in results),
               "obj_mismatches": sum(r.get("obj_mismatches", 0) for r in results),
               "visibility_mismatches": sum(r.get("visibility_mismatches", 0) for r in results),
               "overlay_help_lists_level": help_ok, "overlay_help_tail": help_tail,
               "overlay_sha256": sha(OVERLAY), "release": str(a.release),
               "release_manifest_sha256": sha(a.release / "manifest.json"),
               "module_sha256": {n: sha(HERE / n) for n in ("ladder_text_past.py", "objinfo_tasks.py", "objinfo_state.py",
                                                            "w8_libero_state.py", "w8_libero_text.py")},
               "ladder_text_sha256": sha(SCRIPTS / "ladder_text.py"), "host": os.uname().nodename,
               "seconds": round(time.time() - t0), "results": results}
    summary["all_ok"] = summary["ok"] == summary["episodes"] > 0 and help_ok
    (a.work / "past-online-result.json").write_text(json.dumps(summary, indent=1))
    print("LADDER_PAST_ONLINE_%s %s" % ("PASS" if summary["all_ok"] else "FAIL",
                                        json.dumps({k: summary[k] for k in ("episodes", "tasks", "ok", "texts_compared",
                                                                            "texts_with_an_entry", "text_mismatches",
                                                                            "obj_mismatches", "visibility_mismatches",
                                                                            "overlay_help_lists_level", "seconds")})))
    return 0 if summary["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
