#!/usr/bin/env python3
"""Online-vs-offline audit of the w8 LIBERO texts (Context-for-VLA). Python 3.8 LIBERO sim runtime, CPU (OSMesa).

The online path is the LIBERO eval runner's (scripts/run_ladder_eval.py with the w8 text overlay):
at every chunk start it calls w8_libero_state.frame_record(env, obs, emap) on the live env and renders the level with
w8_libero_text.render. This audit drives exactly that call on an environment built the way the eval runner builds it
(openpi examples/libero main.py _get_libero_env: OffScreenRenderEnv(bddl, camera 256 x 256), env.seed, reset,
set_init_state, 10 settle steps with LIBERO_DUMMY_ACTION) -- with the demo's own initial state, seed 0 (the corpus
protocol) and the demo's own actions in 5-step chunks (the runner executes 5 of each 10-action chunk), and compares, at
every chunk start, the online texts with the offline replay record of the same frame (and the annotation / state with the
corpus). Writes <work>/libero-audit-result.json; exit 0 only if every compared chunk agrees.
  MUJOCO_GL=osmesa python w8_libero_audit.py --work <work-dir> [--per-task 1] [--procs 6]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import gzip
import hashlib
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import random
import sys
import time
import traceback

ROOT = Path(("$CVLA_ROOT").replace("$CVLA_ROOT", CVLA_ROOT))
HERE = Path(__file__).resolve().parent
INDEX = ROOT / "runs/preparation/posttrain-20260920/annotations-v1/episode-index.json"
RELEASE = ROOT / "datasets/ladder-20260926-v4"
CORPUS = ROOT / "datasets/libero_context_regenerated/20260920-v1"
LEVELS = ("ST", "STXY")


def audit_episode(job):
    row, replay_dir, config_dir, levels = job[:4]
    v5 = job[4] if len(job) > 4 else None   # ladder v5 (observed annotations): {'release', 'start', 'levels'}
    os.environ.update(MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa", LP_NUM_THREADS="1",
                      LIBERO_CONFIG_PATH=str(config_dir))
    libero = ROOT / "third_party/openpi/third_party/libero/libero/libero"
    sys.path.insert(0, str(libero.parent.parent))
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(HERE))
    out = {"episode_index": row["episode_index"], "instruction": row["instruction"]}
    env = None
    try:
        import h5py
        import numpy as np
        from libero.libero.envs import OffScreenRenderEnv
        from robosuite.utils.transform_utils import quat2axisangle
        import w8_libero_state as st
        import w8_libero_text as T
        motion = None
        if "MOT" in levels:
            import w8_libero_motion as motion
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
        rec = json.loads(gzip.decompress((Path(replay_dir) / ("episode_%06d.w8.json.gz" % row["episode_index"])).read_bytes()))
        if v5:
            import ladder_text as lt
            import w8_libero_obs as O
            rel = Path(v5["release"])
            st_rows = np.load(rel / "state.npy", mmap_mode="r")[v5["start"]:v5["start"] + len(rec["records"])]
            off_v5 = O.episode_texts(row["instruction"], rec["records"], [[float(v) for v in r[:3]] for r in st_rows],
                                     levels=v5["levels"])
            rel_v5 = {}
            for lv in v5["levels"]:
                strings = json.loads((rel / ("prompts-%s.json" % lv)).read_text())
                index = np.load(rel / ("prompts-%s.npy" % lv), mmap_mode="r")
                rel_v5[lv] = [strings[int(index[v5["start"] + k])] for k in range(len(rec["records"]))]
            mem = O.ObservedMemory(row["instruction"])
        random.seed(0)
        np.random.seed(0)
        env = OffScreenRenderEnv(bddl_file_name=str(libero / "bddl_files" / row["suite"] / row["bddl"]),
                                 camera_heights=256, camera_widths=256)
        env.seed(0)
        env.reset()
        obs = env.set_init_state(initial)
        for _ in range(10):
            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
        emap = None
        compared = mism_text = mism_ann = mism_state = 0
        examples = []
        for i, act in enumerate(actions):
            live = None
            if v5:   # the v5 overlay: one memory update per frame
                emap = emap or st.EntityMap(env)
                live = st.frame_record(env, obs, emap)
                mem.update(live)
            if i % 5 == 0:   # a chunk start of the runner
                emap = emap or st.EntityMap(env)
                live = live or st.frame_record(env, obs, emap)
                state = np.r_[obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]
                mism_ann += json.dumps(live["ann"]) != want_ann[i]
                mism_state += not np.array_equal(np.asarray(state, dtype=np.float32), want_state[i])
                for lv in levels:
                    on = T.render(lv, row["instruction"], live, motion=motion)
                    off = T.render(lv, row["instruction"], rec["records"][i], motion=motion)
                    compared += 1
                    if on != off:
                        mism_text += 1
                        if len(examples) < 3:
                            examples.append({"frame": i, "level": lv, "online": on, "offline": off})
                if v5:
                    eef32 = [float(v) for v in np.asarray(obs["robot0_eef_pos"], dtype=np.float32)]
                    ann = mem.annotation(live, eef32, live["eef_world"])
                    for lv in v5["levels"]:
                        on = lt.render(lv, row["instruction"], ann)
                        compared += 1
                        if not (on == off_v5[lv][i] == rel_v5[lv][i]):
                            mism_text += 1
                            if len(examples) < 3:
                                examples.append({"frame": i, "level": lv, "online": on, "offline": off_v5[lv][i],
                                                 "release": rel_v5[lv][i]})
            obs, _, _, _ = env.step(act.tolist())
        out.update(frames=len(actions), chunks=(len(actions) + 4) // 5, texts_compared=compared,
                   text_mismatches=mism_text, annotation_mismatches=mism_ann, state_mismatches=mism_state,
                   examples=examples, ok=(mism_text == 0 and mism_ann == 0 and mism_state == 0 and compared > 0))
    except Exception as e:  # noqa: BLE001
        out.update(ok=False, error="%s: %s" % (type(e).__name__, e), traceback=traceback.format_exc()[-2000:])
    finally:
        if env is not None:
            env.close()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--replay", type=Path, default=ROOT / "logs/w8-20261017/libero/replay")
    p.add_argument("--per-task", type=int, default=1)
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--levels", default=",".join(LEVELS))
    p.add_argument("--episodes", default="", help="corpus episode indices (tests); default: --per-task demos per task")
    p.add_argument("--v5-release", type=Path, help="also audit the ladder v5 levels against this release")
    p.add_argument("--v5-levels", default="L4,L5,UPM,A1,A2,A3")
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    config = a.work / "libero-config"
    config.mkdir(exist_ok=True)
    lib = ROOT / "third_party/openpi/third_party/libero/libero/libero"
    (config / "config.yaml").write_text(json.dumps({"benchmark_root": str(lib), "bddl_files": str(lib / "bddl_files"),
                                                    "init_states": str(lib / "init_files"), "assets": str(lib / "assets"),
                                                    "datasets": str(a.work)}))
    rows = {r["episode_index"]: r for r in json.loads(INDEX.read_text())["episodes"]}
    picked, per = [], {}
    for e in sorted(json.loads((RELEASE / "episodes.json").read_text()), key=lambda e: e["start"]):
        if per.get(e["instruction"], 0) < a.per_task:
            per[e["instruction"]] = per.get(e["instruction"], 0) + 1
            picked.append(e["episode_index"])
    if a.episodes:
        picked = [int(x) for x in a.episodes.split(",") if x]
    levels = tuple(x for x in a.levels.split(",") if x)
    t0 = time.time()
    with ProcessPoolExecutor(a.procs, mp_context=multiprocessing.get_context("spawn")) as pool:
        starts = {e["episode_index"]: e["start"] for e in json.loads((RELEASE / "episodes.json").read_text())}
        v5l = tuple(x for x in a.v5_levels.split(",") if x)
        jobs = [(rows[i], str(a.replay), str(config), levels) + ((
            {"release": str(a.v5_release), "start": starts[i], "levels": v5l},) if a.v5_release else ()) for i in picked]
        results = list(pool.map(audit_episode, jobs))
    for r in results:
        if not r.get("ok"):
            print("ISSUE", json.dumps({k: r.get(k) for k in ("episode_index", "error", "text_mismatches",
                                                              "annotation_mismatches", "state_mismatches", "examples")}))
    summary = {"levels": list(levels), "episodes": len(results), "tasks": len(per), "ok": sum(bool(r.get("ok")) for r in results),
               "texts_compared": sum(r.get("texts_compared", 0) for r in results),
               "text_mismatches": sum(r.get("text_mismatches", 0) for r in results),
               "w8_libero_state_sha256": hashlib.sha256((HERE / "w8_libero_state.py").read_bytes()).hexdigest(),
               "w8_libero_text_sha256": hashlib.sha256((HERE / "w8_libero_text.py").read_bytes()).hexdigest(),
               "w8_libero_obs_sha256": hashlib.sha256((HERE / "w8_libero_obs.py").read_bytes()).hexdigest(),
               "v5_release": str(a.v5_release) if a.v5_release else None,
               "seconds": round(time.time() - t0), "results": results}
    summary["all_ok"] = summary["ok"] == summary["episodes"]
    (a.work / "libero-audit-result.json").write_text(json.dumps(summary, indent=1))
    print("W8_LIBERO_AUDIT_%s %s" % ("PASS" if summary["all_ok"] else "FAIL",
                                     json.dumps({k: summary[k] for k in ("episodes", "tasks", "ok", "texts_compared",
                                                                         "text_mismatches", "seconds")})))
    return 0 if summary["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
