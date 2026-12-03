#!/usr/bin/env python3
"""Replay RoboCasa365 target demos through robocasa_context (sim venv; CPU; no rendering).

Offline pass (training text): load the demo's MJCF + ep_meta + states[0] with robocasa's own playback reset_to,
then for every frame set_state(states[t]) -> forward -> env.update_state() (the fixture hooks the live env runs
in _post_action) -> EpisodeContext.observe(env).  Online audit: the same EpisodeContext on a closed-loop replay of
the demo's actions through env.step (the evaluation code path), compared frame by frame with the offline text.
Also scores the detector against the dataset's per-frame subtask annotation (never used to make text).

CLI:  robocasa_replay.py --dataset-dir D --episodes 0,1 --out DIR [--online-audit] [--max-frames N]
Shard mode is driven by the release builder.
"""
import argparse
import hashlib
import json
import os
import pathlib
import sys
import time
import traceback

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import robocasa_context as rc  # noqa: E402

STAGE_KIND = {"pick": "pick", "place": "place", "execute": "execute", "press": "execute", "wait": "execute",
              "tilt": "move", "navigate": None, "done": None}


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def open_env(dataset_dir):
    import robocasa  # noqa: F401
    import robocasa.utils.lerobot_utils as LU
    import robosuite
    meta = LU.get_env_metadata(pathlib.Path(dataset_dir))
    kw = dict(meta["env_kwargs"])
    kw["env_name"] = meta["env_name"]
    kw.update(has_renderer=False, renderer="mjviewer", has_offscreen_renderer=False, use_camera_obs=False,
              ignore_done=True)  # demos can be longer than the env's default horizon; physics unaffected
    return robosuite.make(**kw), meta["env_name"]


def restore_task_attributes(env, ep_meta):
    """Task attributes that are only set while sampling a new scene (_get_obj_cfgs), which reset_to skips, but that
    env.step's reward/success check reads (the online audit steps the env). RecycleBottlesByType.choice is the
    mystery bottle's object group ("alcohol" / "bottled_water")."""
    if type(env).__name__ == "RecycleBottlesByType":
        for cfg in ep_meta.get("object_cfgs", []):
            if cfg.get("name") == "mystery_middle" and cfg.get("obj_groups"):
                env.choice = cfg["obj_groups"]


def load_demo(env, dataset_dir, ep):
    import robocasa.utils.lerobot_utils as LU
    from robocasa.scripts.dataset_scripts.playback_dataset import reset_to
    D = pathlib.Path(dataset_dir)
    states = LU.get_episode_states(D, ep)
    ep_meta = LU.get_episode_meta(D, ep)
    reset_to(env, {"model": LU.get_episode_model_xml(D, ep), "ep_meta": json.dumps(ep_meta), "states": states[0]})
    restore_task_attributes(env, ep_meta)
    return states, ep_meta


def annotation(dataset_dir, ep):
    import pandas as pd
    D = pathlib.Path(dataset_dir)
    texts = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in open(D / "meta" / "tasks.jsonl")}
    df = pd.read_parquet(D / "data" / "chunk-000" / ("episode_%06d.parquet" % ep),
                         columns=["subtask_idx", "annotation.human.subtask", "annotation.human.subtask_stage",
                                  "annotation.human.subtask_name", "annotation.human.task_description"])
    idx = df["subtask_idx"].to_numpy()
    segs, start = [], 0
    for i in range(1, len(idx) + 1):
        if i == len(idx) or idx[i] != idx[start]:
            r = df.iloc[start]
            segs.append({"start": int(start), "end": int(i - 1), "stage": texts[int(r["annotation.human.subtask_stage"])],
                         "skill": texts[int(r["annotation.human.subtask_name"])],
                         "text": texts[int(r["annotation.human.subtask"])]})
            start = i
    instruction = texts[int(df["annotation.human.task_description"].iloc[0])]
    return segs, instruction, len(idx)


def agreement(events, segs, frames):
    """Completed-subtask counts per frame: annotation (non-navigation segments, completed when the next segment
    starts) vs detector events of the matching kinds; plus ordered boundary offsets per kind."""
    kinds = ("pick", "place", "execute", "move")
    ann_done = {k: [] for k in kinds}
    for i, s in enumerate(segs[:-1]):
        k = STAGE_KIND.get(s["stage"])
        if k:
            ann_done[k].append(segs[i + 1]["start"])
    det = {k: [e["t"] for e in events if e["kind"] == k] for k in kinds}
    A = np.zeros(frames, np.int32)
    Dn = np.zeros(frames, np.int32)
    out = {"per_kind": {}}
    for k in kinds:
        a = np.zeros(frames, np.int32)
        d = np.zeros(frames, np.int32)
        for b in ann_done[k]:
            a[b:] += 1
        for t in det[k]:
            d[min(t, frames - 1):] += 1
        A += a
        Dn += d
        pairs = list(zip(ann_done[k], det[k]))
        out["per_kind"][k] = {"annotated": len(ann_done[k]), "detected": len(det[k]),
                              "frame_agreement": float(np.mean(a == d)),
                              "offsets": [int(dt - bt) for bt, dt in pairs]}
    out["frame_agreement"] = float(np.mean(A == Dn))
    out["final_counts"] = {"annotated": int(A[-1]), "detected": int(Dn[-1])}
    return out


def set_recorded(env, state):
    """Recorded post-step state -> fixture hooks the live env runs in _post_action -> recorded state again.

    update_state() advances the fixtures' python-side state (microwave/coffee flags, toaster timers) from the
    recorded contacts; some hooks also drive joints (the toaster holds its lever down), so the recorded state is
    restored afterwards: the detector always sees exactly the recorded simulator state."""
    env.sim.set_state_from_flattened(state)
    env.sim.forward()
    env.update_state()
    env.sim.set_state_from_flattened(state)
    env.sim.forward()


def replay_offline(env, dataset_dir, ep, max_frames=0, trace=False):
    t0 = time.perf_counter()
    states, ep_meta = load_demo(env, dataset_dir, ep)
    load_s = time.perf_counter() - t0
    segs, instruction, frames = annotation(dataset_dir, ep)
    if len(states) != frames:
        raise ValueError("states.npz has %d frames, parquet %d" % (len(states), frames))
    T = min(frames, max_frames) if max_frames else frames
    t0 = time.perf_counter()
    ctx = rc.EpisodeContext(env, ep_meta.get("lang", instruction))
    prog, mem = [], []
    rows = [] if trace else None
    for t in range(T):
        if t > 0:
            set_recorded(env, states[t])
        else:  # reset_to already ran the hooks for states[0]; restore the recorded state as for every frame
            env.sim.set_state_from_flattened(states[0])
            env.sim.forward()
        row = ctx.observe(env)
        f = ctx.fields()
        prog.append(f["progress"])
        mem.append(f["memory"])
        if trace:
            rows.append({"objects": {o: {k: (round(float(v[2]), 4) if k == "pos" else v) for k, v in r.items()
                                         if k != "held_contacts"} for o, r in row["objects"].items()},
                         "fixtures": row["fixtures"]})
    frames_s = time.perf_counter() - t0
    return {"instruction": ctx.instruction, "annotation_instruction": instruction, "frames": T, "progress": prog,
            "memory": mem, "events": ctx.events, "segments": segs,
            "agreement": agreement(ctx.events, segs, T) if T == frames else None, "trace": rows,
            "spec": {"objects": ctx.spec.lang, "fixtures": ctx.spec.fx_lang,
                     "features": ctx.spec.features, "containers": sorted(ctx.spec.containers)},
            "timing": {"load_s": round(load_s, 2), "frames_s": round(frames_s, 2),
                       "ms_per_frame": round(1000 * frames_s / max(1, T), 3)}}


def replay_online(env, dataset_dir, ep, max_frames=0, teacher_forced=True):
    """The evaluation code path on the demo: EpisodeContext observing after every env.step(action_t).

    teacher_forced: before every step the recorded state s_t is put back, so step t goes s_t -> ~s_{t+1} and the
    comparison with the offline text isolates the generator (online hooks, post-step derived state) from long-
    horizon physics drift.  Otherwise the actions run closed loop from s_0 (drift included)."""
    import robocasa.utils.lerobot_utils as LU
    states, ep_meta = load_demo(env, dataset_dir, ep)
    actions = LU.get_episode_actions(pathlib.Path(dataset_dir), ep)
    T = min(len(actions), max_frames) if max_frames else len(actions)
    env.sim.set_state_from_flattened(states[0])
    env.sim.forward()
    ctx = rc.EpisodeContext(env, ep_meta.get("lang", ""))
    prog, mem = [], []
    ctx.observe(env)
    f = ctx.fields()
    prog.append(f["progress"])
    mem.append(f["memory"])
    for t in range(T - 1):
        if teacher_forced:
            env.sim.set_state_from_flattened(states[t])
            env.sim.forward()
        env.step(actions[t])
        ctx.observe(env)
        f = ctx.fields()
        prog.append(f["progress"])
        mem.append(f["memory"])
    return {"progress": prog, "memory": mem, "events": ctx.events, "success": bool(env._check_success())}


def policy_state_at(env, state):
    """16-d policy-order state computed by the env's observables at a recorded sim state (alignment sample)."""
    env.sim.set_state_from_flattened(state)
    env.sim.forward()
    obs = env._get_observations(force_update=True)
    return np.concatenate([np.asarray(obs[k], dtype=np.float64).reshape(-1) for k in (
        "robot0_base_to_eef_pos", "robot0_base_to_eef_quat", "robot0_base_pos", "robot0_base_quat",
        "robot0_gripper_qpos")])


def video_means(dataset_dir, ep, frames):
    import av
    D = pathlib.Path(dataset_dir)
    out = {}
    for cam in ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"):
        path = D / "videos" / "chunk-000" / ("observation.images." + cam) / ("episode_%06d.mp4" % ep)
        want, got = set(frames), {}
        with av.open(str(path)) as c:
            for i, fr in enumerate(c.decode(video=0)):
                if i in want:
                    got[i] = fr.to_ndarray(format="rgb24").reshape(-1, 3).mean(0).tolist()
                if i >= max(frames):
                    break
        out[cam.replace("robot0_", "")] = got
    return {f: {cam: out[cam][f] for cam in out} for f in frames}


POLICY_FROM_RAW = (7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15)


def on_text(row, field, frame):
    tab = row["online_fields"][field]
    return tab["strings"][tab["index"][frame]]


def compact(strings):
    table, index = [], []
    pos = {}
    for s in strings:
        if s not in pos:
            pos[s] = len(table)
            table.append(s)
        index.append(pos[s])
    return {"strings": table, "index": index}


def process_episode(env, dataset_dir, ep, online_audit=False, max_frames=0, trace=False):
    D = pathlib.Path(dataset_dir)
    started = time.perf_counter()
    rec = replay_offline(env, D, ep, max_frames, trace)
    row = {"episode": ep, "dataset_dir": str(D), "task": None, "context_version": rc.VERSION,
           "instruction": rec["instruction"], "annotation_instruction": rec["annotation_instruction"],
           "frames": rec["frames"], "progress": compact(rec["progress"]), "memory": compact(rec["memory"]),
           "events": rec["events"], "segments": rec["segments"], "agreement": rec["agreement"], "spec": rec["spec"],
           "timing": rec["timing"], "trace": rec["trace"],
           "hashes": {name: sha_file(p) for name, p in (
               ("states.npz", D / "extras" / ("episode_%06d" % ep) / "states.npz"),
               ("ep_meta.json", D / "extras" / ("episode_%06d" % ep) / "ep_meta.json"),
               ("model.xml.gz", D / "extras" / ("episode_%06d" % ep) / "model.xml.gz"),
               ("parquet", D / "data" / "chunk-000" / ("episode_%06d.parquet" % ep)))}}
    import pandas as pd
    for cam in ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"):
        v = D / "videos" / "chunk-000" / ("observation.images." + cam) / ("episode_%06d.mp4" % ep)
        row["hashes"]["video:" + cam] = {"sha256": sha_file(v), "bytes": v.stat().st_size}
    if online_audit:
        for mode in ("teacher_forced", "closed_loop"):
            t0 = time.perf_counter()
            on = replay_online(env, D, ep, max_frames, teacher_forced=(mode == "teacher_forced"))
            n = min(len(on["progress"]), rec["frames"])
            p_eq = [on["progress"][t] == rec["progress"][t] for t in range(n)]
            m_eq = [on["memory"][t] == rec["memory"][t] for t in range(n)]
            row["online_audit_" + mode] = {
                "frames": n, "progress_agreement": float(np.mean(p_eq)), "memory_agreement": float(np.mean(m_eq)),
                "both_agreement": float(np.mean([a and b for a, b in zip(p_eq, m_eq)])),
                "online_success": on["success"], "online_events": len(on["events"]),
                "offline_events": len(rec["events"]), "seconds": round(time.perf_counter() - t0, 1),
                "first_mismatch": next((t for t in range(n) if not (p_eq[t] and m_eq[t])), None)}
            if mode == "teacher_forced":
                row["online_fields"] = {"progress": compact(on["progress"]), "memory": compact(on["memory"])}
        row["online_audit"] = row["online_audit_teacher_forced"]
        # alignment sample: frames 0, T/3, 2T/3, T-1 with the online (teacher-forced env.step) fields next to the
        # offline ones, the recorded state (parquet, policy order), the env observables at the recorded sim state,
        # and the mean RGB of the official video frames
        import robocasa.utils.lerobot_utils as LU
        states = LU.get_episode_states(D, ep)
        df = pd.read_parquet(D / "data" / "chunk-000" / ("episode_%06d.parquet" % ep), columns=["observation.state"])
        sample = []
        T = rec["frames"]
        frames = sorted({0, T // 3, (2 * T) // 3, T - 1})
        means = video_means(D, ep, frames)
        for f in frames:
            st = policy_state_at(env, states[f])
            recorded = np.asarray(df["observation.state"].iloc[f], dtype=np.float64)[list(POLICY_FROM_RAW)]
            sample.append({"frame": f, "state_parquet": recorded.tolist(), "state_sim": st.tolist(),
                           "state_sim_max_abs_diff": float(np.max(np.abs(st - recorded))),
                           "progress_online": on_text(row, "progress", f), "memory_online": on_text(row, "memory", f),
                           "progress_offline": rec["progress"][f], "memory_offline": rec["memory"][f],
                           "image_mean_rgb": means[f]})
        row["alignment_sample"] = sample
    row["wall_s"] = round(time.perf_counter() - started, 2)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-dir", type=pathlib.Path, required=True)
    p.add_argument("--episodes", default="0")
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--online-audit", action="store_true")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--trace", action="store_true", help="store per-frame predicates (calibration only)")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    env, task = open_env(a.dataset_dir)
    for ep in [int(x) for x in a.episodes.split(",")]:
        try:
            row = process_episode(env, a.dataset_dir, ep, a.online_audit, a.max_frames, a.trace)
            row["task"] = task
        except Exception as exc:  # noqa: BLE001
            row = {"episode": ep, "task": task, "error": repr(exc), "traceback": traceback.format_exc()[-3000:]}
        path = a.out / ("%s_ep%04d.json" % (task, ep))
        path.write_text(json.dumps(row, default=str) + "\n")
        ag = row.get("agreement") or {}
        print("EPISODE", json.dumps({"task": task, "ep": ep, "error": row.get("error"), "frames": row.get("frames"),
                                     "frame_agreement": ag.get("frame_agreement"), "final": ag.get("final_counts"),
                                     "timing": row.get("timing"), "online": row.get("online_audit")}), flush=True)


if __name__ == "__main__":
    main()
