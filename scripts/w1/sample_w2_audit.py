#!/usr/bin/env python3
"""Sample online-vs-offline audit for the wave-2 additions (the project notes section 13), sim venv,
CPU, NO RENDERING (robocasa_replay.open_env: has_offscreen_renderer=False, same as the W1 consistency audit).

For each (task, episode) in SAMPLE, replays the demo teacher-forced (put the recorded state back, env.step, the
evaluation code path -- robocasa_replay.replay_online's own method) while:
  * feeding the resulting per-frame progress/memory text into an ONLINE DoseTracker/KV renderer and comparing it,
    frame by frame, with an OFFLINE DoseTracker/KV renderer fed by the release's stored per-frame text (same
    episode_id, so the per-episode reveal subset is identical if the underlying text is) -- this is the direct
    online-vs-offline agreement audit for D0/D25/D50/D100 and I+PM-KV;
  * feeding (ctx, row, success) into a fresh SubtaskTracker and comparing its predicted category/object with the
    dataset's own per-frame annotation (subtask_stage / the object named in annotation.human.subtask) -- the
    online-vs-offline agreement audit for C / C+PM (see robocasa_context.py's module docstring for why this one
    is a genuine two-estimator comparison rather than one detector scored both ways).

Usage: <sim venv python> sample_w2_audit.py [--out FILE]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import robocasa_context as rc  # noqa: E402
import robocasa_replay as rr  # noqa: E402

ROOT = pathlib.Path(("$CVLA_ROOT").replace("$CVLA_ROOT", CVLA_ROOT))
W1_WORK = ROOT / "datasets/w1-robocasa-20260929-work"
DATASETS = ROOT / "datasets/robocasa365-target/v1.0/target/composite"

# A fixed, documented small sample: the plan's rank-0 (first) validation demo of each task (the same demo the W1
# online consistency audit used, per the project notes section 12.9), for a spread of task shapes:
# simple 2-object pick/place, doors, water, burners, long/many-repeat tasks and one task with the known "pot"
# substring defect (section 12.12), so the sample is not all one kind of task.
SAMPLE = [
    ("StackBowlsCabinet", 0), ("WashLettuce", 0), ("LoadDishwasher", 0), ("SteamInMicrowave", 0),
    ("RinseSinkBasin", 0), ("ScrubCuttingBoard", 0), ("PackIdenticalLunches", 0), ("GetToastedBread", 0),
    ("StoreLeftoversInBowl", 0), ("HeatKebabSandwich", 0),
]

STAGE_OF = rc.STAGE_OF


def dataset_dir_for(task):
    hits = sorted((DATASETS / task).glob("*/lerobot"))
    if not hits:
        raise SystemExit("no dataset dir for %s" % task)
    return hits[0]


def audit_one(task, ep):
    d_dir = dataset_dir_for(task)
    env, _ = rr.open_env(d_dir)
    try:
        episode_id = "%s-%06d" % (task, ep)
        replay = json.loads((W1_WORK / "replay" / task / ("ep%06d.json" % ep)).read_text())
        lang = replay["spec"]["objects"]
        prog_s, prog_i = replay["progress"]["strings"], replay["progress"]["index"]
        mem_s, mem_i = replay["memory"]["strings"], replay["memory"]["index"]
        segs, instruction, n_frames = rr.annotation(d_dir, ep)
        stage_lookup = rc.offline_subtask_lookup(segs)

        import robocasa.utils.lerobot_utils as LU
        states, ep_meta = rr.load_demo(env, d_dir, ep)
        actions = LU.get_episode_actions(d_dir, ep)
        T = min(len(actions), replay["frames"], n_frames)

        env.sim.set_state_from_flattened(states[0])
        env.sim.forward()
        ctx = rc.EpisodeContext(env, ep_meta.get("lang", instruction))
        tr_on = rc.DoseTracker(episode_id, lang)
        tr_off = rc.DoseTracker(episode_id, lang)
        sub_on = rc.SubtaskTracker()

        def compare_frame(frame, row, success):
            f = ctx.fields()
            p_off, m_off = prog_s[prog_i[frame]], mem_s[mem_i[frame]]
            tr_on.update(f["progress"], f["memory"])
            tr_off.update(p_off, m_off)
            sub_text = sub_on.update(ctx, row, success)
            ann_text, ann_stage = stage_lookup.get(frame, (rc.NONE, "other"))
            pred_cat, ann_cat = STAGE_OF.get(sub_on.stage), STAGE_OF.get(ann_stage)
            dose_eq = {c: tr_on.masked_fields(c) == tr_off.masked_fields(c) for c in rc.DOSE_CONDITIONS}
            kv_on = rc.render_kv_field(f["progress"]) + "|" + rc.render_kv_field(f["memory"])
            kv_off = rc.render_kv_field(p_off) + "|" + rc.render_kv_field(m_off)
            return {"frame": frame, "prog_eq": f["progress"] == p_off, "mem_eq": f["memory"] == m_off,
                    "dose_eq": dose_eq, "kv_eq": kv_on == kv_off,
                    "subtask_online": sub_text, "subtask_online_stage": sub_on.stage, "subtask_online_object": sub_on.object,
                    "annotation_text": ann_text, "annotation_stage": ann_stage,
                    "cat_pred": pred_cat, "cat_ann": ann_cat, "excluded": ann_cat is None,
                    "cat_eq": (pred_cat == ann_cat) if ann_cat is not None else None}

        rows = [compare_frame(0, ctx.observe(env), bool(env._check_success()))]
        for t in range(T - 1):
            env.sim.set_state_from_flattened(states[t])
            env.sim.forward()
            env.step(actions[t])
            row = ctx.observe(env)
            success = bool(env._check_success())
            rows.append(compare_frame(t + 1, row, success))
        return rows
    finally:
        env.close()


def summarize(all_rows):
    n = len(all_rows)
    out = {"frames": n}
    out["progress_agreement"] = sum(r["prog_eq"] for r in all_rows) / n
    out["memory_agreement"] = sum(r["mem_eq"] for r in all_rows) / n
    out["kv_agreement"] = sum(r["kv_eq"] for r in all_rows) / n
    for c in rc.DOSE_CONDITIONS:
        out["dose_%s_agreement" % c] = sum(r["dose_eq"][c] for r in all_rows) / n
    included = [r for r in all_rows if not r["excluded"]]
    out["c_frames_excluded_navigate_execute_press_wait_tilt"] = n - len(included)
    out["c_frames_excluded_fraction"] = (n - len(included)) / n
    if included:
        out["c_category_agreement"] = sum(bool(r["cat_eq"]) for r in included) / len(included)
        both_pp = [r for r in included if r["cat_ann"] in ("pick", "place") and r["cat_pred"] in ("pick", "place")]
        out["c_category_pick_place_frames"] = len(both_pp)
    stage_counts = collections.Counter(r["annotation_stage"] for r in all_rows)
    out["annotation_stage_distribution"] = dict(stage_counts)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("/tmp/context-vla-w2-dev/w2-audit-sample.json"))
    p.add_argument("--tasks", nargs="*", default=None)
    a = p.parse_args()
    sample = SAMPLE if not a.tasks else [(t, e) for t, e in SAMPLE if t in a.tasks]
    all_rows, per_task = [], {}
    t0 = time.time()
    for task, ep in sample:
        ts = time.time()
        rows = audit_one(task, ep)
        per_task[task] = summarize(rows)
        per_task[task]["episode"] = ep
        per_task[task]["wall_s"] = round(time.time() - ts, 1)
        all_rows += rows
        print("DONE %s ep%d: %d frames in %.1fs; c_category_agreement=%s progress_agreement=%s"
              % (task, ep, len(rows), per_task[task]["wall_s"], per_task[task].get("c_category_agreement"),
                 per_task[task]["progress_agreement"]), flush=True)
    overall = summarize(all_rows)
    out = {"sample": sample, "per_task": per_task, "overall": overall, "wall_s": round(time.time() - t0, 1)}
    a.out.write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps(overall, indent=1))
    print("written to", a.out)


if __name__ == "__main__":
    main()
