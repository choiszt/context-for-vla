#!/usr/bin/env python3
"""Build the wave-1 RoboCasa365 release datasets/w1-robocasa-20260929/ (spec wave1-data-spec-2026-09-29 section 2).

Three steps (the middle one is the only expensive one and runs sharded on workers):
  plan          list the 32 target composite datasets and their demos; roles (5 validation demos per task),
                nested subsets d025 in d100 by a fixed per-task hash order; shard assignment balanced by estimated
                replay cost; 2 online-audit demos per task.  -> <work>/plan.json
  replay-shard  for the demos of one shard (process pool): replay stored states through robocasa_context
                (offline text), score it against the per-frame subtask annotation, and for audit demos also run
                the closed-loop action replay (online text).  -> <work>/replay/<task>/epNNNNNN.json (resumable)
  status        per-shard progress (done / error / missing); --delete-errors lets a rerun retry failed demos
  assemble      read all per-demo outputs + the official parquet state/action; write episodes.json, state/action
                copies (policy order), prompts-<cond>.json/.npy for I, I+M, I+P, I+PM, N, files.json,
                alignment-sample.json (rows whose online text differs from the table carry
                "texts_equal_offline": false), norm-zscore.json (per-subset z-score reference over training frames
                only; the training bundle recomputes its own stats) and manifest.json (source hashes, code version,
                token audit, annotation agreement, online/offline agreement).  The official LeRobot videos are
                referenced relative to data_root (= the w1_videopack pack root, so the per-task video tars extract to
                exactly these paths), never re-encoded.
Contract: scripts/w1/w1_data.py docstring and the project notes section 8; check the finished
release with w1_checks.check_release (see the project notes section 12).
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import concurrent.futures as cf
import datetime
import glob
import hashlib
import json
import math
import os
import pathlib
import sys
import time
import traceback

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = pathlib.Path(("$CVLA_ROOT").replace("$CVLA_ROOT", CVLA_ROOT))
DATASETS = ROOT / "datasets/robocasa365-target/v1.0/target/composite"
RELEASE = ROOT / "datasets/w1-robocasa-20260929"
WORK = ROOT / "datasets/w1-robocasa-20260929-work"
TOKENIZER = ROOT / "cache/big_vision/paligemma_tokenizer.model"
VALIDATION_PER_TASK = 5
AUDIT_PER_TASK = 2
SUBSETS = (("d025", 0.25), ("d100", 1.0))
EST_LOAD_S, EST_FRAME_S, EST_STEP_S = 20.0, 0.0096, 0.055   # dev host 2026-09-29: 64 demos, 2 processes
RAW_STATE_TO_POLICY = (7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15)
RAW_ACTION_TO_POLICY = (5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4)
COMPOSITE_SEEN = ["DeliverStraw", "GetToastedBread", "KettleBoiling", "LoadDishwasher", "PackIdenticalLunches",
                  "PreSoakPan", "PrepareCoffee", "RinseSinkBasin", "ScrubCuttingBoard", "SearingMeat",
                  "SetUpCuttingStation", "StackBowlsCabinet", "SteamInMicrowave", "StirVegetables",
                  "StoreLeftoversInBowl", "WashLettuce"]


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("%s.tmp%d" % (path.name, os.getpid()))
    tmp.write_text(text)
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ plan
def cmd_plan(a):
    episodes = []
    for d in sorted(glob.glob(str(DATASETS / "*/*/lerobot"))):
        task = d.split("/")[-3]
        if a.tasks and task not in a.tasks:
            continue
        rows = [json.loads(l) for l in open(pathlib.Path(d) / "meta" / "episodes.jsonl")]
        if a.limit_per_task:   # tests only: the first N demos of the task (roles then follow their hash order)
            rows = [r for r in rows if r["episode_index"] < a.limit_per_task]
        ranked = sorted(rows, key=lambda r: sha_bytes(("w1-robocasa-20260929|%s|%d" % (task, r["episode_index"])).encode()))
        n_val = VALIDATION_PER_TASK
        train = ranked[n_val:]
        cut = {name: math.ceil(frac * len(train)) for name, frac in SUBSETS}
        for rank, r in enumerate(ranked):
            role = "validation" if rank < n_val else "train"
            subsets = [] if role == "validation" else [name for name, _ in SUBSETS if rank - n_val < cut[name]]
            episodes.append({"id": "robocasa/%s/ep%06d" % (task, r["episode_index"]), "task": task,
                             "task_set": "composite_seen" if task in COMPOSITE_SEEN else "composite_unseen",
                             "dataset_dir": d, "episode_index": int(r["episode_index"]), "length": int(r["length"]),
                             "hash_rank": rank, "role": role, "subsets": subsets,
                             "online_audit": rank < AUDIT_PER_TASK})
    # balance shards by estimated cost; keep each task's demos together inside a worker for env reuse
    cost = lambda e: EST_LOAD_S + e["length"] * EST_FRAME_S + (2 * (EST_LOAD_S + e["length"] * EST_STEP_S) if e["online_audit"] else 0)  # noqa: E731
    load = [0.0] * a.shards
    for e in sorted(episodes, key=cost, reverse=True):
        k = int(np.argmin(load))
        e["shard"] = k
        load[k] += cost(e)
    plan = {"created": utc_now(), "version": "w1-robocasa-release-v1", "datasets_root": str(DATASETS),
            "test_subset": {"tasks": a.tasks, "limit_per_task": a.limit_per_task} if (a.tasks or a.limit_per_task) else None,
            "validation_per_task": VALIDATION_PER_TASK, "subsets": dict(SUBSETS), "audit_per_task": AUDIT_PER_TASK,
            "shards": a.shards, "estimated_cpu_hours_per_shard": [round(x / 3600, 2) for x in load],
            "estimate_model": {"load_s": EST_LOAD_S, "frame_s": EST_FRAME_S, "online_step_s": EST_STEP_S},
            "tasks": sorted({e["task"] for e in episodes}), "episodes": episodes}
    out = a.work / "plan.json"
    atomic_write(out, json.dumps(plan, indent=0) + "\n")
    print(json.dumps({"plan": str(out), "episodes": len(episodes), "tasks": len(plan["tasks"]),
                      "frames": sum(e["length"] for e in episodes),
                      "cpu_hours_total": round(sum(load) / 3600, 1),
                      "cpu_hours_per_shard_max": round(max(load) / 3600, 2)}))


# ------------------------------------------------------------------------------------------------ replay
def _replay_list(items, out_dir, deadline):
    """Worker process: replay a list of demos (grouped by task, one env per task)."""
    import robocasa_replay as rr
    done = collections.Counter()
    env = None
    env_task = None
    for e in items:
        path = pathlib.Path(out_dir) / e["task"] / ("ep%06d.json" % e["episode_index"])
        if path.exists():
            done["skipped"] += 1
            continue
        if deadline and time.time() > deadline:
            done["deadline"] += 1
            continue
        try:
            if env_task != e["task"]:
                if env is not None:
                    env.close()
                env, _ = rr.open_env(e["dataset_dir"])
                env_task = e["task"]
            row = rr.process_episode(env, e["dataset_dir"], e["episode_index"], online_audit=e["online_audit"])
            row.update(task=e["task"], id=e["id"])
            done["ok"] += 1
        except Exception as exc:  # noqa: BLE001
            row = {"id": e["id"], "task": e["task"], "episode": e["episode_index"], "error": repr(exc),
                   "traceback": traceback.format_exc()[-3000:]}
            done["error"] += 1
            env, env_task = None, None  # rebuild after any failure
        atomic_write(path, json.dumps(row, default=str) + "\n")
    return dict(done)


def cmd_replay_shard(a):
    plan = json.loads(a.plan.read_text())
    mine = [e for e in plan["episodes"] if e["shard"] == a.shard]
    by_task = collections.OrderedDict()
    for e in sorted(mine, key=lambda e: (e["task"], e["episode_index"])):
        by_task.setdefault(e["task"], []).append(e)
    # split into worker lists: whole tasks where possible, long tasks split in chunks, balanced by length
    chunks = []
    for task, rows in by_task.items():
        size = max(1, math.ceil(len(rows) / max(1, a.workers // 2)))
        chunks += [rows[i:i + size] for i in range(0, len(rows), size)]
    lists = [[] for _ in range(a.workers)]
    loads = [0.0] * a.workers
    for c in sorted(chunks, key=lambda c: -sum(e["length"] for e in c)):
        k = int(np.argmin(loads))
        lists[k] += c
        loads[k] += sum(EST_LOAD_S + e["length"] * EST_FRAME_S for e in c)
    deadline = time.time() + a.deadline_minutes * 60 if a.deadline_minutes else 0
    started = time.time()
    totals = collections.Counter()
    ctx = __import__("multiprocessing").get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx) as pool:
        futures = [pool.submit(_replay_list, lst, str(a.out), deadline) for lst in lists if lst]
        for f in cf.as_completed(futures):
            try:
                totals.update(f.result())
            except Exception as exc:  # noqa: BLE001
                totals["worker_crash"] += 1
                print("WORKER_CRASH", repr(exc), flush=True)
    summary = {"shard": a.shard, "episodes": len(mine), "counts": dict(totals), "wall_s": round(time.time() - started, 1),
               "workers": a.workers, "finished": utc_now()}
    print("SHARD_DONE " + json.dumps(summary), flush=True)
    if a.summary:
        atomic_write(a.summary, json.dumps(summary, indent=1) + "\n")
    return 0 if not totals["error"] and not totals["worker_crash"] and not totals["deadline"] else 2


def cmd_status(a):
    """Per-shard progress of the replay outputs (done / error / missing); lists what a rerun would redo."""
    plan = json.loads(a.plan.read_text())
    per = collections.defaultdict(collections.Counter)
    redo = []
    for e in plan["episodes"]:
        path = a.replay / e["task"] / ("ep%06d.json" % e["episode_index"])
        if not path.exists():
            per[e["shard"]]["missing"] += 1
            redo.append(e["id"])
            continue
        try:
            bad = bool(json.loads(path.read_text()).get("error"))
        except ValueError:
            bad = True
        per[e["shard"]]["error" if bad else "done"] += 1
        if bad:
            redo.append(e["id"])
    out = {"shards": {k: dict(v) for k, v in sorted(per.items())}, "episodes": len(plan["episodes"]),
           "done": sum(v["done"] for v in per.values()), "redo": len(redo), "redo_examples": redo[:10]}
    print(json.dumps(out, indent=1))
    if a.delete_errors:   # error outputs are kept until explicitly cleared, so a rerun retries them
        for e in plan["episodes"]:
            path = a.replay / e["task"] / ("ep%06d.json" % e["episode_index"])
            if e["id"] in redo and path.exists():
                path.unlink()
    return 0 if not redo else 2


# ------------------------------------------------------------------------------------------------ assemble
CAMS = {"agentview_left": "robot0_agentview_left", "agentview_right": "robot0_agentview_right",
        "eye_in_hand": "robot0_eye_in_hand"}


def cmd_assemble(a):
    """Release in the w1_data.py contract (scripts/w1/w1_data.py docstring; same layout as the synthetic fixture)."""
    import pandas as pd
    import robocasa_context as rc
    tok = rc.PromptTokenizer(str(a.tokenizer))
    plan = json.loads(a.plan.read_text())
    out = a.release
    if out.exists() and any(out.iterdir()):
        raise SystemExit("release directory exists and is not empty: %s" % out)
    data_root = pathlib.Path(plan["datasets_root"])
    rows_out, states, actions, fields = [], [], [], []
    missing, errors, files = [], [], []
    agree, events_stat = collections.defaultdict(list), collections.defaultdict(lambda: collections.Counter())
    tf, cl = collections.defaultdict(list), collections.defaultdict(list)
    source_hashes, align_src = {}, []
    start = 0
    for e in plan["episodes"]:
        path = a.replay / e["task"] / ("ep%06d.json" % e["episode_index"])
        if not path.exists():
            missing.append(e["id"])
            continue
        row = json.loads(path.read_text())
        if row.get("error"):
            errors.append({"id": e["id"], "error": row["error"]})
            continue
        D = pathlib.Path(e["dataset_dir"])
        df = pd.read_parquet(D / "data" / "chunk-000" / ("episode_%06d.parquet" % e["episode_index"]),
                             columns=["observation.state", "action", "frame_index"])
        T = len(df)
        if T != row["frames"] or T != e["length"] or not np.array_equal(df["frame_index"].to_numpy(), np.arange(T)):
            errors.append({"id": e["id"], "error": "frame count/index mismatch %d/%d/%d" % (T, row["frames"], e["length"])})
            continue
        states.append(np.stack(df["observation.state"].to_numpy()).astype(np.float32)[:, list(RAW_STATE_TO_POLICY)])
        actions.append(np.stack(df["action"].to_numpy()).astype(np.float32)[:, list(RAW_ACTION_TO_POLICY)])
        rel_dir = D.relative_to(data_root)
        videos = {short: str(rel_dir / "videos" / "chunk-000" / ("observation.images." + full) / ("episode_%06d.mp4" % e["episode_index"]))
                  for short, full in CAMS.items()}
        for short, full in CAMS.items():
            h = row["hashes"]["video:" + full]
            files.append({"path": videos[short], "bytes": h["bytes"], "sha256": h["sha256"]})
        episode_id = "%s-%06d" % (e["task"], e["episode_index"])
        rows_out.append({"episode_id": episode_id, "task": e["task"], "task_set": e["task_set"],
                         "instruction": row["instruction"], "role": e["role"], "subsets": e["subsets"],
                         "start": start, "end": start + T, "frames": T, "videos": videos,
                         "lerobot_episode_index": e["episode_index"], "dataset": str(rel_dir), "hash_rank": e["hash_rank"],
                         "annotation_frame_agreement": (row.get("agreement") or {}).get("frame_agreement")})
        # compact per-episode fields: string tables + int32 per-frame indices (memory stays O(unique strings))
        fields.append((row["instruction"], row["progress"]["strings"], np.asarray(row["progress"]["index"], np.int64),
                       row["memory"]["strings"], np.asarray(row["memory"]["index"], np.int64), e["task"]))
        source_hashes[episode_id] = {k: v for k, v in row["hashes"].items() if not k.startswith("video:")}
        if row.get("agreement"):
            agree[e["task"]].append(row["agreement"])
        for ev in row.get("events", []):
            events_stat[e["task"]][ev["kind"]] += 1
        if row.get("online_audit_teacher_forced"):
            tf[e["task"]].append(row["online_audit_teacher_forced"])
            cl[e["task"]].append(row.get("online_audit_closed_loop"))
            align_src.append((episode_id, start, row))
        start += T
    if not rows_out:
        raise SystemExit("no episodes")
    if (missing or errors) and not a.allow_missing:
        raise SystemExit("%d demos missing and %d failed (e.g. %s); rerun the shards (status --delete-errors) or pass "
                         "--allow-missing" % (len(missing), len(errors), (missing + [x["id"] for x in errors])[:3]))
    # N: constant per episode, as long as the task's longest I+PM (all episodes of the task) within 1 token
    cache = {}

    def count(text):
        if text not in cache:
            cache[text] = tok.count(text)
        return cache[text]

    def combos(ps, pi, ms, mi):
        """Unique (progress, memory) pairs of an episode and the per-frame index into them."""
        codes, inverse = np.unique(pi * (len(ms) + 1) + mi, return_inverse=True)
        return [(ps[c // (len(ms) + 1)], ms[c % (len(ms) + 1)]) for c in codes.tolist()], inverse

    n_target = {}
    for instruction, ps, pi, ms, mi, task in fields:
        for p_, m_ in combos(ps, pi, ms, mi)[0]:
            n_target[task] = max(n_target.get(task, 0), count(rc.render_prompt("I+PM", instruction, p_, m_)))
    tables = {c: {"strings": [], "pos": {}, "parts": []} for c in rc.CONDITIONS}
    n_dev = collections.defaultdict(int)
    for instruction, ps, pi, ms, mi, task in fields:
        n_text = rc.render_prompt("N", instruction, rc.NONE, rc.NONE, n_target[task], tok)
        n_dev[task] = max(n_dev[task], abs(count(n_text) - n_target[task]))
        pairs, inverse = combos(ps, pi, ms, mi)
        for c in rc.CONDITIONS:
            t_ = tables[c]
            ids = np.empty(len(pairs), np.int32)
            for j, (p_, m_) in enumerate(pairs):
                text = n_text if c == "N" else rc.render_prompt(c, instruction, p_, m_)
                if text not in t_["pos"]:
                    t_["pos"][text] = len(t_["strings"])
                    t_["strings"].append(text)
                ids[j] = t_["pos"][text]
            t_["parts"].append(ids[inverse])
    for t_ in tables.values():
        t_["index"] = np.concatenate(t_.pop("parts")).astype(np.int32)
    out.mkdir(parents=True, exist_ok=True)
    S, A = np.concatenate(states), np.concatenate(actions)
    del states, actions
    for t_ in tables.values():
        if len(t_["index"]) != len(S):
            raise SystemExit("prompt index length %d != %d rows" % (len(t_["index"]), len(S)))
    np.save(out / "state.npy", S)
    np.save(out / "actions.npy", A)
    audit = {}
    for c, t_ in tables.items():
        idx = t_["index"]
        np.save(out / ("prompts-%s.npy" % c), idx)
        (out / ("prompts-%s.json" % c)).write_text(json.dumps(t_["strings"]) + "\n")
        lens = np.asarray([count(x) for x in t_["strings"]])[idx]
        audit[c] = {"unique_strings": len(t_["strings"]), "min_tokens": int(lens.min()), "max_tokens": int(lens.max()),
                    "mean_tokens": float(lens.mean()), "over_cap": int((lens > rc.TOKEN_CAP).sum())}
    (out / "episodes.json").write_text(json.dumps(rows_out) + "\n")
    (out / "files.json").write_text(json.dumps(files) + "\n")
    # alignment sample: rows replayed online (teacher forced) with their texts, recorded state and video means;
    # a row whose online text differs from the table is flagged (w1_checks then checks its state and image only)
    arows, align_tasks, align_text_tasks = [], set(), set()
    for episode_id, row_start, row in align_src:
        instruction = row["instruction"]
        task = episode_id.rsplit("-", 1)[0]
        for smp in row.get("alignment_sample", []):
            p_, m_ = smp["progress_online"], smp["memory_online"]
            r_ = row_start + smp["frame"]
            texts = {c: (rc.render_prompt("N", instruction, rc.NONE, rc.NONE, n_target[task], tok) if c == "N"
                         else rc.render_prompt(c, instruction, p_, m_)) for c in rc.CONDITIONS}
            table = {c: tables[c]["strings"][tables[c]["index"][r_]] for c in rc.CONDITIONS}
            equal = all(texts[c] == table[c] for c in rc.CONDITIONS)
            sim_ok = smp["state_sim_max_abs_diff"] <= 1e-5     # observed ~1e-7: use the simulator's own state
            arow = {"row": r_, "episode_id": episode_id, "frame": smp["frame"], "texts": texts,
                    "texts_equal_offline": equal, "state": smp["state_sim"] if sim_ok else smp["state_parquet"],
                    "state_source": "sim" if sim_ok else "parquet",
                    "state_sim_max_abs_diff": smp["state_sim_max_abs_diff"], "image_mean_rgb": smp["image_mean_rgb"]}
            if not equal:
                arow["texts_offline"] = {c: table[c] for c in rc.CONDITIONS if table[c] != texts[c]}
            arows.append(arow)
            align_tasks.add(task)
            if equal:
                align_text_tasks.add(task)
    (out / "alignment-sample.json").write_text(json.dumps(
        {"version": "w1-alignment-v1", "source": "online replay (put s_t back, env.step(a_t), observe: the evaluation "
         "code path) of %d demos per task at frames 0, T/3, 2T/3, T-1; texts_equal_offline=false marks rows whose online "
         "text differs from the offline table (texts_offline); state = the env observables (policy order) at the "
         "recorded sim state when they match the demo parquet row within 1e-5 (state_source sim), else the parquet row; "
         "image means decoded from the official videos (PyAV rgb24)" % AUDIT_PER_TASK, "rows": arows}, indent=1) + "\n")
    align_audit = {"rows": len(arows), "text_equal_rows": sum(r["texts_equal_offline"] for r in arows),
                   "tasks": len(align_tasks), "tasks_with_text_equal_row": len(align_text_tasks),
                   "tasks_without_text_equal_row": sorted({r["task"] for r in rows_out} - align_text_tasks)}
    # z-score reference (official RoboCasa training normalizes with mean/std): per subset, training frames only
    norm_ref = {}
    for name, _ in SUBSETS:
        sel = np.concatenate([np.arange(r["start"], r["end"]) for r in rows_out
                              if r["role"] == "train" and name in r["subsets"]])
        entry_ = {"train_rows": int(len(sel))}
        for key, arr in (("state", S), ("actions", A)):
            x = arr[sel].astype(np.float64)
            entry_[key] = {"mean": x.mean(0).tolist(), "std": x.std(0).tolist(), "min": x.min(0).tolist(),
                           "max": x.max(0).tolist()}
        norm_ref[name] = entry_
    (out / "norm-zscore.json").write_text(json.dumps(
        {"version": "w1-robocasa-norm-reference-v1", "note": "per-frame mean/std/min/max of state.npy/actions.npy "
         "(policy order) over the training rows of each subset; validation rows excluded. Reference only: the training "
         "bundle recomputes normalization through its own transforms (w1_data.compute_norm_stats).",
         "subsets": norm_ref}, indent=1) + "\n")
    counts = {name: {"episodes": sum(r["role"] == "train" and name in r["subsets"] for r in rows_out),
                     "frames": sum(r["frames"] for r in rows_out if r["role"] == "train" and name in r["subsets"])}
              for name, _ in SUBSETS}
    tf_frames = sum(x["frames"] for v in tf.values() for x in v)
    tf_both = sum(x["both_agreement"] * x["frames"] for v in tf.values() for x in v)
    cl_ok = [x for v in cl.values() for x in v if x]
    code = {p_.name: sha_file(p_) for p_ in (HERE / "robocasa_context.py", HERE / "robocasa_replay.py", pathlib.Path(__file__))}
    manifest = {
        "release": out.name, "env": "robocasa", "status": "wave1",
        "text_version": rc.VERSION, "conditions": list(rc.CONDITIONS), "subsets": {name: frac for name, frac in SUBSETS},
        "subset_counts": counts, "validation_per_task": VALIDATION_PER_TASK,
        "validation": {"episodes": sum(r["role"] == "validation" for r in rows_out),
                       "frames": sum(r["frames"] for r in rows_out if r["role"] == "validation")},
        "frames": int(len(S)), "tasks": sorted({r["task"] for r in rows_out}), "token_audit": audit,
        "max_token_len": rc.TOKEN_CAP,
        "consistency_audit": {
            "agreement": round(tf_both / max(1, tf_frames), 5), "frames_compared": int(tf_frames),
            "method": "teacher-forced online replay (put s_t back, env.step(a_t), observe) of 2 demos per task vs the "
                      "offline text of the same frames; progress and memory must both match",
            "closed_loop_agreement": round(float(np.average([x["both_agreement"] for x in cl_ok],
                                                            weights=[x["frames"] for x in cl_ok])), 5) if cl_ok else None,
            "closed_loop_note": "demo actions replayed from s_0 without state resets (physics drift included)",
            "per_task": {t: {"teacher_forced": round(float(np.mean([x["both_agreement"] for x in v])), 4),
                             "closed_loop": round(float(np.mean([x["both_agreement"] for x in cl[t] if x])), 4) if any(cl[t]) else None}
                         for t, v in sorted(tf.items())}},
        "annotation_agreement": {
            "note": "detector completion counts vs the dataset's per-frame subtask annotation (not used to make text): "
                    "frame agreement of completed pick/place/fixture subtasks; navigation segments excluded",
            "per_task": {t: {"episodes": len(v), "mean_frame_agreement": round(float(np.mean([x["frame_agreement"] for x in v])), 4),
                             "final_counts_equal": round(float(np.mean([x["final_counts"]["annotated"] == x["final_counts"]["detected"] for x in v])), 4),
                             "events": dict(events_stat[t])}
                         for t, v in sorted(agree.items())}},
        "alignment_audit": align_audit,
        "norm_reference": {"file": "norm-zscore.json", "method": "z-score (mean/std) per subset over training rows only",
                           "train_rows": {k: v["train_rows"] for k, v in norm_ref.items()}},
        "n_target_tokens": n_target, "n_max_abs_deviation": dict(n_dev),
        "data_root": str(data_root),
        "state_layout": "policy order: eef_pos_rel(3), eef_quat_rel(4), base_pos(3), base_quat(4), gripper_qpos(2)",
        "action_layout": "policy order: eef_pos(3), eef_rot(3), gripper(1), base_motion(4), control_mode(1)",
        "videos": "official LeRobot v2.1 mp4 (h264, 256x256, 20 fps), untouched; paths relative to data_root, which is "
                  "the w1_videopack pack root (per-task tars in datasets/w1-robocasa-videotars-20260929 extract to "
                  "these paths)", "fps": 20,
        "prompt_rule": "row t = fields after observing frames 0..t of the demo (stored MuJoCo states replayed); "
                       "evaluation renders the same generator at every action-chunk start",
        "source": {"robocasa_commit": "456174f62b89b8fca99eaaf33949c29fec9cfc2a", "plan_sha256": sha_file(a.plan),
                   "episode_file_sha256": source_hashes},
        "code_sha256": code, "missing": missing, "errors": errors, "created": utc_now()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str) + "\n")
    print(json.dumps({"release": str(out), "episodes": len(rows_out), "frames": int(len(S)), "missing": len(missing),
                      "errors": len(errors), "consistency": manifest["consistency_audit"]["agreement"],
                      "alignment": align_audit, "token_max": {c: v["max_tokens"] for c, v in audit.items()}}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("plan")
    q.add_argument("--work", type=pathlib.Path, default=WORK)
    q.add_argument("--shards", type=int, default=16)
    q.add_argument("--tasks", nargs="*", default=None, help="tests only: restrict to these tasks")
    q.add_argument("--limit-per-task", type=int, default=0, help="tests only: first N demos per task")
    q = sub.add_parser("replay-shard")
    q.add_argument("--plan", type=pathlib.Path, default=WORK / "plan.json")
    q.add_argument("--shard", type=int, required=True)
    q.add_argument("--workers", type=int, default=8)
    q.add_argument("--out", type=pathlib.Path, default=WORK / "replay")
    q.add_argument("--deadline-minutes", type=float, default=0)
    q.add_argument("--summary", type=pathlib.Path, default=None)
    q = sub.add_parser("status")
    q.add_argument("--plan", type=pathlib.Path, default=WORK / "plan.json")
    q.add_argument("--replay", type=pathlib.Path, default=WORK / "replay")
    q.add_argument("--delete-errors", action="store_true", help="remove error outputs so the next run retries them")
    q = sub.add_parser("assemble")
    q.add_argument("--plan", type=pathlib.Path, default=WORK / "plan.json")
    q.add_argument("--replay", type=pathlib.Path, default=WORK / "replay")
    q.add_argument("--release", type=pathlib.Path, default=RELEASE)
    q.add_argument("--tokenizer", type=pathlib.Path, default=TOKENIZER)
    q.add_argument("--allow-missing", action="store_true",
                   help="skip missing/failed demos (listed in the manifest); only for tests or train demos that stay "
                        "broken after a rerun (a missing validation demo still fails the 5-per-task check)")
    a = p.parse_args()
    if a.cmd == "plan":
        return cmd_plan(a)
    if a.cmd == "replay-shard":
        return cmd_replay_shard(a)
    if a.cmd == "status":
        return cmd_status(a)
    return cmd_assemble(a)


if __name__ == "__main__":
    sys.exit(main() or 0)
