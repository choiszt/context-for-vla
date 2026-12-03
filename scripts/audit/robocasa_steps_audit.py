#!/usr/bin/env python3
"""Observability audit of the RoboCasa365 per-step labels (robocasa_steps; Context-for-VLA, 2026-10-27;
project notes).  Extends scripts/audit/observability_audit.py, which is imported
read-only: the same principle and checks, the same result rows (observability_audit.Agg / write_result); merge with
`observability_audit.py report --results <these JSONs> ...`.

The labels (per frame: done steps, current step, phase) are robocasa_steps.StageMachine over per-step bits (cond,
placed, free) and the held object; the bits come from simulator state (robocasa_steps_replay.py records).

  records  (standard library)
    T-rec   StageMachine on the bits of frames 0..t only gives the full episode's labels at 0..t (6 random cuts per
            demo plus the frame before and the frame of every step event);
    coverage --expect is the intended release scope; missing/error/unpinned records block release.
             Exactly one w8rc version is accepted, with source SHA and episode/start/frame identity checks.
    H-src / H-rec are candidate-support DIAGNOSTICS with the existing whole-entity masks. Candidate witnesses
             are tracked per signal, allowing different facts to be seen at different times; relations require
             their own participants together. Hidden bits AND held identity are replaced by remembered/perturbed
             values. These tests cannot prove that a door leaf, contact or indicator was seen. Field-specific
             evidence remains explicitly unresolved; positive pixel tests never make the release gate green.
  sim      (dev host, RoboCasa runtime, heavy lock) T-sim: a new env replays frames 0..t only
           (robocasa_steps_replay.replay_episode(max_frames=t+1)); signals, bits and labels of frames 0..t equal the
           full replay's. Missing planned inputs and execution errors are blocking result rows.

Exit 0 means this subcommand's gate passed; exit 2 means a report was written but the gate failed/was blocked.
The records and sim gates are separate prerequisites, not a complete text release certificate.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import glob
import gzip
import hashlib
import json
import os
import pathlib
import random
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import observability_audit as oa  # noqa: E402

ENV, GEN = "RoboCasa", "steps v1 (robocasa_steps)"
COND = "C[0,1] / C[0,2] step labels (done, current step, phase)"
WINDOW = 10            # frames, as the W1 progress events (observability_audit.RC_EVENT_WINDOW)
AUDIT_VERSION = "robocasa-steps-audit-v2"


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def block(agg, task, eid, check, reason):
    """A missing proof/input is a release blocker, not a demonstrated information leak."""
    agg.add(ENV, GEN, COND, "release prerequisites", task, "coverage:" + check, eid,
            units=1, violations=1, example={"episode": eid, "reason": reason}, note="blocking; not proof of leakage")


def finish(path, meta, agg):
    rows = agg.rows()
    blocked = [r for r in rows if r["status"] == "fail" and r["check"].startswith(("coverage:", "unresolved:"))]
    failed = [r for r in rows if r["status"] == "fail" and r not in blocked]
    meta.update(audit_version=AUDIT_VERSION,
                release_gate={"status": "blocked" if blocked else "fail" if failed else "pass",
                              "blocking_cells": len(blocked), "failed_cells": len(failed),
                              "scope": meta["subcommand"]})
    oa.write_result(path, meta, agg)
    return meta["release_gate"]["status"] == "pass"


def steps_import(scripts):
    p = os.path.join(scripts, "w8", "robocasa")
    if p not in sys.path:
        sys.path.insert(0, p)
    import robocasa_steps as rs
    return rs


def step_paths(dirs):
    out, seen = [], set()
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "*", "*.steps.json.gz"))):
            eid = os.path.basename(p).split(".")[0]
            if eid not in seen:
                seen.add(eid)
                out.append(p)
    return out


def w8rc_index(dirs):
    idx = {}
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "*", "*.w8rc.json.gz"))):
            idx.setdefault(os.path.basename(p).split(".")[0], p)
    return idx


def label_tuple(lab, n):
    return ("".join("1" if k in lab["done"] else "0" for k in range(n)), lab["cur"], lab["phase"])


def watched(st):
    """Entities needed for coverage; entity pixels are not field-level evidence."""
    return sorted(set(st["entities"]) | {"obj:" + o for o in st["subject"]})


def candidate_support(res, vis):
    """Conservative candidate diagnostics, explicitly NOT observability proof.

    The candidate rule views a relation's participants together in one camera; this
    does not model inference across calibrated views and is not a necessary condition. Different
    signals can be witnessed at different times: retain the last value separately for
    each signal. Hidden changes invalidate that candidate witness. This avoids both
    the old 'one visible entity proves everything' and a blanket requirement that all
    entities of a step must be visible simultaneously. Pixel counts cannot show that
    a door leaf/contact/indicator was seen, so even a positive result remains unresolved.
    """
    meta = res["meta"]
    names = meta["signals"]
    entities = meta["signal_entities"]
    plan = meta["plan"]
    last = {}
    last_candidate_held = ""
    seen, seen_s, held_seen = [], [], []
    for r, pixels in zip(res["records"], vis):
        vals = dict(zip(names, r["v"]))
        supported = {}
        for name in names:
            ents = entities.get(name, [])
            # Same camera for the two ends of a relation, not max() independently.
            together = bool(ents) and any(all(pixels.get(e, [False] * 3)[cam] for e in ents) for cam in range(3))
            if together:
                last[name] = vals[name]
            supported[name] = name in last and last[name] == vals[name]
        row = []
        for st in plan:
            uses = st.get("uses", [])
            state_ok = bool(uses) and all(supported.get(n, False) for n in uses)
            # The record lacks per-object contact evidence. Subject visibility is
            # a candidate diagnostic for release; never a proof of contact.
            subject_ok = not st.get("release") or all(any(pixels.get("obj:" + o, [])) for o in st["subject"])
            row.append(state_ok and subject_ok)
        seen.append(row)
        uses = meta["success"].get("uses", [])
        seen_s.append(bool(uses) and all(supported.get(n, False) for n in uses))
        h = r["h"]
        # An empty held identity cannot be certified by the absence of object pixels.
        # Releasing a hidden object must not silently update remembered identity.
        visible_h = bool(h) and any(pixels.get("obj:" + h, []))
        visible_release = not h and bool(last_candidate_held) and any(pixels.get("obj:" + last_candidate_held, []))
        held_seen.append(bool(visible_h or visible_release))
        if visible_h or visible_release:
            last_candidate_held = h
    return seen, seen_s, held_seen


def remembered_frames(frames, seen, seen_s, held_seen, rng):
    """Perturb hidden bits AND held identity; keep observed history in the memory arm."""
    n = len(frames[0][0])
    last = [("0", "0", "1")] * n
    last_s, last_h = "0", ""
    rem, rnd, held_only = [], [], []
    for t, (c, p, f, s, h) in enumerate(frames):
        cc, pp, ff = list(c), list(p), list(f)
        rc, rp, rf = list(c), list(p), list(f)
        for k in range(n):
            if seen[t][k]:
                last[k] = (c[k], p[k], f[k])
            else:
                cc[k], pp[k], ff[k] = last[k]
                rc[k], rp[k], rf[k] = (rng.choice("01") for _ in range(3))
        if seen_s[t]:
            last_s = s
        if held_seen[t]:
            last_h = h
        rem.append(("".join(cc), "".join(pp), "".join(ff), last_s, last_h))
        rnd.append(("".join(rc), "".join(rp), "".join(rf), s if seen_s[t] else rng.choice("01"),
                    h if held_seen[t] else "__hidden_identity__"))
        held_only.append((c, p, f, s, last_h))
    return rem, rnd, held_only


# ================================================================================================== records
def _read_record_inputs(path, vis_idx, expected):
    """Load one episode on a shared read worker; never run checks or consume RNG."""
    eid = os.path.basename(path).split(".")[0]
    if expected and eid not in expected:
        return path, None, None, None, None
    try:
        res = oa.load_json(path)
    except (OSError, ValueError, EOFError) as exc:
        return path, None, str(exc), None, None
    vp = vis_idx.get(eid)
    if vp is None or res.get("error"):
        return path, res, None, None, None
    try:
        # Sequential within the episode: steps and visibility share the same
        # worker budget, rather than creating a second per-file thread pool.
        vr = oa.load_json(vp)
    except (OSError, ValueError, EOFError) as exc:
        return path, res, None, None, str(exc)
    return path, res, None, vr, None


def consume_record_inputs(paths, vis_idx, expected, consume, workers=8):
    """Consume in source order with <=8 shared reads and episode buffers.

    The window includes the episode currently being checked. Refill only after
    its callback returns and its payload/future references have been released.
    This also keeps all audit output and random-number use on the caller thread.
    """
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("read workers must be between 1 and 8")
    paths = iter(paths)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        pending = collections.deque()
        for path in paths:
            pending.append(pool.submit(_read_record_inputs, path, vis_idx, expected))
            if len(pending) == workers:
                break
        while pending:
            future = pending.popleft()
            inputs = future.result()
            del future
            consume(*inputs)
            del inputs
            path = next(paths, None)
            if path is not None:
                pending.append(pool.submit(_read_record_inputs, path, vis_idx, expected))


def cmd_records(a):
    rs = steps_import(a.scripts)
    rng = random.Random(a.seed)
    agg = oa.Agg()
    # One explicitly selected version only. Never fill gaps from older directories.
    vis_idx = w8rc_index(a.w8rc) if len(a.w8rc) == 1 else {}
    if len(a.w8rc) != 1:
        block(agg, "(manifest)", "(manifest)", "visibility-version", "select exactly one pinned w8rc directory; no fallback")
    expected = {}
    if a.expect:
        for e in oa.load_json(a.expect):
            if e["episode_id"] in expected:
                block(agg, e["task"], e["episode_id"], "expected-manifest", "duplicate expected episode")
            expected[e["episode_id"]] = e
        if not expected:
            block(agg, "(manifest)", "(manifest)", "expected-manifest", "empty expected manifest")
    else:
        block(agg, "(manifest)", "(manifest)", "expected-manifest", "--expect is required to certify release coverage")
    source_shas = {"robocasa_steps_sha256": sha(os.path.join(a.scripts, "w8/robocasa/robocasa_steps.py")),
                   "replay_driver_sha256": sha(os.path.join(a.scripts, "w8/robocasa/robocasa_steps_replay.py"))}
    visibility_shas = {"robocasa_context_v23_sha256": sha(os.path.join(a.scripts, "w8/robocasa/robocasa_context_v23.py")),
                       "w8rc_state_sha256": sha(os.path.join(a.scripts, "w8/robocasa/w8rc_state.py"))}
    skipped = collections.Counter()
    found = set()
    n_eps = n_vis = 0
    t0 = time.time()

    def audit_episode(path, res, steps_error, vr, visibility_error):
        nonlocal n_eps, n_vis
        eid = os.path.basename(path).split(".")[0]
        task = pathlib.Path(path).parent.name
        found.add(eid)
        if expected and eid not in expected:
            skipped["outside expected manifest"] += 1
            return
        if steps_error is not None:
            block(agg, task, eid, "steps-record", steps_error)
            return
        if res.get("error"):
            skipped["replay error"] += 1
            block(agg, task, eid, "steps-record", res["error"])
            return
        errors = [k for k, v in source_shas.items() if res.get("versions", {}).get(k) != v]
        if res.get("episode_id") != eid or res.get("task") != task:
            errors.append("episode/task identity")
        if errors:
            block(agg, task, eid, "steps-identity", ", ".join(errors))
            return
        task, eid = res["task"], res["episode_id"]
        plan = res["meta"]["plan"]
        n = len(plan)
        recs = res["records"]
        T = len(recs)
        ep = expected.get(eid, {})
        if not T or T != res.get("frames") or any(k in ep and ep[k] != res.get(k) for k in ("task", "start", "frames")):
            block(agg, task, eid, "steps-manifest", "empty or mismatched task/start/frames")
            return
        frames = [(r["c"], r["p"], r["f"], r["s"], r["h"]) for r in recs]
        labels, events = rs.replay_bits(plan, frames)
        full = [label_tuple(l, n) for l in labels]
        n_eps += 1
        # ---- T-rec
        cuts = {rng.randrange(0, T) for _ in range(a.cuts)} | {T - 1}
        for t, _, _ in events:
            cuts |= {max(0, t - 1), t}
        bad, ex, fr = 0, None, 0
        for t in sorted(cuts):
            part, _ = rs.replay_bits(plan, frames[:t + 1])
            fr += len(part)
            for k, l in enumerate(part):
                if label_tuple(l, n) != full[k]:
                    bad += 1
                    if ex is None:
                        ex = {"episode": eid, "cut": t, "frame": k, "full": full[k], "truncated": label_tuple(l, n)}
        agg.add(ENV, GEN, COND, "labels", task, "T-rec", eid, frames=fr, units=len(cuts), violations=bad, example=ex,
                note="units = cut points")
        # ---- visibility
        vp = vis_idx.get(eid)
        if vp is None:
            skipped["no w8rc visibility record"] += 1
            block(agg, task, eid, "visibility-record", "no w8rc visibility record")
            return
        if visibility_error is not None:
            block(agg, task, eid, "visibility-record", visibility_error)
            return
        if vr.get("error") or not vr.get("records") or len(vr["records"]) != T:
            skipped["w8rc record unusable (error / frame count)"] += 1
            block(agg, task, eid, "visibility-record", "error / empty / frame count mismatch")
            return
        errors = [k for k, v in visibility_shas.items() if vr.get("versions", {}).get(k) != v]
        if vr.get("versions", {}).get("seg_method") != "nomsaa-context":
            errors.append("segmentation method")
        if any(vr.get(k) != res.get(k) for k in ("episode_id", "task", "start", "frames")):
            errors.append("episode/task/start/frames identity")
        if errors:
            block(agg, task, eid, "visibility-identity", ", ".join(errors))
            return
        ents = vr["scene"]["entities"]
        if len(set(ents)) != len(ents) or any(len(f["px"]) != len(ents) or any(len(px) != 3 for px in f["px"])
                                            for f in vr["records"]):
            block(agg, task, eid, "visibility-shape", "duplicate entities or malformed camera pixel arrays")
            return
        vis = [{e: [p >= oa.VIS_MIN_PX for p in px] for e, px in zip(ents, f["px"])} for f in vr["records"]]
        n_vis += 1
        watch = [watched(st) for st in plan]
        sw_watch = list(res["meta"]["success"]["entities"])
        missing = sorted({e for w in watch + [sw_watch] for e in w if e not in ents})
        agg.add(ENV, GEN, COND, "watched entity without a segmentation channel", task, "coverage:entity-channel", eid, frames=T,
                units=sum(len(w) for w in watch), violations=len(missing),
                example={"episode": eid, "missing": missing} if missing else None)
        # Existing records only provide whole-entity masks. They cannot certify
        # field-specific observability (door leaf, indicator, contact, held identity).
        # Preserve useful candidate-support diagnostics without calling them proof.
        unresolved = sorted({u for st in plan + [res["meta"]["success"]] for u in st.get("uses", [])} | {"held/contact"})
        agg.add(ENV, GEN, COND, "field evidence", task, "unresolved:field-witness", eid, frames=T,
                units=len(unresolved), violations=len(unresolved), example={"episode": eid, "signals": unresolved},
                note="entity masks alone do not prove field visibility; requires a reviewed observation-derived witness")
        seen, seen_s, held_seen = candidate_support(res, vis)
        # ---- H-src: events
        bad, ex = 0, None
        for t, kind, k in events:
            col = seen_s if k < 0 else [row[k] for row in seen]
            if not any(col[j] for j in range(max(0, t - WINDOW), t + 1)):
                bad += 1
                if ex is None:
                    ex = {"episode": eid, "frame": t, "event": kind, "step": plan[k]["key"] if k >= 0 else "(task)",
                          "watched": watch[k] if k >= 0 else sw_watch,
                          "why": "no candidate signal support in frames %d..%d" % (max(0, t - WINDOW), t)}
        agg.add(ENV, GEN, COND, "step events (done / undone / complete)", task, "H-src:events", eid, frames=T,
                units=len(events),
                violations=bad, example=ex, info=True, note="candidate-support diagnostic, not observability proof")
        hid = 0
        for t, r in enumerate(recs):
            h = r["h"]
            if h and r["cur"] >= 0 and not held_seen[t]:
                hid += 1
        agg.add(ENV, GEN, COND, "held identity without current candidate visual support", task, "H-src:held", eid, frames=T,
                units=sum(1 for r in recs if r["h"]), violations=hid, info=True,
                note="identity is not supplied by proprioception; absence of candidate visual support is diagnostic")
        # ---- H-rec: remembered and strict
        rem, rnd, held_only = remembered_frames(frames, seen, seen_s, held_seen, rng)
        for name, fr_ in (("H-rec:candidate-memory", rem), ("H-rec:candidate-perturbed", rnd),
                          ("H-rec:held-memory", held_only)):
            lab2, _ = rs.replay_bits(plan, fr_)
            bad, ex = 0, None
            for t, l in enumerate(lab2):
                lt = label_tuple(l, n)
                if lt != full[t]:
                    bad += 1
                    if ex is None:
                        ex = {"episode": eid, "frame": t, "actual": full[t], "recomputed": lt,
                              "hidden_steps": [plan[k]["key"] for k in range(n) if not seen[t][k]]
                              + ([] if seen_s[t] else ["(success)"])}
            agg.add(ENV, GEN, COND, "labels", task, name, eid, frames=T, units=T, violations=bad, example=ex, info=True,
                    note="candidate-support diagnostic only; field evidence unresolved; held identity is also perturbed")
        if n_eps % 500 == 0:
            print("records: %d episodes (%d with visibility), %.0f s" % (n_eps, n_vis, time.time() - t0), flush=True)

    read_workers = getattr(a, "read_workers", 8)
    consume_record_inputs(step_paths(a.steps), vis_idx, expected, audit_episode, read_workers)
    for eid in sorted(set(expected) - found):
        block(agg, expected[eid]["task"], eid, "steps-record", "expected episode has no steps record")
    if n_eps == 0:
        block(agg, "(manifest)", "(manifest)", "empty-audit", "no usable steps episodes audited")
    meta = {"version": oa.VERSION, "extension": "robocasa_steps_audit", "subcommand": "robocasa-steps-records",
            "steps": a.steps, "w8rc": a.w8rc, "episodes": n_eps, "episodes_with_visibility": n_vis,
            "expect": a.expect, "expected_episodes": len(expected), "expect_sha256": sha(a.expect) if a.expect else None,
            "source_pins": source_shas, "visibility_pins": visibility_shas,
            "input_prefetch": {"read_workers": read_workers, "max_episode_buffers": read_workers,
                               "shared_steps_visibility_budget": True, "consume_order": "step_paths"},
            "skipped": dict(skipped), "window": WINDOW, "vis_min_px": oa.VIS_MIN_PX,
            "modules": oa.module_shas([os.path.join(a.scripts, "w8/robocasa/robocasa_steps.py"), __file__])}
    return finish(a.out, meta, agg)


# ================================================================================================== sim
def _sim_init(scripts):
    p = os.path.join(scripts, "w8", "robocasa")
    if p not in sys.path:
        sys.path.insert(0, p)


def _sim_job(job):
    import robocasa_steps_replay as drv
    ep, t, full_path = job
    full = oa.load_json(full_path)
    try:
        part = drv.replay_episode(ep, max_frames=t + 1)
    except Exception as exc:  # noqa: BLE001
        return ep["task"], ep["episode_id"], t, None, {"error": repr(exc)}
    keys = ("v", "c", "p", "f", "s", "h", "d", "cur", "ph")
    bad, ex = 0, None
    for k, (r1, r2) in enumerate(zip(full["records"][:t + 1], part["records"])):
        if any(r1[x] != r2[x] for x in keys):
            bad += 1
            if ex is None:
                ex = {"episode": ep["episode_id"], "cut": t, "frame": k,
                      "fields": [x for x in keys if r1[x] != r2[x]],
                      "full": {x: r1[x] for x in keys if r1[x] != r2[x]},
                      "truncated": {x: r2[x] for x in keys if r1[x] != r2[x]}}
    if len(part["records"]) != t + 1:
        bad += 1
    return ep["task"], ep["episode_id"], t, bad, ex


def add_sim_result(agg, errors, result):
    task, eid, t, bad, ex = result
    if bad is None:
        errors.append({"episode": eid, "cut": t, **(ex or {})})
        block(agg, task, eid, "T-sim-execution", {"cut": t, **(ex or {})})
    else:
        agg.add(ENV, GEN, COND, "signals, bits and labels", task, "T-sim", eid, frames=t + 1, units=1,
                violations=bad, example=ex)


def cmd_sim(a):
    import multiprocessing as mp
    sys.path.insert(0, os.path.join(a.scripts, "w8", "robocasa"))
    import robocasa_steps_replay as drv
    rng = random.Random(a.seed)
    eps = json.loads((drv.RELEASE / "episodes.json").read_text())
    by = collections.defaultdict(list)
    for e in eps:
        by[e["task"]].append(e)
    full_idx = {os.path.basename(p).split(".")[0]: p for p in step_paths(a.steps)}
    agg = oa.Agg()
    tasks = set(a.tasks.split(",")) if a.tasks else set(by)
    for task in sorted(tasks - set(by)):
        block(agg, task, "(plan)", "T-sim-plan", "task absent from source manifest")
    jobs = []
    for task in sorted(by):
        if task not in tasks:
            continue
        rows = sorted((e for e in by[task] if e["episode_id"] in full_idx), key=lambda e: e["episode_id"])
        if len(rows) < a.per_task:
            block(agg, task, "(plan)", "T-sim-plan", "available episodes %d < requested %d" % (len(rows), a.per_task))
        rng.shuffle(rows)
        for e in rows[:a.per_task]:
            full = oa.load_json(full_idx[e["episode_id"]])
            if full.get("error"):
                block(agg, task, e["episode_id"], "T-sim-input", full["error"])
                continue
            n = len(full["records"])
            if n < a.cuts + 2:
                block(agg, task, e["episode_id"], "T-sim-plan", "too few frames for requested distinct cuts")
                continue
            ev = [t for t, _, _ in full["events"] if 0 < t < n - 1]
            cuts = set(rng.sample(range(1, n - 1), a.cuts))
            if ev:
                cuts.add(rng.choice(ev))       # a cut on a step event frame
            for t in sorted(cuts):
                jobs.append((e, t, full_idx[e["episode_id"]]))
    print("T-sim: %d truncated replays" % len(jobs), flush=True)
    if not jobs:
        block(agg, "(plan)", "(plan)", "T-sim-plan", "zero planned truncation replays")
    t0 = time.time()
    errors = []
    completed = 0
    with mp.get_context("spawn").Pool(a.procs, initializer=_sim_init, initargs=(a.scripts,),
                                      maxtasksperchild=8) as pool:
        for i, (task, eid, t, bad, ex) in enumerate(pool.imap_unordered(_sim_job, jobs)):
            completed += 1
            add_sim_result(agg, errors, (task, eid, t, bad, ex))
            if (i + 1) % 20 == 0:
                print("T-sim %d/%d (%.0f s)" % (i + 1, len(jobs), time.time() - t0), flush=True)
    meta = {"version": oa.VERSION, "extension": "robocasa_steps_audit", "subcommand": "robocasa-steps-sim",
            "steps": a.steps, "per_task": a.per_task, "cuts": a.cuts, "seed": a.seed, "errors": errors,
            "tasks": sorted(tasks), "planned_jobs": len(jobs), "completed_jobs": completed,
            "plan": [{"episode_id": e["episode_id"], "task": e["task"], "cut": t} for e, t, _ in jobs],
            "host": os.uname().nodename, "elapsed_s": round(time.time() - t0, 1),
            "modules": oa.module_shas([os.path.join(a.scripts, p) for p in (
                "w8/robocasa/robocasa_steps.py", "w8/robocasa/robocasa_steps_replay.py", "w1/robocasa_replay.py")])}
    if completed != len(jobs):
        block(agg, "(plan)", "(plan)", "T-sim-execution", "completed jobs differ from plan")
    return finish(a.out, meta, agg)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("records")
    r.add_argument("--steps", nargs="+", required=True, help="robocasa_steps_replay.py output dirs")
    r.add_argument("--w8rc", nargs="*", default=[], help="w8rc replay dirs (<task>/<episode>.w8rc.json.gz)")
    r.add_argument("--scripts", required=True, help="the repo's scripts/")
    r.add_argument("--expect", help="release episodes.json; omission blocks release coverage")
    r.add_argument("--cuts", type=int, default=6)
    r.add_argument("--seed", type=int, default=20261027)
    r.add_argument("--read-workers", type=int, choices=range(1, 9), default=8,
                   help="shared steps/visibility read budget and episode buffer limit (default: 8)")
    r.add_argument("--out", required=True)
    r.set_defaults(func=cmd_records)
    s = sp.add_parser("sim")
    s.add_argument("--steps", nargs="+", required=True)
    s.add_argument("--scripts", required=True)
    s.add_argument("--tasks", default="")
    s.add_argument("--per-task", type=int, default=2)
    s.add_argument("--cuts", type=int, default=2)
    s.add_argument("--procs", type=int, default=6)
    s.add_argument("--seed", type=int, default=20261027)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_sim)
    a = ap.parse_args(argv)
    if a.cuts < 1 or getattr(a, "per_task", 1) < 1:
        ap.error("cuts and per-task must be positive")
    return 0 if a.func(a) else 2


if __name__ == "__main__":
    sys.exit(main())
