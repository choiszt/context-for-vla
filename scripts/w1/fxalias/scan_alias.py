#!/usr/bin/env python3
"""Read-only scan of every RoboCasa closed-loop episode record for the fixture-alias text defect
("init robot base ref", RoboCasa fixture_refs alias; robocasa-fixture-alias 2026-10-11).

Reads runs/w1-eval/<shard>/{shard.json,out/episodes/<task>/ep*.json}; writes only under --out (dev host /tmp).
One JSONL row per episode file; plus fixture-key inventory per task (event subjects / fx: locations).
Memory: rows are streamed to disk; per-task key sets are small.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ALIAS = "init robot base ref"
ALIAS_KEY = "init_robot_base_ref"
ROOT = ("$CVLA_ROOT").replace("$CVLA_ROOT", CVLA_ROOT)


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return None


def first_and_count(flags):
    first, n = None, 0
    for i, v in enumerate(flags):
        if v:
            n += 1
            if first is None:
                first = i
    return first, n


def episode_row(path, meta):
    with open(path, "rb") as f:
        raw = f.read()
    d = json.loads(raw)
    has_raw = ALIAS.encode() in raw
    has_key = ALIAS_KEY.encode() in raw
    fc = d.get("fields_per_chunk") or []
    fflags = [ALIAS in (c.get("progress", "") + "\n" + c.get("memory", "")) for c in fc]
    pflags_field = [ALIAS in c.get("progress", "") for c in fc]
    mflags_field = [ALIAS in c.get("memory", "") for c in fc]
    f_first, f_n = first_and_count(fflags)
    pr = d.get("prompts") or {}
    strings = pr.get("strings") or []
    idx = pr.get("index_per_chunk") or []
    sflags = [ALIAS in s for s in strings]
    cflags = [sflags[i] if 0 <= i < len(sflags) else False for i in idx]
    p_first, p_n = first_and_count(cflags)
    ev = d.get("context_events") or []
    aev = [e for e in ev if ALIAS in str(e.get("text", ""))]
    kev = [e for e in ev if e.get("subject") == ALIAS_KEY or ALIAS_KEY in str(e.get("detail", ""))]
    fx_subjects = sorted({e.get("subject") for e in ev if e.get("kind") == "execute"})
    fx_locs = sorted({str(e.get("detail"))[3:] for e in ev if str(e.get("detail", "")).startswith("fx:")})
    probe = d.get("probe")
    probe_has = None
    if isinstance(probe, dict):
        probe_has = ALIAS in json.dumps(probe)
    scene = d.get("scene") or {}
    row = {
        "shard": meta["shard"], "unit": meta.get("unit"), "run_id": meta.get("run_id"),
        "train_condition": meta.get("train_condition"), "serve_condition": meta.get("serve_condition"),
        "runner_condition": meta.get("runner_condition"), "kind": meta.get("kind"), "probe_name": meta.get("probe"),
        "seed": meta.get("seed"), "step": meta.get("step"), "klass": meta.get("klass"), "bundle": meta.get("bundle"),
        "shard_render": meta.get("render"),
        "task": d.get("task"), "name": d.get("name"), "episode": d.get("episode"), "attempt": d.get("attempt"),
        "status": d.get("status"), "success": d.get("success"), "steps": d.get("steps"),
        "success_step": d.get("success_step"), "horizon": d.get("horizon"),
        "condition": d.get("condition"), "context_version": d.get("context_version"),
        "render_backend": d.get("render_backend"), "episode_seed": d.get("episode_seed"),
        "sim_state": scene.get("sim_state"), "ep_meta_hash": scene.get("ep_meta"),
        "layout": scene.get("layout_id"), "style": scene.get("style_id"),
        "n_chunks": len(fc), "n_prompt_chunks": len(idx), "replan_steps": d.get("replan_steps"),
        "alias_raw": has_raw, "alias_key_raw": has_key,
        "alias_field_first": f_first, "alias_field_chunks": f_n,
        "alias_in_progress": any(pflags_field), "alias_in_memory": any(mflags_field),
        "alias_prompt_first": p_first, "alias_prompt_chunks": p_n,
        "alias_events": [[e.get("t"), e.get("kind"), e.get("detail"), e.get("text")] for e in aev][:12],
        "n_alias_events": len(aev), "n_alias_key_events": len(kev),
        "first_alias_event_t": min([e.get("t") for e in aev], default=None),
        "first_alias_key_event_t": min([e.get("t") for e in kev], default=None),
        "fx_subjects": fx_subjects, "fx_locs": fx_locs,
        "probe_kind": probe.get("kind") if isinstance(probe, dict) else None,
        "probe_has_alias": probe_has,
    }
    return row


def scan_shard(shard):
    d = os.path.join(ROOT, "runs", "w1-eval", shard)
    meta = load(os.path.join(d, "shard.json")) or {}
    meta["shard"] = shard
    rows, errors = [], []
    ep_root = os.path.join(d, "out", "episodes")
    if not os.path.isdir(ep_root):
        return shard, rows, errors, meta
    for task in sorted(os.listdir(ep_root)):
        tdir = os.path.join(ep_root, task)
        if not os.path.isdir(tdir):
            continue
        for fn in sorted(os.listdir(tdir)):
            if not (fn.startswith("ep") and fn.endswith(".json")):
                continue
            p = os.path.join(tdir, fn)
            try:
                rows.append(episode_row(p, meta))
            except Exception as ex:  # noqa: BLE001
                errors.append([p, "%s: %s" % (type(ex).__name__, ex)])
    return shard, rows, errors, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--match", default="robocasa", help="comma list: every substring must occur in the shard name")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shards-file", help="scan exactly these shard names (one per line) instead of --match")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    subs = [m for m in a.match.split(",") if m]
    if a.shards_file:
        shards = sorted({l.strip() for l in open(a.shards_file) if l.strip()})
    else:
        shards = sorted(s for s in os.listdir(os.path.join(ROOT, "runs", "w1-eval")) if all(m in s for m in subs))
    if a.limit:
        shards = shards[: a.limit]
    t0 = time.time()
    n_rows = n_err = 0
    keys = collections.defaultdict(lambda: collections.Counter())
    tmp = os.path.join(a.out, "episodes.jsonl.tmp")
    with open(tmp, "w") as out, open(os.path.join(a.out, "shards.jsonl.tmp"), "w") as sout, \
            ThreadPoolExecutor(a.workers) as ex:
        for i, (shard, rows, errors, meta) in enumerate(ex.map(scan_shard, shards)):
            for r in rows:
                out.write(json.dumps(r, sort_keys=True) + "\n")
                fam = (r["run_id"] or "").split("-")[0]
                for s in r["fx_subjects"]:
                    keys[(r["task"], "subject")][s] += 1
                for s in r["fx_locs"]:
                    keys[(r["task"], "loc")][s] += 1
            n_rows += len(rows)
            n_err += len(errors)
            sout.write(json.dumps({"shard": shard, "n": len(rows), "errors": errors[:5], "n_errors": len(errors),
                                   "unit": meta.get("unit"), "kind": meta.get("kind"), "bundle": meta.get("bundle"),
                                   "render": meta.get("render")}) + "\n")
            if (i + 1) % 250 == 0:
                print("%d/%d shards, %d rows, %d errors, %.0fs" % (i + 1, len(shards), n_rows, n_err, time.time() - t0),
                      flush=True)
    os.replace(tmp, os.path.join(a.out, "episodes.jsonl"))
    os.replace(os.path.join(a.out, "shards.jsonl.tmp"), os.path.join(a.out, "shards.jsonl"))
    json.dump({"%s|%s" % k: dict(v) for k, v in keys.items()}, open(os.path.join(a.out, "fixture_keys.json"), "w"),
              indent=1, sort_keys=True)
    print("done shards=%d rows=%d errors=%d %.0fs" % (len(shards), n_rows, n_err, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
