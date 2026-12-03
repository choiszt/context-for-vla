#!/usr/bin/env python3
"""Label rendered simulator assets with the labelling LLM (gpt-6-astra via `codex exec`, read-only sandbox); runs on the Mac.

  label_assets.py --pass 1|2 --assets A.jsonl[,B.jsonl] --renders DIR --out DIR
                  [--ids FILE] [--max-priority N] [--concurrency 6] [--effort low] [--limit N] [--require-crop]

Pass 1: prompt variant A, canonical image order. Pass 2 (independent re-label of a sample + flagged assets): a fresh
`codex exec --ephemeral` session per asset, paraphrased prompt variant B and a shuffled image order (seeded by the
asset id).  Both passes use the same closed-vocabulary JSON schema (--output-schema) and are validated here; one
retry on an invalid reply or a transient failure.  Output: OUT/pass<k>/<asset>.json (valid) or
OUT/pass<k>/_failed/<asset>.json.  Assets with a valid file are skipped (resume).
The provider's working root (-C) is a neutral per-call directory holding only that call's images; the schema and the
reply file live in a sibling directory.  Rate/usage-limit replies back off (2, 4, 8 ... minutes, at most 30); after
--max-limit-hits consecutive ones the run stops and writes OUT/pass<k>/_STOPPED.json.  Replies are data only.
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_spec as LS  # noqa: E402

CODEX = os.path.expanduser("~/.local/bin/codex")
MODEL = "gpt-6-astra"
WORK = "/tmp/vlbl/w"
LIMIT_PAT = re.compile(r"rate.?limit|usage.?limit|429|quota|too many requests|limit reached|exceeded your|"
                       r"try again (?:later|in)|upgrade to|purchase more", re.I)


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def roles_for(asset, adir, meta):
    """Image roles in canonical order; None if any expected file is missing (e.g. a dir still being copied).
    Open-state views are expected exactly when meta.json lists them; the crop when scene.json exists (RoboCasa)
    or meta.json has a scene record (LIBERO)."""
    files = dict(LS.ROLE_FILES)
    if asset.get("kind") == "surface":
        roles = ["frame512", "frame256"]
    else:
        roles = ["az045", "az135", "az225", "az315", "top"]
        if meta.get("views_open"):
            roles += ["open_az045", "open_az315"]
        has_scene = os.path.exists(os.path.join(adir, "scene.json")) or (meta.get("scene") or {}).get("visible_px")
        if has_scene:
            roles.append("crop")
    ok = all(os.path.exists(os.path.join(adir, files[r])) for r in roles)
    return roles if ok else None


class Limiter:
    def __init__(self, max_hits):
        self.lock = threading.Lock()
        self.hits = 0
        self.max_hits = max_hits
        self.stopped = False
        self.pause_until = 0.0

    def wait(self):
        while True:
            with self.lock:
                left = self.pause_until - time.time()
                if left <= 0 or self.stopped:
                    return
            time.sleep(min(left, 15))

    def hit(self):
        with self.lock:
            self.hits += 1
            back = min(60 * 2 ** self.hits, 1800)
            self.pause_until = max(self.pause_until, time.time() + back)
            if self.hits >= self.max_hits:
                self.stopped = True
            return back

    def ok(self):
        with self.lock:
            self.hits = 0


def codex_call(wdir, sdir, imgs, prompt, with_crop, effort, timeout):
    t0 = time.time()
    sch = os.path.join(sdir, "schema.json")
    json.dump(LS.schema(with_crop), open(sch, "w"))
    out = os.path.join(sdir, "reply.json")
    cmd = [CODEX, "exec", "--ignore-user-config", "--ignore-rules", "-m", MODEL,
           "-c", 'model_reasoning_effort="%s"' % effort, "-s", "read-only", "--skip-git-repo-check", "--ephemeral",
           "-C", wdir]
    for p in imgs:
        cmd += ["-i", p]
    cmd += ["--output-schema", sch, "-o", out, prompt]
    try:
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout, cwd=wdir)
        rc, so, se = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as e:
        rc, so, se = -9, (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""), "timeout"
    text = open(out).read() if os.path.exists(out) else ""
    m = re.search(r"tokens used\s*\n?\s*([\d,]+)", (so or "") + (se or ""))
    usage = {"tokens_used": int(m.group(1).replace(",", ""))} if m else {}
    tail = ((so or "")[-1200:] + "\n" + (se or "")[-1200:]) if (rc or not text) else ""
    return {"rc": rc, "text": text, "usage": usage, "latency_s": round(time.time() - t0, 1), "log_tail": tail}


def label_one(lim, asset, adir, out_dir, idx, pass_no, effort, timeout):
    ok_p = os.path.join(out_dir, asset["asset_id"] + ".json")
    if os.path.exists(ok_p):
        return "skip"
    meta_p = os.path.join(adir, "meta.json")
    if not os.path.exists(meta_p):
        return "no-render"
    meta = json.load(open(meta_p))
    roles = roles_for(asset, adir, meta)
    if not roles:
        return "no-render"
    if pass_no == 2:
        roles = LS.shuffled_roles(roles, asset["asset_id"])
    variant = "A" if pass_no == 1 else "B"
    files = dict(LS.ROLE_FILES)
    imgs = [os.path.join(adir, files[r]) for r in roles]
    with_crop = "crop" in roles or asset.get("kind") == "surface"
    size = [100.0 * v for v in meta.get("bbox_size_m") or [0, 0, 0]]
    scene_kind = "kitchen" if asset["env"] == "robocasa" else "tabletop"
    prompt = LS.build_prompt(asset, size, roles, scene_kind, variant)
    base = os.path.join(WORK, "p%d-%d-%05d" % (pass_no, os.getpid(), idx))   # unique per run and call
    wdir, sdir = os.path.join(base, "w"), os.path.join(base, "s")
    attempts = []
    for attempt in (1, 2, 3):
        if lim.stopped:
            break
        lim.wait()
        shutil.rmtree(base, ignore_errors=True)
        os.makedirs(wdir)
        os.makedirs(sdir)
        local = []
        for k, p in enumerate(imgs, 1):
            q = os.path.join(wdir, "%d.png" % k)
            shutil.copyfile(p, q)
            local.append(q)
        res = codex_call(wdir, sdir, local, prompt, with_crop, effort, timeout)
        res["attempt"], res["at"] = attempt, now()
        parsed, errs = None, []
        normalized = False
        try:
            parsed = LS.parse_json(res["text"])
            normalized = LS.normalize_label(parsed)
            errs = LS.validate(parsed, with_crop)
        except Exception as e:  # noqa: BLE001
            errs = ["parse: %r" % e]
        res["errors"] = errs
        att = {k: res[k] for k in ("attempt", "at", "rc", "latency_s", "usage", "errors", "log_tail")}
        att["normalized"] = normalized
        if errs:
            att["reply_head"] = (res.get("text") or "")[:600]
        attempts.append(att)
        if not errs:
            lim.ok()
            rec = {"asset_id": asset["asset_id"], "env": asset["env"], "kind": asset["kind"],
                   "category": asset["category"], "pass": pass_no, "provider": "openai-codex-cli", "model": MODEL,
                   "effort": effort, "prompt_variant": variant, "image_roles": roles,
                   "spec_version": LS.SPEC_VERSION, "label": parsed, "raw_text": res["text"],
                   "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                   "images": [{"role": r, "sha256": sha(p)} for r, p in zip(roles, imgs)],
                   "with_crop": with_crop, "attempts": attempts, "labeled_at": now()}
            json.dump(rec, open(ok_p + ".tmp", "w"), indent=1)
            os.replace(ok_p + ".tmp", ok_p)
            shutil.rmtree(base, ignore_errors=True)
            return "ok"
        blob = (res.get("text") or "") + " " + (res.get("log_tail") or "")
        if (res["rc"] != 0 or not res.get("text")) and LIMIT_PAT.search(blob):
            back = lim.hit()
            print(json.dumps({"asset": asset["asset_id"], "limit_backoff_s": back, "tail": blob[-300:]}), flush=True)
    os.makedirs(os.path.join(out_dir, "_failed"), exist_ok=True)
    json.dump({"asset_id": asset["asset_id"], "pass": pass_no, "attempts": attempts, "prompt": prompt,
               "image_roles": roles, "at": now(), "stopped": lim.stopped},
              open(os.path.join(out_dir, "_failed", asset["asset_id"] + ".json"), "w"), indent=1)
    shutil.rmtree(base, ignore_errors=True)
    return "failed"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pass", dest="pass_no", type=int, required=True, choices=[1, 2])
    ap.add_argument("--assets", required=True)
    ap.add_argument("--renders", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", default="")
    ap.add_argument("--max-priority", type=int, default=9)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--timeout", type=int, default=420)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-limit-hits", type=int, default=6)
    ap.add_argument("--require-crop", action="store_true", help="RoboCasa objects: skip until the in-scene crop exists")
    a = ap.parse_args()
    rows = []
    for f in a.assets.split(","):
        rows += [json.loads(l) for l in open(f) if l.strip()]
    if a.ids:
        want = [l.split()[0] for l in open(a.ids) if l.strip() and not l.startswith("#")]
        pos = {k: i for i, k in enumerate(want)}
        rows = sorted([r for r in rows if r["asset_id"] in pos], key=lambda r: pos[r["asset_id"]])
    else:
        rows.sort(key=lambda r: (r.get("priority", 9), r["asset_id"]))
    rows = [r for r in rows if r.get("priority", 9) <= a.max_priority]
    out_dir = os.path.join(a.out, "pass%d" % a.pass_no)
    os.makedirs(out_dir, exist_ok=True)
    todo = []
    for r in rows:
        adir = os.path.join(a.renders, r["env"], r["asset_id"])
        if os.path.exists(os.path.join(out_dir, r["asset_id"] + ".json")):
            continue
        if a.require_crop and r["env"] == "robocasa" and r["kind"] == "object" and \
                not os.path.exists(os.path.join(adir, "scene_crop.png")):
            continue
        todo.append((r, adir))
    if a.limit:
        todo = todo[:a.limit]
    lim = Limiter(a.max_limit_hits)
    stats = {"ok": 0, "failed": 0, "skip": 0, "no-render": 0}
    t0 = time.time()
    print(json.dumps({"pass": a.pass_no, "todo": len(todo), "concurrency": a.concurrency, "effort": a.effort,
                      "model": MODEL, "at": now()}), flush=True)
    lock = threading.Lock()

    def work(item):
        i, (r, adir) = item
        if lim.stopped:
            return
        try:
            res = label_one(lim, r, adir, out_dir, i, a.pass_no, a.effort, a.timeout)
        except Exception as e:  # noqa: BLE001
            res = "failed"
            print(json.dumps({"asset": r["asset_id"], "exception": repr(e)[:300]}), flush=True)
        with lock:
            stats[res] = stats.get(res, 0) + 1
            n = stats["ok"] + stats["failed"]
            if res in ("ok", "failed"):
                el = time.time() - t0
                print(json.dumps({"asset": r["asset_id"], "result": res, "done": n, "todo": len(todo),
                                  "per_min": round(60 * n / max(el, 1), 2), "t": now()}), flush=True)
    with ThreadPoolExecutor(a.concurrency) as ex:
        list(ex.map(work, enumerate(todo)))
    summ = {"pass": a.pass_no, "stats": stats, "wall_s": round(time.time() - t0, 1), "stopped": lim.stopped,
            "at": now()}
    if lim.stopped:
        json.dump(summ, open(os.path.join(out_dir, "_STOPPED.json"), "w"), indent=1)
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
