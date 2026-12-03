#!/usr/bin/env python3
"""Shadow query (2026-10-11, stage-1 closure P1-1a): patch a probe bundle's RoboCasa runner (code/robocasa_eval.py of
w1-eval-bundle-w4rp-d100 / -d025, i.e. the W1 runner plus the W4R --action-log / --noise episode flags).

Adds opt-in runner flags; without them the runner behaves exactly as the input file:
  --shadow-port-file F [--shadow-server-pid P --shadow-expect-instance I --shadow-expect-run R]
        a second, logging-only W1 policy server. At every episode reset it gets the same reset message; at every
        policy query it gets exactly the request the executed server got (same images, state, prompt, chunk index
        and noise seed). Its chunk is checked (shape, finite) and stored, never executed. Its identity must be a W1
        server of the same environment, protocol, served condition and max_token_len as the executed server, with a
        different checkpoint (unless both are stub/mock servers); --shadow-expect-run pins its run_id.
        A shadow failure is an episode error (retried like any server failure); both connections are re-made.
  --state-log
        the timing npz also stores query_state (n_calls x 16, robocasa_obs.policy_state at every query),
        query_digest (n_calls, sha256[:16] of the three 224x224 request images) and step_state (n_steps x 16, the
        state after every env.step), so action size, chunk-to-chunk reversals and robot motion can be recomputed.
Timing npz with a shadow: shadow_chunks (n_calls x 10 x 12, float32), shadow_server_ms, shadow_rtt_s; next to the
W4R 'chunks' (--action-log) of the executed server. The episode JSON gets 'shadow' (run, instance, calls, rtt) and
'shadow_instance'; the runner JSON gets 'shadow_server' (the shadow identity).

Usage: python3 patch_runner_shadow.py IN.py OUT.py
"""
import sys

HELPERS = '''

# --- shadow query (2026-10-11, stage-1 closure P1-1a; scripts/w1/patches/patch_runner_shadow.py) -------------------
def shadow_args(a):
    """The runner arguments with the executed server's connection fields replaced by the shadow server's."""
    import argparse as _argparse
    s = _argparse.Namespace(**vars(a))
    s.port, s.port_file, s.server_pid = 0, a.shadow_port_file, a.shadow_server_pid
    s.expect_instance = a.shadow_expect_instance
    return s


def check_shadow_identity(primary, shadow, a):
    """The shadow must answer the same request the same way the executed server would parse it."""
    p, s = primary.metadata.get("context_vla") or {}, shadow.metadata.get("context_vla") or {}
    problems = [k for k in ("protocol", "env", "w1", "eval_condition", "max_token_len", "action_horizon",
                            "output_action_dim", "normalization") if p.get(k) != s.get(k)]
    if a.shadow_expect_run and s.get("run_id") != a.shadow_expect_run:
        problems.append("run_id %s != %s" % (s.get("run_id"), a.shadow_expect_run))
    if s.get("instance_id") == p.get("instance_id"):
        problems.append("same instance as the executed server")
    real = not (p.get("mock") or p.get("stub_model") or s.get("mock") or s.get("stub_model"))
    if real and (s.get("transfer_manifest_sha256") == p.get("transfer_manifest_sha256")
                 or (s.get("run_id"), s.get("step")) == (p.get("run_id"), p.get("step"))):
        problems.append("same checkpoint as the executed server")
    if problems:
        raise ServerFailure("shadow server identity (%s): %s" % (", ".join(problems), json.dumps(s, sort_keys=True,
                                                                                               default=str)[:2000]))
    return s


'''

REPLACEMENTS = [
    # helpers before the env holder
    ('\n\nclass EnvHolder:\n', HELPERS + 'class EnvHolder:\n'),
    # run_episode gets the shadow connection
    ('def run_episode(conn, env, item, args, horizon, record_video):\n',
     'def run_episode(conn, env, item, args, horizon, record_video, shadow=None):\n'),
    ('    ack = conn.infer({ro.CONTROL_KEY: control})\n'
     '    if not ack.get("context_audit", {}).get("reset"):\n'
     '        raise ServerFailure("server did not acknowledge the episode reset")\n',
     '    ack = conn.infer({ro.CONTROL_KEY: control})\n'
     '    if not ack.get("context_audit", {}).get("reset"):\n'
     '        raise ServerFailure("server did not acknowledge the episode reset")\n'
     '    if shadow is not None:  # shadow query: same reset message\n'
     '        sack = shadow.infer({ro.CONTROL_KEY: dict(control)})\n'
     '        if not sack.get("context_audit", {}).get("reset"):\n'
     '            raise ServerFailure("shadow server did not acknowledge the episode reset")\n'),
    ('    chunk_log = []  # W4R probe (--action-log)\n',
     '    chunk_log = []  # W4R probe (--action-log)\n'
     '    shadow_log, shadow_ms, shadow_rtt = [], [], []  # shadow query\n'
     '    query_state, query_digest, step_state = [], [], []  # --state-log\n'),
    ('            if getattr(args, "action_log", False):  # W4R probe\n'
     '                chunk_log.append(np.asarray(chunk, dtype=np.float32))\n'
     '            plan.extend(chunk[: args.replan_steps])\n',
     '            if getattr(args, "action_log", False):  # W4R probe\n'
     '                chunk_log.append(np.asarray(chunk, dtype=np.float32))\n'
     '            if getattr(args, "state_log", False):\n'
     '                query_state.append(ro.policy_state(obs))\n'
     '                query_digest.append(ro.sha(np.concatenate([np.asarray(element[k]).reshape(-1)\n'
     '                                                           for k, _ in ro.CAMERAS]))[:16])\n'
     '            if shadow is not None:  # shadow query: the identical request, logged, never executed\n'
     '                t1 = time.perf_counter()\n'
     '                sreply = shadow.infer(element)\n'
     '                shadow_rtt.append(time.perf_counter() - t1)\n'
     '                schunk = np.asarray(sreply["actions"], dtype=np.float64)\n'
     '                if schunk.shape != chunk.shape or not np.all(np.isfinite(schunk)):\n'
     '                    raise ServerFailure("bad shadow action chunk %s" % (schunk.shape,))\n'
     '                shadow_log.append(np.asarray(schunk, dtype=np.float32))\n'
     '                shadow_ms.append(float(sreply.get("server_timing", {}).get("infer_ms", np.nan)))\n'
     '            plan.extend(chunk[: args.replan_steps])\n'),
    ('        with deadline(args.step_timeout, "env.step"):\n'
     '            obs, _, _, _, info = step(convert_action(action))\n'
     '        step_s.append(time.perf_counter() - t0)\n',
     '        with deadline(args.step_timeout, "env.step"):\n'
     '            obs, _, _, _, info = step(convert_action(action))\n'
     '        step_s.append(time.perf_counter() - t0)\n'
     '        if getattr(args, "state_log", False):\n'
     '            step_state.append(ro.policy_state(obs))\n'),
    ('    if getattr(args, "action_log", False):  # W4R probe\n'
     '        timing["chunks"] = np.asarray(chunk_log, np.float32)\n'
     '    return row, timing, frames\n',
     '    if getattr(args, "action_log", False):  # W4R probe\n'
     '        timing["chunks"] = np.asarray(chunk_log, np.float32)\n'
     '    if getattr(args, "state_log", False):\n'
     '        timing["query_state"] = np.asarray(query_state, np.float32).reshape(-1, ro.STATE_DIM)\n'
     '        timing["query_digest"] = np.asarray(query_digest, dtype="S16")\n'
     '        timing["step_state"] = np.asarray(step_state, np.float32).reshape(-1, ro.STATE_DIM)\n'
     '    if shadow is not None:\n'
     '        timing["shadow_chunks"] = np.asarray(shadow_log, np.float32)\n'
     '        timing["shadow_server_ms"] = np.asarray(shadow_ms, np.float32)\n'
     '        timing["shadow_rtt_s"] = np.asarray(shadow_rtt, np.float32)\n'
     '        ident = shadow.metadata.get("context_vla") or {}\n'
     '        row["shadow"] = {"run_id": ident.get("run_id"), "step": ident.get("step"),\n'
     '                         "instance": ident.get("instance_id"), "calls": len(shadow_log),\n'
     '                         "rtt_ms": stats_ms(shadow_rtt), "executed": False}\n'
     '    return row, timing, frames\n'),
    # Runner: shadow connection next to the executed one
    ('        self.conn = None\n        self.est = {"step_s": args.est_step_s, "reset_s": 60.0}\n',
     '        self.conn = None\n        self.shadow = None  # shadow query (--shadow-port-file)\n'
     '        self.est = {"step_s": args.est_step_s, "reset_s": 60.0}\n'),
    ('               "server_instance": (self.conn.metadata.get("context_vla") or {}).get("instance_id"),\n',
     '               "server_instance": (self.conn.metadata.get("context_vla") or {}).get("instance_id"),\n'
     '               "shadow_instance": ((self.shadow.metadata.get("context_vla") or {}).get("instance_id")\n'
     '                                   if self.shadow is not None else None),\n'),
    ('            result, timing, frames = run_episode(self.conn, env, it, a, a.max_steps or it["horizon"], record_video)\n',
     '            result, timing, frames = run_episode(self.conn, env, it, a, a.max_steps or it["horizon"], record_video,\n'
     '                                                 shadow=self.shadow)\n'),
    ('            try:\n'
     '                self.conn = Connection(a).connect()\n'
     '            except Exception as again:  # noqa: BLE001\n'
     '                raise ServerFailure("policy server unreachable after an episode error: %r" % again) from again\n',
     '            try:\n'
     '                self.conn = Connection(a).connect()\n'
     '                if self.shadow is not None:  # shadow query: re-make the shadow connection too\n'
     '                    self.shadow = Connection(shadow_args(a)).connect()\n'
     '                    check_shadow_identity(self.conn, self.shadow, a)\n'
     '            except Exception as again:  # noqa: BLE001\n'
     '                raise ServerFailure("policy server unreachable after an episode error: %r" % again) from again\n'),
    # flags
    ('    p.add_argument("--action-log", action="store_true",\n'
     '                   help="W4R probe: store every returned action chunk in the timing npz (key chunks)")\n',
     '    p.add_argument("--action-log", action="store_true",\n'
     '                   help="W4R probe: store every returned action chunk in the timing npz (key chunks)")\n'
     '    p.add_argument("--shadow-port-file", type=pathlib.Path, default=None,\n'
     '                   help="shadow query: port file of a second, logging-only policy server (never executed)")\n'
     '    p.add_argument("--shadow-server-pid", type=int, default=0)\n'
     '    p.add_argument("--shadow-expect-instance", default="")\n'
     '    p.add_argument("--shadow-expect-run", default="", help="shadow query: the shadow server\'s run_id")\n'
     '    p.add_argument("--state-log", action="store_true",\n'
     '                   help="store the policy state at every query and env step, and an image digest per query")\n'),
    # connect the shadow right after the executed server
    ('        runner.conn = Connection(a).connect()\n'
     '        record["server"] = runner.conn.metadata.get("context_vla")\n',
     '        runner.conn = Connection(a).connect()\n'
     '        record["server"] = runner.conn.metadata.get("context_vla")\n'
     '        if a.shadow_port_file is not None:  # shadow query (2026-10-11)\n'
     '            runner.shadow = Connection(shadow_args(a)).connect()\n'
     '            record["shadow_server"] = check_shadow_identity(runner.conn, runner.shadow, a)\n'),
]


def patch(text):
    for old, new in REPLACEMENTS:
        if text.count(old) != 1:
            raise SystemExit('patch anchor found %d times: %r' % (text.count(old), old[:80]))
        text = text.replace(old, new)
    return text


def main():
    src, dst = sys.argv[1], sys.argv[2]
    text = patch(open(src).read())
    compile(text, dst, 'exec')
    open(dst, 'w').write(text)
    print('patched', src, '->', dst)


if __name__ == '__main__':
    main()
