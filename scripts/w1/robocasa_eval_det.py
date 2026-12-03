#!/usr/bin/env python3
"""Runs a RoboCasa365 eval runner with deterministic reset scenes (2026-11-03, Context-for-VLA).

Loads robocasa_scene_order from this file's directory by path (nothing is added to sys.path) and applies it, appends
one line per start to <out>/scene-order-runner-<id>.jsonl (version, sha256 of this file and of the patch, pid, host,
time; <out> and <id> from the runner's --out / --runner-id), prints `SCENE_ORDER <version>` for the runner log, then
runs the runner in this process with runpy: same arguments, outputs and exit code.
usage: robocasa_eval_det.py RUNNER.py [runner arguments ...]
  in the shard probe: w1_runner_heartbeat.py --heartbeat FILE -- robocasa_eval_det.py CODE/robocasa_eval.py [args]
sys.path: the interpreter puts the directory of the script it started first. Under w1_runner_heartbeat.py (started
from the bundle's code directory) that is already the runner's directory and stays as it is; when this file is the
script started, its own directory is replaced by the runner's, as if the runner had been started. Either way every
module resolves as without the wrapper. Every arm of a comparison runs with this wrapper or without it, never mixed;
a runner log without the SCENE_ORDER line is an arm without the patch.
"""
import datetime
import hashlib
import importlib.util
import json
import os
import runpy
import socket
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PATCH = os.path.join(HERE, 'robocasa_scene_order.py')


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def option(argv, name):
    return argv[argv.index(name) + 1] if name in argv[:-1] else None


def main():
    if len(sys.argv) < 2 or not sys.argv[1].endswith('.py'):
        sys.exit(__doc__)
    runner = os.path.abspath(sys.argv[1])
    runner_dir = os.path.dirname(runner)
    real = os.path.realpath
    if sys.path and real(sys.path[0] or os.getcwd()) == real(HERE):
        sys.path[0] = runner_dir
    sys.path[:] = [p for i, p in enumerate(sys.path) if i == 0 or not p or real(p) != real(HERE)
                   or real(p) == real(runner_dir)]
    spec = importlib.util.spec_from_file_location('robocasa_scene_order', PATCH)
    patch = importlib.util.module_from_spec(spec)
    sys.modules['robocasa_scene_order'] = patch
    spec.loader.exec_module(patch)
    version = patch.apply()
    args = sys.argv[2:]
    out, runner_id = option(args, '--out'), option(args, '--runner-id') or '0'
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, 'scene-order-runner-%s.jsonl' % runner_id), 'a') as f:
            f.write(json.dumps({'version': version, 'wrapper_sha256': sha(os.path.abspath(__file__)),
                                'patch_sha256': sha(PATCH), 'runner': runner, 'runner_sha256': sha(runner),
                                'pid': os.getpid(), 'host': socket.gethostname(),
                                'at': datetime.datetime.now(datetime.timezone.utc).isoformat()},
                               sort_keys=True) + '\n')
    print('SCENE_ORDER %s' % version, flush=True)
    sys.argv = [runner] + args
    runpy.run_path(runner, run_name='__main__')


if __name__ == '__main__':
    main()
