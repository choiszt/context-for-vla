#!/usr/bin/env python3
"""Run the five fixed prefix diagnostics serially; never produce release acceptance.

Each prefix gets a fresh Python process, <=900 seconds plus <=20 seconds of
termination grace. The worker's absolute deadline also bounds the whole batch.
This runs on a GPU worker; it never acquires the developer-container heavy lock.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import robocasa_legacy_pm_prefix_diagnostic as diagnostic

VERSION = 'robocasa-legacy-pm-prefix-batch-v1'
DIAGNOSTIC_SHA = '133cbcc6677077f98201998995853cfa45ff4d7a7f67100e62c9f2ee7c5132f1'
REPLAY_SHA = 'bb9569616713cbaec9d8fd182432e25cca5ec2ddaa106ad15ce6ec6cc89c7b3d'
PREFIX_SECONDS = 900
KILL_GRACE_SECONDS = 20


def group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # Unconfirmed cleanup must stop later prefixes.


def clear_group(proc, grace):
    """Reap the parent and prove the entire process group is gone, or fail closed."""
    proc.poll()
    if not group_alive(proc.pid):
        return True
    # The total cleanup envelope is ``grace`` (20s in production), including
    # up to 2s to confirm SIGKILL cleanup; it is not 20s plus another 2s.
    confirm = min(2, grace)
    for sig, seconds in ((signal.SIGTERM, max(0, grace-confirm)), (signal.SIGKILL, confirm)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass
        except PermissionError:
            # A group can be transiently unaddressable while its leader exits.
            # Only the later absence check may certify cleanup; otherwise the
            # caller receives kill_pending and must not launch another prefix.
            pass
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            proc.poll()
            if not group_alive(proc.pid):
                return True
            time.sleep(min(0.05, max(0, end-time.monotonic())))
    proc.poll()
    return not group_alive(proc.pid)


def run_one(command, log, seconds, stop_requested=lambda: False, grace=KILL_GRACE_SECONDS):
    """Supervise one process group; return a failure for timeout or interruption."""
    started = time.monotonic()
    reason, error, cleared = None, None, True
    proc = None
    with Path(log).open('x') as output:
        try:
            proc = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
            while proc.poll() is None:
                remaining = seconds - (time.monotonic() - started)
                if stop_requested() or remaining <= 0:
                    reason = 'interrupted' if stop_requested() else 'timeout'
                    break
                try:
                    proc.wait(timeout=min(0.25, remaining))
                except subprocess.TimeoutExpired:
                    pass
        except BaseException as exc:
            reason = 'supervisor_error'
            error = type(exc).__name__ + ': ' + str(exc)
        finally:
            if proc is not None:
                try:
                    proc.poll()
                    if group_alive(proc.pid) and reason is None:
                        reason = 'descendants_survived'
                    cleared = clear_group(proc, grace)
                except BaseException as exc:
                    cleared = False
                    error = 'cleanup failed: ' + type(exc).__name__ + ': ' + str(exc)
                if not cleared:
                    reason = 'kill_pending'
    return dict(exit_code=proc.returncode if proc is not None else None, termination=reason,
                pid=proc.pid if proc is not None else None, process_group_cleared=cleared,
                elapsed_s=round(time.monotonic() - started, 3), error=error)


def command_for(args, episode, target):
    return [sys.executable, '-B', str(Path(diagnostic.__file__).resolve()),
            '--root', args.root, '--replay-code-dir', args.replay_code_dir,
            '--release', args.release, '--eval-code-dir', args.eval_code_dir,
            '--data-root', args.data_root, '--episode', episode, '--out', str(target),
            '--expected-script-sha256', DIAGNOSTIC_SHA, '--expected-replay-sha256', REPLAY_SHA]


def completed_diagnostic(path, episode):
    value = json.loads(gzip.decompress(Path(path).read_bytes()))
    count = diagnostic.PREFIX_ENDS[episode] + 1
    if value.get('version') != diagnostic.VERSION or value.get('result') != 'diagnostic_complete' \
            or value.get('episode_id') != episode or value.get('prefix_frames') != count \
            or value.get('prefix_end_inclusive') != count - 1:
        raise ValueError('diagnostic identity/completeness mismatch')
    if any(value.get(k) is not False for k in ('accepted_for_release', 'training_labels_produced',
                                              'complete_episode', 'clean_rgb_verified')) or 'records' in value:
        raise ValueError('diagnostic output has an invalid acceptance/label claim')
    if [row.get('frame') for row in value.get('trace', [])] != list(range(count)):
        raise ValueError('incomplete diagnostic trace')
    return dict(output_sha256=diagnostic.sha_file(path), prefix_frames=count,
                mismatches=len(value['new_mismatch_frames_in_prefix']))


def execute(args, runner=run_one):
    out = Path(args.out_dir)
    out.mkdir()  # A retry must use a new directory; never overwrite prior evidence.
    rows, stopped = [], []
    old_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    for sig in old_handlers:
        signal.signal(sig, lambda received, frame: stopped.append(received))
    try:
        for eid in diagnostic.PREFIX_ENDS:
            remaining = args.deadline_unix - time.time()
            row = dict(episode_id=eid, result='failed', accepted_for_release=False)
            if stopped or remaining <= KILL_GRACE_SECONDS + 2:
                row.update(termination='not_started', reason='interrupted' if stopped else 'batch_deadline')
                rows.append(row)
                continue
            target = out / (eid + '.legacy-pm-diagnostic.json.gz')
            command = command_for(args, eid, target)
            seconds = min(PREFIX_SECONDS, remaining - KILL_GRACE_SECONDS - 2)
            row.update(command=command, output=str(target), timeout_seconds=seconds)
            try:
                outcome = runner(command, out / (eid + '.log'), seconds, lambda: bool(stopped))
                row.update(outcome)
                if outcome.get('process_group_cleared') is not True:
                    row['termination'] = outcome['termination'] = 'kill_pending'
                if outcome.get('termination') in ('interrupted', 'kill_pending'):
                    stopped.append(outcome['termination'])
                if outcome.get('exit_code') == 0 and outcome.get('termination') is None \
                        and outcome.get('process_group_cleared') is True:
                    row.update(completed_diagnostic(target, eid), result='diagnostic_complete')
            except Exception as exc:
                row['error'] = type(exc).__name__ + ': ' + str(exc)
            rows.append(row)
            # Persist each result even if a later renderer hangs or the worker stops.
            with (out / (eid + '.receipt.json')).open('x') as f:
                json.dump(row, f, indent=1); f.write('\n')
            print(json.dumps({k: row.get(k) for k in ('episode_id', 'result', 'termination', 'exit_code')}), flush=True)
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
    complete = sum(row['result'] == 'diagnostic_complete' for row in rows)
    summary = dict(version=VERSION, result='diagnostic_batch_complete' if complete == 5 else 'diagnostic_batch_incomplete',
                   accepted_for_release=False, training_labels_produced=False, simulation_acceptance=False,
                   selected=5, completed=complete, failed=5-complete, rows=rows,
                   batch_sha256=diagnostic.sha_file(__file__), diagnostic_sha256=DIAGNOSTIC_SHA,
                   replay_sha256=REPLAY_SHA, deadline_unix=args.deadline_unix,
                   serial_processes=True, maximum_concurrent_prefixes=1,
                   prefix_timeout_seconds=PREFIX_SECONDS, kill_grace_seconds=KILL_GRACE_SECONDS)
    with (out / 'batch-summary.json').open('x') as f:
        json.dump(summary, f, indent=1); f.write('\n')
    return (0 if complete == 5 else 2), summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'replay-code-dir', 'release', 'eval-code-dir', 'data-root', 'out-dir', 'expected-batch-sha256'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--deadline-unix', required=True, type=float)
    args = parser.parse_args(argv)
    for name in ('root', 'replay_code_dir', 'release', 'eval_code_dir', 'data_root', 'out_dir'):
        setattr(args, name, str(diagnostic.absolute_path(getattr(args, name))))
    output, root = Path(args.out_dir), Path(args.root)
    if output.exists() or not output.parent.is_dir() or not output.is_relative_to(root / 'logs') \
            or output.is_relative_to(root / 'logs/w8-20261017'):
        parser.error('new separate output directory below root/logs with existing parent required')
    if not math.isfinite(args.deadline_unix) or args.deadline_unix <= 0:
        parser.error('finite positive worker deadline required')
    if diagnostic.sha_file(__file__) != args.expected_batch_sha256 \
            or diagnostic.sha_file(diagnostic.__file__) != DIAGNOSTIC_SHA \
            or diagnostic.sha_file(Path(args.replay_code_dir) / 'w8rc_replay.py') != REPLAY_SHA:
        parser.error('frozen batch/diagnostic/replay SHA mismatch')
    if os.environ.get('MUJOCO_GL') != 'egl':
        parser.error('EGL required; no OSMesa fallback')
    code, _ = execute(args)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
