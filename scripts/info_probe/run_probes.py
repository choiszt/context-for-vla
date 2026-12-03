#!/usr/bin/env python3
"""Run probe.py on every shard whose features exist (information probes, 2026-10-29). Dev host, system python3.

Order: the 13 main checkpoints (100 % data, C[0], every text condition), then the blank-image controls and the
shuffled-label controls of the same checkpoints, then the data-scale checkpoints (V_VL only). At most --parallel probe
processes at a time, each with --jobs workers (the container has 8 cores shared with other work). Results go to
runs/info-probe/probe-results/<shard>[-shuffle].json; a shard with a result is skipped, so the script can be run again
as features arrive. With --wait-hours it keeps going until every planned shard has a result or the time is up.

  python3 scripts/info_probe/run_probes.py [--wait-hours 8]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
JOB = ROOT / 'runs/info-probe'
OUT = JOB / 'probe-results'
FRAMES = JOB / 'frames-v1'
# text conditions per env (prompt tables): LIBERO L0 (no text) and L1 / L2 (old instruction variants) are not used
CONDITIONS = {'libero': 'L4,L5,L5N', 'robomme': 'I+P,I+M,I+PM,N', 'robocasa': 'I+P,I+M,I+PM,N'}
# decision labels per env; RoboMME memory (1.6k per-episode strings) and RoboCasa text (311 phrases) are left out
TARGETS = {'libero': 'subtask,phase,goal,satisfied,holding,actions', 'robomme': 'progress,completed,actions',
           'robocasa': 'subtask,stage,skill,actions'}


BASELINE_BLANK = False


def plan():
    sys.path.insert(0, str(ROOT / 'scripts/info_probe'))
    import ip_job
    items = []
    for fam, env, tag, run_id, step, blank in ip_job.shards([], [], ['main', 'blank', 'scale']):
        sdir = ip_job.shard_dir(fam, env, tag)
        base = {'shard': sdir.name, 'env': env, 'features': str(sdir / 'out/features')}
        if tag == 'd100':
            blank_dir = ip_job.shard_dir(fam, env, 'd100-blank')
            items.append(dict(base, prio=0, mode='main', shuffle=False, out=sdir.name,
                              baseline=str(blank_dir / 'out/features')))
            items.append(dict(base, prio=2, mode='vl', shuffle=True, out=sdir.name + '-shuffle'))
        elif blank:
            items.append(dict(base, prio=1, mode='vl', shuffle=False, out=sdir.name))
        else:
            items.append(dict(base, prio=3, mode='vl', shuffle=False, out=sdir.name))
    return sorted(items, key=lambda x: (x['prio'], x['shard']))


def command(it, jobs):
    cmd = [sys.executable, str(ROOT / 'scripts/info_probe/probe.py'), '--env', it['env'], '--frames', str(FRAMES),
           '--features', it['features'], '--out', str(OUT / (it['out'] + '.json')), '--mode', it['mode'],
           '--targets', TARGETS[it['env']], '--jobs', str(jobs)]
    if it['mode'] == 'main':
        cmd += ['--conditions', CONDITIONS[it['env']]]
    if it['shuffle']:
        cmd += ['--shuffle']
    if it.get('baseline') and BASELINE_BLANK:
        cmd += ['--baseline-features', it['baseline']]
    return cmd


def main():
    global OUT, BASELINE_BLANK
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--parallel', type=int, default=2)
    ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--wait-hours', type=float, default=0.0)
    ap.add_argument('--out-dir', default=str(OUT))
    ap.add_argument('--baseline-blank', action='store_true',
                    help='main probes: the same checkpoint\'s blank-image features enter the (nested) baseline')
    ap.add_argument('--prio-max', type=int, default=3, help='0 main, 1 blank controls, 2 shuffled labels, 3 scale')
    a = ap.parse_args()
    OUT, BASELINE_BLANK = Path(a.out_dir), a.baseline_blank
    OUT.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + a.wait_hours * 3600
    running, failed = {}, set()
    while True:
        items = [it for it in plan() if it['prio'] <= a.prio_max]
        for out, (proc, log) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                if proc.returncode != 0:
                    failed.add(out)
                print(json.dumps({'done': out, 'exit': proc.returncode, 'at': time.strftime('%H:%M:%S')}), flush=True)
                del running[out]
        todo = [it for it in items if not (OUT / (it['out'] + '.json')).is_file() and it['out'] not in running
                and it['out'] not in failed
                and Path(it['features'] + '.npz').is_file() and Path(it['features'] + '.json').is_file()]
        while todo and len(running) < a.parallel:
            it = todo.pop(0)
            log = open(OUT / (it['out'] + '.log'), 'w')
            running[it['out']] = (subprocess.Popen(command(it, a.jobs), stdout=log, stderr=subprocess.STDOUT), log)
            print(json.dumps({'start': it['out'], 'mode': it['mode'], 'at': time.strftime('%H:%M:%S')}), flush=True)
        finished = all((OUT / (it['out'] + '.json')).is_file() for it in items)
        if finished or (not running and (not todo) and time.time() > deadline):
            break
        time.sleep(30)
    print(json.dumps({'results': len(list(OUT.glob('*.json'))), 'all_planned_done': finished}), flush=True)


if __name__ == '__main__':
    main()
