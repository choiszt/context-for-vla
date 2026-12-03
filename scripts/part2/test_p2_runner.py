#!/usr/bin/env python3
"""OSMesa CPU test of the Part 2 LIBERO runner on the dev host (Context-for-VLA, 2026-11-03). Under the heavy lock:
  flock -w 14400 /tmp/context-vla-heavy.lock nice -n 10 scripts/dyn_eval/simenv.sh scripts/part2/test_p2_runner.py \
      --work /tmp/p2-runner-test --report logs/p2-harness-20261103/test-p2-runner.json
The runner runs as in an evaluation bundle: the scripts/ of a frozen LIBERO bundle (--base; default the B1 shards'
runs/lad0926-eval-bundle-v5, also runs/lad0926-eval-bundle-v7-u1-v5-dyn1) plus scripts/part2/ and
scripts/w8/libero/w8_libero_state.py from this checkout (as p2_libero_eval.py bundle build adds them). Policy: the dyn1 replay stub (a training demo's actions, so episodes grasp, place, open and close).
VLM: vlm_job/mock_server.py (one entry per call). Checks, per (task, init):
  - every episode completes; the P2 episodes' harness audits are clean (not void), one observe per policy call
  - P2E (harness echo) sends exactly the L3 prompt and gets exactly the L3 actions at every chunk (the harness path
    changes nothing in the simulation)
  - P2T (truth perception + harness) prompt vs L5 (the bundle's truth text) at every chunk: equal share and the first
    differences (the same demo actions, so the same states)
  - P2V-mock prompts are L5-format texts of the task
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
HERE = Path(__file__).resolve().parent
LIBERO = ROOT / 'third_party/openpi/third_party/libero'
POLICY_PY = '/tmp/context-vla-runtime-20260918/policy/bin/python'
BASE_BUNDLE = ROOT / 'runs/lad0926-eval-bundle-v5'
FRAMES = ROOT / 'datasets/p2-vlm-frames-20261027/libero'
PART2 = ('obs_protocol.py', 'harness_client.py', 'harness_server.py', 'harness_libero.py', 'run_p2_libero.py',
         'vlm_schema.py', 'vlm_frames.py')
GROUPS = {   # runner process -> instructions (resolved to suite ids from the benchmark), steps override
    'goal': (['open the middle drawer of the cabinet', 'put the bowl on the plate'], 0),
    'long': (['put both moka pots on the stove',
              'put the black bowl in the bottom drawer of the cabinet and close it'], 260)}
CONDITIONS = ['L3', 'L5', 'P2E', 'P2T', 'P2V-mock']
RESULTS = []


def record(name, ok, detail=None):
    RESULTS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    print('%s %s %s' % ('PASS' if ok else 'FAIL', name, '' if detail is None else json.dumps(detail)[:400]), flush=True)


def libero_config(work):
    lib = LIBERO / 'libero/libero'
    cfg = Path(work) / 'libero-config'
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / 'config.yaml').write_text(json.dumps({'benchmark_root': str(lib), 'bddl_files': str(lib / 'bddl_files'),
                                                 'init_states': str(lib / 'init_files'), 'assets': str(lib / 'assets'),
                                                 'datasets': str(work)}))
    return cfg


def free_port():
    import socket
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
    s.close()
    return port


def stage(work, base):
    tree = work / 'tree'
    if tree.exists():
        shutil.rmtree(str(tree))
    tree.mkdir(parents=True)
    subprocess.run(['tar', '-xzf', str(base / 'code.tar.gz'), '-C', str(tree), 'scripts'], check=True)
    dst = tree / 'scripts' / 'part2'
    dst.mkdir()
    for n in PART2:
        shutil.copyfile(str(HERE / n), str(dst / n))
    w8 = tree / 'scripts' / 'w8' / 'libero'
    w8.mkdir(parents=True)
    shutil.copyfile(str(HERE.parent / 'w8' / 'libero' / 'w8_libero_state.py'), str(w8 / 'w8_libero_state.py'))
    tables = work / 'p2-tables.json'
    subprocess.run([sys.executable, str(dst / 'harness_server.py'), 'tables', '--lib-frames', str(FRAMES), '--out',
                    str(tables)], check=True)
    return tree / 'scripts', tables


def benchmark_ids(work):
    os.environ['LIBERO_CONFIG_PATH'] = str(libero_config(work))
    sys.path.insert(0, str(LIBERO))
    from libero.libero import benchmark
    bench = benchmark.get_benchmark_dict()
    ids, order = {}, []
    for s in ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10'):
        spec = bench[s](task_order_index=0)
        for t in range(spec.n_tasks):
            ids[spec.get_task(t).language] = (s, t)
            order.append(spec.get_task(t).language)
    return ids, order


def runner(scripts, out, tasks, conditions, port_file, server_pid, steps, work):
    cmd = [sys.executable, '-u', str(scripts / 'part2' / 'run_p2_libero.py'), '--openpi-root',
           str(ROOT / 'third_party/openpi'), '--output-dir', str(out), '--tasks'] + tasks + [
           '--inits', '0', '--conditions'] + conditions + ['--port-file', str(port_file), '--server-pid',
           str(server_pid), '--expect-instance', 'dyn1-replay-test', '--connect-timeout', '600', '--request-timeout',
           '600', '--require-renderer', 'llvmpipe', '--wall-budget-minutes', '120']
    if steps:
        cmd += ['--max-steps-override', str(steps)]
    env = dict(os.environ, LIBERO_CONFIG_PATH=str(libero_config(work)),
               PYTHONPATH=str(LIBERO) + (':' + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else ''))
    log = open(str(out) + '.log', 'w')
    return subprocess.Popen(cmd, stdout=log, stderr=log, env=env, cwd=str(work))


def events(out, row, kind):
    return [e for e in (json.loads(x) for x in (out / row['trace']).read_text().splitlines()) if e.get('event') == kind]


def check(out, name):
    rows = [json.loads(x) for x in (out / 'episodes.jsonl').read_text().splitlines()]
    hrows = [json.loads(x) for x in (out / 'harness-episodes.jsonl').read_text().splitlines()]
    record('%s: every episode completed' % name, all(r['status'].startswith('completed') for r in rows),
           {r['episode_key']: r['status'] for r in rows})
    record('%s: harness audits clean' % name, hrows and all(not h['void'] for h in hrows),
           {h['episode_key']: h['audit'].get('counts') for h in hrows})
    by = {}
    for r in rows:
        by.setdefault((r['suite'], r['suite_task_id'], r['init_id']), {})[r['condition']] = r
    for h in hrows:
        r = next(r for r in rows if r['episode_key'] == h['episode_key'])
        record('%s: one observe per policy call (%s)' % (name, h['episode_key']), h['chunks'] == r['policy_calls'],
               [h['chunks'], r['policy_calls']])
    summary = {}
    for k, conds in sorted(by.items()):
        req = {c: events(out, r, 'policy_request') for c, r in conds.items()}
        res = {c: events(out, r, 'policy_response') for c, r in conds.items()}
        tag = '%s %s:%d' % (name, k[0], k[1])
        if 'P2E' in conds and 'L3' in conds:
            same_p = [a['prompt'] for a in req['P2E']] == [a['prompt'] for a in req['L3']]
            same_a = [a['actions'] for a in res['P2E']] == [a['actions'] for a in res['L3']]
            record('%s: P2E prompts == L3' % tag, same_p, len(req['P2E']))
            record('%s: P2E actions == L3' % tag, same_a and conds['P2E']['success'] == conds['L3']['success'])
        if 'P2T' in conds and 'L5' in conds:
            pt, l5 = [a['prompt'] for a in req['P2T']], [a['prompt'] for a in req['L5']]
            n = min(len(pt), len(l5))
            eq = sum(pt[i] == l5[i] for i in range(n))
            diffs = [{'chunk': i, 'p2t': pt[i], 'l5': l5[i]} for i in range(n) if pt[i] != l5[i]][:3]
            summary[tag] = {'chunks': n, 'equal': eq, 'first_differences': diffs,
                            'same_actions': [a['actions'] for a in res['P2T']] == [a['actions'] for a in res['L5']]}
            record('%s: P2T vs L5 (equal %d / %d)' % (tag, eq, n), n > 0 and len(pt) == len(l5), diffs[:1])
        if 'P2V-mock' in conds:
            ins = conds['P2V-mock']['instruction']
            pv = [a['prompt'] for a in req['P2V-mock']]
            record('%s: P2V-mock prompts are L5-format' % tag, pv and all(p.startswith(ins + '. Scene: ') for p in pv),
                   pv[:1])
    log_text = ''.join(p.read_text() for p in (out / 'harness' / 'episodes').glob('*.jsonl'))
    record('%s: harness logs hold no image payloads' % name, '"b64"' not in log_text)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', type=Path, default=Path('/tmp/p2-runner-test'))
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--base', type=Path, default=BASE_BUNDLE)
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    scripts, tables = stage(a.work, a.base)
    ids, order = benchmark_ids(a.work)
    (a.work / 'tasks.json').write_text(json.dumps(order))
    vlm_port = free_port()
    vlm = subprocess.Popen([sys.executable, str(HERE / 'vlm_job' / 'mock_server.py'), str(vlm_port)])
    (scripts / 'part2' / 'p2-eval.json').write_text(json.dumps({
        'tables': [str(tables)], 'vlms': {'mock': 'url:http://127.0.0.1:%d,model=mock' % vlm_port}}))
    port_file = a.work / 'stub-port.json'
    if port_file.exists():
        port_file.unlink()
    stub = subprocess.Popen([POLICY_PY, str(ROOT / 'scripts/dyn_eval/replay_stub_server.py'), '--openpi-root',
                             str(ROOT / 'third_party/openpi'), '--port-file', str(port_file), '--instance-id',
                             'dyn1-replay-test', '--tasks-json', str(a.work / 'tasks.json')],
                            stdout=open(str(a.work / 'stub.log'), 'w'), stderr=subprocess.STDOUT,
                            env=dict(os.environ, JAX_PLATFORMS='cpu'))
    summary = {}
    try:
        procs = {}
        for name, (instructions, steps) in GROUPS.items():
            by_suite = {}
            for ins in instructions:
                s, t = ids[ins]
                by_suite.setdefault(s, []).append(str(t))
            tasks = ['%s:%s' % (s, ','.join(ts)) for s, ts in by_suite.items()]
            out = a.work / ('runner-%s' % name)
            if out.exists():
                shutil.rmtree(str(out))
            procs[name] = (out, runner(scripts, out, tasks, CONDITIONS, port_file, stub.pid, steps, a.work))
        for name, (out, p) in procs.items():
            rc = p.wait()
            record('%s: runner exit 0' % name, rc == 0, rc)
            if (out / 'episodes.jsonl').is_file():
                summary.update(check(out, name))
    finally:
        for p in (stub, vlm):
            p.terminate()
    report = {'at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'seconds': round(time.time() - t0),
              'base': str(a.base),
              'passed': all(r['ok'] for r in RESULTS), 'results': RESULTS, 'p2t_vs_l5': summary}
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=1) + '\n')
    print('P2_RUNNER_TEST %s (%d checks, %d s)' % ('PASS' if report['passed'] else 'FAIL', len(RESULTS),
                                                  report['seconds']))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
