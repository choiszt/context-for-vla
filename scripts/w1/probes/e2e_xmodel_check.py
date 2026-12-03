#!/usr/bin/env python3
"""End-to-end check of the probe runners against the GR00T / Hy servers on the dev host (CPU, stub models).

scripts/w1/probes/e2e_runner_check.py did this for the pi0.5 server; here the server is the family's own
(serve_groot_policy.py in the GR00T runtime, serve_hyvla_policy.py in the Hy runtime) from the cross-model probe
bundle, started with --stub-model noise on the run's published final checkpoint (configs and statistics read, no
weights) and the family's executed steps per chunk (GR00T RoboMME 16, Hy RoboMME 10, RoboCasa 5). The real adapters
audit every prompt (template; PaliGemma budget where the runtime can count it). For each probe setting the bundle's
runner runs with W1P_PROBE as probe.sh starts it, and the check asserts:
  * every episode finishes (no server refusal: corrupted prompts pass the family server's audits);
  * episode['probe'] is consistent: one per-chunk row per policy call, served fields reconstruct the served prompts,
    changed chunks exist where the setting must change something, N under miss gets 'progress: none / memory: none';
  * the executed steps per chunk are the family's (chunk_step spacing / replan_steps).
Usage (dev host, from $ROOT; ~1-2 GB; run under flock /tmp/context-vla-heavy.lock):
  python3 scripts/w1/probes/e2e_xmodel_check.py --family groot --env robomme [--run R] [--settings ...] --out DIR
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
OPENPI = ROOT / 'third_party/openpi'
TOK = ROOT / 'cache/big_vision/paligemma_tokenizer.model'
sys.path[:0] = [str(ROOT / 'scripts/w1'), str(ROOT / 'scripts/w1/probes'), str(ROOT / 'scripts')]
import eval_text_probes_xmodel as X  # noqa: E402
import text_probes as tp  # noqa: E402

PY = {'groot': '/tmp/context-vla-groot-n16-20261003/venv/bin/python', 'hy': '/tmp/context-vla-hyvla-20261004/venv/bin/python'}
HY_REPO = '/tmp/context-vla-hyvla-20261004/Hy-Embodied-0.5-VLA'
DEFAULT_RUN = {('groot', 'robomme'): 'g16r-robomme-IPM-d100-s0', ('groot', 'robocasa'): 'g16-robocasa-IPM-d100-s0',
               ('hy', 'robomme'): 'hy-robomme-IPM-d100-s0', ('hy', 'robocasa'): 'hy-robocasa-IPM-d100-s0'}
CHECKS = []


def check(name, ok, detail=None):
    CHECKS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    print('%s %s %s' % ('PASS' if ok else 'FAIL', name, '' if detail is None else json.dumps(detail, default=str)[:600]),
          flush=True)
    return ok


def start_server(family, env, run, step, code, out):
    run_json = ROOT / 'runs' / run / 'run.json'
    cond = json.loads(run_json.read_text())['condition']
    port_file = out / 'server.json'
    port_file.unlink(missing_ok=True)
    inst = 'w4x-e2e-%s' % uuid.uuid4()
    log = open(out / 'server.log', 'w')
    envv = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                OMP_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
    envv.pop('VIRTUAL_ENV', None)
    envv.pop('PYTHONPATH', None)
    common = ['--openpi-root', str(OPENPI), '--checkpoint', str(ROOT / 'runs' / run / 'checkpoints' / str(step)),
              '--run-json', str(run_json), '--step', str(step), '--env', env, '--condition', cond,
              '--paligemma-tokenizer', str(TOK), '--port-file', str(port_file), '--instance-id', inst,
              '--stub-model', 'noise', '--device', 'cpu']
    if family == 'groot':
        cmd = [PY['groot'], '-u', str(code / 'serve_groot_policy.py')] + common + [
            '--io-spec', str(code / ('groot_io_%s.json' % env)), '--pylib', str(code / 'pylib-groot')]
    else:
        envv.update(HYVLA_REPO=HY_REPO, HF_HOME=str(out / 'hf-home'))
        cmd = [PY['hy'], '-u', str(code / 'serve_hyvla_policy.py')] + common + [
            '--hyvla-repo', HY_REPO, '--exec-steps', str(X.FAMILIES[family]['exec'][env])]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=envv)
    for _ in range(300):
        if port_file.is_file() and port_file.stat().st_size:
            return proc, port_file, inst, cond
        if proc.poll() is not None:
            raise SystemExit('server exited: see %s' % (out / 'server.log'))
        time.sleep(2)
    raise SystemExit('server not ready')


def sim_env(env, code, vk):
    if env == 'robomme':
        script = ('source /tmp/context-vla-runtime-20260929/robomme/env.sh; source %s cpu %s >/dev/null; env'
                  % (code / 'robomme_vulkan_env.sh', vk))
    else:
        script = 'source /tmp/context-vla-runtime-20260929/robocasa/env.sh; env'
    out = subprocess.check_output(['bash', '-c', script], text=True)
    e = dict(line.split('=', 1) for line in out.splitlines() if '=' in line)
    e.update(PYTHONHASHSEED='0', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', WANDB_MODE='disabled')
    if env == 'robocasa':
        e.update(MUJOCO_GL='osmesa', PYOPENGL_PLATFORM='osmesa', LP_NUM_THREADS='2')
    return e


def runner_cmd(env, bundle, out, tasks, eps, cond, port_file, server_pid, inst, max_steps, tag, exec_steps):
    code = bundle / 'code'
    if env == 'robomme':
        cmd = ['/tmp/context-vla-runtime-20260929/robomme/robomme_benchmark/.venv/bin/python', '-u',
               str(code / 'robomme_eval_w1.py'), '--out', str(out), '--tasks', tasks, '--episodes', eps, '--dataset',
               'test', '--shard', '0/1', '--render', 'cpu', '--condition', cond, '--context-dir', str(code),
               '--exec-horizon', str(exec_steps), '--max-steps', str(max_steps), '--noise-seed-mode', 'episode',
               '--seed', '20260929', '--video', 'none', '--port-file', str(port_file), '--server-pid', str(server_pid),
               '--expect-instance', inst, '--run-tag', tag, '--openpi-client-src',
               str(OPENPI / 'packages/openpi-client/src'), '--tokenizer', str(TOK), '--pylib',
               str(bundle / 'pylib/robomme'), '--torch-threads', '1']
        if cond == 'N':
            cmd += ['--null-spec', str(bundle / 'donor/robomme/manifest.json')]
    else:
        cmd = ['/tmp/context-vla-runtime-20260929/robocasa/venv/bin/python', str(code / 'robocasa_eval.py'), '--tasks',
               tasks, '--episodes', eps, '--split', 'target', '--seed-mode', 'per_episode', '--base-seed', '7', '--out',
               str(out), '--runner-id', '0', '--claims-dir', str(out / 'claims'), '--video', 'none', '--max-steps',
               str(max_steps), '--replan-steps', str(exec_steps), '--max-attempts', '4', '--condition', cond,
               '--context-dir', str(code), '--port-file', str(port_file), '--server-pid', str(server_pid),
               '--expect-instance', inst, '--expect-server', 'stub', '--require-renderer', 'llvmpipe',
               '--deadline-unix', str(time.time() + 7200), '--est-step-s', '0.3', '--tokenizer', str(TOK), '--pylib',
               str(bundle / 'pylib/robocasa')]
        if cond == 'N':
            cmd += ['--n-table', str(bundle / 'donor/robocasa/manifest.json')]
    return cmd


def episodes(env, out):
    pat = 'ep[0-9][0-9][0-9].json' if env == 'robomme' else 'ep[0-9][0-9][0-9][0-9].json'
    return {(p.parent.name, p.name): json.loads(p.read_text()) for p in sorted((out / 'episodes').glob('*/' + pat))}


def served_prompts(env, rec):
    if env == 'robomme':
        c = rec['context']
        return [c['prompts_unique'][i] for i in c['chunk_prompt_index']]
    return [rec['prompts']['strings'][i] for i in rec['prompts']['index_per_chunk']]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--family', required=True, choices=sorted(X.FAMILIES))
    ap.add_argument('--env', required=True, choices=['robomme', 'robocasa'])
    ap.add_argument('--run', default=None)
    ap.add_argument('--tasks', default=None)
    ap.add_argument('--episodes', default='0')
    ap.add_argument('--max-steps', type=int, default=0, help='default: 8 chunks (RoboMME) / 60 steps (RoboCasa)')
    ap.add_argument('--settings', default=None)
    ap.add_argument('--out', default='/tmp/w4x-dev/e2e')
    a = ap.parse_args()
    f = X.FAMILIES[a.family]
    run = a.run or DEFAULT_RUN[(a.family, a.env)]
    bundle = ROOT / 'runs' / f['bundle'][a.env]
    code = bundle / 'code'
    exec_steps = f['exec'][a.env]
    max_steps = a.max_steps or (8 * exec_steps if a.env == 'robomme' else 60)
    out = Path(a.out) / ('%s-%s' % (a.family, run))
    out.mkdir(parents=True, exist_ok=True)
    proc, port_file, inst, cond = start_server(a.family, a.env, run, f['step'], code, out)
    tasks = a.tasks or ('VideoUnmask,PickXtimes,PickHighlight' if a.env == 'robomme' else 'PanTransfer,StackBowlsCabinet')
    if a.settings:
        settings = a.settings.split(',')
    elif cond == 'N':
        settings = ['miss-r100', 'retest']
    else:
        settings = [s for s in ('stale-r50', 'prev-r100', 'prem-r100', 'miss-r100', 'wref-r100', 'cf', 'shuf', 'retest')
                    if any(tp.applicable_tasks(a.env, cond, s))]
    simenv = sim_env(a.env, code, out / 'vk')
    try:
        u = X.make_unit(a.family, a.env, run, 'shuf', tasks.split(','), [int(e) for e in a.episodes.split(',')])
        own_path = out / 'own-trace.json'
        table = X.own_trace_table(u, tasks.split(','), [int(e) for e in a.episodes.split(',')])
        own_path.write_text(json.dumps(table))
        check('%s %s own trace built from the family own unit' % (a.family, run), not table['missing'],
              {'episodes': len(table['episodes']), 'missing': table['missing']})
        for setting in settings:
            sdir = out / setting
            spec = tp.make_spec(setting, cond, own_trace='probe/own-trace.json' if setting == 'shuf' else None)
            e = dict(simenv, W1P_PROBE=json.dumps(spec), W1P_OWN_TRACE_PATH=str(own_path))
            t0 = time.time()
            for attempt in range(3):   # dev-host CPU starvation can drop the websocket (keepalive ping timeout)
                r = subprocess.run(runner_cmd(a.env, bundle, sdir, tasks, a.episodes, cond, port_file, proc.pid, inst,
                                              max_steps, 'w4x-e2e-' + setting, exec_steps),
                                   env=e, capture_output=True, text=True, timeout=7200)
                sdir.mkdir(parents=True, exist_ok=True)
                with (sdir / 'runner.log').open('a') as fh:
                    fh.write(r.stdout + r.stderr)
                eps = episodes(a.env, sdir)
                infra = [k for k, rec in eps.items() if 'keepalive ping timeout' in str(rec.get('error', ''))]
                if not infra:
                    break
            probs, exec_seen = [], set()
            for key, rec in eps.items():
                done = rec.get('outcome' if a.env == 'robomme' else 'status')
                if done not in ('success', 'fail', 'timeout', 'failure'):
                    probs.append((key, 'episode', done, (rec.get('error') or '')[:300]))
                    continue
                pr = rec.get('probe')
                if not pr:
                    probs.append((key, 'no probe record'))
                    continue
                if a.env == 'robomme':
                    cs = rec['context'].get('chunk_step') or []
                    exec_seen |= {b - c for c, b in zip(cs, cs[1:])}
                else:
                    exec_seen.add(rec.get('replan_steps'))
                prompts = served_prompts(a.env, rec)
                if pr['chunks'] != len(prompts):
                    probs.append((key, 'chunks', pr['chunks'], len(prompts)))
                fields = rec['context']['chunk_fields'] if a.env == 'robomme' else \
                    [(x['progress'], x['memory']) for x in rec['fields_per_chunk']]
                for c, row in enumerate(pr['per_chunk']):
                    served = tuple(pr['served_unique'][pr['served_index'][c]])
                    if bool(row[3]) != (served != tuple(fields[c])) and not (cond == 'N' and setting.startswith('miss')):
                        probs.append((key, 'changed flag', c))
                        break
                    want_lines = []
                    if 'progress' in tp.SHOWN[cond] and served[0] != fields[c][0]:
                        want_lines.append('progress: ' + served[0])
                    if 'memory' in tp.SHOWN[cond] and served[1] != fields[c][1]:
                        want_lines.append('memory: ' + served[1])
                    if row[3] and a.env == 'robomme' and any(l not in prompts[c] for l in want_lines):
                        probs.append((key, 'served fields not in the prompt', c, want_lines, prompts[c][:300]))
                        break
                    if row[3] and cond == 'N' and 'progress: none\nmemory: none' not in prompts[c]:
                        probs.append((key, 'N miss prompt', c, prompts[c][:200]))
                        break
            changed = sum((rec.get('probe') or {}).get('changed_chunks', 0) for rec in eps.values())
            expect_change = None if setting.startswith(('stale', 'prev')) or (
                a.env == 'robocasa' and setting.split('-')[0] in ('miss', 'wref')) else setting != 'retest'
            ok_exec = exec_seen <= {exec_steps}
            res = {'episodes': len(eps), 'changed_chunks': changed, 'runner_rc': r.returncode, 's': round(time.time() - t0),
                   'exec_seen': sorted(x for x in exec_seen if x is not None)}
            check('%s %s %s %s: episodes finish, server accepts, probe log consistent%s, %d steps per chunk'
                  % (a.family, a.env, cond, setting, ', changes served' if expect_change else '', exec_steps),
                  r.returncode == 0 and eps and not probs and ok_exec and
                  (expect_change is None or (changed > 0) == expect_change), dict(res, problems=probs[:3]))
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
    failed = [c['check'] for c in CHECKS if not c['ok']]
    print(json.dumps({'checks': len(CHECKS), 'passed': len(CHECKS) - len(failed), 'failed': failed}))
    (out / 'checks.json').write_text(json.dumps(CHECKS, indent=1, default=str))
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
