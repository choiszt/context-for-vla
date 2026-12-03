#!/usr/bin/env python3
"""End-to-end check of the probe runners from the built bundle on the dev host (CPU; stub policy server).

For one (env, run): starts serve_w1_policy.py --stub-model noise on the run's published k29999 checkpoint (CPU JAX,
no weights loaded; the real W1 adapter audits every prompt: template, tokens), then runs the bundle's runner
(code/robomme_eval_w1.py or code/robocasa_eval.py, the probe.sh argument set) once per probe setting with
W1P_PROBE in the environment, and once without it next to the original W1 runner (scripts/w1/...):
  * every episode finishes (no server refusal: corrupted prompts pass the server's template and token audit);
  * episode['probe'] is consistent: one per-chunk row per policy call, served fields reconstruct the served prompts
    (RoboMME chunk_prompt / RoboCasa prompts), changed chunks exist where the setting must change something;
  * without W1P_PROBE the probe runner reproduces the original runner exactly (prompts and actions / outcome).
Usage (dev host, from $ROOT; ~2 GB per process):
  python3 scripts/w1/probes/e2e_runner_check.py --env robomme --run w1-robomme-IPM-s0 --out /tmp/w4p-dev/e2e
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
BUNDLE = ROOT / 'runs' / next((x.split('=', 1)[1] for x in sys.argv if x.startswith('--bundle=')),
                             'w1-eval-bundle-v13b-probes')
CODE = BUNDLE / 'code'
POLICY_PY = '/tmp/context-vla-runtime-20260918/policy/bin/python'
OPENPI = ROOT / 'third_party/openpi'
TOK = ROOT / 'cache/big_vision/paligemma_tokenizer.model'
sys.path[:0] = [str(CODE)]
import text_probes as tp  # noqa: E402

CHECKS = []


def check(name, ok, detail=None):
    CHECKS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    print('%s %s %s' % ('PASS' if ok else 'FAIL', name, '' if detail is None else json.dumps(detail, default=str)[:500]),
          flush=True)
    return ok


def start_server(env, run, out):
    run_json = ROOT / 'runs' / run / 'run.json'
    cond = json.loads(run_json.read_text())['condition']
    port_file = out / 'server.json'
    port_file.unlink(missing_ok=True)
    inst = 'w4p-e2e-%s' % uuid.uuid4()
    log = open(out / 'server.log', 'w')
    envv = dict(os.environ, JAX_PLATFORMS='cpu', XLA_PYTHON_CLIENT_PREALLOCATE='false', OPENPI_DATA_HOME=str(ROOT / 'cache'),
                PYTHONDONTWRITEBYTECODE='1')
    envv.pop('VIRTUAL_ENV', None)
    proc = subprocess.Popen([POLICY_PY, '-u', str(CODE / 'serve_w1_policy.py'), '--openpi-root', str(OPENPI),
                             '--checkpoint', str(ROOT / 'runs' / run / 'checkpoints/29999'), '--run-json', str(run_json),
                             '--step', '29999', '--env', env, '--condition', cond, '--port-file', str(port_file),
                             '--instance-id', inst, '--stub-model', 'noise'], stdout=log, stderr=subprocess.STDOUT, env=envv)
    for _ in range(300):
        if port_file.is_file() and port_file.stat().st_size:
            return proc, port_file, inst, cond
        if proc.poll() is not None:
            raise SystemExit('server exited: see %s' % (out / 'server.log'))
        time.sleep(2)
    raise SystemExit('server not ready')


def sim_env(env):
    """The probe.sh runner environment for the simulator (sourced env.sh + renderer)."""
    if env == 'robomme':
        script = ('source /tmp/context-vla-runtime-20260929/robomme/env.sh; source %s cpu /tmp/w4p-dev/vk >/dev/null; '
                  'env' % (CODE / 'robomme_vulkan_env.sh'))
    else:
        script = 'source /tmp/context-vla-runtime-20260929/robocasa/env.sh; env'
    out = subprocess.check_output(['bash', '-c', script], text=True)
    e = dict(line.split('=', 1) for line in out.splitlines() if '=' in line)
    e.update(PYTHONHASHSEED='0', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', WANDB_MODE='disabled')
    if env == 'robocasa':
        e.update(MUJOCO_GL='osmesa', PYOPENGL_PLATFORM='osmesa', LP_NUM_THREADS='2')
    return e


def runner_cmd(env, runner, out, tasks, eps, cond, port_file, server_pid, inst, max_steps, tag):
    if env == 'robomme':
        cmd = ['/tmp/context-vla-runtime-20260929/robomme/robomme_benchmark/.venv/bin/python', '-u', str(runner),
               '--out', str(out), '--tasks', tasks, '--episodes', eps, '--dataset', 'test', '--shard', '0/1',
               '--render', 'cpu', '--condition', cond, '--context-dir', str(CODE), '--exec-horizon', '5',
               '--max-steps', str(max_steps), '--noise-seed-mode', 'episode', '--seed', '20260929', '--video', 'none',
               '--port-file', str(port_file), '--server-pid', str(server_pid), '--expect-instance', inst,
               '--run-tag', tag, '--openpi-client-src', str(OPENPI / 'packages/openpi-client/src'),
               '--tokenizer', str(TOK), '--pylib', str(BUNDLE / 'pylib/robomme'), '--torch-threads', '1']
        if cond == 'N':
            cmd += ['--null-spec', str(BUNDLE / 'donor/robomme/manifest.json')]
    else:
        cmd = ['/tmp/context-vla-runtime-20260929/robocasa/venv/bin/python', str(runner), '--tasks', tasks,
               '--episodes', eps, '--split', 'target', '--seed-mode', 'per_episode', '--base-seed', '7', '--out', str(out),
               '--runner-id', '0', '--claims-dir', str(out / 'claims'), '--video', 'none', '--max-steps', str(max_steps),
               '--replan-steps', '5', '--max-attempts', '4', '--condition', cond, '--context-dir', str(CODE),
               '--port-file', str(port_file), '--server-pid', str(server_pid), '--expect-instance', inst,
               '--expect-server', 'stub', '--require-renderer', 'llvmpipe', '--deadline-unix', str(time.time() + 7200),
               '--est-step-s', '0.3', '--tokenizer', str(TOK), '--pylib', str(BUNDLE / 'pylib/robocasa')]
        if cond == 'N':
            cmd += ['--n-table', str(BUNDLE / 'donor/robocasa/manifest.json')]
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
    ap = argparse.ArgumentParser()
    ap.add_argument('--env', required=True, choices=['robomme', 'robocasa'])
    ap.add_argument('--run', required=True)
    ap.add_argument('--tasks', default=None)
    ap.add_argument('--episodes', default='0')
    ap.add_argument('--max-steps', type=int, default=60)
    ap.add_argument('--settings', default=None)
    ap.add_argument('--no-baseline', action='store_true')
    ap.add_argument('--out', default='/tmp/w4p-dev/e2e')
    ap.add_argument('--bundle', default=BUNDLE.name, help='--bundle=<name> (read before the imports)')
    a = ap.parse_args()
    out = Path(a.out) / a.run
    out.mkdir(parents=True, exist_ok=True)
    proc, port_file, inst, cond = start_server(a.env, a.run, out)
    tasks = a.tasks or ('VideoUnmask,PickXtimes,PickHighlight' if a.env == 'robomme' else 'PanTransfer,StackBowlsCabinet')
    if a.settings:
        settings = a.settings.split(',')
    elif cond == 'N':
        settings = ['miss-r100', 'retest']
    else:
        settings = [s for s in ('stale-r50', 'prem-r100', 'miss-r100', 'wref-r100', 'cf', 'shuf', 'retest')
                    if any(tp.applicable_tasks(a.env, cond, s))]
        if a.env == 'robocasa':
            settings = [s for s in settings if s != 'cf']
    simenv = sim_env(a.env)
    runner = CODE / ('robomme_eval_w1.py' if a.env == 'robomme' else 'robocasa_eval.py')
    try:
        # own trace for shuf: the driver's builder on the real own unit
        sys.path[:0] = [str(ROOT / 'scripts/w1'), str(ROOT / 'scripts')]
        import eval_text_probes as drv
        own_path = out / 'own-trace.json'
        u = drv.make_unit(a.env, a.run, 'shuf', tasks.split(','), [int(e) for e in a.episodes.split(',')])
        own_path.write_text(json.dumps(drv.own_trace_table(u, tasks.split(','), [int(e) for e in a.episodes.split(',')])))
        results = {}
        for setting in settings:
            sdir = out / setting
            spec = tp.make_spec(setting, cond, own_trace='probe/own-trace.json' if setting == 'shuf' else None)
            e = dict(simenv, W1P_PROBE=json.dumps(spec), W1P_OWN_TRACE_PATH=str(own_path))
            t0 = time.time()
            for attempt in range(3):  # dev-host CPU starvation can drop the websocket (keepalive ping timeout):
                r = subprocess.run(runner_cmd(a.env, runner, sdir, tasks, a.episodes, cond, port_file, proc.pid, inst,
                                              a.max_steps, 'w4p-e2e-' + setting),
                                   env=e, capture_output=True, text=True, timeout=7200)
                (sdir / 'runner.log').parent.mkdir(parents=True, exist_ok=True)
                with (sdir / 'runner.log').open('a') as fh:
                    fh.write(r.stdout + r.stderr)
                eps = episodes(a.env, sdir)
                infra = [k for k, rec in eps.items() if 'keepalive ping timeout' in str(rec.get('error', ''))]
                if not infra:
                    break
                print('retry %s after websocket keepalive drops (dev-host CPU starvation): %s' % (setting, infra),
                      flush=True)  # the runner re-runs only the error episodes
            probs = []
            for key, rec in eps.items():
                done = rec.get('outcome' if a.env == 'robomme' else 'status')
                if done not in ('success', 'fail', 'timeout', 'failure'):
                    probs.append((key, 'episode', done, (rec.get('error') or '')[:300]))
                    continue
                pr = rec.get('probe')
                if not pr:
                    probs.append((key, 'no probe record'))
                    continue
                prompts = served_prompts(a.env, rec)
                if pr['chunks'] != len(prompts):
                    probs.append((key, 'chunks', pr['chunks'], len(prompts)))
                fields = rec['context']['chunk_fields'] if a.env == 'robomme' else \
                    [(f['progress'], f['memory']) for f in rec['fields_per_chunk']]
                for c, row in enumerate(pr['per_chunk']):
                    served = tuple(pr['served_unique'][pr['served_index'][c]])
                    if bool(row[3]) != (served != tuple(fields[c])) and not (cond == 'N' and setting.startswith('miss')):
                        probs.append((key, 'changed flag', c))
                        break
                    if a.env == 'robomme' and cond != 'N' and not row[3]:
                        pass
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
            # stale changes only chunks right after a field change (none may occur in a short episode), and with the
            # noise-action stub a RoboCasa robot never picks anything, so its fields stay 'none' (miss and wref then
            # change nothing; sim_check_robocasa.py covers them on recorded text): not required there
            expect_change = None if setting.startswith(('stale', 'prev')) or (
                a.env == 'robocasa' and setting.split('-')[0] in ('miss', 'wref')) else setting != 'retest'
            results[setting] = {'episodes': len(eps), 'changed_chunks': changed, 'runner_rc': r.returncode,
                                's': round(time.time() - t0)}
            check('%s %s %s: episodes finish, probe log consistent%s' % (a.env, cond, setting,
                                                                        ', changes served' if expect_change else ''),
                  r.returncode == 0 and eps and not probs and (expect_change is None or (changed > 0) == expect_change),
                  dict(results[setting], problems=probs[:3]))
        if not a.no_baseline:
            # without W1P_PROBE: the bundle runner vs the original W1 runner, same episodes
            base = {}
            for label, path in (('probe-runner-no-spec', runner),
                                ('original-runner', ROOT / 'scripts/w1' / runner.name)):
                sdir = out / label
                e = dict(simenv)
                e.pop('W1P_PROBE', None)
                r = subprocess.run(runner_cmd(a.env, path, sdir, tasks, a.episodes, cond, port_file, proc.pid, inst,
                                              a.max_steps, 'w4p-e2e-base'),
                                   env=e, capture_output=True, text=True, timeout=7200)
                (sdir / 'runner.log').write_text(r.stdout + r.stderr)
                base[label] = episodes(a.env, sdir)
            same = []
            for key, rec in base['original-runner'].items():
                other = base['probe-runner-no-spec'].get(key)
                if other is None:
                    same.append((key, 'missing'))
                    continue
                if served_prompts(a.env, rec) != served_prompts(a.env, other) or 'probe' in other:
                    same.append((key, 'prompts differ'))
                k1 = 'outcome' if a.env == 'robomme' else 'status'
                if rec.get(k1) != other.get(k1) or rec.get('steps') != other.get('steps'):
                    same.append((key, 'outcome/steps differ', rec.get(k1), other.get(k1), rec.get('steps'), other.get('steps')))
            if a.env == 'robomme':
                import numpy as np
                for key in base['original-runner']:
                    t, n = key
                    x = np.load(out / 'original-runner/episodes' / t / n.replace('.json', '.npz'))['actions']
                    y = np.load(out / 'probe-runner-no-spec/episodes' / t / n.replace('.json', '.npz'))['actions']
                    if x.shape != y.shape or not np.array_equal(x, y):
                        same.append((key, 'actions differ'))
            check('%s %s: without W1P_PROBE the probe runner reproduces the original runner' % (a.env, cond),
                  base['original-runner'] and not same, {'episodes': len(base['original-runner']), 'problems': same[:3]})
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
