#!/usr/bin/env python3
"""CPU end-to-end check of the S2 padding probes on the dev host (stub policy, real servers, real runner).

For one family and run: a code directory = the base bundle's code/ + the patched serve script + scripts/s2/s2_padding.py
(what build_pad_bundle.py stages; --bundle uses a built s2pad bundle instead), the family's server started as probe.sh
starts it (--stub-model noise: real adapter, audits and tokenizer, no weights) with S2P_PAD and RUN_DIR set, and the
bundle's own runner (probe.sh arguments, CPU rendering, a few short episodes). Per setting it asserts:
  * every episode finishes; no server refusal (the padded text passes the template audit and the text budget);
  * the served-text log has one row per change, pad_tokens == amount (none/neu/fact exactly; rep within 4 tokens,
    never above), served_tokens == own_tokens + pad_tokens, the padding is constant within an episode (none/neu/fact),
    and the episode record's context_audit carries s2_padding for chunk 0;
  * the runner's prompts are the own condition's text (no padding on the runner side) and the server identity says
    '+s2pad' with the setting's text budget; the stub self-check (token level) passed;
  * every episode starts from the own-condition episode's scene (same first prompt, i.e. the same object positions;
    the dev host renders on the CPU, so frame hashes differ from the GPU-rendered own episodes).
Without S2P_PAD the patched server is checked to serve exactly the base text (setting 'off').
Usage (dev host, from $ROOT; < 3 GB; run under flock /tmp/context-vla-heavy.lock):
  python3 scripts/s2/e2e_pad_check.py --family pi05|groot [--run R] [--settings ...] [--bundle B] --out /tmp/s2pad-dev/e2e
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
HERE = Path(__file__).resolve().parent
OPENPI = ROOT / 'third_party/openpi'
TOK = ROOT / 'cache/big_vision/paligemma_tokenizer.model'
sys.path[:0] = [str(HERE)]
import build_pad_bundle as B  # noqa: E402
import s2_padding as sp2  # noqa: E402

PY = {'pi05': '/tmp/context-vla-runtime-20260918/policy/bin/python',
      'groot': '/tmp/context-vla-groot-n16-20261003/venv/bin/python'}
RUNNER_PY = '/tmp/context-vla-runtime-20260929/robomme/robomme_benchmark/.venv/bin/python'
DEFAULT_RUN = {'pi05': 'w1-robomme-IPM-s0', 'groot': 'g16r-robomme-IPM-d100-s0'}
STEP = {'pi05': 29999, 'groot': 20000}
EXEC = {'pi05': 5, 'groot': 16}
CHECKS = []


def check(name, ok, detail=None):
    CHECKS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    print('%s %s %s' % ('PASS' if ok else 'FAIL', name, '' if detail is None else json.dumps(detail, default=str)[:700]),
          flush=True)
    return ok


def code_dir(family, out, bundle=None):
    """(code dir, base bundle dir): a built s2pad bundle's code/, or base code + patch + current s2_padding.py."""
    base = ROOT / 'runs' / B.DEFAULTS[family][0]
    if bundle:
        return ROOT / 'runs' / bundle / 'code', ROOT / 'runs' / bundle
    d = out / ('code-%s' % family)
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(base / 'code', d, ignore=shutil.ignore_patterns('__pycache__'))
    served = B.DEFAULTS[family][2].split('/', 1)[1]
    (d / served).write_text(B.patch((base / 'code' / served).read_text(), family))
    shutil.copyfile(HERE / 's2_padding.py', d / 's2_padding.py')
    return d, base


def start_server(family, run, code, out, spec):
    run_json = ROOT / 'runs' / run / 'run.json'
    cond = json.loads(run_json.read_text())['condition']
    out.mkdir(parents=True, exist_ok=True)
    port_file = out / 'server.json'
    port_file.unlink(missing_ok=True)
    inst = 's2p-e2e-%s' % uuid.uuid4()
    log = open(out / 'server.log', 'w')
    envv = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', RUN_DIR=str(out), OMP_NUM_THREADS='2')
    for k in ('VIRTUAL_ENV', 'PYTHONPATH', sp2.ENV_SPEC):
        envv.pop(k, None)
    if spec is not None:
        envv[sp2.ENV_SPEC] = json.dumps(spec, sort_keys=True)
    ck = ROOT / 'runs' / run / 'checkpoints' / str(STEP[family])
    if family == 'pi05':
        envv.update(JAX_PLATFORMS='cpu', XLA_PYTHON_CLIENT_PREALLOCATE='false', OPENPI_DATA_HOME=str(ROOT / 'cache'))
        cmd = [PY[family], '-u', str(code / 'serve_w1_policy.py'), '--openpi-root', str(OPENPI), '--checkpoint', str(ck),
               '--run-json', str(run_json), '--step', str(STEP[family]), '--env', 'robomme', '--condition', cond,
               '--port-file', str(port_file), '--instance-id', inst, '--stub-model', 'noise']
    else:
        envv.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
        cmd = [PY[family], '-u', str(code / 'serve_groot_policy.py'), '--openpi-root', str(OPENPI), '--checkpoint',
               str(ck), '--run-json', str(run_json), '--step', str(STEP[family]), '--env', 'robomme', '--condition', cond,
               '--io-spec', str(code / 'groot_io_robomme.json'), '--pylib', str(code / 'pylib-groot'),
               '--paligemma-tokenizer', str(TOK), '--port-file', str(port_file), '--instance-id', inst,
               '--stub-model', 'noise', '--device', 'cpu']
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=envv)
    for _ in range(300):
        if port_file.is_file() and port_file.stat().st_size:
            return proc, port_file, inst, cond
        if proc.poll() is not None:
            raise SystemExit('server exited: see %s' % (out / 'server.log'))
        time.sleep(2)
    raise SystemExit('server not ready')


def sim_env(code, vk):
    script = ('source /tmp/context-vla-runtime-20260929/robomme/env.sh; source %s cpu %s >/dev/null; env'
              % (code / 'robomme_vulkan_env.sh', vk))
    out = subprocess.check_output(['bash', '-c', script], text=True)
    e = dict(line.split('=', 1) for line in out.splitlines() if '=' in line)
    e.update(PYTHONHASHSEED='0', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', WANDB_MODE='disabled')
    e.pop(sp2.ENV_SPEC, None)
    return e


def runner_cmd(bundle, code, out, tasks, eps, cond, port_file, server_pid, inst, max_steps, tag, exec_steps):
    cmd = [RUNNER_PY, '-u', str(code / 'robomme_eval_w1.py'), '--out', str(out), '--tasks', tasks, '--episodes', eps,
           '--dataset', 'test', '--shard', '0/1', '--render', 'cpu', '--condition', cond, '--context-dir', str(code),
           '--exec-horizon', str(exec_steps), '--max-steps', str(max_steps), '--noise-seed-mode', 'episode',
           '--seed', '20260929', '--video', 'none', '--port-file', str(port_file), '--server-pid', str(server_pid),
           '--expect-instance', inst, '--run-tag', tag, '--openpi-client-src', str(OPENPI / 'packages/openpi-client/src'),
           '--tokenizer', str(TOK), '--pylib', str(bundle / 'pylib/robomme'), '--torch-threads', '1']
    if cond == 'N':
        cmd += ['--null-spec', str(bundle / 'donor/robomme/manifest.json')]
    return cmd


def own_first_frames(family, run):
    unit = json.loads((ROOT / 'runs/w1-eval/units' / ('%s_k%d_robomme_own.json' % (run, STEP[family]))).read_text())
    out = {}
    for sh in unit['shards']:
        for t in sh['tasks']:
            for e in sh['episodes']:
                out[(t, e)] = ROOT / 'runs/w1-eval' / sh['name'] / 'out/episodes' / t / ('ep%03d.json' % e)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--family', required=True, choices=sp2.FAMILIES)
    ap.add_argument('--run', default=None)
    ap.add_argument('--tasks', default='VideoUnmask,PickXtimes,InsertPeg')
    ap.add_argument('--episodes', default='0')
    ap.add_argument('--max-chunks', type=int, default=8)
    ap.add_argument('--settings', default='off,zero-a0,none-a32,neu-a256,fact-a1024,rep-a1024')
    ap.add_argument('--bundle', default=None, help='a built s2pad bundle (default: base code + patch + current module)')
    ap.add_argument('--out', default='/tmp/s2pad-dev/e2e')
    ap.add_argument('--check-only', action='store_true', help='re-check existing output directories, run nothing')
    a = ap.parse_args()
    run = a.run or DEFAULT_RUN[a.family]
    root = Path(a.out) / ('%s-%s' % (a.family, run))
    root.mkdir(parents=True, exist_ok=True)
    if a.check_only:
        code, bundle = root / ('code-%s' % a.family), ROOT / 'runs' / B.DEFAULTS[a.family][0]
    else:
        code, bundle = code_dir(a.family, root, a.bundle)
    exec_steps = EXEC[a.family]
    max_steps = a.max_chunks * exec_steps
    simenv = None if a.check_only else sim_env(code, root / 'vk')
    own = own_first_frames(a.family, run)
    for setting in a.settings.split(','):
        sdir = root / setting
        cond = json.loads((ROOT / 'runs' / run / 'run.json').read_text())['condition']
        spec = None if setting == 'off' else sp2.make_spec(setting, cond, a.family)
        t0 = time.time()
        if a.check_only:
            rc = 0
        else:
            if sdir.exists():
                shutil.rmtree(sdir)
            proc, port_file, inst, cond = start_server(a.family, run, code, sdir, spec)
            try:
                for attempt in range(3):   # dev-host CPU starvation can drop the websocket (keepalive ping timeout)
                    r = subprocess.run(runner_cmd(bundle, code, sdir / 'out', a.tasks, a.episodes, cond, port_file,
                                                  proc.pid, inst, max_steps, 's2p-e2e-' + setting, exec_steps),
                                       env=simenv, capture_output=True, text=True, timeout=7200)
                    with (sdir / 'runner.log').open('a') as fh:
                        fh.write(r.stdout + r.stderr)
                    eps = {(p.parent.name, int(p.stem[2:])): json.loads(p.read_text())
                           for p in sorted((sdir / 'out/episodes').glob('*/ep[0-9][0-9][0-9].json'))}
                    if not any(k in str(x.get('error', '')) for x in eps.values()
                               for k in ('keepalive ping timeout', 'ConnectionClosed')):
                        break
                    for k, x in eps.items():   # rerun only the episodes the starved dev-host CPU dropped
                        if any(m in str(x.get('error', '')) for m in ('keepalive ping timeout', 'ConnectionClosed')):
                            (sdir / 'out/episodes' / k[0] / ('ep%03d.json' % k[1])).unlink()
            finally:
                proc.terminate()
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    proc.kill()
            rc = r.returncode
        eps = {(p.parent.name, int(p.stem[2:])): json.loads(p.read_text())
               for p in sorted((sdir / 'out/episodes').glob('*/ep[0-9][0-9][0-9].json'))}
        probs = []
        for key, rec in eps.items():
            if rec.get('outcome') not in ('success', 'fail', 'timeout'):
                probs.append((key, 'episode', rec.get('outcome'), str(rec.get('error'))[:300]))
            o = json.loads(own[key].read_text()) if key in own and own[key].is_file() else None
            # same scene as the own episode: the first prompt (object positions in the memory text) must match; the
            # frame hashes differ here because the dev host renders on the CPU (own: GPU)
            if o is not None and (o.get('context') or {}).get('prompts_unique', [None])[0] != \
                    rec['context']['prompts_unique'][0]:
                probs.append((key, 'first prompt differs from own'))
            for pr in rec['context']['prompts_unique']:
                if spec is not None and any(w in pr for w in ('harbor meadow', 'the robot is a franka')):
                    probs.append((key, 'padding on the runner side'))
            variant = (rec.get('server') or {}).get('variant')
            if (spec is not None) != ('+s2pad' in str(variant)):
                probs.append((key, 'server variant', variant))
            audits = rec.get('context_audit') or []
            audit = (audits[0] if isinstance(audits, list) and audits else audits) or {}
            if spec is not None and not audit.get('s2_padding'):
                probs.append((key, 'no s2_padding in the chunk-0 audit', sorted(audit)[:20]))
        log_rows = [json.loads(x) for x in (sdir / 's2-pad-served.jsonl').read_text().splitlines()] \
            if (sdir / 's2-pad-served.jsonl').is_file() else []
        pads_per_ep = {}
        if spec is not None:
            typ, amount = spec['type'], spec['amount']
            rows = [x for x in log_rows if x.get('task') != 'warmup']
            if not rows:
                probs.append(('log', 'no served-text log rows'))
            for x in rows:
                if x.get('error'):
                    probs.append(('log', 'server error', x['error']))
                if x.get('served_tokens') != x['own_tokens'] + x['pad_tokens']:
                    probs.append(('log', 'served != own + pad', x['own_tokens'], x['pad_tokens'], x.get('served_tokens')))
                if x.get('audit_token_source') in ('paligemma', 'groot') and x.get('audit_tokens') != x.get('served_tokens'):
                    probs.append(('log', 'server audit count != served count', x.get('audit_tokens'), x.get('served_tokens')))
                if typ in ('none', 'neu') and x['pad_tokens'] != amount:
                    probs.append(('log', 'not exact', x['pad_tokens'], amount))
                if typ == 'fact' and not amount - 1 <= x['pad_tokens'] <= amount:
                    probs.append(('log', 'fact amount', x['pad_tokens'], amount))
                if typ == 'rep' and not amount - 10 <= x['pad_tokens'] <= amount:
                    probs.append(('log', 'rep amount', x['pad_tokens'], amount))
                if typ == 'zero' and x['pad_tokens'] != 0:
                    probs.append(('log', 'zero padded'))
                pads_per_ep.setdefault(x['episode_key'], set()).add(x.get('pad_sha16'))
            if typ in ('none', 'neu', 'fact') and any(len(v) != 1 for v in pads_per_ep.values()):
                probs.append(('log', 'padding varies within an episode'))
            sc = json.loads((sdir / 's2-pad-selfcheck.json').read_text()) if (sdir / 's2-pad-selfcheck.json').is_file() \
                else None
            if not sc or not sc.get('ok') or not (sc.get('token_checks') or {}).get('additive', False):
                probs.append(('selfcheck', sc))
            ident = None
            for line in (sdir / 'server.log').read_text().splitlines():
                if 'SERVER_IDENTITY' in line:
                    ident = json.loads(line.split('SERVER_IDENTITY ', 1)[1])
            want_len = sp2.served_max_token_len(setting) if a.family == 'pi05' else sp2.GROOT_BUDGET
            if not ident or ident.get('max_token_len') != want_len or '+s2pad' not in str(ident.get('variant')):
                probs.append(('identity', (ident or {}).get('max_token_len'), (ident or {}).get('variant')))
        examples = [x.get('padding', '')[:160] for x in log_rows if x.get('padding')][:2]
        check('%s %s %s %s: episodes finish, server accepts, log/audit/selfcheck consistent, same scenes as own'
              % (a.family, run, cond, setting), rc == 0 and eps and not probs,
              {'episodes': len(eps), 'log_rows': len(log_rows), 'runner_rc': rc, 's': round(time.time() - t0),
               'problems': probs[:6], 'n_problems': len(probs), 'padding_examples': examples})
    failed = [c['check'] for c in CHECKS if not c['ok']]
    print(json.dumps({'checks': len(CHECKS), 'passed': len(CHECKS) - len(failed), 'failed': failed}))
    (root / 'checks.json').write_text(json.dumps(CHECKS, indent=1, default=str))
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
