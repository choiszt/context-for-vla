#!/usr/bin/env python3
"""Wire-level check of the X-VLA RoboCasa decoding-check bundle (Context-for-VLA 2026-10-16;
project notes): the bundle's own serve_xvla_policy.py (stub model, CPU, fake checkpoint) and
its own robocasa_eval.Connection (the runner's handshake and infer round trip) talk over the real websocket, without a
simulator -- two small processes, no GPU, no heavy lock needed.

  dec-E5        dec1 server E=5 + dec1 runner --replan-steps 5: handshake passes, 10-row chunk (production shape)
  dec-E30       dec1 server E=30 + dec1 runner --replan-steps 30: handshake passes, 30-row chunk
  dec-E30-ns0   as dec-E30 with --noise-scale 0: the chunk is the de-normalised zero action (stub 'noise' model), identical
                for two different noise seeds
  prodrunner    dec1 server E=30 + the production runner (w1-eval-bundle-xv-v1-fxref1) --replan-steps 30: the production
                handshake refuses ("action shape"), i.e. the runner patch is what makes E=30 possible
  prodserver    the production server with E=30 refuses to start (served chunk fixed at 10 rows on RoboCasa)
usage (dev host): test_xvla_dec_handshake.py --work /tmp/context-vla-xvdec-hs [--out report.json]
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
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
XVLA_PY = '/tmp/context-vla-xvla-20261006/venv/bin/python'
XVLA_REPO = '/tmp/context-vla-xvla-20261006/X-VLA'
RC_PY = '/tmp/context-vla-runtime-20260929/robocasa/venv/bin/python'
OPENPI = '/tmp/context-vla-openpi-215abfb'
TOKENIZER = ROOT / 'cache/big_vision/paligemma_tokenizer.model'
DEC = ROOT / 'runs/w1-eval-bundle-xv-v1-fxref1-dec1'
PROD = ROOT / 'runs/w1-eval-bundle-xv-v1-fxref1'
RESULTS = []

CLIENT = r'''
import json, pathlib, sys, types
import numpy as np
sys.dont_write_bytecode = True
code, port_file, pid, inst, replan, seeds = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), sys.argv[6]
sys.path.insert(0, code)
sys.path.insert(0, "%s/packages/openpi-client/src" % sys.argv[7])
import robocasa_eval as R
import robocasa_obs as ro
import xvla_policy as sp   # numpy only: the request layout the X-VLA server validates
args = types.SimpleNamespace(port_file=pathlib.Path(port_file), port=0, host="127.0.0.1", connect_timeout=180,
                             request_timeout=120, server_pid=pid, expect_instance=inst, expect_server="stub", condition="I",
                             replan_steps=replan)
out = {}
try:
    conn = R.Connection(args).connect()
    out["handshake"] = "ok"
    out["identity"] = {k: conn.metadata.get("context_vla", {}).get(k) for k in ("action_horizon", "exec_steps", "noise_scale", "w1")}
except Exception as e:
    out["handshake"] = "refused: %s" % str(e)[:300]
    print("CLIENT_JSON " + json.dumps(out)); sys.exit(0)
chunks = []
for i, seed in enumerate(int(s) for s in seeds.split(",")):
    el = {k: np.zeros(s, np.uint8) for k, s in sp.REQUEST_IMAGES["robocasa"].items()}
    el.update({"observation/state": np.zeros(16, np.float32), "prompt": "Pick up the pan from the stove and place it in the sink."})
    key = "PanTransfer|target|ep%04d" % i
    conn.infer({ro.CONTROL_KEY: {"protocol": ro.PROTOCOL, "command": "reset", "episode_key": key}})
    el[ro.CONTROL_KEY] = {"protocol": ro.PROTOCOL, "command": "infer", "episode_key": key, "chunk_index": 0,
                          "replan_steps": replan, "noise_seed": seed}
    reply = conn.infer(el)
    chunks.append(np.asarray(reply["actions"], np.float64))
out["shapes"] = [list(c.shape) for c in chunks]
out["chunks_equal"] = bool(len(chunks) == 2 and np.array_equal(chunks[0], chunks[1]))
print("CLIENT_JSON " + json.dumps(out))
'''


def record(name, ok, detail=None):
    RESULTS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    print('%s %s %s' % ('PASS' if ok else 'FAIL', name, '' if detail is None else json.dumps(detail, default=str)[:900]),
          flush=True)


def fake_checkpoint(t):
    sys.path.insert(0, str(HERE))
    import prepare_xvla_runs as P
    run = {'run_id': 'xvdechs-robocasa-I-d100-s1', 'wave': 'xvla-smoke', 'model': 'x-vla', 'model_family': 'x-vla',
           'env': 'robocasa', 'mode': 'robocasa', 'condition': 'I', 'slug': P.SLUG['I'], 'subset': 'd100', 'seed': 1,
           'eval_checkpoints': [30000], 'max_token_len': P.ENV_CONFIG['robocasa']['max_token_len'], 'exec_steps': 5}
    (t / 'run.json').write_text(json.dumps(run, indent=1))
    r = subprocess.run([sys.executable, str(HERE / 'xvla_policy_check.py'), 'fake-checkpoint', '--env', 'robocasa',
                        '--out-dir', str(t / 'ckpt/30000')], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return t / 'ckpt/30000', t / 'run.json'


def start_server(t, bundle, tag, ckpt, run_json, E, extra=()):
    port_file = t / ('port-%s.json' % tag)
    inst = 'xvdechs-' + tag
    log = open(t / ('server-%s.log' % tag), 'w')
    cmd = [XVLA_PY, '-u', str(bundle / 'code/serve_xvla_policy.py'), '--openpi-root', OPENPI, '--xvla-repo', XVLA_REPO,
           '--checkpoint', str(ckpt), '--run-json', str(run_json), '--step', '30000', '--env', 'robocasa',
           '--exec-steps', str(E), *extra, '--condition', 'I', '--paligemma-tokenizer', str(TOKENIZER),
           '--port-file', str(port_file), '--instance-id', inst, '--stub-model', 'noise']
    env = dict(os.environ, PYTHONPATH=XVLA_REPO, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
               HF_HOME=str(t / 'hf-home'), OMP_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1', W1E_CPU_DRYRUN='1')
    env.pop('VIRTUAL_ENV', None)
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(t))
    for _ in range(120):
        if port_file.is_file() and port_file.stat().st_size:
            return proc, port_file, inst
        if proc.poll() is not None:
            return proc, None, inst
        time.sleep(1)
    return proc, None, inst


def client(t, runner_bundle, port_file, proc, inst, E, seeds='11,12'):
    r = subprocess.run([RC_PY, '-c', CLIENT, str(runner_bundle / 'code'), str(port_file), str(proc.pid), inst, str(E), seeds,
                        OPENPI], capture_output=True, text=True, timeout=600, cwd=str(t),
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
    line = [x for x in r.stdout.splitlines() if x.startswith('CLIENT_JSON ')]
    return json.loads(line[0][len('CLIENT_JSON '):]) if line else {'error': (r.stdout + r.stderr)[-800:]}


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            proc.kill()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    t = a.work.resolve()
    if t.exists():
        shutil.rmtree(t)
    t.mkdir(parents=True)
    ckpt, run_json = fake_checkpoint(t)
    stats = json.loads((ckpt / 'cvla_action_stats.json').read_text()) if (ckpt / 'cvla_action_stats.json').is_file() else None
    cases = [('dec-E5', DEC, DEC, 5, ()), ('dec-E30', DEC, DEC, 30, ()), ('dec-E30-ns0', DEC, DEC, 30, ('--noise-scale', '0')),
             ('prodrunner', DEC, PROD, 30, ())]
    for tag, server_bundle, runner_bundle, E, extra in cases:
        proc, port_file, inst = start_server(t, server_bundle, tag, ckpt, run_json, E, extra)
        if port_file is None:
            record('%s: server started' % tag, False, (t / ('server-%s.log' % tag)).read_text()[-800:])
            stop(proc)
            continue
        out = client(t, runner_bundle, port_file, proc, inst, E)
        stop(proc)
        if tag == 'prodrunner':
            record('prodrunner: production runner refuses the 30-row server at the handshake',
                   str(out.get('handshake', '')).startswith('refused') and 'action shape' in out.get('handshake', ''), out)
            continue
        rows = max(10, E)
        ok = out.get('handshake') == 'ok' and out.get('shapes') == [[rows, 12], [rows, 12]] \
            and (out.get('identity') or {}).get('action_horizon') == rows
        if tag == 'dec-E30-ns0':
            ok = ok and out.get('chunks_equal') is True and (out.get('identity') or {}).get('noise_scale') == 0.0
        elif tag == 'dec-E30':
            ok = ok and out.get('chunks_equal') is False
        record('%s: handshake + infer, %d-row chunks%s' % (tag, rows, ', noise scale 0 -> same chunk for two noise seeds'
                                                          if tag == 'dec-E30-ns0' else ''), ok, out)
    proc, port_file, inst = start_server(t, PROD, 'prodserver', ckpt, run_json, 30)
    time.sleep(2)
    refused = port_file is None and proc.poll() not in (None, 0)
    log = (t / 'server-prodserver.log').read_text()
    stop(proc)
    record('prodserver: production server refuses E=30 on RoboCasa at start', refused and 'exec steps 30' in log,
           log.strip().splitlines()[-1:] if log.strip() else None)
    rep = {'at_unix': time.time(), 'checks': RESULTS, 'ok': all(r['ok'] for r in RESULTS), 'stats_present': stats is not None}
    if a.out:
        a.out.write_text(json.dumps(rep, indent=1, default=str) + '\n')
    print('XVLA_DEC_HANDSHAKE %s %d/%d' % ('PASS' if rep['ok'] else 'FAIL', sum(r['ok'] for r in RESULTS), len(RESULTS)))
    shutil.rmtree(t, ignore_errors=True)
    return 0 if rep['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
