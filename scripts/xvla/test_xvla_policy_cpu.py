#!/usr/bin/env python3
"""Dev-host checks of the X-VLA serving side (Context-for-VLA 2026-10-06), X-VLA runtime, CPU:

  P  xvla_policy_check.py check on fake checkpoints for LIBERO / RoboMME / RoboCasa (protocol, refusals, paired noise,
     action assembly, camera order, template/budget audits, wrong-context Donor on the real releases, the checkpoint
     tokenizer) with --processor require
  S  a real-weight published checkpoint (X-VLA-Pt in the Context-for-VLA format, step 0, CPU) served by
     serve_xvla_policy.py and driven like the runners by smoke_xvla_serving.py (identity, open-loop replay of training
     episodes through the protocol, determinism, paired noise used) for --serve-envs
Usage: XVLA_REPO=... python test_xvla_policy_cpu.py --work DIR [--serve-envs robomme,libero]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RELEASES = {'robomme': ROOT / 'datasets/w1-robomme-20260929', 'robocasa': ROOT / 'datasets/w1-robocasa-20260929'}
COND = {'libero': 'L3', 'robomme': 'I+PM', 'robocasa': 'I+PM'}
BUDGET = {'libero': 200, 'robomme': 120, 'robocasa': 152}
RESULTS = []


def record(name, ok, detail=None):
    RESULTS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    print('%s %s %s' % ('PASS' if ok else 'FAIL', name, '' if detail is None else json.dumps(detail, default=str)[:400]),
          flush=True)


def fake_run(work, env, step, real=False):
    sys.path.insert(0, str(HERE))
    import prepare_xvla_runs as P
    rid = 'xvtest-%s-%s-d100-s0' % (env, P.SLUG[COND[env]])
    run_dir = work / 'runs' / rid
    (run_dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
    run = {'run_id': rid, 'wave': 'xvla-test', 'model': 'x-vla', 'model_family': 'x-vla', 'env': env, 'mode': env,
           'condition': COND[env], 'slug': P.SLUG[COND[env]], 'subset': 'd100', 'seed': 0, 'steps': 30000,
           'eval_checkpoints': [step], 'max_token_len': BUDGET[env], 'exec_steps': 5, 'recipe': P.RECIPE,
           'xvla': {'data': dict(P.ENV_CONFIG[env]['data']), 'max_text_tokens': 256, 'domain_id': P.RECIPE['domain_ids'][env]}}
    if env == 'libero':
        run['level'] = COND[env]
    (run_dir / 'run.json').write_text(json.dumps(run, indent=1) + '\n')
    return run_dir, run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--serve-envs', default='robomme,libero')
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    env_vars = dict(os.environ, PYTHONPATH=os.pathsep.join([str(HERE), str(ROOT / 'scripts/hyvla'), str(ROOT / 'scripts/w1'),
                                                            os.environ['XVLA_REPO']]))
    pali = ROOT / 'cache/big_vision/paligemma_tokenizer.model'
    # P: fake checkpoints
    for env in ('libero', 'robomme', 'robocasa'):
        run_dir, run = fake_run(a.work, env, 1000)
        ck = run_dir / 'checkpoints' / '1000'
        subprocess.run([sys.executable, str(HERE / 'xvla_policy_check.py'), 'fake-checkpoint', '--env', env, '--out-dir',
                        str(ck)], check=True, env=env_vars, capture_output=True)
        cmd = [sys.executable, str(HERE / 'xvla_policy_check.py'), 'check', '--checkpoint', str(ck), '--run-json',
               str(run_dir / 'run.json'), '--step', '1000', '--env', env, '--exec-steps', '5', '--processor', 'require',
               '--paligemma-tokenizer', str(pali), '--out', str(a.work / ('check-%s.json' % env))]
        if env in RELEASES:
            cmd += ['--donor-release', str(RELEASES[env])]
        r = subprocess.run(cmd, env=env_vars, capture_output=True, text=True)
        rep = json.loads((a.work / ('check-%s.json' % env)).read_text()) if (a.work / ('check-%s.json' % env)).is_file() else {}
        fails = [c['check'] for c in rep.get('checks', []) if not c['ok']]
        record('P %s xvla_policy_check on a fake checkpoint: %d/%d' % (env, sum(c['ok'] for c in rep.get('checks', [])),
                                                                         len(rep.get('checks', []))),
               r.returncode == 0 and rep.get('ok'), {'failed': fails, 'tail': r.stdout[-300:] + r.stderr[-300:]})
    # S: real weights (X-VLA-Pt as a step-0 checkpoint of each env), CPU server + runner-style replay
    import xvla_model as xm
    local = a.work / 'local'
    for rel, src in {'data/libero-release': ROOT / 'datasets/ladder-20260926-v3',
                     'data/libero-corpus': ROOT / 'datasets/libero_context_regenerated/20260920-v1',
                     'data/robomme': ROOT / 'datasets/w1-robomme-20260929',
                     'data/robocasa-release': ROOT / 'datasets/w1-robocasa-20260929',
                     'data/robocasa': ROOT / 'datasets/groot-robocasa-20261003/root'}.items():
        p = local / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            p.symlink_to(src)
    for env in [e for e in a.serve_envs.split(',') if e]:
        run_dir, run = fake_run(a.work / 'real', env, 0, real=True)
        ck = run_dir / 'checkpoints' / '0'
        if not (ck / 'transfer-manifest.json').is_file():
            stats = json.loads((ROOT / ('datasets/xvla-stats-20261006/%s-d100-h30.json' % env)).read_text())
            policy, _ = xm.build_policy(ROOT / 'weights/X-VLA-Pt', env, {'libero': 7, 'robomme': 8, 'robocasa': 12}[env])
            side = xm.sidecar_record(run, env, policy.action_dim, 256, policy.domain_id, 'test', step=0)
            xm.save_checkpoint(policy, ck, ROOT / 'weights/X-VLA-Pt', side, stats)
            del policy
            subprocess.run([sys.executable, '-c', 'import sys; sys.path.insert(0, %r); import xvla_policy_check as c, '
                            'pathlib; c.write_manifest(pathlib.Path(%r), {"step": 0, "source": "test"})'
                            % (str(HERE), str(ck))], check=True, env=env_vars)
        t = time.time()
        out = a.work / ('serve-%s.json' % env)
        cmd = [sys.executable, str(HERE / 'smoke_xvla_serving.py'), '--run-dir', str(run_dir), '--step', '0', '--local-root',
               str(local), '--env', env, '--gpu', '', '--out', str(out), '--episodes', '1', '--requests', '2',
               '--python', sys.executable, '--device', 'cpu']
        r = subprocess.run(cmd, env=env_vars, capture_output=True, text=True)
        rep = json.loads(out.read_text()) if out.is_file() else {}
        record('S %s real-weight CPU server: identity, replay, determinism, paired noise used' % env,
               r.returncode == 0 and rep.get('ok'), {'checks': rep.get('checks'), 'identity': rep.get('identity'),
                                                     'replays': rep.get('replays'), 'seconds': round(time.time() - t),
                                                     'tail': (r.stdout + r.stderr)[-600:]})
    rep = {'at_unix': time.time(), 'checks': RESULTS, 'ok': all(r['ok'] for r in RESULTS)}
    if a.out:
        a.out.write_text(json.dumps(rep, indent=1, default=str) + '\n')
    print('XVLA_POLICY_CPU_TEST %s %d/%d' % ('PASS' if rep['ok'] else 'FAIL', sum(r['ok'] for r in RESULTS), len(RESULTS)))
    return 0 if rep['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
