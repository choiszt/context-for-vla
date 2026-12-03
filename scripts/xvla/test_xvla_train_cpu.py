#!/usr/bin/env python3
"""CPU integration test of the X-VLA training entry on the real releases (Context-for-VLA 2026-10-06), with a tiny
random X-VLA (xvla.tiny) and two processes (torchrun, gloo DDP), DataLoader workers as in production.

For LIBERO (L5, d010), RoboMME (I+PM, d025) and RoboCasa (I+PM, d025; window sampling, NAS videos):
  A   steps 0 -> 4 uninterrupted (eval checkpoints 2 and 4, train state at 2)
  C   resumed from A's checkpoint-2 state -> 4
  T1  every run starts (context_vla_launch.json without problems: verbatim text, shapes), logs CVLA_STEP, saves
  T2  LIBERO/RoboMME: C's step 3-4 losses and step-4 weights equal A's bit for bit (exact resume: step-indexed sample
      stream + restored RNG/AdamW); RoboCasa: C runs (windows are reseeded with the resume step, so it differs)
  T3  CVLA_TEST_EXIT_AFTER_STEP=2 exits 17 after a complete checkpoint-2 (LIBERO)
  T4  the published eval checkpoint loads with xvla_model.load_published and serves a chunk
Usage (dev host, X-VLA runtime): XVLA_REPO=... python test_xvla_train_cpu.py --work DIR [--envs libero,robomme,robocasa]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RESULTS = []
CASES = {'libero': ('L5', 'd010'), 'robomme': ('I+PM', 'd025'), 'robocasa': ('I+PM', 'd025')}


def record(name, ok, detail=None):
    RESULTS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    print('%s %s %s' % ('PASS' if ok else 'FAIL', name, '' if detail is None else json.dumps(detail, default=str)[:400]),
          flush=True)


def local_root(work):
    lr = work / 'local'
    links = {'weights/X-VLA-Pt': ROOT / 'weights/X-VLA-Pt',
             'data/libero-release': ROOT / 'datasets/ladder-20260926-v3',
             'data/libero-corpus': ROOT / 'datasets/libero_context_regenerated/20260920-v1',
             'data/robomme': ROOT / 'datasets/w1-robomme-20260929',
             'data/robocasa-release': ROOT / 'datasets/w1-robocasa-20260929',
             'data/robocasa': ROOT / 'datasets/groot-robocasa-20261003/root',
             'data/xvla-stats': ROOT / 'datasets/xvla-stats-20261006'}
    for rel, src in links.items():
        p = lr / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            p.symlink_to(src)
    return lr


def run_json(work, env, cond, subset, tag):
    sys.path.insert(0, str(HERE))
    import prepare_xvla_runs as P
    rec = dict(P.RECIPE, steps=4, per_device_batch_size=2, gradient_accumulation_steps=1, gpus=2, global_batch_size=4,
               eval_checkpoints=[2, 4], publish_state_steps=[2], num_workers=2, log_every=1, freeze_steps=1,
               warmup_steps=2, window_anchors=8, window_buffer=2)
    cfg = P.ENV_CONFIG[env]
    run = {'run_id': 'xvcpu-%s-%s-%s' % (env, tag, P.SLUG[cond]), 'wave': 'xvla-cpu-test', 'model_family': 'x-vla',
           'env': env, 'mode': env, 'condition': cond, 'subset': subset, 'seed': 0, 'steps': 4,
           'eval_checkpoints': [2, 4], 'publish_state_steps': [2], 'recipe': rec, 'gpu': 2,
           'xvla': {'repo': os.environ['XVLA_REPO'], 'weights': '{LOCAL_ROOT}/weights/X-VLA-Pt',
                    'action_stats': '{LOCAL_ROOT}/data/xvla-stats/%s-%s-h30.json' % (env, subset),
                    'max_text_tokens': 256, 'domain_id': rec['domain_ids'][env], 'data': dict(cfg['data']),
                    'tiny': True}}
    p = work / ('%s-%s.run.json' % (env, tag))
    p.write_text(json.dumps(run, indent=1) + '\n')
    return p


def launch(work, run_json_path, lr, out, extra=(), env_extra=None, log=None):
    env = dict(os.environ, OMP_NUM_THREADS='4', CVLA_METRICS_JSONL=str(out) + '.metrics.jsonl',
               PYTHONPATH=os.pathsep.join([str(HERE), os.environ['XVLA_REPO']]), **(env_extra or {}))
    port = 29000 + (abs(hash(str(out))) % 2000)
    cmd = [sys.executable, '-m', 'torch.distributed.run', '--nproc_per_node', '2', '--master_port', str(port),
           str(HERE / 'train_xvla_ctx.py'), '--run-json', str(run_json_path), '--local-root', str(lr),
           '--output-dir', str(out), '--cpu'] + list(extra)
    t = time.time()
    with open(log, 'w') as f:
        code = subprocess.call(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=str(work))
    return code, round(time.time() - t, 1)


def metrics(path):
    p = Path(str(path) + '.metrics.jsonl')
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.is_file() else []


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--envs', default='libero,robomme,robocasa')
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    lr = local_root(a.work)
    for env in a.envs.split(','):
        cond, subset = CASES[env]
        rj = run_json(a.work, env, cond, subset, 'A')
        outA, outC = a.work / ('out-%s-A' % env), a.work / ('out-%s-C' % env)
        for o in (outA, outC):
            shutil.rmtree(o, ignore_errors=True)
            for suffix in ('.metrics.jsonl',):
                Path(str(o) + suffix).unlink(missing_ok=True)
        code, secs = launch(a.work, rj, lr, outA, log=a.work / ('%s-A.log' % env))
        launch_rec = json.loads((outA / 'context_vla_launch.json').read_text()) if (outA / 'context_vla_launch.json').is_file() else {}
        mA = metrics(outA)
        record('T1 %s A 0->4 runs (launch record without problems, 4 logged steps, checkpoints 2/4)' % env,
               code == 0 and not launch_rec.get('problems') and [m['step'] for m in mA] == [1, 2, 3, 4]
               and (outA / 'checkpoint-4/model/model.safetensors').is_file() and (outA / 'checkpoint-2/state').is_dir(),
               {'code': code, 'seconds': secs, 'losses': [round(m['loss'], 4) for m in mA],
                'samples': [(s['xvla_tokens'], s['verbatim']) for s in launch_rec.get('samples', [])][:4],
                'batch_shapes': launch_rec.get('batch_shapes'), 'lrs': [(m['lr'], m['lr_soft'], m['lr_heads']) for m in mA]})
        if code:
            print((a.work / ('%s-A.log' % env)).read_text()[-3000:])
            continue
        shutil.copytree(outA / 'checkpoint-2', outC / 'checkpoint-2')
        code, secs = launch(a.work, rj, lr, outC, extra=['--resume-dir', str(outC / 'checkpoint-2'), '--resume-step', '2'],
                            log=a.work / ('%s-C.log' % env))
        mC = metrics(outC)
        if env == 'robocasa':
            record('T2 %s C resumed 2->4 runs (windows reseeded: not compared)' % env,
                   code == 0 and [m['step'] for m in mC] == [3, 4], {'code': code, 'losses': [m['loss'] for m in mC]})
        else:
            same_loss = [m['loss'] for m in mC] == [m['loss'] for m in mA[2:]]
            wa, wc = outA / 'checkpoint-4/model/model.safetensors', outC / 'checkpoint-4/model/model.safetensors'
            same_w = code == 0 and wc.is_file() and sha(wa) == sha(wc)
            record('T2 %s C resumed from A@2: losses 3-4 and weights@4 bitwise = A' % env, same_loss and same_w,
                   {'code': code, 'A': [m['loss'] for m in mA[2:]], 'C': [m['loss'] for m in mC], 'weights_equal': same_w})
        if env == 'libero':
            outX = a.work / 'out-libero-X'
            shutil.rmtree(outX, ignore_errors=True)
            code, secs = launch(a.work, rj, lr, outX, env_extra={'CVLA_TEST_EXIT_AFTER_STEP': '2'},
                                log=a.work / 'libero-X.log')
            record('T3 libero crash after the step-2 save: non-zero exit, complete checkpoint-2',
                   code != 0 and (outX / 'checkpoint-2/cvla-save-complete.json').is_file()
                   and not (outX / 'checkpoint-3').exists(), {'code': code})
        import numpy as np
        import xvla_model as xm
        pol, side, stats = xm.load_published(outA / 'checkpoint-4/model', device='cpu')
        views = [np.zeros((224, 224, 3), np.uint8) for _ in range(len(side['cameras']))]
        chunk = xm.sample_chunk(pol, views, 'pick up the cube', np.zeros((30, side['action_dim']), np.float32))
        record('T4 %s published checkpoint loads and serves a (30, %d) chunk' % (env, side['action_dim']),
               chunk.shape == (30, side['action_dim']) and np.all(np.isfinite(chunk)),
               {k: side.get(k) for k in ('env', 'domain_id', 'max_text_tokens', 'step', 'condition')})
    rep = {'at_unix': time.time(), 'checks': RESULTS, 'ok': all(r['ok'] for r in RESULTS)}
    if a.out:
        a.out.write_text(json.dumps(rep, indent=1, default=str) + '\n')
    print('XVLA_TRAIN_CPU_TEST %s %d/%d' % ('PASS' if rep['ok'] else 'FAIL', sum(r['ok'] for r in RESULTS), len(RESULTS)))
    return 0 if rep['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
