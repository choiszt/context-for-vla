#!/usr/bin/env python3
"""CPU end-to-end check of a prepared core-wave-1 run's training entry (Context-for-VLA, 2026-10-17). Never submits.

Launches the run's OWN code/<family>_core1_entry.py under torchrun (1 process, --cpu, gloo) on a tiny random model
(run.json xvla.tiny / oft.tiny, as scripts/xvla/test_xvla_train_cpu.py and scripts/oft/test_oft_cpu.py do) for 2
optimizer steps of 2 samples, with 2 forked DataLoader workers reading the real staged view (stage-manifest symlinks):
the registration, the condition's prompt table, the family's loader and the unchanged training main run as in the job,
only the model size, batch and steps are test values (written to a scratch copy of run.json; the prepared run is not
touched). Pass: exit 0, context_vla_launch.json without problems, every launch sample's text = the release table row,
2 logged steps and the step-2 checkpoint written.
Usage: <family python> cpu_entry_check.py --run RUN [--runs-root DIR] [--out JSON]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path.insert(0, str(HERE))
import check_xvoft as ck  # noqa: E402
import core1_conds as cc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--runs-root', type=Path, default=ROOT / 'runs')
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    run_dir = a.runs_root.resolve() / a.run
    run = json.loads((run_dir / 'run.json').read_text())
    family, cond = run['model_family'], run['condition']
    work = Path(tempfile.mkdtemp(prefix='xvoft-entry-'))
    t0 = time.time()
    try:
        view = work / 'local'
        view.mkdir()
        ck.stage_view(run_dir, view)
        tiny = json.loads(json.dumps(run))
        tiny['steps'] = 2
        tiny['eval_checkpoints'] = [2]
        tiny['publish_state_steps'] = []
        tiny['gpu'] = 1
        rec = tiny['recipe']
        rec.update(steps=2, per_device_batch_size=2, gradient_accumulation_steps=1, global_batch_size=2,
                   eval_checkpoints=[2], publish_state_steps=[], num_workers=2, log_every=1)
        if family == 'x-vla':
            rec.update(gpus=1, freeze_steps=1, warmup_steps=1)
            tiny['xvla']['tiny'] = True
            entry = run_dir / 'code' / 'xvla_core1_entry.py'
            torchrun = [sys.executable, '-m', 'torch.distributed.run']
            env_extra = {'XVLA_REPO': tiny['xvla']['repo'], 'PYTHONPATH': tiny['xvla']['repo']}
        else:
            rec.update(decay_step=1000)
            tiny['oft']['tiny'] = {'seed': 0}
            entry = run_dir / 'code' / 'oft_core1_entry.py'
            torchrun = [tiny['oft']['torchrun']]
            env_extra = {'OFT_REPO': tiny['oft']['repo'], 'CVLA_OFT_PLATFORM': 'CVLA_ROBOMME'}
        rj = work / 'run.json'
        rj.write_text(json.dumps(tiny, indent=1) + '\n')
        out = work / 'out'
        env = dict(os.environ, OMP_NUM_THREADS='4', CVLA_METRICS_JSONL=str(work / 'metrics.jsonl'), CVLA_ATTEMPT='cpu',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', **env_extra)
        port = 29500 + (os.getpid() % 2000)
        cmd = torchrun + ['--nnodes', '1', '--nproc-per-node', '1', '--master-addr', '127.0.0.1', '--master-port', str(port),
                          str(entry), '--run-json', str(rj), '--local-root', str(view), '--output-dir', str(out), '--cpu']
        with open(work / 'train.log', 'w') as f:
            code = subprocess.call(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=str(work), timeout=1800)
        log = (work / 'train.log').read_text()
        launch = json.loads((out / 'context_vla_launch.json').read_text()) if (out / 'context_vla_launch.json').is_file() else {}
        metrics = [json.loads(l) for l in (work / 'metrics.jsonl').read_text().splitlines() if l.strip()] \
            if (work / 'metrics.jsonl').is_file() else []
        rel = Path(cc.RELEASES[cc.CONDITIONS[cond]['release']])
        import numpy as np
        strings = json.loads((rel / ('prompts-%s.json' % cond)).read_text())
        index = np.load(rel / ('prompts-%s.npy' % cond), mmap_mode='r')
        samples = launch.get('samples') or []
        text_ok = bool(samples) and all(s['text'] == strings[int(index[int(s['row'])])] for s in samples)
        ckpt = any(out.glob('checkpoint-2/*'))
        res = {'run_id': run['run_id'], 'family': family, 'condition': cond, 'exit_code': code,
               'launch_problems': launch.get('problems'), 'samples': len(samples), 'texts_equal_release': text_ok,
               'logged_steps': [m.get('step') for m in metrics], 'checkpoint_2': ckpt, 'seconds': round(time.time() - t0, 1),
               'log_tail': log[-1500:] if code else log[-300:]}
        res['result'] = 'PASS' if (code == 0 and launch and not launch.get('problems') and text_ok
                                   and [m.get('step') for m in metrics][-1:] == [2] and ckpt) else 'FAIL'
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'log_tail'}), flush=True)
    if res['result'] != 'PASS':
        print(res['log_tail'], flush=True)
    sys.exit(0 if res['result'] == 'PASS' else 1)


if __name__ == '__main__':
    main()
