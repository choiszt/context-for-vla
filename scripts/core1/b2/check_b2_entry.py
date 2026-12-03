#!/usr/bin/env python3
"""CPU end-to-end check of a prepared batch-2 X-VLA / OpenVLA-OFT run's training entry (Context-for-VLA, 2026-10-18;
project notes): scripts/core1/appx/check_appx_entry.py with the batch-2 manifest (b2_common)
and the run.json b2 block (prompt_tables); records the sha256 of the run.json it checked (the dry run accepts the check
only for that run.json); the method of scripts/core1/xvoft/cpu_entry_check.py. Never submits; the prepared run is not
touched.

Launches the run's OWN code/train_xvla_ctx.py / code/train_oft_ctx.py under torchrun (1 process, --cpu, gloo) on a
tiny random model (run.json xvla.tiny / oft.tiny, as scripts/xvla/test_xvla_train_cpu.py and scripts/oft/test_oft_cpu.py)
for 2 optimizer steps of 2 samples, with 2 forked DataLoader workers reading the real staged view (stage-manifest
symlinks of data/ and weights/): the condition's prompt table, the family's loader and the unchanged training main run
as in the job; only the model size, batch and steps are test values (a scratch copy of run.json). Pass: exit 0,
context_vla_launch.json without problems, every launch sample's text = the staged table's row, 2 logged steps and the
step-2 checkpoint written.
Usage (family python):
  /tmp/context-vla-xvla-20261006/venv/bin/python check_b2_entry.py RUN [RUN ...] --out JSON
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b2_common as ac  # noqa: E402


def stage_view(run_dir, work):
    man = ac.load(run_dir / 'stage-manifest.json')
    n = 0
    for f in man['files']:
        d = f['destination']
        if not (d.startswith('data/') or d.startswith('weights/')):
            continue
        p = work / d
        p.parent.mkdir(parents=True, exist_ok=True)
        p.symlink_to(f['source'])
        n += 1
    return n


def check(rid):
    import numpy as np
    run_dir = ac.RUNS / rid
    run = ac.load(run_dir / 'run.json')
    family, cond, env = run['model_family'], run['condition'], run['env']
    work = Path(tempfile.mkdtemp(prefix='b2-entry-', dir='/tmp'))
    t0 = time.time()
    try:
        view = work / 'local'
        view.mkdir()
        links = stage_view(run_dir, view)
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
            entry = Path(tiny['xvla']['entry'].replace('{RUN_DIR}', str(run_dir)))
            torchrun = [sys.executable, '-m', 'torch.distributed.run']
            env_extra = {'XVLA_REPO': tiny['xvla']['repo'], 'PYTHONPATH': tiny['xvla']['repo']}
        else:
            rec.update(decay_step=1000)
            tiny['oft']['tiny'] = {'seed': 0}
            entry = Path(tiny['oft']['entry'].replace('{RUN_DIR}', str(run_dir)))
            torchrun = [tiny['oft']['torchrun']]
            env_extra = {'OFT_REPO': tiny['oft']['repo']}
        if entry.resolve().parent != (run_dir/'code').resolve() or not entry.is_file():
            raise ValueError('CPU check entry must be the frozen run code')
        rj = work / 'run.json'
        rj.write_text(json.dumps(tiny, indent=1) + '\n')
        out = work / 'out'
        env_ = dict(os.environ, OMP_NUM_THREADS='4', CVLA_METRICS_JSONL=str(work / 'metrics.jsonl'), CVLA_ATTEMPT='cpu',
                    HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', **env_extra)
        port = 29500 + (os.getpid() % 2000)
        cmd = torchrun + ['--nnodes', '1', '--nproc-per-node', '1', '--master-addr', '127.0.0.1', '--master-port', str(port),
                          str(entry), '--run-json', str(rj), '--local-root', str(view), '--output-dir', str(out), '--cpu']
        with open(work / 'train.log', 'w') as f:
            code = subprocess.call(cmd, env=env_, stdout=f, stderr=subprocess.STDOUT, cwd=str(work), timeout=1800)
        log = (work / 'train.log').read_text()
        launch = ac.load(out / 'context_vla_launch.json', {}) or {}
        metrics = [json.loads(line) for line in (work / 'metrics.jsonl').read_text().splitlines() if line.strip()] \
            if (work / 'metrics.jsonl').is_file() else []
        tables = Path((run.get('b2') or {}).get('prompt_tables') or '')
        strings = json.loads((tables / ('prompts-%s.json' % cond)).read_text())
        index = np.load(tables / ('prompts-%s.npy' % cond), mmap_mode='r')
        samples = launch.get('samples') or []
        text_ok = bool(samples) and all(s['text'] == strings[int(index[int(s['row'])])] for s in samples)
        ckpt = any(out.glob('checkpoint-2/*'))
        res = {'run_id': rid, 'family': family, 'env': env, 'condition': cond, 'links': links, 'exit_code': code,
               'entry': str(entry), 'entry_sha256': ac.sha(entry),
               'launch_problems': launch.get('problems'), 'samples': len(samples), 'texts_equal_table': text_ok,
               'sample_text_head': [s['text'][:90] for s in samples[:2]],
               'logged_steps': [m.get('step') for m in metrics], 'checkpoint_2': ckpt, 'seconds': round(time.time() - t0, 1),
               'log_tail': log[-1500:] if code else log[-300:], 'run_json_sha256': ac.sha(run_dir / 'run.json')}
        res['result'] = 'PASS' if (code == 0 and launch and not launch.get('problems') and text_ok
                                   and [m.get('step') for m in metrics][-1:] == [2] and ckpt) else 'FAIL'
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    out = ac.load(a.out, {}) or {}
    out.setdefault('runs', {})
    for rid in a.runs:
        res = check(rid)
        out['runs'][rid] = res
        out['at'] = ac.now()
        ac.save(a.out, out)
        print(json.dumps({k: v for k, v in res.items() if k != 'log_tail'}), flush=True)
        if res['result'] != 'PASS':
            print(res['log_tail'], flush=True)
    m = ac.manifest()
    ac.record(groups=[{'group': (m['runs'].get(r) or {}).get('group'), 'entry_check_pass': x['result'] == 'PASS',
                       'entry_check_at': ac.now(), 'entry_check_file': str(a.out)}
                      for r, x in out['runs'].items() if (m['runs'].get(r) or {}).get('group') and r in a.runs])
    bad = [r for r in a.runs if out['runs'][r]['result'] != 'PASS']
    print('B2_ENTRY_%s %s' % ('PASS' if not bad else 'FAIL', bad), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
