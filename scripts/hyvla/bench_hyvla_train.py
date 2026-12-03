#!/usr/bin/env python3
"""1-GPU training-step benchmark of Hy-VLA (Context-for-VLA 2026-10-04): forward + backward of the real model (UMI
weights, Context-for-VLA geometry) on synthetic batches of the real shapes, per (speed mode, micro-batch). No optimizer
and no DeepSpeed: it measures the per-micro-batch cost and activation memory that set the 8-GPU recipe (the 8-GPU step
= accumulation x micro-batch time + DeepSpeed communication/optimizer, measured in the smoke).

  modes: base (upstream code paths), sf (sync-free MoT routing), ckpt+sf (+ ViT activation checkpointing)
  python3 bench_hyvla_train.py --weights DIR --env robomme --history 6 --modes base,sf,ckpt+sf --micro 8,16,32 --out X.json
Numerics of the modes are identical (local test test_speed_patches.py); only time and memory differ.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PROMPTS = ['pick up the red block and place it in the bin',
           'progress: 2/3 steps done\nmemory: the cube was under the left cup\nnext: lift the left cup',
           'open the top drawer of the cabinet, then put the bowl inside and close it',
           'stack the green cube on the yellow cube']


class GpuSampler:
    """nvidia-smi utilization/power of one GPU every 200 ms while active."""

    def __init__(self, index):
        self.index, self.rows, self.proc, self.thread = index, [], None, None

    def __enter__(self):
        self.proc = subprocess.Popen(['nvidia-smi', '-i', str(self.index), '--query-gpu=utilization.gpu,power.draw',
                                      '--format=csv,noheader,nounits', '-lms', '200'],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        return self

    def _read(self):
        for line in self.proc.stdout:
            try:
                u, p = (float(x) for x in line.strip().split(','))
                self.rows.append((u, p))
            except ValueError:
                pass

    def __exit__(self, *exc):
        self.proc.terminate()
        self.proc.wait(timeout=10)

    def summary(self):
        if not self.rows:
            return {}
        n = len(self.rows)
        return {'util_mean': round(sum(r[0] for r in self.rows) / n, 1), 'power_w_mean': round(sum(r[1] for r in self.rows) / n, 1),
                'samples': n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--env', required=True, choices=['libero', 'robomme', 'robocasa'])
    ap.add_argument('--history', type=int, default=6)
    ap.add_argument('--modes', default='base,sf,ckpt+sf')
    ap.add_argument('--micro', default='8,16,32')
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--iters', type=int, default=8)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--gpu-index', type=int, default=0)
    a = ap.parse_args()
    import torch
    import cvla_hyvla_data as cd
    import hyvla_model as hm
    spec = cd.ENV_SPEC[a.env]
    t0 = time.time()
    policy, report = hm.build_policy(a.weights, a.env, 20, a.history, spec['max_text_tokens'], spec['action_dim'])
    policy = policy.to(torch.bfloat16).cuda()
    policy.train()
    build_s = time.time() - t0
    keys = hm.hy_keys(a.env)
    results = []
    record = {'env': a.env, 'history': a.history, 'build_s': round(build_s, 1), 'weights_load': report,
              'alloc_conf': os.environ.get('PYTORCH_CUDA_ALLOC_CONF', ''), 'torch': torch.__version__,
              'gpu': torch.cuda.get_device_name(0), 'results': results}

    def save():
        a.out.write_text(json.dumps(record, indent=1) + '\n')

    ckpt_on = False
    for mode in a.modes.split(','):
        if 'ckpt' in mode and not ckpt_on:
            record['vit_checkpointing_blocks'] = hm.enable_vit_checkpointing(policy)
            ckpt_on = True
        if 'ckpt' not in mode and ckpt_on:
            raise SystemExit('modes without ckpt must come before ckpt modes')
        (hm.enable_sync_free_routing if 'sf' in mode else hm.disable_sync_free_routing)()
        for B in [int(x) for x in a.micro.split(',')]:
            g = torch.Generator(device='cuda').manual_seed(B)
            batch = {k: torch.rand(B, a.history, 3, 224, 224, generator=g, device='cuda').to(torch.bfloat16) for k in keys}
            batch['action'] = torch.randn(B, 20, 32, generator=g, device='cuda').to(torch.bfloat16)
            batch['observation.state'] = torch.zeros(B, 32, device='cuda', dtype=torch.bfloat16)
            batch['task'] = [PROMPTS[i % len(PROMPTS)] for i in range(B)]
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            retries0 = torch.cuda.memory_stats().get('num_alloc_retries', 0)
            row = {'mode': mode, 'micro': B}
            try:
                fwd, bwd, tot = [], [], []
                with GpuSampler(a.gpu_index) as sampler:
                    for it in range(a.warmup + a.iters):
                        if it == a.warmup:
                            sampler.rows.clear()
                        policy.zero_grad(set_to_none=True)
                        torch.cuda.synchronize()
                        t1 = time.time()
                        loss = policy.forward(batch)['loss']
                        t2 = time.time()
                        loss.backward()
                        t3 = time.time()
                        torch.cuda.synchronize()
                        t4 = time.time()
                        if it >= a.warmup:
                            fwd.append(t2 - t1), bwd.append(t3 - t2), tot.append(t4 - t1)
                row.update(ok=True, ms_per_micro=round(1000 * sum(tot) / len(tot), 1),
                           ms_per_sample=round(1000 * sum(tot) / len(tot) / B, 2),
                           ms_fwd_return=round(1000 * sum(fwd) / len(fwd), 1), ms_bwd_return=round(1000 * sum(bwd) / len(bwd), 1),
                           peak_alloc_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                           peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2),
                           alloc_retries=torch.cuda.memory_stats().get('num_alloc_retries', 0) - retries0,
                           loss=float(loss.detach().float()), **sampler.summary())
            except torch.cuda.OutOfMemoryError as e:
                row.update(ok=False, error='OOM', detail=str(e)[:300])
            except Exception as e:  # noqa: BLE001 -- record and continue with the next cell
                row.update(ok=False, error=type(e).__name__, detail=str(e)[:500])
            del batch
            policy.zero_grad(set_to_none=True)
            loss = None
            torch.cuda.empty_cache()
            results.append(row)
            print('HYVLA_BENCH ' + json.dumps(dict(row, env=a.env, history=a.history, alloc_conf=record['alloc_conf'])),
                  flush=True)
            save()
    record['finished'] = True
    save()


if __name__ == '__main__':
    main()
