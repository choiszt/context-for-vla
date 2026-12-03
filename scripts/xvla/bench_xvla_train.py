#!/usr/bin/env python3
"""One-GPU training micro-benchmark of X-VLA (Context-for-VLA 2026-10-06): real X-VLA-Pt weights, synthetic batches
with each environment's geometry (cameras, the longest training prompt of the matrix, H=30), AdamW over the upstream
groups, bf16 autocast; ms per micro-batch, ms per sample and peak memory for micro-batches 16/32/64 with and without
activation checkpointing. Recommends, per environment, the fastest (micro, accumulation, checkpointing) whose peak stays
under --limit-gb (DDP gradient buckets and allocator slack come on top) for 8 GPUs (micro x accum = 32) and 4 GPUs
(micro x accum = 64). Usage: bench_xvla_train.py --out JSON [--gpu 0] [--limit-gb 66]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'hyvla')]
ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
GEOMETRY = {'libero': {'views': 2, 'tokens': 83, 'action_dim': 7}, 'robomme': {'views': 2, 'tokens': 114, 'action_dim': 8},
            'robocasa': {'views': 3, 'tokens': 154, 'action_dim': 12}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--limit-gb', type=float, default=66.0)
    ap.add_argument('--iters', type=int, default=5)
    a = ap.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(a.gpu)
    import torch
    import xvla_model as xm
    torch.manual_seed(0)
    policy, report = xm.build_policy(ROOT / 'weights/X-VLA-Pt', 'robocasa', 12)
    policy = policy.cuda().train()
    groups = xm.lr_groups(policy)
    opt = torch.optim.AdamW([{'params': v, 'lr': 1e-6} for v in groups.values()], betas=(0.9, 0.95), weight_decay=0.01)
    results = []

    def run(env, micro, ckpt):
        g = GEOMETRY[env]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        B = micro
        images = torch.randint(0, 255, (B, 3, 224, 224, 3), dtype=torch.uint8)
        mask = torch.zeros(B, 3, dtype=torch.bool)
        mask[:, :g['views']] = True
        ids = torch.randint(3, 50000, (B, g['tokens']))
        ids[:, 0], ids[:, -1] = 0, 2
        lengths = torch.full((B,), g['tokens'])
        lengths[::2] = 40  # half the batch short: overflow padding masked, as a mixed batch
        for i in range(0, B, 2):
            ids[i, 39], ids[i, 40:] = 2, 1
        action = torch.randn(B, 30, 12)[:, :, :g['action_dim']].contiguous()
        policy.action_dim = g['action_dim']
        times = []
        try:
            for it in range(2 + a.iters):
                torch.cuda.synchronize()
                t = time.time()
                x_ids, x_len = xm.batch_text(ids.cuda(), lengths.cuda())
                img, msk = xm.normalize_images(images, mask, 'cuda')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = policy(x_ids, x_len, img, msk, action.cuda())['loss']
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                if it >= 2:
                    times.append(time.time() - t)
            ms = 1000 * sum(times) / len(times)
            rec = {'env': env, 'micro': micro, 'checkpointing': ckpt, 'ms_per_micro': round(ms, 1),
                   'ms_per_sample': round(ms / micro, 2), 'peak_gb': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                   'ok': True}
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            rec = {'env': env, 'micro': micro, 'checkpointing': ckpt, 'ok': False, 'oom': True}
        results.append(rec)
        print('XVLA_BENCH ' + json.dumps(rec), flush=True)
        torch.cuda.empty_cache()

    for env in GEOMETRY:
        for micro in (16, 32, 64):
            run(env, micro, False)
    speed = xm.apply_speed_options(policy, {'activation_checkpointing': True})
    for env in GEOMETRY:
        for micro in (32, 64):
            run(env, micro, True)
    rec = {}
    for env in GEOMETRY:
        for gpus, per_gpu in ((8, 32), (4, 64)):
            best = None
            for r in results:
                if r['env'] != env or not r['ok'] or r['peak_gb'] > a.limit_gb or per_gpu % r['micro']:
                    continue
                if best is None or r['ms_per_sample'] < best['ms_per_sample']:
                    best = r
            rec['%s/%dgpu' % (env, gpus)] = None if best is None else {
                'per_device_batch_size': best['micro'], 'gradient_accumulation_steps': per_gpu // best['micro'],
                'activation_checkpointing': best['checkpointing'], 'ms_per_sample': best['ms_per_sample'],
                'peak_gb': best['peak_gb'], 'est_s_per_step': round(best['ms_per_sample'] * 256 / gpus / 1000, 3)}
    out = {'at_unix': time.time(), 'gpu': torch.cuda.get_device_name(0), 'limit_gb': a.limit_gb, 'speed_options': speed,
           'florence_attention': report.get('florence_encoder_attention'), 'results': results, 'recommended': rec}
    a.out.write_text(json.dumps(out, indent=1) + '\n')
    print('XVLA_BENCH_RECOMMENDED ' + json.dumps(rec), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
