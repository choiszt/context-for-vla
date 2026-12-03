#!/usr/bin/env python3
"""One-GPU X-VLA long-text memory/speed check for core wave 1 (Context-for-VLA, 2026-10-17).

scripts/xvla/bench_xvla_train.py with the text length as a parameter and every sample of the micro-batch at that length
(the worst case; the 10-06 bench made half the batch 40 tokens): real X-VLA-Pt weights, RoboMME geometry (2 views of 3,
8 action channels, H=30), the production model wrapper (xvla_model: text window + appended overflow, overflow padding
masked), AdamW over the upstream groups, bf16 autocast, grad clip 1.0 -- forward + backward + step as train_xvla_ctx.py.
Per (tokens, micro, activation checkpointing): ms per sample and the PyTorch peak (max_memory_allocated); OOM recorded.
The production recipe is micro 32 x accumulation 1 on 8 GPUs without checkpointing (scripts/xvla/prepare_xvla_runs.py
MICRO / ACTIVATION_CKPT); checkpointing leaves loss and gradients unchanged (test_xvla_ckpt.py).
Usage: bench_xvoft_xvla.py --out JSON --cases 114:32:0,182:32:0,182:32:1 [--cap 256]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path[:0] = [str(ROOT / 'scripts/xvla'), str(ROOT / 'scripts/hyvla')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--cases', default='114:32:0,182:32:0,182:32:1')
    ap.add_argument('--cap', type=int, default=256)
    ap.add_argument('--iters', type=int, default=5)
    a = ap.parse_args()
    import torch
    import xvla_model as xm
    torch.manual_seed(0)
    t = time.time()
    policy, report = xm.build_policy(ROOT / 'weights/X-VLA-Pt', 'robomme', 8, a.cap)
    policy = policy.cuda().train()
    groups = xm.lr_groups(policy)
    opt = torch.optim.AdamW([{'params': v, 'lr': 1e-6} for v in groups.values()], betas=(0.9, 0.95), weight_decay=0.01)
    out = {'at_unix': time.time(), 'gpu': torch.cuda.get_device_name(0), 'load_s': round(time.time() - t, 1),
           'cap': a.cap, 'max_positions': report.get('max_positions'), 'results': []}
    ckpt_on = False
    for case in a.cases.split(','):
        tokens, micro, ckpt = (int(x) for x in case.split(':'))
        if ckpt and not ckpt_on:
            out['speed_options'] = xm.apply_speed_options(policy, {'activation_checkpointing': True})
            ckpt_on = True
        if not ckpt and ckpt_on:
            raise SystemExit('list the cases without checkpointing first')
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        B = micro
        images = torch.randint(0, 255, (B, 3, 224, 224, 3), dtype=torch.uint8)
        mask = torch.zeros(B, 3, dtype=torch.bool)
        mask[:, :2] = True
        ids = torch.randint(3, 50000, (B, tokens))
        ids[:, 0], ids[:, -1] = 0, 2
        lengths = torch.full((B,), tokens)
        action = torch.randn(B, 30, 8)
        times, rec = [], {'tokens': tokens, 'micro': micro, 'checkpointing': bool(ckpt)}
        try:
            for it in range(2 + a.iters):
                torch.cuda.synchronize()
                t0 = time.time()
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
                    times.append(time.time() - t0)
            ms = 1000 * sum(times) / len(times)
            rec.update(ok=True, ms_per_micro=round(ms, 1), ms_per_sample=round(ms / micro, 2),
                       peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                       peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2),
                       est_s_per_step_8gpu=round(ms / micro * 256 / 8 / 1000, 3))
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            rec.update(ok=False, oom=True)
        out['results'].append(rec)
        print('XVOFT_XVLA_BENCH ' + json.dumps(rec), flush=True)
        a.out.write_text(json.dumps(out, indent=1) + '\n')
        torch.cuda.empty_cache()
    return 0


if __name__ == '__main__':
    sys.exit(main())
