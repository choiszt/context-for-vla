#!/usr/bin/env python3
"""One-GPU OpenVLA-OFT training micro-benchmark (Context-for-VLA 2026-10-06; after scripts/hyvla/bench_hyvla_train.py):
real openvla-7b weights + the production LoRA/action head, synthetic batches with each environment's geometry
(cameras, prompt length, H*D action tokens), forward + backward + AdamW step exactly as train_oft_ctx.py (bf16 autocast,
L1 loss). Reports ms per micro-batch, ms per sample and peak memory for each --micro (OOM recorded, not fatal).
  bench_oft_train.py --env robomme --micro 4,8,12,16 --base <weights dir> --out bench-robomme.json [--prompt-tokens 120]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PROMPT = {'libero': 110, 'robomme': 125, 'robocasa': 190}  # ~ the longest training prompts (text-audit.json) + margin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env', required=True)
    ap.add_argument('--micro', default='4,8,12,16')
    ap.add_argument('--base', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--iters', type=int, default=8)
    ap.add_argument('--prompt-tokens', type=int, default=0)
    ap.add_argument('--grad-checkpointing', action='store_true')
    a = ap.parse_args()
    import oft_model as om
    os.environ['CVLA_OFT_PLATFORM'] = om.PLATFORMS[a.env]
    import torch
    U = om.import_oft(a.env)
    torch.cuda.set_device(0)
    dev = torch.device('cuda', 0)
    t = time.time()
    vla = om.load_base(U, a.base, device=dev)
    vla = om.add_lora(vla, 0)
    head = om.make_action_head(U, vla.llm_dim, 0).to(dev)
    if a.grad_checkpointing:
        om.enable_grad_checkpointing(vla)
    report = {'env': a.env, 'load_s': round(time.time() - t, 1), 'trainable': om.trainable_report(vla, head),
              'attention': om.attention_classes(vla), 'grad_checkpointing': a.grad_checkpointing, 'runs': [],
              'static_gb': round(torch.cuda.memory_allocated() / 2 ** 30, 2), 'gpu': torch.cuda.get_device_name(0)}
    params = [p for p in vla.parameters() if p.requires_grad] + [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=5e-4)
    n_img, n_p = om.NUM_IMAGES[a.env], om.num_patches(vla)
    prompt = a.prompt_tokens or PROMPT[a.env]
    vla.train()
    for m in [int(x) for x in a.micro.split(',')]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        g = torch.Generator().manual_seed(m)
        L = prompt + U.H * U.D + 1
        ids = torch.randint(100, 30000, (m, L), generator=g)
        ids[:, 0] = 1
        ids[:, prompt - 1] = om.EMPTY_TOKEN
        ids[:, prompt:prompt + U.H * U.D] = torch.randint(31744, 32000, (m, U.H * U.D), generator=g)
        ids[:, -1] = U.STOP_INDEX
        labels = ids.clone()
        labels[:, :prompt] = U.IGNORE_INDEX
        batch = {'input_ids': ids, 'attention_mask': torch.ones_like(ids, dtype=torch.bool), 'labels': labels,
                 'pixel_values': torch.randn(m, 6 * n_img, 224, 224, generator=g),
                 'actions': torch.rand(m, U.H, U.D, generator=g) * 2 - 1}
        rec = {'micro': m, 'seq_tokens': 1 + n_p + L - 1}
        try:
            times = []
            for i in range(a.iters + 3):
                torch.cuda.synchronize()
                t0 = time.time()
                loss, _, _ = om.l1_forward(U, vla, head, batch, dev, n_p)
                loss.backward()
                opt.step()
                opt.zero_grad()
                torch.cuda.synchronize()
                if i >= 3:
                    times.append(time.time() - t0)
            ms = 1000 * sorted(times)[len(times) // 2]
            rec.update(ms_per_micro=round(ms, 1), ms_per_sample=round(ms / m, 1),
                       peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                       reserved_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2), loss=float(loss))
        except torch.cuda.OutOfMemoryError as error:
            rec.update(oom=True, error=str(error)[:200])
            opt.zero_grad(set_to_none=True)
            del error
        report['runs'].append(rec)
        print('OFT_BENCH ' + json.dumps(rec), flush=True)
        a.out.write_text(json.dumps(report, indent=1) + '\n')
    print('OFT_BENCH_DONE', flush=True)


if __name__ == '__main__':
    main()
