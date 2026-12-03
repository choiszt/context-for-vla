#!/usr/bin/env python3
"""One-GPU OpenVLA-OFT long-text memory/speed check for core wave 1 (Context-for-VLA, 2026-10-17).

scripts/oft/bench_oft_train.py's loop (real openvla-7b weights, the production LoRA r32 + L1 action head, RoboMME
geometry: 2 images = 512 patches, H x D = 80 action tokens, every sample at the given prompt length; bf16 autocast
forward + backward + AdamW step through oft_model.l1_forward exactly as train_oft_ctx.py) with the model loaded ONCE for
every case: cases 'prompt:micro:ckpt', those without activation checkpointing first (oft_model.enable_grad_checkpointing
then switches the Llama layers to recomputation in place: same gradients). Reports ms per sample, the PyTorch peak
(max_memory_allocated / reserved) and the 8-GPU s/step (micro x accumulation = 32 samples per GPU per step); OOM is
recorded, not fatal. Production RoboMME recipe: micro 8 x accumulation 4 on 8 GPUs, no checkpointing.
Usage: bench_xvoft_oft.py --base WEIGHTS --out JSON --cases 127:8:0,215:8:0,387:8:0,1127:8:0,387:8:1,1127:8:1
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
sys.path.insert(0, str(ROOT / 'scripts/oft'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--cases', default='127:8:0,215:8:0,387:8:0,1127:8:0,387:8:1,1127:8:1')
    ap.add_argument('--iters', type=int, default=5)
    a = ap.parse_args()
    import oft_model as om
    os.environ['CVLA_OFT_PLATFORM'] = om.PLATFORMS['robomme']
    import torch
    U = om.import_oft('robomme')
    torch.cuda.set_device(0)
    dev = torch.device('cuda', 0)
    t = time.time()
    vla = om.load_base(U, a.base, device=dev)
    vla = om.add_lora(vla, 0)
    head = om.make_action_head(U, vla.llm_dim, 0).to(dev)
    report = {'load_s': round(time.time() - t, 1), 'gpu': torch.cuda.get_device_name(0),
              'static_gib': round(torch.cuda.memory_allocated() / 2 ** 30, 2), 'runs': []}
    params = [p for p in vla.parameters() if p.requires_grad] + [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=5e-4)
    n_p = om.num_patches(vla)
    vla.train()
    ckpt_on = False
    for case in a.cases.split(','):
        prompt, m, ckpt = (int(x) for x in case.split(':'))
        if ckpt and not ckpt_on:
            om.enable_grad_checkpointing(vla)
            ckpt_on = True
        if not ckpt and ckpt_on:
            raise SystemExit('list the cases without checkpointing first')
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        g = torch.Generator().manual_seed(m + prompt)
        L = prompt + U.H * U.D + 1
        ids = torch.randint(100, 30000, (m, L), generator=g)
        ids[:, 0] = 1
        ids[:, prompt - 1] = om.EMPTY_TOKEN
        ids[:, prompt:prompt + U.H * U.D] = torch.randint(31744, 32000, (m, U.H * U.D), generator=g)
        ids[:, -1] = U.STOP_INDEX
        labels = ids.clone()
        labels[:, :prompt] = U.IGNORE_INDEX
        batch = {'input_ids': ids, 'attention_mask': torch.ones_like(ids, dtype=torch.bool), 'labels': labels,
                 'pixel_values': torch.randn(m, 6 * 2, 224, 224, generator=g),
                 'actions': torch.rand(m, U.H, U.D, generator=g) * 2 - 1}
        rec = {'prompt_tokens': prompt, 'micro': m, 'checkpointing': bool(ckpt), 'seq_tokens': 1 + n_p + L - 1}
        try:
            times = []
            for i in range(a.iters + 2):
                torch.cuda.synchronize()
                t0 = time.time()
                loss, _, _ = om.l1_forward(U, vla, head, batch, dev, n_p)
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                if i >= 2:
                    times.append(time.time() - t0)
            ms = 1000 * sorted(times)[len(times) // 2]
            rec.update(ok=True, ms_per_micro=round(ms, 1), ms_per_sample=round(ms / m, 1),
                       peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                       peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2),
                       est_s_per_step_8gpu=round(ms / m * 32 / 1000, 3))
        except torch.cuda.OutOfMemoryError as error:
            rec.update(ok=False, oom=True, error=str(error)[:160])
            opt.zero_grad(set_to_none=True)
            del error
        report['runs'].append(rec)
        print('XVOFT_OFT_BENCH ' + json.dumps(rec), flush=True)
        a.out.write_text(json.dumps(report, indent=1) + '\n')
    print('XVOFT_OFT_BENCH_DONE', flush=True)


if __name__ == '__main__':
    main()
