#!/usr/bin/env python3
"""CPU check that activation checkpointing (xvla_model.apply_speed_options) leaves training numerics unchanged
(Context-for-VLA 2026-10-06): a tiny random X-VLA in train mode (dropout and drop-path active), the same batch and RNG
seed with and without checkpointing -> identical loss, gradients and the RNG state afterwards (bit for bit).
Usage: XVLA_REPO=... python test_xvla_ckpt.py"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'hyvla')]
ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))


def run(ckpt):
    import torch
    import xvla_model as xm
    torch.manual_seed(0)
    policy, _ = xm.build_policy(ROOT / 'weights/X-VLA-Pt', 'robocasa', 12, tiny=True)
    if ckpt:
        xm.apply_speed_options(policy, {'activation_checkpointing': True})
    policy.train()
    g = torch.Generator().manual_seed(1)
    B = 3
    images = torch.randint(0, 255, (B, 3, 224, 224, 3), dtype=torch.uint8, generator=g)
    mask = torch.ones(B, 3, dtype=torch.bool)
    ids = torch.randint(3, 50000, (B, 90), generator=g)
    ids[:, 0] = 0
    lengths = torch.tensor([90, 60, 30])
    for i, n in enumerate(lengths.tolist()):
        ids[i, n - 1], ids[i, n:] = 2, 1
    ids, lengths = xm.batch_text(ids, lengths)
    img, msk = xm.normalize_images(images, mask)
    action = torch.randn(B, 30, 12, generator=g)
    torch.manual_seed(123)
    loss = policy(ids, lengths, img, msk, action)['loss']
    loss.backward()
    grads = {n: p.grad.clone() for n, p in policy.named_parameters() if p.grad is not None}
    after = torch.rand(4)
    return float(loss), grads, after


def main():
    import torch
    l0, g0, r0 = run(False)
    l1, g1, r1 = run(True)
    same_grads = g0.keys() == g1.keys() and all(torch.equal(g0[k], g1[k]) for k in g0)
    worst = max(float((g0[k] - g1[k]).abs().max()) for k in g0)
    ok = l0 == l1 and same_grads and torch.equal(r0, r1)
    print('%s activation checkpointing: loss %r vs %r, %d grads identical=%s (max diff %g), RNG after identical=%s'
          % ('PASS' if ok else 'FAIL', l0, l1, len(g0), same_grads, worst, torch.equal(r0, r1)))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
