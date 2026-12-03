#!/usr/bin/env python3
"""GPU check of the sync-free MoT routing at inference (Context-for-VLA 2026-10-04): for each published checkpoint, the
same synthetic request sequence (K-frame stacks per camera, a fixed prompt, paired noise from default_rng) goes through
hyvla_model.sample_chunk with the upstream routing, again with the upstream routing (determinism), and with
mask_apply_sync_free. Reports bitwise equality and per-call latency (CUDA-synchronised) of both paths.
  python3 compare_hyvla_routing.py --out X.json CKPT_DIR [CKPT_DIR ...]
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PROMPTS = {'robomme': 'put one red cube into the bin, then press the button to stop\nprogress: step 1 of 2\nmemory: none',
           'libero': 'put the bowl on the plate',
           'robocasa': 'pick the pan from the counter and place it on the stove\nsubtask: pick up the pan'}


def run_sequence(hm, policy, keys, K, prompt, n, seed):
    import numpy as np
    import torch
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    rng = np.random.default_rng(seed)
    acts, lat = [], []
    for i in range(n):
        images = {k: torch.from_numpy(rng.integers(0, 256, (1, K, 224, 224, 3), dtype=np.uint8)).permute(0, 1, 4, 2, 3)
                  .float().div(255.0) for k in keys}
        noise = rng.standard_normal((20, 32)).astype(np.float32)
        sync()
        t = time.perf_counter()
        a = hm.sample_chunk(policy, images, prompt, noise)
        sync()
        lat.append(time.perf_counter() - t)
        acts.append(a)
    return np.stack(acts), lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('checkpoints', nargs='+', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--requests', type=int, default=16)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--cpu-shim', action='store_true', help='CPU tests only')
    a = ap.parse_args()
    import numpy as np
    import hyvla_model as hm
    import cvla_hyvla_data as cd
    report = []
    for ck in a.checkpoints:
        t0 = time.time()
        policy, side, _ = hm.load_published(ck, device=a.device, cpu_shim=a.cpu_shim)
        env, K = side['env'], int(side['history'])
        keys = cd.hy_keys(env)
        rec = {'checkpoint': str(ck), 'env': env, 'history': K, 'load_s': round(time.time() - t0, 1)}
        hm.disable_sync_free_routing()
        run_sequence(hm, policy, keys, K, PROMPTS[env], 2, 99)  # warm-up
        up1, lat_up = run_sequence(hm, policy, keys, K, PROMPTS[env], a.requests, 7)
        up2, _ = run_sequence(hm, policy, keys, K, PROMPTS[env], a.requests, 7)
        hm.enable_sync_free_routing()
        run_sequence(hm, policy, keys, K, PROMPTS[env], 2, 99)
        sf, lat_sf = run_sequence(hm, policy, keys, K, PROMPTS[env], a.requests, 7)
        hm.disable_sync_free_routing()
        rec.update(upstream_deterministic=bool(np.array_equal(up1, up2)),
                   sync_free_identical=bool(np.array_equal(up1, sf)),
                   max_abs_diff=float(np.abs(up1 - sf).max()),
                   latency_ms_upstream={'median': round(1000 * float(np.median(lat_up)), 1), 'min': round(1000 * min(lat_up), 1)},
                   latency_ms_sync_free={'median': round(1000 * float(np.median(lat_sf)), 1), 'min': round(1000 * min(lat_sf), 1)},
                   requests=a.requests)
        print('HYVLA_ROUTING_CHECK ' + json.dumps(rec), flush=True)
        report.append(rec)
        a.out.write_text(json.dumps(report, indent=1) + '\n')
        del policy
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print('HYVLA_ROUTING_CHECK_DONE %s' % all(r['sync_free_identical'] and r['upstream_deterministic'] for r in report),
          flush=True)


if __name__ == '__main__':
    main()
