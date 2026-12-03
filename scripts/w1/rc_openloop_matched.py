#!/usr/bin/env python3
"""Offline open-loop predictions of one pi0.5 W1 RoboCasa checkpoint on the matched demonstration frames
(2026-10-11, stage-1 closure P1-1b). Runs on a GPU worker (policy runtime, JAX GPU); every model gets the same frames
(rc_openloop_frames.py) and the same flow-matching noise per (frame, k), so predictions pair frame by frame.

Server path, as the evaluation server: w1_policy.W1Pipeline (training transforms; RoboCasa: no state input, z-score)
-> pi0.5 sample_actions with explicit noise robocasa_noise(seed) -> W1Outputs (z-score inverse) -> 10 x 12 actions in
policy order. The K noise draws of one frame run as one batch.

  python rc_openloop_matched.py --frames PREFIX --checkpoint CKPT_STEP_DIR --run-json RUN_JSON --condition I \
      --out OUT.npz [--require-gpu] [--max-frames N] [--stub-model noise]
Output: OUT.npz (pred F x K x 10 x 12 float32, frames sha, seeds) and OUT.json (identity: run, step, checkpoint
fingerprint, norm stats sha, code shas, timing).
"""
import argparse
import datetime
import hashlib
import json
import pathlib
import sys
import time

import numpy as np


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--frames', required=True, help='prefix of rc_openloop_frames.py outputs')
    ap.add_argument('--checkpoint', required=True, type=pathlib.Path)
    ap.add_argument('--run-json', required=True, type=pathlib.Path)
    ap.add_argument('--condition', default='I', choices=['I', 'I+PM'])
    ap.add_argument('--out', required=True, type=pathlib.Path)
    ap.add_argument('--require-gpu', action='store_true')
    ap.add_argument('--max-frames', type=int, default=0)
    ap.add_argument('--stub-model', choices=['noise'], default=None, help='CPU dry run without weights')
    a = ap.parse_args()
    t_start = time.time()
    import jax
    import jax.numpy as jnp
    import w1_data as wd
    import w1_policy as wp
    from openpi.models import model as _model
    if a.require_gpu and not any(d.platform == 'gpu' for d in jax.devices()):
        raise SystemExit('JAX did not find a GPU: %s' % jax.devices())
    run = json.loads(a.run_json.read_text())
    meta = json.loads(pathlib.Path(a.frames + '.json').read_text())
    arrays = np.load(a.frames + '.npz')
    images = np.load(a.frames + '.images.npy', mmap_mode='r')
    n = len(meta['frames']) if not a.max_frames else min(a.max_frames, len(meta['frames']))
    seeds = arrays['noise_seeds'][:n]
    K = seeds.shape[1]
    cfg = wp.model_config(run.get('max_token_len'))
    norm, norm_info = wp.load_checkpoint_norm(a.checkpoint, run, 'robocasa')
    pipeline = wp.W1Pipeline('robocasa', norm, cfg)
    t0 = time.time()
    if a.stub_model:
        sample = None
    else:
        from openpi.shared import nnx_utils
        model = cfg.load(_model.restore_params(a.checkpoint / 'params', dtype=jnp.bfloat16))
        sample = nnx_utils.module_jit(model.sample_actions)
    load_s = time.time() - t0
    print('model loaded in %.1f s; %d frames x %d noise draws' % (load_s, n, K), flush=True)
    rng = jax.random.key(0)
    fields = ('observation/image', 'observation/wrist_image', 'observation/right_image')
    pred = np.zeros((n, K, wd.HORIZON, 12), np.float32)
    tokens = np.zeros(n, np.int32)
    t1 = time.time()
    for f in range(n):
        m = meta['frames'][f]
        obs = {k: np.ascontiguousarray(images[f, i]) for i, k in enumerate(fields)}
        state = np.asarray(arrays['state'][f], np.float32)
        prompt = m['prompt_' + a.condition]
        raw = pipeline.raw_sample(obs, prompt, state)
        inputs = pipeline.inputs(raw)
        tokens[f] = int(np.asarray(inputs['tokenized_prompt_mask']).sum())
        noise = np.stack([wp.robocasa_noise(int(s)) for s in seeds[f]])            # K x 10 x 32
        if sample is None:
            normalized = noise
        else:
            batch = jax.tree.map(lambda x: jnp.broadcast_to(jnp.asarray(x)[None], (K,) + np.shape(x)), inputs)
            rng, key = jax.random.split(rng)
            normalized = np.asarray(sample(key, _model.Observation.from_dict(batch), noise=jnp.asarray(noise)))
        for k in range(K):
            pred[f, k] = np.asarray(pipeline.outputs(normalized[k], state), np.float32)[:, :12]
        if f % 100 == 0:
            print('frame %d/%d  %.2f s/frame' % (f, n, (time.time() - t1) / (f + 1)), flush=True)
    infer_s = time.time() - t1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.stem + '.partial.npz')
    np.savez_compressed(tmp, pred=pred, noise_seeds=seeds, tokens=tokens, row=arrays['row'][:n])
    tmp.replace(a.out)
    here = pathlib.Path(__file__).resolve().parent
    rec = {'version': 'rc-openloop-matched-v1', 'at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'run_id': run.get('run_id'), 'subset': run.get('subset'), 'mode': run.get('mode'),
           'train_condition': run.get('condition'), 'seed': run.get('seed'), 'condition': a.condition,
           'step': int(a.checkpoint.name) if a.checkpoint.name.isdigit() else a.checkpoint.name,
           'checkpoint': wp.checkpoint_fingerprint(a.checkpoint), 'norm_stats_sha256': norm_info.get('sha256'),
           'frames': {'prefix': a.frames, 'n_frames': n, 'noise_per_frame': K, 'images_sha256': meta.get('images_sha256'),
                      'arrays_sha256': meta.get('arrays_sha256')},
           'code_sha256': {p.name: sha_file(p) for p in (here / 'w1_policy.py', here / 'w1_data.py', pathlib.Path(__file__))
                           if p.is_file()},
           'stub_model': a.stub_model, 'jax_devices': [str(d) for d in jax.devices()],
           'timing_s': {'load': round(load_s, 1), 'infer': round(infer_s, 1), 'per_frame': round(infer_s / max(1, n), 3),
                        'total': round(time.time() - t_start, 1)},
           'pred_sha256': sha_file(a.out)}
    a.out.with_suffix('.json').write_text(json.dumps(rec, indent=1, default=str) + '\n')
    print(json.dumps({k: rec[k] for k in ('run_id', 'step', 'condition', 'timing_s', 'pred_sha256')}), flush=True)


if __name__ == '__main__':
    main()
