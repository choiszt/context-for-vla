#!/usr/bin/env python3
"""Held-out flow-matching loss of one published ladder checkpoint (1 GPU).

All 200 validation episodes of the release, in fixed frame order, with the
run's own text level and the checkpoint's own normalization. Batch b always
uses rng key (seed, b), so every checkpoint and level sees identical noise and
flow times on identical frames (common random numbers). The final partial batch
is dropped identically for all runs.
"""
import argparse
import dataclasses
import json
from pathlib import Path
import sys
import time

from ladder_dataset import LadderDataset


class OrderedValidation(LadderDataset):
    """Validation frames in release order; module level so spawn workers can unpickle it."""

    def identity(self, index):
        return int(self.rows[int(index)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path, required=True)
    p.add_argument('--release', type=Path, required=True)
    p.add_argument('--episodes-root', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--level', required=True)
    p.add_argument('--subset', choices=['d100', 'd050', 'd025', 'd010'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=20260926)
    p.add_argument('--max-batches', type=int, default=0, help='Plumbing tests only; 0 evaluates every full batch')
    a = p.parse_args()
    sys.path.insert(0, str(a.project_root / 'third_party/openpi/src'))
    import jax
    import jax.numpy as jnp
    import numpy as np
    import openpi.models.model as _model
    import openpi.training.config as config
    import openpi.training.data_loader as loader
    started = time.monotonic()
    base = config.get_config('pi05_libero')
    data = dataclasses.replace(base.data, repo_id='context-vla/ladder',
                               assets=config.AssetsConfig(assets_dir=str(a.checkpoint / 'assets'), asset_id='norm-' + a.subset))
    cfg = dataclasses.replace(base, name='pi05_ladder', data=data, model=dataclasses.replace(base.model, max_token_len=200),
                              batch_size=a.batch_size, num_workers=a.workers)
    probe = LadderDataset(a.release, a.episodes_root, a.level, a.subset, 0, 1, role='validation')
    frames = len(probe.rows)
    batches = frames // a.batch_size
    if a.max_batches:
        batches = min(batches, a.max_batches)

    dataset = OrderedValidation(a.release, a.episodes_root, a.level, a.subset, 0, batches * a.batch_size, role='validation')
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    stream = loader.TorchDataLoader(loader.transform_dataset(dataset, dc), local_batch_size=a.batch_size, shuffle=False,
                                    num_workers=a.workers, seed=0, num_batches=batches)
    from openpi.shared import nnx_utils
    model = cfg.model.load(_model.restore_params(a.checkpoint / 'params', dtype=jnp.bfloat16))
    # module_jit passes the frozen parameters as arguments instead of baking them into the trace.
    # compute_loss defaults to train=False: no image augmentation, as at inference.
    compute_loss = nnx_utils.module_jit(model.compute_loss)
    losses = []
    for index, batch in enumerate(stream):
        if index >= batches:
            break
        observation, actions = _model.Observation.from_dict(batch), batch['actions']
        rng = jax.random.fold_in(jax.random.key(a.seed), index)
        losses.append(np.asarray(jnp.mean(compute_loss(rng, observation, actions), axis=-1)))
    values = np.concatenate(losses)
    rows = dataset.rows[:len(values)]
    per_task = {}
    for episode in dataset.episodes:
        mask = (rows >= episode['start']) & (rows < episode['end'])
        if mask.any():
            per_task.setdefault(episode['instruction'], []).append(values[mask])
    result = {'checkpoint': str(a.checkpoint), 'level': a.level, 'subset': a.subset, 'frames_evaluated': int(len(values)),
              'validation_frames': frames, 'batch_size': a.batch_size, 'rng_seed': a.seed,
              'mean_loss': float(values.mean()), 'sem': float(values.std(ddof=1) / np.sqrt(len(values))),
              'per_task_mean': {k: float(np.concatenate(v).mean()) for k, v in sorted(per_task.items())},
              'elapsed_s': time.monotonic() - started}
    a.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('level', 'subset', 'frames_evaluated', 'mean_loss', 'sem', 'elapsed_s')}), flush=True)


if __name__ == '__main__':
    main()
