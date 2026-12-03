#!/usr/bin/env python3
"""Text-ladder post-training: project data adapter into unmodified OpenPI train.main.

Optimizer, loss, FSDP, EMA and Orbax checkpointing are native OpenPI (pi05_libero
recipe from pi05_base). The adapter supplies the staged ladder release, the
level-specific prompt, training-only normalization and a local metrics mirror.
Fail-fast checks run before any model initialization.
"""
import argparse
import dataclasses
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_posttrain import wrap_metrics_initializer  # noqa: E402


def precheck(release, level, subset, episodes_root, check_files):
    """Refuse to start on a release/level/subset that is not internally consistent."""
    import numpy as np
    import ladder_text
    manifest = json.loads((release / 'manifest.json').read_text())
    if level not in manifest['levels'] or subset not in manifest['subset_counts']:
        raise ValueError('Level or subset not in release: %s %s' % (level, subset))
    audit = manifest['token_audit'][level]
    if audit['max_tokens'] > manifest['max_token_len'] or manifest['max_token_len'] != 200:
        raise ValueError('Token audit exceeds the common 200-token cap: ' + str(audit))
    if manifest['text_version'] != ladder_text.VERSION:
        raise ValueError('Ladder text version differs from the packed release')
    episodes = json.loads((release / 'episodes.json').read_text())
    train = [e for e in episodes if e['role'] == 'train' and subset in e['subsets']]
    if len(train) != manifest['subset_counts'][subset]['episodes']:
        raise ValueError('Subset episode count differs from manifest')
    if any(e['role'] == 'validation' and subset in e['subsets'] for e in episodes):
        raise ValueError('Validation episode assigned to a training subset')
    strings = json.loads((release / ('prompts-%s.json' % level)).read_text())
    index = np.load(release / ('prompts-%s.npy' % level), mmap_mode='r')
    for e in train[::max(1, len(train) // 50)]:
        text = strings[int(index[e['start']])]
        if level == 'L0' and text != '':
            raise ValueError('L0 must be empty text')
        if level == 'L3' and text != e['instruction']:
            raise ValueError('L3 must equal the native instruction')
        if level in ('L4', 'L5', 'L5N', 'PS', 'PL', 'PR') and not text.startswith(e['instruction'] + '. Scene: '):
            raise ValueError('L4/L5/L5N and the Scene fillers must extend the native instruction')
        if level == 'PI' and not text.startswith(e['instruction'] + '. ' + e['instruction'].split()[0]):
            raise ValueError('PI must repeat the native instruction after itself')
        if level in ('UPM', 'UN') and not (text.startswith(e['instruction'] + '\nprogress: ') and text.endswith('\nmemory: none')):
            raise ValueError('UPM/UN must be the unified progress/memory template after the native instruction')
        if level in ('A1', 'A2', 'A3', 'AN') and not text.startswith(e['instruction'] + '\naction: '):
            raise ValueError('A1-A3/AN must be the unified action template after the native instruction')
        if level in ('K1', 'K2', 'K5', 'K10') and not (text.startswith('the task is one of: ') and e['instruction'] in text):
            raise ValueError('K levels must list candidate instructions including the native one')
    stats = json.loads((release / ('norm-' + subset) / 'norm_stats.json').read_text())['norm_stats']
    for key in ('state', 'actions'):
        for field in ('mean', 'std', 'q01', 'q99'):
            if not all(math.isfinite(v) for v in stats[key][field]):
                raise ValueError('Non-finite normalization: %s.%s' % (key, field))
    if check_files:
        missing = [e['h5'] for e in train if not (episodes_root / e['h5']).is_file()]
        if missing:
            raise ValueError('Staged episode files missing: %d, e.g. %s' % (len(missing), missing[0]))
    return {'level': level, 'subset': subset, 'train_episodes': len(train),
            'train_frames': sum(e['frames'] for e in train), 'token_audit': audit,
            'release': manifest['release'], 'text_version': manifest['text_version']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path, required=True)
    p.add_argument('--release', type=Path, required=True)
    p.add_argument('--episodes-root', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--checkpoint-root', type=Path, required=True)
    p.add_argument('--level', choices=['L0', 'L1', 'L2', 'L3', 'L4', 'L5', 'L5N', 'PS', 'PL', 'PR', 'PI',
                                     'UPM', 'UN', 'K1', 'K2', 'K5', 'K10', 'A1', 'A2', 'A3', 'AN'], required=True)
    p.add_argument('--subset', choices=['d100', 'd050', 'd025', 'd010'], required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--steps', type=int, default=30000)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--fsdp-devices', type=int, default=4)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--save-interval', type=int, default=5000)
    p.add_argument('--log-interval', type=int, default=20)
    p.add_argument('--cpu-audit', action='store_true')
    a = p.parse_args()
    sys.path.insert(0, str(a.project_root / 'third_party/openpi/src'))
    sys.path.insert(0, str(a.project_root / 'third_party/openpi/packages/openpi-client/src'))
    checked = precheck(a.release, a.level, a.subset, a.episodes_root, check_files=True)
    print('LADDER_PRECHECK_PASS ' + json.dumps(checked), flush=True)
    import numpy as np
    import jax
    import wandb
    import openpi.training.config as config
    import openpi.training.data_loader as loader
    import openpi.training.weight_loaders as weights
    from openpi.shared import normalize
    from ladder_dataset import LadderDataset
    base = config.get_config('pi05_libero')
    data = dataclasses.replace(base.data, repo_id='context-vla/ladder',
                               assets=config.AssetsConfig(assets_dir=str(a.release), asset_id='norm-' + a.subset))
    cfg = dataclasses.replace(base, name='pi05_ladder', exp_name=a.run_dir.name, project_name='vla', data=data,
                              model=dataclasses.replace(base.model, max_token_len=200),
                              weight_loader=weights.CheckpointWeightLoader(str(a.weights / 'params')),
                              checkpoint_base_dir=str(a.checkpoint_root), batch_size=a.batch_size,
                              fsdp_devices=a.fsdp_devices, num_workers=a.workers, num_train_steps=a.steps,
                              seed=a.seed, save_interval=a.save_interval, keep_period=None,
                              log_interval=a.log_interval, resume=False)

    def dataset():
        return LadderDataset(a.release, a.episodes_root, a.level, a.subset, a.seed, (a.steps + 1) * a.batch_size)

    def create_data_loader(native_config, *, sharding=None, shuffle=False, **kwargs):
        dc = native_config.data.create(native_config.assets_dirs, native_config.model)
        stream = loader.TorchDataLoader(loader.transform_dataset(dataset(), dc), local_batch_size=native_config.batch_size,
                                        sharding=sharding, shuffle=False, num_workers=native_config.num_workers,
                                        seed=native_config.seed)
        return loader.DataLoaderImpl(dc, stream)

    a.run_dir.mkdir(parents=True, exist_ok=True)
    if a.cpu_audit:
        dc = data.create(cfg.assets_dirs, cfg.model)
        ds = dataset()
        transformed = loader.transform_dataset(ds, dc)
        for i in [0, 1, 255, 4096]:
            ex = transformed[i]
            assert ex['actions'].shape == (10, 32)
            assert ex['tokenized_prompt'].shape == (200,)
            assert all(np.isfinite(ex[k]).all() for k in ('state', 'actions'))
        stream = create_data_loader(dataclasses.replace(cfg, batch_size=32, num_workers=2))
        observation, targets = next(iter(stream))
        assert targets.shape == (32, 10, 32) and observation.tokenized_prompt.shape == (32, 200)
        assert np.isfinite(np.asarray(targets)).all()
        record = {'status': 'passed', **checked, 'spawn_workers_tested': 2, 'collated_batch_tested': 32,
                  'normalization_dimensions': {k: len(v.mean) for k, v in normalize.load(a.release / ('norm-' + a.subset)).items()},
                  'first_rows': [ds.identity(i) for i in range(8)],
                  'first_prompts': [ds[i]['prompt'] for i in range(3)]}
        (a.run_dir / 'cpu-loader-audit.json').write_text(json.dumps(record, indent=2) + '\n')
        print(json.dumps(record), flush=True)
        return
    if len(jax.devices()) != a.fsdp_devices or any(d.platform != 'gpu' for d in jax.devices()):
        raise RuntimeError('Requested GPU mesh is not present')
    loader.create_data_loader = create_data_loader
    spec = importlib.util.spec_from_file_location('openpi_native_train', a.project_root / 'third_party/openpi/scripts/train.py')
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    started = time.monotonic()
    first_loss = {}

    def record_metrics(values, *args, **kwargs):
        record = {k: float(v) for k, v in values.items() if k in ('loss', 'grad_norm', 'param_norm')}
        if record:
            if not all(math.isfinite(v) for v in record.values()):
                raise FloatingPointError('Non-finite training metric')
            step = kwargs.get('step')
            if 'loss' in record:
                first_loss.setdefault('value', record['loss'])
                # A broken prompt/data path shows up as a flat loss long before the run ends.
                if step is not None and step >= 2000 and record['loss'] > 0.9 * first_loss['value']:
                    raise RuntimeError('Loss has not decreased by step %s: %.5f vs %.5f' % (step, record['loss'], first_loss['value']))
            record.update(step=step, elapsed_s=time.monotonic() - started, at_unix=time.time())
            with (a.run_dir / 'metrics.jsonl').open('a') as f:
                f.write(json.dumps(record) + '\n')
                f.flush()

    wrap_metrics_initializer(native, wandb, record_metrics)
    (a.run_dir / 'training-config.json').write_text(json.dumps({
        **checked, 'seed': a.seed, 'steps': a.steps, 'batch_size': a.batch_size, 'fsdp_devices': a.fsdp_devices,
        'save_interval': a.save_interval, 'keep_period': None, 'log_interval': a.log_interval, 'max_token_len': 200,
        'checkpoint_initialization': str(a.weights), 'recipe': 'pi05_libero (full fine-tuning, bs256, cosine lr 5e-5, EMA 0.999)',
        'purpose': 'ladder_wave1', 'native_entrypoint': 'openpi/scripts/train.py:main',
        'checkpoint_dir': str(cfg.checkpoint_dir)}, indent=2) + '\n')
    try:
        native.main(cfg)
        (a.run_dir / 'train-complete.json').write_text(json.dumps({
            'status': 'complete', 'steps': a.steps, 'elapsed_s': time.monotonic() - started}) + '\n')
    finally:
        wandb.finish()


if __name__ == '__main__':
    main()
