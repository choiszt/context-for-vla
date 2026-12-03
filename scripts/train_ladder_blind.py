#!/usr/bin/env python3
"""Text-ladder post-training, +blind (text-only VLA, a project note, 2026-11-05):
train_ladder_dyn.py (frozen member of runs/lad1026-dyn-bundle, sha256 8f8300a7...) with exactly these changes, used only
by the lad1105-blind runs (runs/lad1105-blind-bundle); train_ladder_dyn.py and every run trained with it are unchanged:
  --blind-images     (the worker passes it when run.json "blind" is true) the run's openpi data config factory is
                     ladder_blind.BlindDataConfigFactory: BlindImages is the first data transform, so every camera image
                     of every sample is zeros of the same shape and dtype before any other image processing; state,
                     prompt, actions, normalization, image masks unchanged. Checked on real samples before training
                     (ladder_blind.audit_transformed, LADDER_BLIND_CHECK_PASS).
  image_input        written into every checkpoint record (stream/<label>.json -> published progress.json): MARKER for
                     --blind-images, 'cameras' otherwise; a resume must find the same value in the saved record.
  training-config    recipe / purpose strings describe the run (the warmup comes from run.json; the +blind runs keep the
                     reference schedule, warmup 10000 = OpenPI pi05_libero), plus image_input and the blind module.
Everything else -- recipe, label plan, publication gate, stream records, resume -- is train_ladder_dyn.py's, described
below.

train_ladder_dyn.py's description (libero-long-training, 2026-10-26): train_ladder.py with a run.json
warmup, a fixed list of checkpoint labels and a resumable train state. Used only by the +dyn runs (frozen in
runs/lad1026-dyn-bundle); train_ladder.py and every run trained with it are unchanged.

Recipe: train_ladder.py's pi05_libero from pi05_base (AdamW clip 1.0, EMA 0.999, batch 256 on 4 H100, peak 5e-5,
cosine to decay_lr = 5e-5 over 1M steps, i.e. constant after the warmup), the staged ladder release, the level prompt,
norm-<subset>, max_token_len 200, the same precheck (train_ladder.precheck) and metrics mirror. Changes:
  --warmup-steps W   length of the linear warmup (OpenPI default 10000; +dyn run.json sets it). The update with
                     optimizer count c uses lr(c) = peak / (W + 1) + (peak - peak / (W + 1)) * c / W for c < W, then peak.
  --save-steps L..   checkpoint labels. OpenPI convention, kept everywhere: the checkpoint labelled N is saved after
                     loop step N and holds N + 1 updates (TrainState.step = optimizer count = N + 1; the default final
                     29999 = 30000 updates), so the update counts 500, 1000, 2000, ... are the labels 499, 999, 1999, ...
                     The native loop runs with save_interval 1 and the wrapped checkpoints.save_state saves only the
                     listed labels and the final step (steps - 1). The worker lists every label of
                     ladder_resume_dyn.label_sets(): params labels, kept train-state labels and rolling train-state
                     labels. A save keeps the full native items locally (EMA params, train_state, assets; Orbax
                     max_to_keep=1); ladder_publisher_dyn.py decides what is published. Before each save the label saved
                     before it must be handled by the publisher (local marker, --publish-gate-dir): the new save makes
                     Orbax delete the older local step.
  --resume-step S    continue from the published train state of label S that ladder_resume_dyn.py restored into the
                     local checkpoint directory: native resume=True; Orbax's latest step must be S and the restored
                     TrainState.step S + 1; the loader starts at sample (S + 1) x batch (LadderDataset start_sample) and
                     the record written when S was saved must match the resumed stream (level, subset, seed, batch,
                     warmup, release, rows, sha256 of the first resumed batch's row identities). The optimizer state,
                     its count (hence the learning rate), the EMA and the per-step keys (fold_in(seed key, step)) come
                     back with the train state.
Every save writes <checkpoint dir>/stream/<label>.json, read from the saved TrainState: the stream position plus the
progress fields optimizer_updates, optimizer_count, samples_seen, passes, subset_frames, lr_last_update, lr_next_update
(published as progress.json beside the params and as stream.json beside the train state).
"""
import argparse
import dataclasses
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_posttrain import wrap_metrics_initializer  # noqa: E402
from train_ladder import precheck  # noqa: E402
import ladder_blind  # noqa: E402

CONFIG_NAME = 'pi05_ladder'
STREAM_VERSION = 'ladder-dyn-stream-v1'
LEVELS = ['L0', 'L1', 'L2', 'L3', 'L4', 'L5', 'L5N', 'PS', 'PL', 'PR', 'PI', 'UPM', 'UN', 'K1', 'K2', 'K5', 'K10', 'A1', 'A2',
          'A3', 'AN']
# pi05_libero as pinned (third_party/openpi config.py): any change there must stop a +dyn run, not alter it silently.
PIN_SCHEDULE = ('CosineDecaySchedule', 10000, 5e-5, 1_000_000, 5e-5)
LR_PROBE_STEPS = (0, 500, 999, 1000, 1001, 5000, 30000, 90000)


def save_labels(save_steps, steps):
    """Labels that save in a run of `steps` updates: the listed ones inside the run and always the final step."""
    return sorted({int(s) for s in save_steps if 0 < int(s) < steps} | {steps - 1})


def batch_sha(dataset, start, batch_size):
    """SHA256 of the release row identities of the batch_size samples from loader index `start`."""
    ids = [int(dataset.identity(start + i)) for i in range(batch_size)]
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def stream_record(full, label, a, release_sha):
    """Where the uninterrupted stream stands after saving `label`: the next update (label + 1) trains on global batch
    label + 1, i.e. samples (label + 1) x batch onwards."""
    nxt = (label + 1) * a.batch_size
    epoch, offset = divmod(nxt, len(full.rows))
    return {'version': STREAM_VERSION, 'saved_label': int(label), 'updates': int(label) + 1, 'next_sample_index': nxt,
            'next_batch_identities_sha256': batch_sha(full, nxt, a.batch_size), 'epoch': epoch, 'offset': offset,
            'rows': len(full.rows), 'level': a.level, 'subset': a.subset, 'seed': a.seed, 'batch_size': a.batch_size,
            'warmup_steps': a.warmup_steps, 'release_manifest_sha256': release_sha, 'image_input': a.image_input}


def save_record(state, label, a, full, release_sha, schedule):
    """stream_record plus the progress of checkpoint `label`, read from the TrainState being saved (raises when the
    label convention does not hold: TrainState.step and every optimizer count must be label + 1)."""
    import jax
    updates = int(jax.device_get(state.step))
    counts = sorted({int(jax.device_get(leaf)) for path, leaf in jax.tree_util.tree_flatten_with_path(state.opt_state)[0]
                     if jax.tree_util.keystr(path).endswith('count')})
    if updates != label + 1 or counts != [updates]:
        raise RuntimeError('Checkpoint %d holds TrainState.step %d and optimizer counts %s, expected %d'
                           % (label, updates, counts, label + 1))
    rec = stream_record(full, label, a, release_sha)
    rec.update(optimizer_updates=updates, optimizer_count=counts[0], samples_seen=updates * a.batch_size,
               passes=updates * a.batch_size / len(full.rows), subset_frames=len(full.rows),
               lr_last_update=float(schedule(updates - 1)), lr_next_update=float(schedule(updates)))
    return rec


def check_stream_resume(record, resumed, a, release_sha):
    """The resumed loader must continue exactly where the saved stream stood (raises otherwise)."""
    want = {'version': STREAM_VERSION, 'saved_label': a.resume_step, 'next_sample_index': (a.resume_step + 1) * a.batch_size,
            'level': a.level, 'subset': a.subset, 'seed': a.seed, 'batch_size': a.batch_size,
            'warmup_steps': a.warmup_steps, 'release_manifest_sha256': release_sha, 'rows': len(resumed.rows),
            'image_input': a.image_input}
    bad = {k: [record.get(k), v] for k, v in want.items() if record.get(k) != v}
    if bad:
        raise ValueError('Stream record of label %d does not match this run: %s' % (a.resume_step, bad))
    if resumed.start_sample != record['next_sample_index']:
        raise ValueError('Resumed loader starts at %d, not %d' % (resumed.start_sample, record['next_sample_index']))
    got = batch_sha(resumed, 0, a.batch_size)
    if got != record['next_batch_identities_sha256']:
        raise ValueError('First resumed batch differs from the saved stream position (label %d)' % a.resume_step)
    return {'resume_step': a.resume_step, 'restored_updates': a.resume_step + 1, 'start_sample': resumed.start_sample,
            'first_batch_identities_sha256': got, 'epoch': record['epoch'], 'offset': record['offset']}


def install_save_plan(checkpoints_module, labels, on_saved, gate=None):
    """Wrap the native save_state (called at every step with save_interval 1): only `labels` save; on_saved(label, state)
    runs after each save. Returns the list of labels saved by this process."""
    original = checkpoints_module.save_state
    wanted = set(int(s) for s in labels)
    done = []

    def save_state(checkpoint_manager, state, data_loader, step):
        step = int(step)
        if step not in wanted:
            return
        if gate is not None and done:
            gate(done[-1])
        original(checkpoint_manager, state, data_loader, step)
        on_saved(step, state)
        done.append(step)

    checkpoints_module.save_state = save_state
    return done


def publication_gate(marker_dir, timeout_s, poll_s=5.0):
    """Wait until the publisher has handled `label` (its local marker exists). Raises after timeout_s: the next save
    would make Orbax delete the only local copy of that label."""
    def wait(label):
        path = Path(marker_dir) / ('%d.json' % label)
        t0 = time.monotonic()
        while not path.is_file():
            if time.monotonic() - t0 > timeout_s:
                raise RuntimeError('Checkpoint %d not published after %d s; refusing the next save' % (label, timeout_s))
            time.sleep(poll_s)
        try:
            marker = json.loads(path.read_text())
        except ValueError:
            marker = {}
        print('LADDER_DYN_SAVE_GATE ' + json.dumps({'label': label, 'waited_s': round(time.monotonic() - t0, 1),
                                                     'params': marker.get('params'), 'state': marker.get('state')}), flush=True)
    return wait


def install_restore_check(checkpoints_module, resume_step, out_path):
    """Wrap the native restore_state: Orbax's latest step must be resume_step, the restored TrainState.step
    resume_step + 1."""
    original = checkpoints_module.restore_state

    def restore_state(checkpoint_manager, state, data_loader, step=None):
        latest = checkpoint_manager.latest_step()
        restored = original(checkpoint_manager, state, data_loader, step)
        got = int(restored.step)
        record = {'resume_step': resume_step, 'orbax_latest_step': latest, 'expected_train_state_step': resume_step + 1,
                  'restored_train_state_step': got, 'at_unix': time.time(), 'ok': got == resume_step + 1 and latest == resume_step}
        out_path.write_text(json.dumps(record, indent=2) + '\n')
        if not record['ok']:
            raise RuntimeError('Restored label %s / TrainState.step %d, expected %d / %d' % (latest, got, resume_step, resume_step + 1))
        print('LADDER_DYN_RESTORE_CHECK_PASS ' + json.dumps(record), flush=True)
        return restored

    checkpoints_module.restore_state = restore_state


def first_logged_loss(metrics_path):
    """First loss the run ever logged (its fresh attempt), so the plateau bound survives a resume."""
    if not metrics_path.is_file():
        return None
    with metrics_path.open() as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if 'loss' in rec and math.isfinite(rec['loss']):
                return float(rec['loss'])
    return None


def make_config(a):
    """OpenPI TrainConfig: train_ladder.py's pi05_libero config with the run's warmup, save_interval 1 (the save plan
    filters) and native resume when --resume-step is given."""
    import openpi.training.config as config
    import openpi.training.weight_loaders as weights
    base = config.get_config('pi05_libero')
    s = base.lr_schedule
    got = (type(s).__name__, s.warmup_steps, s.peak_lr, s.decay_steps, s.decay_lr)
    if got != PIN_SCHEDULE:
        raise RuntimeError('pi05_libero learning-rate schedule changed in the pin: %r' % (got,))
    data = dataclasses.replace(base.data, repo_id='context-vla/ladder',
                               assets=config.AssetsConfig(assets_dir=str(a.release), asset_id='norm-' + a.subset))
    if a.blind_images:
        data = ladder_blind.BlindDataConfigFactory(data)
    return dataclasses.replace(base, name=CONFIG_NAME, exp_name=a.exp_name, project_name='vla', data=data,
                               model=dataclasses.replace(base.model, max_token_len=200),
                               weight_loader=weights.CheckpointWeightLoader(str(a.weights / 'params')),
                               lr_schedule=dataclasses.replace(s, warmup_steps=a.warmup_steps),
                               checkpoint_base_dir=str(a.checkpoint_root), batch_size=a.batch_size,
                               fsdp_devices=a.fsdp_devices, num_workers=a.workers, num_train_steps=a.steps,
                               seed=a.seed, save_interval=1, keep_period=None, log_interval=a.log_interval,
                               resume=a.resume_step is not None)


def lr_probe(cfg, steps=LR_PROBE_STEPS):
    schedule = cfg.lr_schedule.create()
    return {str(s): float(schedule(s)) for s in steps}


def run_native(a, cfg, dataset, full, release_sha, resume=None, checked=None, require_gpu=True):
    """Train with OpenPI scripts/train.py main(cfg): the loader reads dataset() (the whole run, or from the resume
    position), saves follow the label plan, every save writes its stream/progress record (from `full`, the uninterrupted
    stream), a resume is checked when it restores. Used by main() and, with a toy model / dataset, by the CPU tests."""
    import jax
    import wandb
    import openpi.training.checkpoints as checkpoints
    import openpi.training.data_loader as loader
    if require_gpu and (len(jax.devices()) != a.fsdp_devices or any(d.platform != 'gpu' for d in jax.devices())):
        raise RuntimeError('Requested GPU mesh is not present')

    def create_data_loader(native_config, *, sharding=None, shuffle=False, **kwargs):
        dc = native_config.data.create(native_config.assets_dirs, native_config.model)
        stream = loader.TorchDataLoader(loader.transform_dataset(dataset(), dc), local_batch_size=native_config.batch_size,
                                        sharding=sharding, shuffle=False, num_workers=native_config.num_workers,
                                        seed=native_config.seed)
        return loader.DataLoaderImpl(dc, stream)

    loader.create_data_loader = create_data_loader
    labels = [s for s in save_labels(a.save_steps, a.steps) if a.resume_step is None or s > a.resume_step]
    stream_dir = a.checkpoint_root / CONFIG_NAME / a.exp_name / 'stream'
    schedule = cfg.lr_schedule.create()
    suffix = '' if a.resume_step is None else '-resume-%d' % a.resume_step

    def write_record(label, state):
        stream_dir.mkdir(parents=True, exist_ok=True)
        rec = dict(save_record(state, label, a, full, release_sha, schedule), run_id=a.run_id, attempt=a.attempt,
                   at_unix=time.time())
        tmp = stream_dir / ('%d.json.tmp' % label)
        tmp.write_text(json.dumps(rec, indent=1) + '\n')
        tmp.replace(stream_dir / ('%d.json' % label))

    gate = publication_gate(a.publish_gate_dir, a.gate_timeout_s) if a.publish_gate_dir else None
    saved = install_save_plan(checkpoints, labels, write_record, gate)
    if a.resume_step is not None:
        install_restore_check(checkpoints, a.resume_step, a.run_dir / ('restore-check%s.json' % suffix))
    spec = importlib.util.spec_from_file_location('openpi_native_train', a.project_root / 'third_party/openpi/scripts/train.py')
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    started = time.monotonic()
    first_loss = {}
    if a.resume_step is not None:
        carried = first_logged_loss(a.run_dir / 'metrics.jsonl')
        if carried is not None:
            first_loss['value'] = carried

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
            if step is not None:
                record['lr'] = float(schedule(step))
            record.update(step=step, attempt=a.attempt, elapsed_s=time.monotonic() - started, at_unix=time.time())
            with (a.run_dir / 'metrics.jsonl').open('a') as f:
                f.write(json.dumps(record) + '\n')
                f.flush()

    wrap_metrics_initializer(native, wandb, record_metrics)
    (a.run_dir / ('training-config%s.json' % suffix)).write_text(json.dumps({
        **(checked or {}), 'seed': a.seed, 'steps': a.steps, 'batch_size': a.batch_size, 'fsdp_devices': a.fsdp_devices,
        'save_interval': 1, 'save_labels': labels, 'label_convention': 'label N holds N + 1 updates', 'keep_period': None,
        'log_interval': a.log_interval, 'max_token_len': cfg.model.max_token_len, 'checkpoint_initialization': str(a.weights),
        'recipe': 'pi05_libero%s (full fine-tuning, bs%d, AdamW clip 1.0, EMA 0.999, cosine lr 5e-5: linear warmup %d to '
                  '5e-5, then constant (decay_lr = peak))' % (' +blind' if a.blind_images else '', a.batch_size,
                                                              a.warmup_steps), 'warmup_steps': a.warmup_steps,
        'lr_schedule': dataclasses.asdict(cfg.lr_schedule), 'lr_probe': lr_probe(cfg),
        'optimizer': dataclasses.asdict(cfg.optimizer), 'ema_decay': cfg.ema_decay,
        'image_input': a.image_input, 'blind': ladder_blind.describe() if a.blind_images else None,
        'blind_check': getattr(a, 'blind_check', None),
        'purpose': 'text-only VLA (+blind)' if a.blind_images else 'ladder (train_ladder_blind.py, cameras)',
        'attempt': a.attempt, 'resume_step': a.resume_step, 'resume': resume,
        'release_manifest_sha256': release_sha, 'subset_frames': len(full.rows),
        'publish_gate_dir': str(a.publish_gate_dir) if a.publish_gate_dir else None,
        'native_entrypoint': 'openpi/scripts/train.py:main', 'checkpoint_dir': str(cfg.checkpoint_dir)}, indent=2) + '\n')
    try:
        native.main(cfg)
        (a.run_dir / 'train-complete.json').write_text(json.dumps({
            'status': 'complete', 'steps': a.steps, 'attempt': a.attempt, 'resume_step': a.resume_step,
            'saved_labels': saved, 'elapsed_s': time.monotonic() - started}) + '\n')
    finally:
        wandb.finish()
    return saved


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--project-root', type=Path, required=True)
    p.add_argument('--release', type=Path, required=True)
    p.add_argument('--episodes-root', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--checkpoint-root', type=Path, required=True)
    p.add_argument('--exp-name', help='checkpoint directory name (default: the run directory name)')
    p.add_argument('--run-id', help='run id written into the checkpoint records (default: --exp-name)')
    p.add_argument('--level', choices=LEVELS, required=True)
    p.add_argument('--subset', choices=['d100', 'd050', 'd025', 'd010'], required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--steps', type=int, default=30000)
    p.add_argument('--warmup-steps', type=int, default=10000)
    p.add_argument('--save-steps', type=int, nargs='+', required=True, help='checkpoint labels (label N = N + 1 updates)')
    p.add_argument('--resume-step', type=int, help='label of the restored train state')
    p.add_argument('--attempt', default='fresh', help='tag written into metrics.jsonl and the checkpoint records')
    p.add_argument('--publish-gate-dir', type=Path, help='local markers of ladder_publisher_dyn.py (no gate if absent)')
    p.add_argument('--gate-timeout-s', type=float, default=3600)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--fsdp-devices', type=int, default=4)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--log-interval', type=int, default=20)
    p.add_argument('--cpu-audit', action='store_true')
    p.add_argument('--blind-images', action='store_true',
                   help='+blind: every camera image -> zeros (ladder_blind.BlindDataConfigFactory); from run.json "blind"')
    a = p.parse_args(argv)
    a.exp_name = a.exp_name or a.run_dir.name
    a.run_id = a.run_id or a.exp_name
    a.image_input = ladder_blind.MARKER if a.blind_images else ladder_blind.CAMERAS
    if a.warmup_steps < 0 or a.steps < 2:
        p.error('bad --warmup-steps / --steps')
    if any(s <= 0 for s in a.save_steps):
        p.error('--save-steps must be positive labels')
    if a.resume_step is not None and not 0 <= a.resume_step < a.steps - 1:
        p.error('--resume-step must be a label before the final step')
    return a


def main(argv=None):
    a = parse(argv)
    sys.path.insert(0, str(a.project_root / 'third_party/openpi/src'))
    sys.path.insert(0, str(a.project_root / 'third_party/openpi/packages/openpi-client/src'))
    checked = precheck(a.release, a.level, a.subset, a.episodes_root, check_files=True)
    print('LADDER_PRECHECK_PASS ' + json.dumps(checked), flush=True)
    import numpy as np
    from ladder_dataset import LadderDataset
    release_sha = hashlib.sha256((a.release / 'manifest.json').read_bytes()).hexdigest()
    full = LadderDataset(a.release, a.episodes_root, a.level, a.subset, a.seed, (a.steps + 1) * a.batch_size)
    first = 0 if a.resume_step is None else a.resume_step + 1

    def dataset():
        # The whole run, or from global batch S + 1 on: the native loop fetches one batch before the step loop and one
        # after every step, so a run of `steps` updates resumed at label S reads steps - S batches.
        return LadderDataset(a.release, a.episodes_root, a.level, a.subset, a.seed, (a.steps - first + 1) * a.batch_size,
                             start_sample=first * a.batch_size)

    resume = None
    if a.resume_step is not None:
        record_path = a.checkpoint_root / CONFIG_NAME / a.exp_name / 'stream' / ('%d.json' % a.resume_step)
        if not record_path.is_file():
            raise FileNotFoundError('Resume from label %d without its stream record %s' % (a.resume_step, record_path))
        resume = check_stream_resume(json.loads(record_path.read_text()), dataset(), a, release_sha)
        print('LADDER_DYN_STREAM_RESUME_PASS ' + json.dumps(resume), flush=True)
    import openpi.training.data_loader as loader
    from openpi.shared import normalize
    cfg = make_config(a)
    a.blind_check = None
    if a.blind_images:
        a.blind_check = ladder_blind.audit_transformed(cfg, dataset())
        print('LADDER_BLIND_CHECK_PASS ' + json.dumps(a.blind_check), flush=True)
    labels = [s for s in save_labels(a.save_steps, a.steps) if a.resume_step is None or s > a.resume_step]
    plan = {'warmup_steps': a.warmup_steps, 'save_labels': labels, 'resume_step': a.resume_step,
            'first_sample': first * a.batch_size, 'lr_schedule': dataclasses.asdict(cfg.lr_schedule), 'lr_probe': lr_probe(cfg),
            'image_input': a.image_input}
    print('LADDER_DYN_PLAN ' + json.dumps(plan), flush=True)
    a.run_dir.mkdir(parents=True, exist_ok=True)
    if a.cpu_audit:
        dc = cfg.data.create(cfg.assets_dirs, cfg.model)
        ds = dataset()
        transformed = loader.transform_dataset(ds, dc)
        for i in [0, 1, 255, 4096]:
            ex = transformed[i]
            assert ex['actions'].shape == (10, 32)
            assert ex['tokenized_prompt'].shape == (200,)
            assert all(np.isfinite(ex[k]).all() for k in ('state', 'actions'))
            if a.blind_images:
                assert all(not np.any(np.asarray(v)) for v in ex['image'].values()), '+blind: non-zero image'
        stream = loader.TorchDataLoader(transformed, local_batch_size=32, shuffle=False, num_workers=2, seed=cfg.seed)
        observation, targets = next(iter(loader.DataLoaderImpl(dc, stream)))
        assert targets.shape == (32, 10, 32) and observation.tokenized_prompt.shape == (32, 200)
        assert np.isfinite(np.asarray(targets)).all()
        if a.blind_images:
            assert all(np.all(np.asarray(v) == -1.0) for v in observation.images.values()), '+blind: batch image not -1'
        suffix = '' if a.resume_step is None else '-resume-%d' % a.resume_step
        record = {'status': 'passed', **checked, 'spawn_workers_tested': 2, 'collated_batch_tested': 32,
                  'normalization_dimensions': {k: len(v.mean) for k, v in normalize.load(a.release / ('norm-' + a.subset)).items()},
                  'first_rows': [ds.identity(i) for i in range(8)], 'first_prompts': [ds[i]['prompt'] for i in range(3)],
                  'plan': plan, 'resume': resume, 'next_label_stream_record': stream_record(full, labels[0], a, release_sha),
                  'image_input': a.image_input, 'blind_check': a.blind_check}
        (a.run_dir / ('cpu-loader-audit%s.json' % suffix)).write_text(json.dumps(record, indent=2) + '\n')
        print(json.dumps(record), flush=True)
        return
    run_native(a, cfg, dataset, full, release_sha, resume=resume, checked=checked)


if __name__ == '__main__':
    main()
