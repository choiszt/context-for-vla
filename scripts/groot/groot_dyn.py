"""+dyn training helpers for GR00T N1.6 (Context-for-VLA, 2026-10-26; the experiment record, wave g16dyn).
Imported by launch_finetune_dyn.py (frozen into the run's code/ next to it) and by test_groot_dyn.py; nothing here runs
in any other GR00T run.

What a +dyn run adds to the GR00T trainer (gr00t/experiment: Gr00tTrainer, an HF Trainer, transformers 4.51.3):
  SaveAtSteps       a full checkpoint save at exactly the listed optimizer steps (every rank: DeepSpeed saves are
                    collective); the Trainer's own save interval lies above max_steps.
  ProgressSidecar   <checkpoint>/context_vla_progress.json at every save (rank 0, before the publisher copies the
                    directory): optimizer updates, samples seen, passes over the subset, learning rates, the data-stream
                    position and the trainable parameters (PROGRESS_FIELDS).
  LrTrace           <output>/context_vla_lr_trace.jsonl: the learning rate of every optimizer parameter group (the
                    groups the scheduler drives; under DeepSpeed ZeRO-2 its flat partitions) at TRACE steps, and
                    <output>/context_vla_trainable.json at train start (trainable tensors per module, LLM layers).
  Resumable data    Gr00tTrainer.get_train_dataloader reseeds the data on resume (seed + global_step: a fresh shard
                    schedule and new in-shard shuffles) and the DataLoader workers draw new augmentation seeds; with
                    ignore_data_skip=True nothing is skipped either, so the data after a resume is a different random
                    stream. Here instead: the seed is kept; each DataLoader worker takes over the stream the continuous
                    run would use next (torch's DataLoader takes batch j from worker j % W) and fast-forwards it by the
                    samples already consumed (whole shards without loading them, replaying their in-shard shuffles,
                    then the partial shard); every sample's image augmentation is seeded from its position in that
                    stream (python random, numpy, torch reseeded before each processor call); and the worker seeds come
                    from a dedicated generator, so creating the iterator does not move the main process RNG. With HF's
                    own restore of optimizer / scheduler / RNG states / step counters, a resumed run then continues the
                    continuous run exactly (bit for bit on CPU; on GPUs up to kernel non-determinism).
  Fingerprints      optional (smoke): <output>/context_vla_fingerprints.rank<r>.jsonl, sha256 of every batch a rank
                    trains on, to compare a continuous and a resumed run step by step.
"""
import datetime
import hashlib
import itertools
import json
import os
from pathlib import Path
import random

import numpy as np

VERSION = 'g16dyn-trainer-v1'
PROGRESS_NAME = 'context_vla_progress.json'
LR_TRACE_NAME = 'context_vla_lr_trace.jsonl'
TRAINABLE_NAME = 'context_vla_trainable.json'
FINGERPRINT_NAME = 'context_vla_fingerprints.rank%d.jsonl'
STREAM_KEYS = ('resumable', 'data_seed', 'per_device_batch', 'num_workers', 'world_size', 'num_shards_per_epoch',
               'gradient_accumulation_steps', 'per_sample_seeding')
PROGRESS_FIELDS = ('optimizer_updates', 'deepspeed_global_steps', 'samples_seen', 'passes_over_subset_frames',
                   'passes_over_subset_steps', 'global_batch_size', 'subset', 'lr', 'data_stream', 'trainable',
                   'resumed_from_step')


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def rank():
    return int(os.environ.get('RANK', '0'))


# ------------------------------------------------------------------------------------------------ resumable data


def stream_of(consumed_batches, worker, num_workers):
    """(stream, batches of it consumed) for DataLoader worker `worker` of a loader created after `consumed_batches`
    batches. torch's DataLoader gives batch j to worker j % W; the continuous run's batch k + j' came from its worker
    (k + j') % W, so the resumed loader's worker w plays stream (k + w) % W, of which (k + w) // W batches are done."""
    return (consumed_batches + worker) % num_workers, (consumed_batches + worker) // num_workers


def sample_seed(key):
    return int.from_bytes(hashlib.blake2b(repr(key).encode(), digest_size=8).digest(), 'little')


def seed_rngs(key):
    """Reseed every RNG a GR00T sample transform may draw from (albumentations 1.4: python random / numpy; torchvision:
    torch's CPU generator) from the sample's key."""
    import torch
    s = sample_seed(key)
    random.seed(s)
    np.random.seed(s % (2 ** 32))
    torch.random.default_generator.manual_seed(s)


def _mixture_base():
    from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset
    return ShardedMixtureDataset


def resumable_class():
    base = _mixture_base()
    global ResumableShardedMixtureDataset
    try:
        return ResumableShardedMixtureDataset
    except NameError:
        pass

    class ResumableShardedMixtureDataset(base):
        """GR00T's ShardedMixtureDataset (gr00t/data/dataset/sharded_mixture_dataset.py at 9b37aa1c) with the stream of
        each DataLoader worker chosen and fast-forwarded by self._dyn, and per-sample seeding. Same schedule, same
        shuffles, same shards: with consumed_batches 0 and per-sample seeding off it yields exactly what __iter__ of the
        base class yields (test_groot_dyn.py)."""

        def _dyn_stream(self):
            from torch.utils.data import get_worker_info
            info = get_worker_info()
            w, n = (info.id, info.num_workers) if info is not None else (0, 1)
            s, done = stream_of(self._dyn['consumed_batches'], w, n)
            return w, n, s, done * self._dyn['per_device_batch']

        def filter_shard_sample_schedule(self):
            w, n, s, _ = self._dyn_stream()
            if self.worker_id is None:
                assert self.num_workers is None
                self.worker_id, self.num_workers = w, n
            else:
                assert self.worker_id == w and self.num_workers == n, (
                    'Worker ID or number of workers has been changed since it was set. This is not allowed.')
            self._dyn_stream_id = s
            m = self.world_size * n
            return [x for i, x in enumerate(self.shard_sampling_schedule) if i % m == self.rank * n + s]

        def _dyn_next(self):
            """cache_next_shard's bookkeeping: the epoch rolls over when this stream's schedule is used up; returns
            the (dataset, shard) to cache next and its stream position (epoch, index in the epoch's schedule)."""
            if self.curr_shard_index + 1 >= len(self.worker_shard_sampling_schedule):
                self.epoch += 1
                self.shard_sampling_schedule = self.generate_shard_sampling_schedule()
                self.worker_shard_sampling_schedule = self.filter_shard_sample_schedule()
                self.curr_shard_index = -1
            d, sh = self.worker_shard_sampling_schedule[self.curr_shard_index + 1]
            return int(d), int(sh), (int(self.epoch), self.curr_shard_index + 1)

        def _dyn_submit(self, d, sh, pos):
            print(f"Rank {self.rank}, Worker {self.worker_id} (stream {self._dyn_stream_id}): Caching shard...")
            self._cache_job = self._executor.submit(self._dyn_load, d, sh, pos)

        def cache_next_shard(self):
            assert self._executor is not None
            self._dyn_submit(*self._dyn_next())

        def _dyn_load(self, d, sh, pos):
            ds = self.datasets[d]
            if not self._dyn.get('per_sample_seeding'):
                return ds.get_shard(sh)
            key = (int(self._dyn['data_seed']), int(self.rank), int(self._dyn_stream_id), pos[0], pos[1], d, sh)
            get, counter = ds.get_datapoint, itertools.count()

            def seeded(*args, **kwargs):
                seed_rngs(key + (next(counter),))
                return get(*args, **kwargs)

            ds.get_datapoint = seeded
            try:
                out = ds.get_shard(sh)
            finally:
                del ds.get_datapoint
            if next(counter) != len(out):
                raise RuntimeError('per-sample seeding saw %d calls for %d samples of shard %d' % (next(counter) - 1,
                                                                                                    len(out), sh))
            return out

        def __iter__(self):
            from concurrent.futures import ThreadPoolExecutor
            self._executor = ThreadPoolExecutor(max_workers=1)
            self.worker_shard_sampling_schedule = self.filter_shard_sample_schedule()
            _, _, s, skip = self._dyn_stream()
            self.curr_shard_index = -1
            d, sh, pos = self._dyn_next()  # base: cache_next_shard() before the shuffle RNG is created
            rng = np.random.default_rng(self.seed + self.epoch)
            passed = 0
            while True:  # fast-forward: shards consumed in full are passed without loading, their shuffles replayed
                length = int(self.datasets[d].get_shard_length(sh))
                if skip < length:
                    break
                self.curr_shard_index += 1
                d, sh, pos = self._dyn_next()  # the cache_next_shard bookkeeping made while that shard was in use
                rng.shuffle(np.arange(length))
                skip -= length
                passed += 1
            if self._dyn['consumed_batches']:
                print(f"Rank {self.rank}, Worker {self.worker_id}: resumed stream {s} after {passed} shards, "
                      f"{skip} samples into the next", flush=True)
            self._dyn_submit(d, sh, pos)
            while True:
                self.curr_shard_index += 1
                self.finish_cache_shard()
                dataset_index, shard_index = self.worker_shard_sampling_schedule[self.curr_shard_index]
                self.cache_next_shard()
                assert self.curr_shard is not None
                indices_in_shard = np.arange(len(self.curr_shard))
                rng.shuffle(indices_in_shard)
                for index in indices_in_shard[skip:]:
                    yield self.curr_shard[index]
                skip = 0
                self.delete_cached_shard()

    globals()['ResumableShardedMixtureDataset'] = ResumableShardedMixtureDataset
    return ResumableShardedMixtureDataset


def make_resumable(dataset, consumed_batches, per_device_batch, data_seed, per_sample_seeding=True):
    """Turn the pipeline's ShardedMixtureDataset (in place) into the resumable stream of a loader created after
    consumed_batches batches of per_device_batch samples."""
    cls = resumable_class()
    if type(dataset) not in (_mixture_base(), cls):
        raise TypeError('resumable data needs a ShardedMixtureDataset, got %s' % type(dataset))
    dataset.__class__ = cls
    dataset._dyn = {'consumed_batches': int(consumed_batches), 'per_device_batch': int(per_device_batch),
                    'data_seed': int(data_seed), 'per_sample_seeding': bool(per_sample_seeding)}
    return dataset


# ------------------------------------------------------------------------------------------------ callbacks


def group_of(name):
    """Module group of a GR00T N1.6 parameter name (LLM layers by index)."""
    parts = name.split('.')
    if name.startswith('backbone.model.language_model.model.layers.'):
        return 'backbone.llm.layer%02d' % int(parts[5])
    if name.startswith('backbone.model.language_model.'):
        return 'backbone.llm.' + (parts[4] if parts[3] == 'model' else parts[3])
    if name.startswith('backbone.model.'):
        return 'backbone.' + parts[2]
    if name.startswith('backbone.'):
        return 'backbone.' + parts[1]
    return '.'.join(parts[:2])


def trainable_summary(model, decay_names=None):
    groups, total, trainable, layers = {}, 0, 0, set()
    decay = {'tensors': 0, 'params': 0}
    for n, p in model.named_parameters():
        g = groups.setdefault(group_of(n), {'params': 0, 'trainable': 0})
        g['params'] += p.numel()
        total += p.numel()
        if p.requires_grad:
            g['trainable'] += p.numel()
            trainable += p.numel()
            if n.startswith('backbone.model.language_model.model.layers.'):
                layers.add(int(n.split('.')[5]))
            if decay_names is not None and n in decay_names:
                decay['tensors'] += 1
                decay['params'] += p.numel()
    out = {'params_total': total, 'params_trainable': trainable, 'trainable_llm_layers': sorted(layers),
           'modules': {k: v for k, v in sorted(groups.items())}}
    if decay_names is not None:
        tr = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        out['optimizer_groups_from_model'] = [
            {'group': 0, 'weight_decay': 'args.weight_decay', 'tensors': decay['tensors'], 'params': decay['params']},
            {'group': 1, 'weight_decay': 0.0, 'tensors': len(tr) - decay['tensors'],
             'params': sum(p.numel() for _, p in tr) - decay['params']}]
    return out


def lr_record(optimizer, lr_scheduler):
    """Learning rates the optimizer holds now (they apply to the next update) per parameter group, and the scheduler's
    view: last_epoch = updates done, the rate of the last update = base * lambda(last_epoch - 1)."""
    groups = []
    for i, g in enumerate(optimizer.param_groups):
        groups.append({'group': i, 'lr': float(g['lr']), 'initial_lr': float(g.get('initial_lr', g['lr'])),
                       'weight_decay': float(g.get('weight_decay', 0.0)), 'tensors': len(g['params']),
                       'numel': int(sum(p.numel() for p in g['params']))})
    rec = {'param_groups': groups}
    sched = lr_scheduler
    for _ in range(4):  # accelerate / DeepSpeed wrappers keep the torch scheduler in .scheduler or .lr_scheduler
        if sched is None or hasattr(sched, 'last_epoch'):
            break
        sched = getattr(sched, 'scheduler', None) or getattr(sched, 'lr_scheduler', None)
    if sched is not None and hasattr(sched, 'last_epoch'):
        rec['scheduler_last_epoch'] = int(sched.last_epoch)
        lambdas = getattr(sched, 'lr_lambdas', None)
        base = getattr(sched, 'base_lrs', None)
        if lambdas and base and sched.last_epoch >= 1:
            rec['lr_of_last_update'] = [float(b * f(sched.last_epoch - 1)) for b, f in zip(base, lambdas)]
    return rec


def jsonl_append(path, rec):
    with open(path, 'a') as f:
        f.write(json.dumps(rec) + '\n')


def make_callbacks(settings, trainer_ref):
    """settings: launch_finetune_dyn.py's dict (save_at_steps, trace_steps, warmup_steps, lr_scheduler_type, subset,
    run_id, ...); trainer_ref: a one-element list the trainer puts itself in."""
    from transformers import TrainerCallback

    class SaveAtSteps(TrainerCallback):
        def __init__(self, at):
            self.at = frozenset(int(s) for s in at)

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step in self.at:
                control.should_save = True
            return control

    class LrTrace(TrainerCallback):
        def __init__(self, steps):
            self.steps = frozenset(int(s) for s in steps)

        def on_train_begin(self, args, state, control, model=None, optimizer=None, lr_scheduler=None, **kwargs):
            if not state.is_world_process_zero:
                return
            t = trainer_ref[0]
            decay = set(t.get_decay_parameter_names(model)) if t is not None and model is not None else None
            out = Path(args.output_dir)
            rec = {'version': VERSION, 'at_utc': now(), 'global_step': state.global_step,
                   'trainable': trainable_summary(model, decay) if model is not None else None,
                   'lr': lr_record(optimizer, lr_scheduler) if optimizer is not None else None}
            (out / TRAINABLE_NAME).write_text(json.dumps(rec, indent=1) + '\n')
            jsonl_append(out / LR_TRACE_NAME, dict(step=state.global_step, event='train_begin', **(rec['lr'] or {})))

        def on_step_end(self, args, state, control, optimizer=None, lr_scheduler=None, **kwargs):
            if state.is_world_process_zero and (state.global_step in self.steps or settings.get('trace_every_step')):
                jsonl_append(Path(args.output_dir) / LR_TRACE_NAME,
                             dict(step=state.global_step, **lr_record(optimizer, lr_scheduler)))
            return control

    class ProgressSidecar(TrainerCallback):
        def on_save(self, args, state, control, model=None, optimizer=None, lr_scheduler=None, **kwargs):
            if not state.is_world_process_zero:
                return
            t = trainer_ref[0]
            ckpt = Path(args.output_dir) / ('checkpoint-%d' % state.global_step)
            world = int(args.world_size)
            gbs = int(args.per_device_train_batch_size) * world * int(args.gradient_accumulation_steps)
            updates = int(state.global_step)
            samples = updates * gbs
            sub = dict(settings.get('subset') or {})
            ds = getattr(t, 'train_dataset', None) if t is not None else None
            if ds is not None and getattr(ds, 'datasets', None):
                sub['effective_steps'] = int(sum(int(sum(x.shard_lengths)) for x in ds.datasets))
                sub['shards'] = int(sum(len(x) for x in ds.datasets))
            engine = getattr(t, 'model_wrapped', None) if t is not None else None
            rec = {'version': VERSION, 'run_id': settings.get('run_id'), 'step': updates, 'at_utc': now(),
                   'optimizer_updates': updates,
                   'deepspeed_global_steps': int(engine.global_steps) if hasattr(engine, 'global_steps') else None,
                   'global_batch_size': gbs, 'per_device_batch_size': int(args.per_device_train_batch_size),
                   'world_size': world, 'gradient_accumulation_steps': int(args.gradient_accumulation_steps),
                   'samples_seen': samples, 'subset': sub,
                   'passes_over_subset_frames': samples / sub['frames'] if sub.get('frames') else None,
                   'passes_over_subset_steps': samples / sub['effective_steps'] if sub.get('effective_steps') else None,
                   'lr': dict(lr_record(optimizer, lr_scheduler), lr_scheduler_type=settings.get('lr_scheduler_type'),
                              warmup_steps=settings.get('warmup_steps'), peak_lr=float(args.learning_rate)),
                   'data_stream': dict(getattr(t, '_dyn_stream', None) or {}, consumed_batches_per_rank=updates
                                       * int(args.gradient_accumulation_steps)),
                   'trainable': {k: v for k, v in (trainable_summary(model) if model is not None else {}).items()
                                 if k != 'modules'},
                   'resumed_from_step': getattr(t, '_dyn_resumed_from', 0) if t is not None else None}
            tmp = ckpt / (PROGRESS_NAME + '.tmp')
            tmp.write_text(json.dumps(rec, indent=1) + '\n')
            os.replace(tmp, ckpt / PROGRESS_NAME)

    cbs = [ProgressSidecar(), LrTrace(settings.get('trace_steps') or ())]
    if settings.get('save_at_steps'):
        cbs.insert(0, SaveAtSteps(settings['save_at_steps']))
    return cbs


# ------------------------------------------------------------------------------------------------ trainer


def fingerprint(obj, h=None):
    """sha256 over every tensor / array / scalar of a (nested) batch, in key order."""
    import torch
    h = h or hashlib.sha256()
    if isinstance(obj, dict) or hasattr(obj, 'keys'):
        for k in sorted(obj.keys()):
            h.update(str(k).encode())
            fingerprint(obj[k], h)
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            fingerprint(x, h)
    elif isinstance(obj, torch.Tensor):
        h.update(str(obj.dtype).encode() + str(tuple(obj.shape)).encode())
        x = obj.detach().cpu().contiguous().reshape(-1)
        h.update(x.view(torch.uint8).numpy().tobytes() if x.numel() else b'')
    elif isinstance(obj, np.ndarray):
        h.update(str(obj.dtype).encode() + str(obj.shape).encode() + np.ascontiguousarray(obj).tobytes())
    else:
        h.update(repr(obj).encode())
    return h


def trainer_class(base, settings):
    """Subclass of the GR00T trainer class used by gr00t.experiment.experiment.run for a +dyn run."""
    import torch

    class Gr00tTrainerDyn(base):
        _context_vla_dyn = settings

        def __init__(self, *args, **kwargs):
            self._dyn_ref = [None]
            super().__init__(*args, **kwargs)
            self._dyn_ref[0] = self
            self._dyn_stream = None
            self._dyn_resumed_from = 0
            for cb in make_callbacks(settings, self._dyn_ref):
                self.add_callback(cb)

        def get_train_dataloader(self):
            if not settings.get('resumable_data'):
                return super().get_train_dataloader()
            from transformers.trainer_utils import get_last_checkpoint
            self.args.ignore_data_skip = True  # as Gr00tTrainer: the HF skip would load every skipped batch
            k = int(self.state.global_step) * int(self.args.gradient_accumulation_steps)
            workers = int(self.args.dataloader_num_workers)
            ds = self.train_dataset
            stream = {'resumable': True, 'data_seed': int(ds.seed), 'per_device_batch': int(self._train_batch_size),
                      'num_workers': workers, 'world_size': int(self.args.world_size),
                      'num_shards_per_epoch': int(ds.num_shards_per_epoch),
                      'gradient_accumulation_steps': int(self.args.gradient_accumulation_steps),
                      'per_sample_seeding': bool(settings.get('per_sample_seeding', True))}
            if k:  # resuming: the state's own record must describe the same stream
                ckpt = get_last_checkpoint(self.args.output_dir)
                rec = json.loads((Path(ckpt) / PROGRESS_NAME).read_text()) if ckpt else {}
                saved = rec.get('data_stream') or {}
                bad = {x: (saved.get(x), stream[x]) for x in STREAM_KEYS if saved.get(x) != stream[x]}
                if rec.get('optimizer_updates') != self.state.global_step:
                    bad['optimizer_updates'] = (rec.get('optimizer_updates'), self.state.global_step)
                if bad:
                    raise SystemExit('resume refused: %s/%s describes another data stream (saved, now): %s'
                                     % (ckpt, PROGRESS_NAME, bad))
                self._dyn_resumed_from = int(self.state.global_step)
            make_resumable(ds, k, self._train_batch_size, ds.seed, stream['per_sample_seeding'])
            self._dyn_stream = stream
            print('[context-vla] dyn data: resumable stream, %d batches consumed per rank, seed %d kept, %d workers'
                  % (k, ds.seed, workers), flush=True)
            collator = self._get_collator_with_removed_columns(self.data_collator, description='training')
            params = {'batch_size': self._train_batch_size, 'collate_fn': collator, 'num_workers': workers,
                      'pin_memory': self.args.dataloader_pin_memory, 'persistent_workers': workers > 0,
                      'generator': torch.Generator().manual_seed(int(ds.seed))}
            if workers > 0:
                params['multiprocessing_context'] = self.multiprocessing_context
            return torch.utils.data.DataLoader(ds, **params)

        def training_step(self, model, inputs, num_items_in_batch=None):
            if settings.get('fingerprint_batches'):
                out = Path(self.args.output_dir) / (FINGERPRINT_NAME % self.args.process_index)
                jsonl_append(out, {'step': int(self.state.global_step) + 1, 'sha256': fingerprint(inputs).hexdigest()})
            return super().training_step(model, inputs, num_items_in_batch)

    return Gr00tTrainerDyn
