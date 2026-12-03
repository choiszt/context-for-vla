#!/usr/bin/env python
"""GR00T N1.6 fine-tuning with the +dyn recipe switches (Context-for-VLA, 2026-10-26; the experiment record,
wave g16dyn).

= launch_finetune_ctx.py (imported and run unchanged) with its CtxFinetuneConfig extended by these fields, and the
trainer of gr00t/experiment/experiment.py swapped for groot_dyn.trainer_class (both files frozen into the run's code/):
  --lr-scheduler-type NAME    config.training.lr_scheduler_type, which experiment.py passes to the HF TrainingArguments.
                              launch_finetune_ctx.py never sets it, so every other GR00T run trains with the TrainingConfig
                              default 'cosine' (decay to 0 at --max-steps); +dyn: constant_with_warmup (linear ramp over
                              the warmup, then the peak rate to the end).
  --save-at-steps N [N ...]   groot_dyn.SaveAtSteps asks the Trainer for its (full) checkpoint save at exactly these
                              optimizer steps. The Trainer's own interval must lie above --max-steps (--save-steps >
                              --max-steps) so it never fires; the HF Trainer still saves the final step, which must be listed.
  --expect-warmup-steps N     refuse to train unless the HF warmup is exactly N steps: experiment.py passes warmup_ratio and
                              never warmup_steps, and transformers 4.51.3 TrainingArguments.get_warmup_steps takes
                              ceil(max_steps * warmup_ratio) (evaluated here with that very function).
  --resumable-data            groot_dyn's resume-equivalent data stream (no reseed on resume; each DataLoader worker
                              fast-forwards the stream the continuous run would use next; per-sample augmentation seeds;
                              worker seeds from a dedicated generator) instead of Gr00tTrainer's reseed on resume.
  --fingerprint-batches       (smoke) sha256 of every training batch per rank and step, for continuous / resumed comparison.
  --dyn-record RUN_JSON       run.json whose "dyn" block (prepare_groot_runs.prepare_run(dyn=...)) must agree with the above
                              and with --max-steps / --save-steps / --warmup-ratio.
Every +dyn run also writes, through groot_dyn: <checkpoint>/context_vla_progress.json at every save (optimizer updates,
samples seen, passes over the subset, learning rates per parameter group, data-stream position, trainable parameters),
<output>/context_vla_lr_trace.jsonl and <output>/context_vla_trainable.json; rank 0 writes <output>/context_vla_dyn.json.
Every rank runs the checks before the model loads (a refusal stops every rank); context_vla_launch.json
(launch_finetune_ctx.record) lists the new arguments, and the experiment config copied into every checkpoint
(experiment_cfg/config.yaml) carries training.lr_scheduler_type.
Without this wrapper none of this code runs: every other GR00T run calls launch_finetune_ctx.py (or launch_finetune_fd.py).
"""
from dataclasses import dataclass
import datetime
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import launch_finetune_ctx as ctx  # noqa: E402

VERSION = 'g16dyn-launch-v1'
RECORD_NAME = 'context_vla_dyn.json'


@dataclass
class DynFinetuneConfig(ctx.CtxFinetuneConfig):
    lr_scheduler_type: str = "cosine"
    """HF lr_scheduler_type for config.training (TrainingConfig default 'cosine'; +dyn: constant_with_warmup)."""

    save_at_steps: tuple[int, ...] = ()
    """Optimizer steps that get a full checkpoint save (TrainerCallback); empty: only the Trainer's own save_steps."""

    expect_warmup_steps: int | None = None
    """Refuse unless the HF warmup ceil(max_steps * warmup_ratio) equals this number of steps."""

    resumable_data: bool = False
    """Resume-equivalent data stream (groot_dyn) instead of Gr00tTrainer's reseed on resume."""

    fingerprint_batches: bool = False
    """Write a sha256 of every training batch per rank and step (smoke comparison)."""

    dyn_record: str | None = None
    """run.json whose 'dyn' block must agree with these switches."""


def hf_warmup_steps(max_steps, warmup_ratio):
    """The warmup the HF Trainer will use: experiment.py passes warmup_ratio only (TrainingArguments.warmup_steps stays
    0), and transformers' own TrainingArguments.get_warmup_steps is evaluated on a stand-in with exactly those fields."""
    from types import SimpleNamespace

    from transformers import TrainingArguments

    return TrainingArguments.get_warmup_steps(SimpleNamespace(warmup_steps=0, warmup_ratio=warmup_ratio), max_steps)


def check(ft, config):
    """(problems, HF warmup steps, run.json or None) of this launch's +dyn switches; empty problems = OK."""
    from transformers import SchedulerType

    p = []
    tr = config.training
    try:
        SchedulerType(ft.lr_scheduler_type)
    except ValueError:
        p.append('unknown --lr-scheduler-type %r' % ft.lr_scheduler_type)
    steps = [int(s) for s in ft.save_at_steps]
    if steps:
        if steps != sorted(set(steps)) or steps[0] <= 0:
            p.append('--save-at-steps must be increasing positive steps: %s' % steps)
        if steps[-1] != tr.max_steps:
            p.append('--save-at-steps must end at --max-steps %d (the Trainer saves the final step anyway): %s'
                     % (tr.max_steps, steps))
        if tr.save_steps <= tr.max_steps:
            p.append('--save-steps %d must lie above --max-steps %d so that only --save-at-steps are saved'
                     % (tr.save_steps, tr.max_steps))
    warmup = hf_warmup_steps(tr.max_steps, tr.warmup_ratio)
    if ft.expect_warmup_steps is not None and warmup != ft.expect_warmup_steps:
        p.append('HF warmup ceil(%d * %r) = %d steps, expected %d' % (tr.max_steps, tr.warmup_ratio, warmup,
                                                                      ft.expect_warmup_steps))
    if tr.gradient_accumulation_steps != 1:
        p.append('+dyn counts one optimizer update per batch: gradient_accumulation_steps must be 1')
    run = None
    if ft.dyn_record:
        run = json.loads(Path(ft.dyn_record).read_text())
        dyn = run.get('dyn') or {}
        want = {'lr_scheduler_type': ft.lr_scheduler_type, 'save_at_steps': steps, 'warmup_steps': ft.expect_warmup_steps,
                'steps': tr.max_steps, 'warmup_ratio': tr.warmup_ratio, 'trainer_save_steps': tr.save_steps,
                'resumable_data': ft.resumable_data, 'fingerprint_batches': ft.fingerprint_batches}
        bad = {k: (dyn.get(k), v) for k, v in want.items() if dyn.get(k) != v}
        if run.get('steps') != tr.max_steps:
            bad['run.steps'] = (run.get('steps'), tr.max_steps)
        if bad:
            p.append('%s dyn block disagrees with the CLI (record, cli): %s' % (ft.dyn_record, bad))
    return p, warmup, run


def subset_info(dataset_path):
    """Frames / episodes of the training view (meta/info.json), the denominators of passes over the subset."""
    d = Path(dataset_path)
    info = json.loads((d / 'meta/info.json').read_text())
    view = json.loads((d / 'meta/view.json').read_text()) if (d / 'meta/view.json').is_file() else {}
    return {'dataset_path': str(d), 'view': d.name, 'subset': view.get('episodes'), 'frames': int(info['total_frames']),
            'episodes': int(info['total_episodes']), 'language_column': view.get('language_column')}


def trace_steps(max_steps, warmup, save_at):
    s = set(range(1, 21)) | {warmup - 1, warmup, warmup + 1, warmup + 2, max_steps} | set(save_at)
    s |= set(range(100, max_steps + 1, 100))
    return sorted(x for x in s if 1 <= x <= max_steps)


def install(ft, config, warmup, run):
    """Swap gr00t.experiment.experiment's trainer class for the +dyn one (experiment.run() instantiates it by name)."""
    import gr00t.experiment.experiment as experiment
    import groot_dyn

    tr = config.training
    settings = {'save_at_steps': list(ft.save_at_steps), 'trace_steps': trace_steps(tr.max_steps, warmup, ft.save_at_steps),
                'trace_every_step': tr.max_steps <= 1000, 'resumable_data': ft.resumable_data,
                'per_sample_seeding': ft.resumable_data, 'fingerprint_batches': ft.fingerprint_batches,
                'warmup_steps': warmup, 'lr_scheduler_type': tr.lr_scheduler_type,
                'subset': subset_info(ft.dataset_path), 'run_id': (run or {}).get('run_id')}
    if not getattr(experiment.Gr00tTrainer, '_context_vla_dyn', None):
        experiment.Gr00tTrainer = groot_dyn.trainer_class(experiment.Gr00tTrainer, settings)
    return settings


def write_record(ft, config, warmup, settings):
    if int(os.environ.get('RANK', '0')) != 0:
        return
    import groot_dyn

    tr = config.training
    out = Path(tr.output_dir) / tr.experiment_name if tr.experiment_name else Path(tr.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec = {'version': VERSION, 'trainer_version': groot_dyn.VERSION,
           'at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'launcher': str(Path(__file__).resolve()),
           'lr_scheduler_type': tr.lr_scheduler_type, 'learning_rate': tr.learning_rate, 'max_steps': tr.max_steps,
           'warmup_ratio': tr.warmup_ratio, 'hf_warmup_steps': warmup, 'trainer_save_steps': tr.save_steps,
           'save_at_steps': list(ft.save_at_steps), 'resumable_data': ft.resumable_data,
           'fingerprint_batches': ft.fingerprint_batches, 'settings': settings, 'dyn_record': ft.dyn_record}
    (out / RECORD_NAME).write_text(json.dumps(rec, indent=1) + '\n')
    print('[context-vla] dyn:', json.dumps({k: rec[k] for k in ('lr_scheduler_type', 'max_steps', 'hf_warmup_steps',
                                                                'trainer_save_steps', 'save_at_steps', 'resumable_data')}),
          flush=True)


def main(argv=None):
    build = ctx.build_config

    def build_config(ft):
        config, language = build(ft)
        config.training.lr_scheduler_type = ft.lr_scheduler_type
        problems, warmup, run = check(ft, config)
        if problems:
            raise SystemExit('launch_finetune_dyn.py refuses: %s' % '; '.join(problems))
        settings = install(ft, config, warmup, run)
        write_record(ft, config, warmup, settings)
        return config, language

    ctx.CtxFinetuneConfig = DynFinetuneConfig  # launch_finetune_ctx.main parses this (its own fields + the ones above)
    ctx.build_config = build_config
    ctx.main(argv)


if __name__ == '__main__':
    main()
