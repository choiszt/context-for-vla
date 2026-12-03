#!/usr/bin/env python
"""GR00T N1.6 fine-tuning of a +blind (text-only) run (Context-for-VLA, 2026-11-05; a project note,
wave g16blind).

= launch_finetune_ctx.py (imported and run unchanged: same tyro CLI, apply_patches, build_config, context_vla_launch.json,
experiment.run) with its CtxFinetuneConfig extended by three fields, and the trainer class of gr00t/experiment/experiment.py
swapped for groot_blind.trainer_class (all three files frozen into the run's code/):
  --blind                     required: every camera image becomes one constant all-zero image at the raw-frame level of the
                              training data (groot_blind.BlindShardedSingleStepDataset, installed on every dataset of the
                              trainer's ShardedMixtureDataset in the trainer's __init__; BlindGuard refuses to train
                              otherwise). State, text, actions, sampling, the model and every optimizer / LR / save setting
                              are the reference recipe's: this launcher sets nothing in the config.
  --save-at-steps N [N ...]   extra full checkpoint saves at exactly these optimizer steps (groot_blind.SaveAtSteps), on top of
                              the Trainer's own --save-steps interval (unchanged). Every save gets context_vla_blind.json.
  --blind-record RUN_JSON     run.json whose "blind" block (prepare_appx_groot_blind.py) must agree with the switches above,
                              and whose steps / eval_checkpoints must agree with --max-steps / --save-steps / --save-at-steps.
Every rank runs the checks before the model loads (a refusal stops every rank). Rank 0 writes
<output>/context_vla_blind_record.json. Without this wrapper none of this code runs: every other GR00T run calls
launch_finetune_ctx.py (or launch_finetune_dyn.py / launch_finetune_fd.py).
"""
from dataclasses import dataclass
import datetime
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import launch_finetune_ctx as ctx  # noqa: E402

VERSION = 'g16blind-launch-v1'


@dataclass
class BlindFinetuneConfig(ctx.CtxFinetuneConfig):
    blind: bool = False
    """Replace every camera image by one constant all-zero image in the training data (required by this launcher)."""

    save_at_steps: tuple[int, ...] = ()
    """Extra optimizer steps that get a full checkpoint save, besides the Trainer's own save_steps interval."""

    blind_record: str | None = None
    """run.json whose 'blind' block must agree with these switches."""


def check(ft, config):
    """(problems, run.json or None); empty problems = OK."""
    import groot_blind
    p = []
    tr = config.training
    if not ft.blind:
        p.append('launch_finetune_blind.py trains +blind runs only: --blind is required')
    extra = [int(s) for s in ft.save_at_steps]
    if extra != sorted(set(extra)) or (extra and (extra[0] <= 0 or extra[-1] >= tr.max_steps)):
        p.append('--save-at-steps must be increasing steps in (0, --max-steps): %s' % extra)
    regular = list(range(tr.save_steps, tr.max_steps + 1, tr.save_steps)) if tr.save_steps > 0 else []
    if set(extra) & set(regular):
        p.append('--save-at-steps %s repeat Trainer save steps' % sorted(set(extra) & set(regular)))
    if tr.gradient_accumulation_steps != 1:
        p.append('gradient_accumulation_steps must be 1 (one optimizer step per batch, as the reference)')
    run = None
    if ft.blind_record:
        run = json.loads(Path(ft.blind_record).read_text())
        try:
            b = groot_blind.run_blind(run)
        except SystemExit as error:
            b = None
            p.append(str(error))
        want_ck = sorted(set(extra) | set(regular) | {tr.max_steps})
        if not b:
            p.append('%s has no +blind block' % ft.blind_record)
        else:
            bad = {k: (b.get(k), v) for k, v in {'save_at_steps': extra, 'eval_checkpoints': want_ck}.items()
                   if b.get(k) != v}
            if bad:
                p.append('%s blind block disagrees with the CLI (record, cli): %s' % (ft.blind_record, bad))
        bad = {k: (run.get(k), v) for k, v in {'steps': tr.max_steps, 'eval_checkpoints': want_ck}.items()
               if run.get(k) != v}
        if bad:
            p.append('%s disagrees with the CLI (record, cli): %s' % (ft.blind_record, bad))
    return p, run


def install(ft, config, run):
    """Swap gr00t.experiment.experiment's trainer class for the +blind one (experiment.run() instantiates it by name)."""
    import gr00t.experiment.experiment as experiment
    import groot_blind

    groot_blind.blind_dataset_class()  # source pin checked before the model loads
    tag = ft.embodiment_tag.value
    video = config.data.modality_configs[tag].get('video')
    settings = {'save_at_steps': [int(s) for s in ft.save_at_steps], 'run_id': (run or {}).get('run_id'),
                'video_keys': list(video.modality_keys) if video is not None else [],
                'video_delta_indices': list(video.delta_indices) if video is not None else [],
                'embodiment_tag': tag}
    if not getattr(experiment.Gr00tTrainer, '_context_vla_blind', None):
        experiment.Gr00tTrainer = groot_blind.trainer_class(experiment.Gr00tTrainer, settings)
    return settings


def write_record(ft, config, settings):
    if int(os.environ.get('RANK', '0')) != 0:
        return
    import groot_blind
    tr = config.training
    out = Path(tr.output_dir) / tr.experiment_name if tr.experiment_name else Path(tr.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec = {'version': VERSION, 'blind_version': groot_blind.VERSION, 'what': groot_blind.WHAT, 'fill': groot_blind.FILL,
           'at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'launcher': str(Path(__file__).resolve()),
           'groot_blind': str(Path(groot_blind.__file__).resolve()),
           'upstream_get_datapoint_sha256': groot_blind.UPSTREAM_GET_DATAPOINT_SHA256,
           'max_steps': tr.max_steps, 'trainer_save_steps': tr.save_steps, 'lr_scheduler_type': tr.lr_scheduler_type,
           'warmup_ratio': tr.warmup_ratio, 'learning_rate': tr.learning_rate, 'global_batch_size': tr.global_batch_size,
           'settings': settings, 'blind_record': ft.blind_record}
    (out / groot_blind.RECORD_NAME).write_text(json.dumps(rec, indent=1) + '\n')
    print('[context-vla] blind:', json.dumps({k: rec[k] for k in ('blind_version', 'max_steps', 'trainer_save_steps',
                                                                  'lr_scheduler_type', 'warmup_ratio')},
                                             default=str), 'extra saves', settings['save_at_steps'], flush=True)


def main(argv=None):
    build = ctx.build_config

    def build_config(ft):
        config, language = build(ft)
        problems, run = check(ft, config)
        if problems:
            raise SystemExit('launch_finetune_blind.py refuses: %s' % '; '.join(problems))
        settings = install(ft, config, run)
        write_record(ft, config, settings)
        return config, language

    ctx.CtxFinetuneConfig = BlindFinetuneConfig  # launch_finetune_ctx.main parses this (its own fields + the ones above)
    ctx.build_config = build_config
    ctx.main(argv)


if __name__ == '__main__':
    main()
