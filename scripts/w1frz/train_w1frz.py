#!/usr/bin/env python3
"""Training entry for the frozen-backbone pi0.5 runs (Context-for-VLA; training factor +frozen): train_w1.py's main()
(the shared W1 training code) with the PaliGemma backbone frozen.
train_w1.py is not edited; this entry imports it, replaces one of its module functions and
adds three observing hooks, then calls its unchanged main(argv):

  make_train_config  train_w1's TrainConfig (pi05_libero recipe as every W1 run, checked against the W1 values by
                     w1frz_freeze.check_recipe) + freeze_filter = w1frz_freeze.freeze_filter(run.json freeze.spec): OpenPI's
                     own freeze mechanism (see w1frz_freeze.py). Before returning, the frozen / trainable split of the run's
                     model (nnx.eval_shape) must equal run.json freeze.expected_split exactly (<attempt>/w1frz-freeze.json).
  init / restore /   the frozen leaves of params and of the EMA params (fingerprints of their bfloat16 bits) after the
  save hooks         native init (fresh attempt), after a restore (resumed attempt) and after every checkpoint save must be
                     bfloat16, equal to each other, to run.json freeze.reference (bfloat16 of pi05_base, computed at
                     preparation) and to the run's first record; records in <run>/frozen-check.jsonl; any difference aborts
                     the attempt (non-zero exit). init is reached through train_posttrain.wrap_metrics_initializer, which
                     train_w1.main calls with the native module right before native.main.
Everything else -- data, stream and resume checks, recipe, native OpenPI loop, publisher, metrics -- is train_w1's.
A run.json without a valid freeze block is refused: this entry never trains an unfrozen model.
"""
import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
_PIN = HERE.parent.parent / 'third_party/openpi'  # the code root's pin (train_w1.main inserts the same paths later)
for _p in (_PIN / 'packages/openpi-client/src', _PIN / 'src', HERE.parent, HERE.parent / 'w1', HERE):
    sys.path.insert(0, str(_p))  # ..., scripts, scripts/w1, scripts/w1frz (first)
import w1frz_freeze as frz  # noqa: E402
import train_w1 as tw  # noqa: E402

VERSION = 'w1frz-train-v1'
CODE = ('train_w1frz.py', 'w1frz_freeze.py')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_config(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--run-json', type=Path)
    a, _ = p.parse_known_args(argv)
    if a.run_json is None:
        raise SystemExit('train_w1frz.py needs --run-json (the freeze record lives in run.json)')
    return json.loads(a.run_json.read_text())


class FrozenGuard:
    """Fingerprints of the frozen leaves at init / restore / every save; aborts on any difference."""

    def __init__(self, filt, reference):
        self.filt, self.reference = filt, reference
        self.log, self.attempt = None, None  # set once train_w1 hands over its parsed arguments

    def first(self):
        if self.log is None or not self.log.is_file():
            return None
        for line in self.log.read_text().splitlines():
            try:
                return json.loads(line)['fingerprint']
            except (ValueError, KeyError):
                continue
        return None

    def check(self, state, phase, step):
        started = time.monotonic()
        fp, not_bf16 = frz.fingerprint_state(state.params, self.filt)
        problems = ['frozen params not bfloat16: %s' % not_bf16[:4]] if not_bf16 else []
        ema = None
        if state.ema_params is not None:
            ema, ema_not_bf16 = frz.fingerprint_state(state.ema_params, self.filt)
            if ema_not_bf16:
                problems.append('frozen EMA params not bfloat16: %s' % ema_not_bf16[:4])
            elif fp is not None and ema != fp:
                problems.append('EMA frozen leaves differ from the params\' frozen leaves')
        if fp is not None:
            problems += frz.compare(fp, self.reference, self.first())
        rec = {'phase': phase, 'step': int(step), 'attempt': self.attempt, 'at_unix': time.time(),
               'seconds': round(time.monotonic() - started, 2), 'leaves': len(fp or {}),
               'digest': fp and frz.digest(fp), 'ema_digest': ema and frz.digest(ema),
               'equal_reference': fp == self.reference, 'problems': problems, 'fingerprint': fp}
        if self.log is not None:
            with self.log.open('a') as f:
                f.write(json.dumps(rec) + '\n')
        print('W1FRZ_FROZEN_CHECK ' + json.dumps({k: rec[k] for k in ('phase', 'step', 'digest', 'equal_reference',
                                                                       'problems', 'seconds')}), flush=True)
        if problems:
            raise RuntimeError('Frozen backbone check failed at %s %s: %s' % (phase, step, problems))
        return rec


def install(run):
    """Patch train_w1.make_train_config and install the frozen-leaf hooks; returns (freeze block, guard)."""
    block = frz.validate(run.get('freeze'))
    filt = frz.freeze_filter(block['spec'])
    guard = FrozenGuard(filt, block['reference'])
    original_make = tw.make_train_config

    def make_train_config(a, init_params):
        cfg = original_make(a, init_params)
        problems = frz.check_recipe(cfg, a.max_token_len)
        if problems:
            raise RuntimeError('train_w1 TrainConfig is not the W1 recipe: %s' % problems)
        cfg = dataclasses.replace(cfg, freeze_filter=filt)
        started = time.monotonic()
        split = frz.param_split(cfg.model, cfg.freeze_filter)
        problems = frz.check_split(split, block['expected_split'])
        rec = {'version': VERSION, 'spec': block['spec'], 'filter': frz.FILTER_TEXT, 'problems': problems,
               'seconds': round(time.monotonic() - started, 1), 'frozen': split['frozen'], 'trainable': split['trainable'],
               'parts': split['parts'], 'frozen_paths_sha256': split['frozen_paths_sha256'],
               'trainable_filter': repr(cfg.trainable_filter)[:400], 'lr_schedule': dataclasses.asdict(cfg.lr_schedule),
               'optimizer': dataclasses.asdict(cfg.optimizer), 'ema_decay': cfg.ema_decay}
        a.attempt_dir.mkdir(parents=True, exist_ok=True)
        (a.attempt_dir / 'w1frz-freeze.json').write_text(json.dumps(rec, indent=2) + '\n')
        if problems:
            raise RuntimeError('Frozen / trainable split differs from the prepared one: %s' % problems[:4])
        guard.log, guard.attempt = a.run_dir / 'frozen-check.jsonl', a.attempt
        print('W1FRZ_FREEZE_PASS ' + json.dumps({'frozen': split['frozen'], 'trainable': split['trainable'],
                                                 'seconds': rec['seconds']}), flush=True)
        return cfg

    tw.make_train_config = make_train_config

    import openpi.training.checkpoints as checkpoints
    import train_posttrain
    original_save, original_restore = checkpoints.save_state, checkpoints.restore_state

    def save_state(checkpoint_manager, state, data_loader, step):
        original_save(checkpoint_manager, state, data_loader, step)
        guard.check(state, 'save', step)

    def restore_state(checkpoint_manager, state, data_loader, step=None):
        restored = original_restore(checkpoint_manager, state, data_loader, step)
        guard.check(restored, 'restore', int(restored.step))
        return restored

    checkpoints.save_state, checkpoints.restore_state = save_state, restore_state
    original_wrap = train_posttrain.wrap_metrics_initializer

    def wrap_metrics_initializer(native, wandb, record_metrics):
        original_wrap(native, wandb, record_metrics)
        native_init = native.init_train_state

        def init_train_state(config, init_rng, mesh, *, resume):
            state, state_sharding = native_init(config, init_rng, mesh, resume=resume)
            if not resume:  # resumed attempts: the restored state is checked by restore_state above
                guard.check(state, 'init', 0)
            return state, state_sharding

        native.init_train_state = init_train_state

    train_posttrain.wrap_metrics_initializer = wrap_metrics_initializer

    def uninstall():  # CPU checks only (several configurations run in one process)
        tw.make_train_config = original_make
        checkpoints.save_state, checkpoints.restore_state = original_save, original_restore
        train_posttrain.wrap_metrics_initializer = original_wrap

    guard.uninstall = uninstall
    return block, guard


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    run = run_config(argv)
    block, _ = install(run)
    entry = {'version': VERSION, 'run_id': run.get('run_id'), 'condition': run.get('condition'),
             'factor': (run.get('w1frz') or {}).get('factor'), 'freeze_spec': block['spec'],
             'freeze_version': block['version'], 'filter': frz.FILTER_TEXT,
             'expected_frozen': block['expected_split']['frozen'], 'expected_trainable': block['expected_split']['trainable'],
             'reference_digest': frz.digest(block['reference']),
             'code_sha256': {n: sha(HERE / n) for n in CODE}, 'train_w1_sha256': sha(Path(tw.__file__))}
    print('W1FRZ_TRAIN_ENTRY ' + json.dumps(entry), flush=True)
    attempt = argparse.ArgumentParser(add_help=False)
    attempt.add_argument('--attempt-dir', type=Path)
    known, _ = attempt.parse_known_args(argv)
    if known.attempt_dir is not None:
        known.attempt_dir.mkdir(parents=True, exist_ok=True)
        (known.attempt_dir / 'w1frz-entry.json').write_text(json.dumps(entry, indent=2) + '\n')
    tw.main(argv)


if __name__ == '__main__':
    main()
