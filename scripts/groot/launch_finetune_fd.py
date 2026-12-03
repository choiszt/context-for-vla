#!/usr/bin/env python
"""GR00T N1.6 fine-tuning with whole-field dropout (Context-for-VLA, 2026-10-11; wave g16fd30, stage-1 closure P1-3;
project notes).

= launch_finetune_ctx.py (imported and run unchanged) after groot_field_dropout.install(). Same CLI as
launch_finetune_ctx.py, plus:
  --field-dropout-p P            probability that a sample draw gets the instruction-only prompt (0 < P < 1)
  --field-dropout-to-key KEY     annotation column served to a dropped sample (RoboCasa: annotation.human.cond_I)
  --field-dropout-record PATH    run.json whose field_dropout block (prepare_groot_runs.py --field-dropout) must agree
                                 with P, KEY and --language-key
  --field-dropout-audit-dir DIR  optional: rank 0 also writes its drop-count summary to DIR/<host>-<start>.json
Before training, rank 0 runs groot_field_dropout.preflight on the staged dataset (columns, prompt structure on 64
episodes, decision-rule rate) and refuses to train unless it passes (torchrun then stops every rank). During training each
DataLoader worker appends one line per loaded shard (samples, dropped) under <output-dir>/context_vla_field_dropout/;
rank 0 sums them every 5 minutes and at exit into <output-dir>/context_vla_field_dropout.json (and the audit dir).
Without this wrapper none of the dropout code runs: every other GR00T run calls launch_finetune_ctx.py directly.
"""
import datetime
import json
import os
from pathlib import Path
import socket
import sys

OPTIONS = ('--field-dropout-p', '--field-dropout-to-key', '--field-dropout-record', '--field-dropout-audit-dir')


def split_argv(argv):
    """(our options, the rest for launch_finetune_ctx.py); accepts '--opt value' and '--opt=value'."""
    ours, rest, i = {}, [], 0
    while i < len(argv):
        arg = argv[i]
        name = arg.split('=', 1)[0]
        if name in OPTIONS:
            if '=' in arg:
                ours[name] = arg.split('=', 1)[1]
            else:
                if i + 1 >= len(argv):
                    raise SystemExit('%s needs a value' % name)
                ours[name] = argv[i + 1]
                i += 1
        else:
            rest.append(arg)
        i += 1
    return ours, rest


def value_of(argv, name, default=None):
    for i, arg in enumerate(argv):
        if arg == name and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith(name + '='):
            return arg.split('=', 1)[1]
    return default


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ours, rest = split_argv(argv)
    missing = [o for o in OPTIONS[:3] if o not in ours]
    if missing:
        raise SystemExit('launch_finetune_fd.py needs %s (use launch_finetune_ctx.py for runs without dropout)' % missing)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import groot_field_dropout as gfd

    language_key = value_of(rest, '--language-key')
    dataset_path = value_of(rest, '--dataset-path')
    output_dir = value_of(rest, '--output-dir')
    seed = int(value_of(rest, '--seed', '42'))
    if not (language_key and dataset_path and output_dir):
        raise SystemExit('field dropout needs --language-key, --dataset-path and --output-dir')
    run = json.loads(Path(ours['--field-dropout-record']).read_text())
    rec = gfd.validate_record(run.get('field_dropout'), p=float(ours['--field-dropout-p']), language_key=language_key,
                              drop_language_key=ours['--field-dropout-to-key'])
    out = Path(output_dir)
    config = gfd.make_config(rec, out / gfd.LOG_SUBDIR)
    rank = int(os.environ.get('RANK', '0'))
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        pre = gfd.preflight(dataset_path, config, seed)
        gfd.write_json(out / 'context_vla_field_dropout_preflight.json', pre)
        audit = ours.get('--field-dropout-audit-dir')
        tag = '%s-%s' % (socket.gethostname(), datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
        if audit:
            try:
                gfd.write_json(Path(audit) / ('%s-preflight.json' % tag), pre)
            except OSError as error:
                print('[context-vla] field dropout: audit dir not writable: %r' % error, flush=True)
        print('[context-vla] field dropout preflight:', json.dumps({k: pre[k] for k in (
            'pass', 'rows_checked', 'rows_drop_is_first_line', 'field_names', 'decision_fraction', 'problems')}),
              flush=True)
        if not pre['pass']:
            raise SystemExit('field dropout preflight failed: %s' % pre['problems'])
        outputs = [out / 'context_vla_field_dropout.json'] + ([Path(audit) / ('%s.json' % tag)] if audit else [])
        gfd.start_auditor(config['log_dir'], outputs, config['p'])
        gfd.write_json(out / 'context_vla_field_dropout_config.json',
                       {'config': config, 'record': rec, 'argv': sys.argv, 'seed': seed, 'audit': [str(o) for o in outputs]})
    gfd.install(config)
    print('[context-vla] field dropout installed (rank %d): p=%s, %s -> %s, rule %s' % (
        rank, config['p'], config['language_key'], config['drop_language_key'], gfd.VERSION), flush=True)
    import launch_finetune_ctx
    launch_finetune_ctx.main(rest)


if __name__ == '__main__':
    main()
