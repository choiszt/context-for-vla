#!/usr/bin/env python
"""GR00T N1.6 fine-tuning with the per-draw text mix (Context-for-VLA core wave 1, 2026-10-17; E4a / E4b / E6 for GR00T;
project notes). = launch_finetune_ctx.py (imported and run unchanged) after
groot_text_mix.install(); the structure of scripts/groot/launch_finetune_fd.py. Same CLI as launch_finetune_ctx.py plus:
  --text-mix-mode MODE         unk | wrong | mix4 (must equal run.json text_mix.mode)
  --text-mix-record PATH       run.json whose text_mix block (groot_text_mix.record) must agree with MODE / --language-key
  --text-mix-audit-dir DIR     optional: rank 0 also writes its per-kind count summary to DIR/<host>-<start>.json
Before training, rank 0 runs groot_text_mix.preflight on the staged dataset and refuses to train unless it passes
(torchrun then stops every rank). Each DataLoader worker appends one line per loaded shard (counts per kind) under
<output-dir>/context_vla_text_mix/; rank 0 sums them every 5 minutes and at exit (context_vla_text_mix.json).
"""
import datetime
import json
import os
from pathlib import Path
import socket
import sys

OPTIONS = ('--text-mix-mode', '--text-mix-record', '--text-mix-audit-dir')


def split_argv(argv):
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
    missing = [o for o in OPTIONS[:2] if o not in ours]
    if missing:
        raise SystemExit('launch_finetune_tm.py needs %s' % missing)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import groot_text_mix as gtm

    language_key = value_of(rest, '--language-key')
    dataset_path = value_of(rest, '--dataset-path')
    output_dir = value_of(rest, '--output-dir')
    seed = int(value_of(rest, '--seed', '42'))
    if not (language_key and dataset_path and output_dir):
        raise SystemExit('text mix needs --language-key, --dataset-path and --output-dir')
    run = json.loads(Path(ours['--text-mix-record']).read_text())
    rec = gtm.validate_record(run.get('text_mix'), mode=ours['--text-mix-mode'], language_key=language_key)
    out = Path(output_dir)
    config = gtm.make_config(rec, out / gtm.LOG_SUBDIR)
    rank = int(os.environ.get('RANK', '0'))
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        pre = gtm.preflight(dataset_path, config, seed)
        gtm.write_json(out / 'context_vla_text_mix_preflight.json', pre)
        audit = ours.get('--text-mix-audit-dir')
        tag = '%s-%s' % (socket.gethostname(), datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
        if audit:
            try:
                gtm.write_json(Path(audit) / ('%s-preflight.json' % tag), pre)
            except OSError as error:
                print('[context-vla] text mix: audit dir not writable: %r' % error, flush=True)
        print('[context-vla] text mix preflight:', json.dumps({k: pre[k] for k in (
            'pass', 'rows_checked', 'row_failures', 'decision_fractions', 'problems')}), flush=True)
        if not pre['pass']:
            raise SystemExit('text mix preflight failed: %s' % pre['problems'])
        outputs = [out / 'context_vla_text_mix.json'] + ([Path(audit) / ('%s.json' % tag)] if audit else [])
        gtm.start_auditor(config, outputs)
        gtm.write_json(out / 'context_vla_text_mix_config.json', {'config': config, 'record': rec, 'argv': sys.argv,
                                                                   'seed': seed, 'audit': [str(o) for o in outputs]})
    gtm.install(config)
    print('[context-vla] text mix installed (rank %d): mode %s, %s' % (rank, config['mode'], gtm.VERSION), flush=True)
    import launch_finetune_ctx
    launch_finetune_ctx.main(rest)


if __name__ == '__main__':
    main()
