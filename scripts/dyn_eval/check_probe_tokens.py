#!/usr/bin/env python3
"""Prompt lengths of the dyn1 probe texts against the training texts (Context-for-VLA, 2026-10-26). Policy runtime
python (sentencepiece); PaliGemma tokens counted as build_ladder_v5.counter() / the release token audit (the count the
π0.5 / GR00T / X-VLA / OFT LIBERO servers check against their budget; Hy's L5J / L5B are never served, its 128 cap).

Per task and format (L5 plain, L5J, L5B), from the donor library (every training frame's L5 fields): the longest
training text, and the longest text any probe can serve -- W / T (training frames themselves), FS / FP / FH (a field of
one frame with the other two fields of any other frame: every combination of the task's distinct field values), Z
(the frame's structure with every value 'none') and XV (render_false_state; bounded by the same combinations: its
facts are mirrored relations / flipped states / inverted progress and holding of the same goals). Cross-format texts
are training texts of the format runs (release token audit).
  policy/bin/python scripts/dyn_eval/check_probe_tokens.py --out logs/dyneval-20261026/probe-tokens.json
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
HERE = Path(__file__).resolve().parent
TOKENIZER = ROOT / 'cache/big_vision/paligemma_tokenizer.model'
FORMATS_MODULE = ROOT / 'scripts/w8/libero/ladder_text_formats.py'
CAPS = {'pi05': 200, 'groot': 200, 'xvla': 230, 'oft': 256}  # PaliGemma-token budgets the families' servers check


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--library', type=Path, default=HERE / 'assets/donor-library-v1.json.gz')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    spec = importlib.util.spec_from_file_location('ladder_text', str(HERE / 'ladder_text_dyn1.py'))
    lt = importlib.util.module_from_spec(spec)
    sys.modules['ladder_text'] = lt
    spec.loader.exec_module(lt)
    spec = importlib.util.spec_from_file_location('ladder_text_formats', str(FORMATS_MODULE))
    fm = importlib.util.module_from_spec(spec)
    sys.modules['ladder_text_formats'] = fm
    spec.loader.exec_module(fm)
    sys.path.insert(0, str(HERE))
    import libero_dyn_probes as P
    import sentencepiece
    sp = sentencepiece.SentencePieceProcessor(model_file=str(TOKENIZER))
    nl = len(sp.encode('\n'))
    cache = {}

    def count(text):
        if text not in cache:
            cache[text] = len(sp.encode(text.strip().replace('_', ' ').replace('\n', ' '), add_bos=True)) + nl
        return cache[text]

    def in_level(level, plain, ins):
        return plain if level == 'L5' else fm.render_facts(level, fm.decode('L5', plain))

    lib = P.DonorLibrary(a.library)
    out, worst = {}, {'L5': 0, 'L5J': 0, 'L5B': 0}
    for ins, task in sorted(lib.tasks.items()):
        frames = sorted({tuple(ids) for d in task['demos'] for ids in d['fields']})
        values = [sorted({f[i] for f in frames}) for i in range(3)]
        rec = {'distinct_fields': [len(v) for v in values]}
        for level in ('L5', 'L5J', 'L5B'):
            training = max(count(in_level(level, P.join_l5(ins, *lib.fields(f)), ins)) for f in frames)
            combos = [P.join_l5(ins, lib.strings['scene'][s], lib.strings['progress'][q], lib.strings['holding'][h])
                      for s in values[0] for q in values[1] for h in values[2]]
            combo = max(count(in_level(level, c, ins)) for c in combos)
            zero = max(count(P.none_text(P.join_l5(ins, *lib.fields(f)), ins)) if level == 'L5' else
                       count(P.none_format(level, fm.decode('L5', P.join_l5(ins, *lib.fields(f))))) for f in frames)
            rec[level] = {'training_max': training, 'probe_max': max(combo, zero), 'one_field_max': combo,
                          'none_max': zero}
            worst[level] = max(worst[level], training, combo, zero)
        out[ins] = rec
    report = {'caps': CAPS, 'max_tokens_any_probe_text': worst,
              'within_every_cap': all(v <= min(CAPS.values()) for v in worst.values()),
              'tasks_where_a_probe_exceeds_the_training_max': sorted(
                  '%s / %s' % (ins, lv) for ins, r in out.items() for lv in ('L5', 'L5J', 'L5B')
                  if r[lv]['probe_max'] > r[lv]['training_max']),
              'per_task': out}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'per_task'}, indent=1))
    sys.exit(0 if report['within_every_cap'] else 1)


if __name__ == '__main__':
    main()
