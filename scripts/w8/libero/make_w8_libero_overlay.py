#!/usr/bin/env python3
"""Build the wave-w8 LIBERO evaluation overlay: an anchored patch of the live scripts/run_ladder_eval.py
(Context-for-VLA, 2026-10-17; project notes). The live runner is shared by the running LIBERO
evaluations and is never edited in place; a w8 LIBERO eval bundle ships this patched copy plus w8_libero_state.py /
w8_libero_text.py (/ w8_libero_motion.py), staged next to it. The patch:
  * CONDITIONS gains the w8 levels ST, STXY, MOT (so --conditions accepts them);
  * at a chunk start of a w8 level the runner builds the episode's entity map once (w8_libero_state.EntityMap), takes the
    frame record of the live env (w8_libero_state.frame_record: posttrain_context.produce + segmentation of the front and
    wrist cameras) and renders the prompt with w8_libero_text.render -- the functions the release builder rendered the
    training text with; the trace keeps the annotation as for the other state levels.
Output scripts/w8/libero/eval_overlay/run_ladder_eval.py + OVERLAY.json; --check verifies it against the live source.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent.parent / 'run_ladder_eval.py'
OUT = HERE / 'eval_overlay'
NOTE = 'w8 (2026-10-17, LIBERO eval overlay of scripts/w8/libero, make_w8_libero_overlay.py)'
PATCHES = [
    ("STATE_CONDITIONS = ('L4', 'L5', 'L5X', 'UPM', 'A1', 'A2', 'A3')\n",
     "# %s: segmentation-checked state levels and the\n"
     "# motion level, rendered from the live frame by w8_libero_state / w8_libero_text (staged next to this file).\n"
     "import w8_libero_state as _w8_state  # noqa: E402\n"
     "import w8_libero_text as _w8_text  # noqa: E402\n"
     "W8_LEVELS = ('ST', 'STXY', 'MOT')\n"
     "CONDITIONS = CONDITIONS + W8_LEVELS\n" % NOTE, 'after'),
    ("        frozen_annotation = None\n",
     "        w8_emap = None  # w8 overlay: the episode's entity map, built at its first w8 chunk\n", 'after'),
    ("                prompt = condition_text(condition, instruction, swap_instruction, annotation)\n",
     "                if condition in W8_LEVELS:  # w8 overlay: frame record of the live env\n"
     "                    produced = time.perf_counter()\n"
     "                    w8_emap = w8_emap or _w8_state.EntityMap(env)\n"
     "                    w8_record = _w8_state.frame_record(env, obs, w8_emap)\n"
     "                    annotation = w8_record['ann']\n"
     "                    prompt = _w8_text.render(condition, instruction, w8_record)\n"
     "                    row['producer_ms'] += (time.perf_counter() - produced) * 1000\n"
     "                else:\n"
     "                    prompt = condition_text(condition, instruction, swap_instruction, annotation)\n", 'replace'),
]


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def patched(text):
    for i, (anchor, insert, mode) in enumerate(PATCHES):
        if text.count(anchor) != 1:
            raise SystemExit('anchor %d occurs %d times (live source changed?)' % (i, text.count(anchor)))
        text = text.replace(anchor, anchor + insert if mode == 'after' else insert)
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    src = SOURCE.read_text()
    new = patched(src)
    if a.check:
        rec = json.loads((OUT / 'OVERLAY.json').read_text())
        ok = rec['source_sha256'] == sha(src) and (OUT / 'run_ladder_eval.py').read_text() == new
        print(json.dumps({'ok': ok}))
        sys.exit(0 if ok else 1)
    OUT.mkdir(exist_ok=True)
    (OUT / 'run_ladder_eval.py').write_text(new)
    rec = {'at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'note': NOTE, 'source': str(SOURCE),
           'source_sha256': sha(src), 'overlay_sha256': sha(new),
           'patches': [{'anchor': x, 'text': y, 'mode': m} for x, y, m in PATCHES]}
    (OUT / 'OVERLAY.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps({k: v[:16] if k.endswith('sha256') else v for k, v in rec.items() if k != 'patches'}, indent=1))


if __name__ == '__main__':
    main()
