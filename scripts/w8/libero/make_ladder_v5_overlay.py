#!/usr/bin/env python3
"""Build the ladder-v5 LIBERO evaluation overlay: an anchored patch of the live scripts/run_ladder_eval.py
(Context-for-VLA, 2026-10-18; observability fix of L4 / L5 / UPM / A1-A3, scripts/w8/libero/w8_libero_obs.py; ops record
project notes). The live runner is shared by running LIBERO evaluations and never edited in
place; a v5 LIBERO eval bundle ships this patched copy with w8_libero_state.py / w8_libero_text.py / w8_libero_obs.py
staged next to it. In this runner the six levels are always rendered from the observed annotation (the training text of
datasets/ladder-20260926-v5):
  * every frame of a v5-level episode (frame 0 after the settle steps, then after every env step) feeds
    w8_libero_state.frame_record (the corpus annotation + the segmentation of the two policy cameras) to the episode's
    w8_libero_obs.ObservedMemory -- the release builder's per-frame path;
  * at a chunk start the prompt is ladder_text.render of ObservedMemory.annotation(frame, eef_pos = the observation's
    gripper position as float32 = the release's state[:3], eef_select = the simulator's) instead of the current-oracle
    annotation.
Output scripts/w8/libero/eval_overlay_v5/run_ladder_eval.py + OVERLAY.json; --check verifies it against the live source.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent.parent / 'run_ladder_eval.py'
OUT = HERE / 'eval_overlay_v5'
NOTE = 'ladder v5 (2026-10-18, observed annotations; scripts/w8/libero/make_ladder_v5_overlay.py)'
PATCHES = [
    ("STATE_CONDITIONS = ('L4', 'L5', 'L5X', 'UPM', 'A1', 'A2', 'A3')\n",
     "# %s: L4 / L5 / UPM / A1-A3 from\n"
     "# the observed annotation (hidden goal entities at their last observed position), as datasets/ladder-20260926-v5.\n"
     "import numpy as _np_v5  # noqa: E402\n"
     "import w8_libero_state as _w8_state  # noqa: E402\n"
     "import w8_libero_obs as _w8_obs  # noqa: E402\n"
     "V5_LEVELS = _w8_obs.LEVELS\n" % NOTE, 'after'),
    ("        frozen_annotation = None\n",
     "        v5_emap = v5_mem = v5_frame = None  # ladder v5 overlay: the episode's observed-annotation memory\n", 'after'),
    ("            diagnostics.step = step\n",
     "            if condition in V5_LEVELS:  # ladder v5 overlay: one memory update per frame (frame `step`)\n"
     "                v5_emap = v5_emap or _w8_state.EntityMap(env)\n"
     "                v5_mem = v5_mem or _w8_obs.ObservedMemory(instruction)\n"
     "                v5_frame = _w8_state.frame_record(env, obs, v5_emap)\n"
     "                v5_mem.update(v5_frame)\n", 'after'),
    ("                if condition in STATE_CONDITIONS or (condition == 'L5S' and frozen_annotation is None):\n",
     "                if condition in V5_LEVELS:  # ladder v5 overlay: the observed annotation of this frame\n"
     "                    produced = time.perf_counter()\n"
     "                    annotation = v5_mem.annotation(\n"
     "                        v5_frame, [float(v) for v in _np_v5.asarray(obs['robot0_eef_pos'], dtype=_np_v5.float32)],\n"
     "                        v5_frame['eef_world'])\n"
     "                    row['producer_ms'] += (time.perf_counter() - produced) * 1000\n"
     "                elif condition in STATE_CONDITIONS or (condition == 'L5S' and frozen_annotation is None):\n",
     'replace'),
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
