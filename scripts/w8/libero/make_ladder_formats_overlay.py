#!/usr/bin/env python3
"""Build the LIBERO format-levels evaluation overlay: the ladder-v5 overlay (make_ladder_v5_overlay.PATCHES, unchanged)
plus the four format levels of ladder_text_formats.py, as one anchored patch of the live scripts/run_ladder_eval.py
(Context-for-VLA, 2026-10-26; the experiment record, the experiment record). The live runner and the v5 overlay are never
edited; a format eval bundle ships this patched copy with ladder_text_formats.py, w8_libero_state.py, w8_libero_text.py
and w8_libero_obs.py staged next to it (as the v5 bundles, scripts/core1/appx/build_appx_lib_v5_bundles.py, plus
ladder_text_formats.py). In this runner:
  * L4 / L5 / UPM / A1-A3 behave exactly as in the v5 overlay (observed annotations, datasets/ladder-20260926-v5);
  * L5J / L5B join the v5 levels: the episode's ObservedMemory is updated every env step and the chunk prompt is
    ladder_text_formats.render(level, instruction, the observed annotation of the frame) -- the training text of
    datasets/ladder-20260926-v6-formats, built by build_ladder_formats.py from the same annotation;
  * L3J / L3B are constant per task (ladder_text_formats.render without an annotation);
  * --conditions accepts the four levels (the default list stays the live runner's); the eval manifest lists L5J / L5B
    among the privileged conditions and hashes the four staged modules.
Output scripts/w8/libero/eval_overlay_formats/run_ladder_eval.py + OVERLAY.json; --check verifies it against the live
source and the v5 patch list.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_ladder_v5_overlay as V5  # noqa: E402

SOURCE = HERE.parent.parent / 'run_ladder_eval.py'
OUT = HERE / 'eval_overlay_formats'
NOTE = 'ladder formats (2026-10-26, S1j / S1b levels L5J L5B L3J L3B; scripts/w8/libero/make_ladder_formats_overlay.py)'
PATCHES = [   # applied after the v5 patches, to the v5-patched text
    ("V5_LEVELS = _w8_obs.LEVELS\n",
     "# %s: L5J / L5B render\n"
     "# from the same observed annotation as L5 (they join the v5 levels); L3J / L3B are constant per task.\n"
     "import ladder_text_formats as _fmt  # noqa: E402\n"
     "V5_LEVELS = tuple(V5_LEVELS) + tuple(_fmt.STATE_LEVELS)\n" % NOTE, 'after'),
    ("def condition_text(condition, instruction, swap_instruction, annotation):\n",
     "    if condition in _fmt.LEVELS:  # ladder formats overlay: JSON / BDDL-style texts of the same facts\n"
     "        return _fmt.render(condition, instruction, annotation)\n", 'after'),
    ("        'privileged_conditions': ['L4', 'L5', 'L5S', 'L5X', 'UPM', 'A1', 'A2', 'A3'],\n",
     "        'privileged_conditions': ['L4', 'L5', 'L5S', 'L5X', 'UPM', 'A1', 'A2', 'A3'] + list(_fmt.STATE_LEVELS),\n"
     "        'formats_text_version': _fmt.VERSION,\n", 'replace'),
    ("                          root / 'egl_device_select.py') if p.is_file()},\n",
     "                          root / 'egl_device_select.py', root / 'ladder_text_formats.py', root / 'w8_libero_obs.py',\n"
     "                          root / 'w8_libero_state.py', root / 'w8_libero_text.py') if p.is_file()},\n", 'replace'),
    ("    p.add_argument('--conditions', nargs='+', default=list(CONDITIONS), choices=CONDITIONS)\n",
     "    p.add_argument('--conditions', nargs='+', default=list(CONDITIONS), choices=CONDITIONS + tuple(_fmt.LEVELS))\n",
     'replace'),
]


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def apply(text, patches, label):
    for i, (anchor, insert, mode) in enumerate(patches):
        if text.count(anchor) != 1:
            raise SystemExit('%s anchor %d occurs %d times (source changed?)' % (label, i, text.count(anchor)))
        text = text.replace(anchor, anchor + insert if mode == 'after' else insert)
    return text


def patched(src):
    return apply(apply(src, V5.PATCHES, 'v5'), PATCHES, 'formats')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    src = SOURCE.read_text()
    new = patched(src)
    if a.check:
        rec = json.loads((OUT / 'OVERLAY.json').read_text())
        v5_out = (V5.OUT / 'run_ladder_eval.py').read_text()
        ok = (rec['source_sha256'] == sha(src) and (OUT / 'run_ladder_eval.py').read_text() == new
              and rec['v5_patches_sha256'] == sha(json.dumps(V5.PATCHES)) and apply(src, V5.PATCHES, 'v5') == v5_out)
        print(json.dumps({'ok': ok, 'overlay_sha256': sha(new)}))
        sys.exit(0 if ok else 1)
    OUT.mkdir(exist_ok=True)
    (OUT / 'run_ladder_eval.py').write_text(new)
    rec = {'at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'note': NOTE, 'source': str(SOURCE),
           'source_sha256': sha(src), 'overlay_sha256': sha(new),
           'v5_overlay': str(V5.OUT / 'run_ladder_eval.py'), 'v5_overlay_sha256': sha((V5.OUT / 'run_ladder_eval.py')
                                                                                    .read_bytes()),
           'v5_patches_sha256': sha(json.dumps(V5.PATCHES)),
           'stage_next_to_runner': ['ladder_text_formats.py', 'w8_libero_obs.py', 'w8_libero_state.py',
                                    'w8_libero_text.py'],
           'module_sha256': {n: sha((HERE / n).read_bytes()) for n in ('ladder_text_formats.py', 'w8_libero_obs.py',
                                                                       'w8_libero_state.py', 'w8_libero_text.py')},
           'patches': [{'anchor': x, 'text': y, 'mode': m} for x, y, m in V5.PATCHES + PATCHES]}
    (OUT / 'OVERLAY.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps({k: v[:16] if k.endswith('sha256') and isinstance(v, str) else v for k, v in rec.items()
                      if k not in ('patches', 'module_sha256')}, indent=1))


if __name__ == '__main__':
    main()
