#!/usr/bin/env python3
"""Build the LIBERO object-information / step / plan evaluation overlay: the ladder-v5 overlay (make_ladder_v5_overlay.PATCHES,
unchanged) plus the five new levels of ladder_text_objinfo.py (OB2 OB3 OB4) and ladder_text_stepplan.py (ST1 RP2), as one
anchored patch of the live scripts/run_ladder_eval.py (Context-for-VLA, 2026-10-27; the experiment record, the experiment record). The live
runner and the v5 overlay are never edited; an eval bundle ships this patched copy with ladder_text_objinfo.py,
ladder_text_stepplan.py, libero_appearance.json, objinfo_tasks.py, objinfo_state.py, objinfo_obs.py, w8_libero_state.py,
w8_libero_text.py and w8_libero_obs.py staged next to it. In this runner:
  * L4 / L5 / UPM / A1-A3 behave exactly as in the v5 overlay (observed annotations, datasets/ladder-20260926-v5);
  * ST1 / RP2 join the v5 levels: the episode's ObservedMemory is updated every env step and the chunk prompt is
    ladder_text_stepplan.render(level, instruction, the observed annotation of the frame) -- the training text of
    datasets/ladder-20260926-v6-objinfo, built by build_ladder_objinfo.py from the same annotation;
  * OB2 / OB3 / OB4 keep their own memory: every env step feeds objinfo_state.frame_record_obj (the frame record + the
    object record, read before any render) to objinfo_obs.ObjectMemory, and the chunk prompt is
    ladder_text_objinfo.render(level, instruction, memory.objects());
  * --conditions accepts the five levels (the default list stays the live runner's); the eval manifest lists them among the
    privileged conditions and hashes the staged modules.
Output scripts/w8/libero/eval_overlay_objinfo/run_ladder_eval.py + OVERLAY.json; --check verifies it against the live source and
the v5 patch list.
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
OUT = HERE / 'eval_overlay_objinfo'
NOTE = 'objinfo (2026-10-27, levels OB2 OB3 OB4 ST1 RP2; scripts/w8/libero/make_objinfo_overlay.py)'
STAGE = ['ladder_text_objinfo.py', 'ladder_text_stepplan.py', 'libero_appearance.json', 'objinfo_tasks.py', 'objinfo_state.py',
         'objinfo_obs.py', 'w8_libero_obs.py', 'w8_libero_state.py', 'w8_libero_text.py']
PATCHES = [   # applied after the v5 patches, to the v5-patched text
    ("V5_LEVELS = _w8_obs.LEVELS\n",
     "# %s: ST1 / RP2 render from the same\n"
     "# observed annotation as L5 (they join the v5 levels); OB2 / OB3 / OB4 render from their own observed-objects memory.\n"
     "import ladder_text_stepplan as _sp  # noqa: E402\n"
     "import ladder_text_objinfo as _ob  # noqa: E402\n"
     "import objinfo_state as _ob_state  # noqa: E402\n"
     "import objinfo_obs as _ob_obs  # noqa: E402\n"
     "V5_LEVELS = tuple(V5_LEVELS) + tuple(_sp.LEVELS)\n"
     "OB_LEVELS = tuple(_ob.LEVELS)\n" % NOTE, 'after'),
    ("def condition_text(condition, instruction, swap_instruction, annotation):\n",
     "    if condition in _sp.LEVELS:  # objinfo overlay: the step / plan text of the observed annotation\n"
     "        return _sp.render(condition, instruction, annotation)\n"
     "    if condition in OB_LEVELS:  # objinfo overlay: annotation = the objects observed so far [(ref, value now)]\n"
     "        return _ob.render(condition, instruction, annotation)\n", 'after'),
    ("        v5_emap = v5_mem = v5_frame = None  # ladder v5 overlay: the episode's observed-annotation memory\n",
     "        ob_emap = ob_omap = ob_mem = None  # objinfo overlay: the episode's observed-objects memory\n", 'after'),
    ("                v5_mem.update(v5_frame)\n",
     "            if condition in OB_LEVELS:  # objinfo overlay: one object-memory update per frame (frame `step`)\n"
     "                ob_emap = ob_emap or _w8_state.EntityMap(env)\n"
     "                ob_omap = ob_omap or _ob_state.ObjectMap(env, instruction)\n"
     "                ob_mem = ob_mem or _ob_obs.ObjectMemory(instruction)\n"
     "                ob_mem.update(_ob_state.frame_record_obj(env, obs, ob_emap, ob_omap))\n", 'after'),
    ("                if condition in V5_LEVELS:  # ladder v5 overlay: the observed annotation of this frame\n",
     "                if condition in OB_LEVELS:  # objinfo overlay: the objects observed so far, values of this frame\n"
     "                    annotation = ob_mem.objects()\n"
     "                elif condition in V5_LEVELS:  # ladder v5 overlay: the observed annotation of this frame\n", 'replace'),
    ("        'privileged_conditions': ['L4', 'L5', 'L5S', 'L5X', 'UPM', 'A1', 'A2', 'A3'],\n",
     "        'privileged_conditions': ['L4', 'L5', 'L5S', 'L5X', 'UPM', 'A1', 'A2', 'A3'] + list(_sp.LEVELS) + list(_ob.LEVELS),\n"
     "        'objinfo_text_version': _ob.VERSION,\n"
     "        'stepplan_text_version': _sp.VERSION,\n", 'replace'),
    ("                          root / 'egl_device_select.py') if p.is_file()},\n",
     "                          root / 'egl_device_select.py', root / 'ladder_text_objinfo.py',\n"
     "                          root / 'ladder_text_stepplan.py', root / 'libero_appearance.json', root / 'objinfo_tasks.py',\n"
     "                          root / 'objinfo_state.py', root / 'objinfo_obs.py', root / 'w8_libero_obs.py',\n"
     "                          root / 'w8_libero_state.py', root / 'w8_libero_text.py') if p.is_file()},\n", 'replace'),
    ("    p.add_argument('--conditions', nargs='+', default=list(CONDITIONS), choices=CONDITIONS)\n",
     "    p.add_argument('--conditions', nargs='+', default=list(CONDITIONS),\n"
     "                   choices=CONDITIONS + tuple(_sp.LEVELS) + tuple(_ob.LEVELS))\n", 'replace'),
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
    return apply(apply(src, V5.PATCHES, 'v5'), PATCHES, 'objinfo')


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
           'stage_next_to_runner': STAGE,
           'module_sha256': {n: sha((HERE / n).read_bytes()) for n in STAGE},
           'patches': [{'anchor': x, 'text': y, 'mode': m} for x, y, m in V5.PATCHES + PATCHES]}
    (OUT / 'OVERLAY.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps({k: v[:16] if k.endswith('sha256') and isinstance(v, str) else v for k, v in rec.items()
                      if k not in ('patches', 'module_sha256')}, indent=1))


if __name__ == '__main__':
    main()
