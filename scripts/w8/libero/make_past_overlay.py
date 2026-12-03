#!/usr/bin/env python3
"""Build the LIBERO past-observation evaluation overlay: the objinfo overlay (make_ladder_v5_overlay.PATCHES then
make_objinfo_overlay.PATCHES, both unchanged) plus the level PAST of ladder_text_past.py (C[0,6]_F[P2]), as one anchored patch
of the live scripts/run_ladder_eval.py (Context-for-VLA, 2026-11-16; project notes). The live
runner and the v5 / objinfo overlays are never edited; an eval bundle ships this patched copy with ladder_text_past.py,
objinfo_tasks.py, objinfo_state.py, w8_libero_state.py and w8_libero_text.py staged next to it (plus the objinfo overlay's
modules: ladder_text_objinfo.py, ladder_text_stepplan.py, libero_appearance.json, objinfo_obs.py, w8_libero_obs.py). In this runner:
  * every level of the objinfo overlay behaves exactly as there;
  * PAST keeps its own memory: every env step feeds objinfo_state.frame_record_obj (the frame record + the object record, read
    before any render) to ladder_text_past.PastMemory, and the chunk prompt is ladder_text_past.render('PAST', instruction,
    memory.entries()) -- the training text of datasets/ladder-20260926-v8-past, built by build_ladder_past.py from the same
    memory over the replay records;
  * --conditions accepts PAST (the default list stays the live runner's); the eval manifest lists it among the privileged
    conditions, records past_text_version and hashes ladder_text_past.py.
Output scripts/w8/libero/eval_overlay_past/run_ladder_eval.py + OVERLAY.json; --check verifies it against the live source and the
v5 / objinfo patch lists.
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
import make_objinfo_overlay as MO  # noqa: E402

SOURCE = HERE.parent.parent / 'run_ladder_eval.py'
OUT = HERE / 'eval_overlay_past'
NOTE = 'past (2026-11-16, level PAST = C[0,6]_F[P2]; scripts/w8/libero/make_past_overlay.py)'
STAGE = list(MO.STAGE) + ['ladder_text_past.py']
PATCHES = [   # applied after the v5 and objinfo patches, to the objinfo-patched text
    ("OB_LEVELS = tuple(_ob.LEVELS)\n",
     "# %s: renders from its own\n"
     "# observed-history memory (ladder_text_past.PastMemory), fed the frame record + object record of every env step.\n"
     "import ladder_text_past as _past  # noqa: E402\n"
     "PAST_LEVELS = tuple(_past.LEVELS)\n" % NOTE, 'after'),
    ("def condition_text(condition, instruction, swap_instruction, annotation):\n",
     "    if condition in PAST_LEVELS:  # past overlay: annotation = PastMemory.entries() of this frame\n"
     "        return _past.render(condition, instruction, annotation)\n", 'after'),
    ("        ob_emap = ob_omap = ob_mem = None  # objinfo overlay: the episode's observed-objects memory\n",
     "        past_emap = past_omap = past_mem = None  # past overlay: the episode's observed-history memory\n", 'after'),
    ("                ob_mem.update(_ob_state.frame_record_obj(env, obs, ob_emap, ob_omap))\n",
     "            if condition in PAST_LEVELS:  # past overlay: one history-memory update per frame (frame `step`)\n"
     "                past_emap = past_emap or _w8_state.EntityMap(env)\n"
     "                past_omap = past_omap or _ob_state.ObjectMap(env, instruction)\n"
     "                past_mem = past_mem or _past.PastMemory(instruction)\n"
     "                past_mem.update(_ob_state.frame_record_obj(env, obs, past_emap, past_omap))\n", 'after'),
    ("                if condition in OB_LEVELS:  # objinfo overlay: the objects observed so far, values of this frame\n",
     "                if condition in PAST_LEVELS:  # past overlay: the entries observed so far (history)\n"
     "                    annotation = past_mem.entries()\n"
     "                elif condition in OB_LEVELS:  # objinfo overlay: the objects observed so far, values of this frame\n",
     'replace'),
    ("        'privileged_conditions': ['L4', 'L5', 'L5S', 'L5X', 'UPM', 'A1', 'A2', 'A3'] + list(_sp.LEVELS) + list(_ob.LEVELS),\n",
     "        'privileged_conditions': ['L4', 'L5', 'L5S', 'L5X', 'UPM', 'A1', 'A2', 'A3'] + list(_sp.LEVELS) + list(_ob.LEVELS)\n"
     "                                 + list(_past.LEVELS),\n"
     "        'past_text_version': _past.VERSION,\n", 'replace'),
    ("                          root / 'w8_libero_state.py', root / 'w8_libero_text.py') if p.is_file()},\n",
     "                          root / 'w8_libero_state.py', root / 'w8_libero_text.py',\n"
     "                          root / 'ladder_text_past.py') if p.is_file()},\n", 'replace'),
    ("                   choices=CONDITIONS + tuple(_sp.LEVELS) + tuple(_ob.LEVELS))\n",
     "                   choices=CONDITIONS + tuple(_sp.LEVELS) + tuple(_ob.LEVELS) + tuple(_past.LEVELS))\n", 'replace'),
]


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def patched(src):
    return MO.apply(MO.patched(src), PATCHES, 'past')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    src = SOURCE.read_text()
    new = patched(src)
    if a.check:
        rec = json.loads((OUT / 'OVERLAY.json').read_text())
        ob_out = (MO.OUT / 'run_ladder_eval.py').read_text()
        ok = (rec['source_sha256'] == sha(src) and (OUT / 'run_ladder_eval.py').read_text() == new
              and rec['v5_patches_sha256'] == sha(json.dumps(V5.PATCHES))
              and rec['objinfo_patches_sha256'] == sha(json.dumps(MO.PATCHES)) and MO.patched(src) == ob_out
              and all(rec['module_sha256'][n] == sha((HERE / n).read_bytes()) for n in STAGE))
        print(json.dumps({'ok': ok, 'overlay_sha256': sha(new)}))
        sys.exit(0 if ok else 1)
    OUT.mkdir(exist_ok=True)
    (OUT / 'run_ladder_eval.py').write_text(new)
    rec = {'at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'note': NOTE, 'source': str(SOURCE),
           'source_sha256': sha(src), 'overlay_sha256': sha(new),
           'objinfo_overlay': str(MO.OUT / 'run_ladder_eval.py'),
           'objinfo_overlay_sha256': sha((MO.OUT / 'run_ladder_eval.py').read_bytes()),
           'v5_patches_sha256': sha(json.dumps(V5.PATCHES)), 'objinfo_patches_sha256': sha(json.dumps(MO.PATCHES)),
           'stage_next_to_runner': STAGE,
           'module_sha256': {n: sha((HERE / n).read_bytes()) for n in STAGE},
           'patches': [{'anchor': x, 'text': y, 'mode': m} for x, y, m in V5.PATCHES + MO.PATCHES + PATCHES]}
    (OUT / 'OVERLAY.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps({k: v[:16] if k.endswith('sha256') and isinstance(v, str) else v for k, v in rec.items()
                      if k not in ('patches', 'module_sha256')}, indent=1))


if __name__ == '__main__':
    main()
