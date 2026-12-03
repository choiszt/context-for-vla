#!/usr/bin/env python3
"""Build the W4 nocoord evaluation overlay: additive patches of four live scripts/w1 eval files (2026-10-03).

The eval server, policy check and RoboMME runner are shared code (scripts/w1) and are not edited in place. The W4
nocoord eval bundle (build_w4_eval_bundle.py) ships patched copies instead, made here from the live sources by exact,
anchored insertions (each anchor must occur exactly once; nothing is removed or reworded):

  w1_data.py           SLUGS gains I+PM-nc -> IPMnc, I+M-nc -> IMnc (canonical_condition knows the two names)
  w1_policy.py         FIELDS gains I+PM-nc -> [progress, memory], I+M-nc -> [memory] (server template audit, warm-up,
                       wrong-context donor lines)
  robomme_context.py   imports w4_nocoord (staged next to it), ALL_CONDITIONS gains the two names, render_prompt
                       renders them with w4_nocoord.nocoord_prompt
  robomme_eval_w1.py   --condition accepts the two names

Output: scripts/w4/eval_overlay/<file> and OVERLAY.json (sha256 of every live source and every output, the patch
texts). --check verifies an existing overlay against the current live sources without writing.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
W1 = HERE.parent / 'w1'
OUT = HERE / 'eval_overlay'
NOTE = 'W4 nocoord (2026-10-03, eval overlay of scripts/w4, scripts/w4/make_eval_overlay.py)'

PATCHES = {
    'w1_data.py': [(
        "SLUGS.update({'D0': 'D0', 'D25': 'D25', 'D50': 'D50', 'D100': 'D100', 'C': 'C', 'C+PM': 'CPM', 'I+PM-KV': 'IPMKV'})\n",
        "# %s: RoboMME memory without image coordinates, conditions\n"
        "# I+PM-nc / I+M-nc (scripts/w4/w4_nocoord.py; release datasets/w4-robomme-nocoord-20261003). Additive.\n"
        "SLUGS.update({'I+PM-nc': 'IPMnc', 'I+M-nc': 'IMnc'})\n" % NOTE)],
    'w1_policy.py': [(
        "SUBGOAL_LINE_W2 = {('robocasa', 'C'): 'subtask', ('robocasa', 'C+PM'): 'subtask'}\n",
        "# %s: I+PM-nc / I+M-nc use the I+PM / I+M\n"
        "# template (progress / memory lines, parsed by w1_data.split_prompt); only the memory text differs. Additive.\n"
        "FIELDS.update({'I+PM-nc': ['progress', 'memory'], 'I+M-nc': ['memory']})\n" % NOTE)],
    'robomme_context.py': [
        ("ALL_CONDITIONS = CONDITIONS + NEW_CONDITIONS\n",
         "# %s: RoboMME memory without image\n"
         "# coordinates (w4_nocoord.py is staged next to this file). Additive: the conditions above are unchanged.\n"
         "import w4_nocoord as _w4_nocoord  # noqa: E402\n"
         "NOCOORD_CONDITIONS = _w4_nocoord.NOCOORD_CONDITIONS\n"
         "ALL_CONDITIONS = ALL_CONDITIONS + NOCOORD_CONDITIONS\n" % NOTE),
        ("    if condition == KV_CONDITION:\n        return kv_prompt(instruction, progress, memory)\n",
         "    if condition in NOCOORD_CONDITIONS:  # W4 nocoord (eval overlay): the same function the release builder used\n"
         "        return _w4_nocoord.nocoord_prompt(condition, instruction, progress, memory)\n")],
    'robomme_eval_w1.py': [(
        '"D0", "D25", "D50", "D100", "C", "C+PM", "I+PM-KV"], default=None,',
        '"I+PM-nc", "I+M-nc",  # W4 nocoord (eval overlay of scripts/w4)\n'
        '                                            ')],
}
# insertion position: after the anchor (True) or before it (False)
AFTER = {('w1_data.py', 0): True, ('w1_policy.py', 0): True, ('robomme_context.py', 0): True,
         ('robomme_context.py', 1): True, ('robomme_eval_w1.py', 0): False}


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def patched(name, text):
    for i, (anchor, insert) in enumerate(PATCHES[name]):
        if text.count(anchor) != 1:
            raise SystemExit('%s: anchor %d occurs %d times (live source changed? re-check the patch)'
                             % (name, i, text.count(anchor)))
        if AFTER[(name, i)]:
            text = text.replace(anchor, anchor + insert)
        else:
            text = text.replace(anchor, insert + anchor)
    return text


def build():
    out = {}
    for name in PATCHES:
        src = (W1 / name).read_text()
        out[name] = (src, patched(name, src))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--check', action='store_true', help='verify the existing overlay against the live sources')
    a = p.parse_args()
    files = build()
    if a.check:
        rec = json.loads((OUT / 'OVERLAY.json').read_text())
        problems = []
        for name, (src, new) in files.items():
            if rec['files'][name]['source_sha256'] != sha(src):
                problems.append('%s: live source changed since the overlay was made' % name)
            if (OUT / name).read_text() != new or rec['files'][name]['overlay_sha256'] != sha(new):
                problems.append('%s: overlay file differs from patch(live source)' % name)
        print(json.dumps({'ok': not problems, 'problems': problems}, indent=1))
        sys.exit(1 if problems else 0)
    OUT.mkdir(exist_ok=True)
    rec = {'at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'note': NOTE, 'source_dir': str(W1),
           'files': {}}
    for name, (src, new) in files.items():
        (OUT / name).write_text(new)
        rec['files'][name] = {'source_sha256': sha(src), 'overlay_sha256': sha(new),
                              'patches': [{'anchor': a_, 'insert': i_, 'after': AFTER[(name, k)]}
                                          for k, (a_, i_) in enumerate(PATCHES[name])]}
    (OUT / 'OVERLAY.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps({n: {k: v[:16] for k, v in r.items() if k.endswith('sha256')} for n, r in rec['files'].items()},
                     indent=1))


if __name__ == '__main__':
    main()
