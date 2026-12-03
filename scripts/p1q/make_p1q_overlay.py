#!/usr/bin/env python3
"""Build the p1q evaluation overlay (Context-for-VLA, 2026-10-26; the experiment record): anchored patches of the
four w7 overlay files, which are themselves anchored patches of the live scripts/w1 eval files.

The pattern of scripts/w7/make_w7_overlay.py, one level up: the w7 overlay (scripts/w7/eval_overlay, the code/ of
w1-eval-bundle-w7s-v1 / g16w-v1 / hyw7s-v1, which serve C[0,6,7]_F[P1·2x2]) is first re-derived from the live scripts/w1
sources with make_w7_overlay.build() and must equal the files on disk byte for byte; then each file gets additive,
exactly-once-anchored insertions (no replacement):

  w1_data.py           SLUGS gains I+PM-g2 -> IPMg2 (p1q_text.SLUGS)
  w1_policy.py         FIELDS gains I+PM-g2 -> [progress, memory] (the I+PM template; the servers' audit_template and
                       the wrong probe's Donor read it)
  robomme_context.py   imports p1q_text (staged next to it, with w7_text / w7_spatial); I+PM-g2 joins W7_FRAME_CONDITIONS
                       and ALL_CONDITIONS; w7_prompt_for renders it from the live frame record with p1q_text.p1q_prompt
                       (the release builder's function) and every w7 condition as before; w7_all_for returns the w7
                       texts and the p1q text of the frame (online audit, --context-every-step)
  robomme_eval_w1.py   --condition accepts I+PM-g2 (the runner's existing W7_FRAME_CONDITIONS branch renders it at every
                       chunk start; with --context-every-step context.step_w7 carries it)
For the w7 conditions every function returns exactly what the w7 overlay returns (the rebound w7_prompt_for delegates to
the w7 one; w7_all_for renders the same w7_text calls on the same frame record).
Output: scripts/p1q/eval_overlay/<file> and OVERLAY.json (sha256 of every live source, every w7 overlay file and every
output; the patches). --check verifies an existing overlay against the current sources without writing.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
W7DIR = HERE.parent / 'w7'
sys.path.insert(0, str(W7DIR))
import make_w7_overlay as m7  # noqa: E402

W1 = HERE.parent / 'w1'
W7_OVERLAY = W7DIR / 'eval_overlay'
OUT = HERE / 'eval_overlay'
NOTE = 'p1q (2026-10-26, eval overlay of scripts/p1q, scripts/p1q/make_p1q_overlay.py)'

# (anchor in the w7 overlay file, inserted text): every insertion goes right after its anchor
PATCHES = {
    'w1_data.py': [(
        "W2_TEXT_CONDITIONS = W2_TEXT_CONDITIONS + ('G2',)\n",
        "# %s: C[0,5,6,7]_F[P1·2x2] = I+PM-g2\n"
        "# (the I+PM progress line + the I+M-g2 memory line; release datasets/p1q-robomme-pmg2-20261026). Additive.\n"
        "SLUGS.update({'I+PM-g2': 'IPMg2'})\n" % NOTE)],
    'w1_policy.py': [(
        "               'I+M-g2': ['memory'], 'G2': ['subgoal']})\n",
        "# %s: I+PM-g2 has the I+PM\n"
        "# template (progress, memory). Additive.\n"
        "FIELDS.update({'I+PM-g2': ['progress', 'memory']})\n" % NOTE)],
    'robomme_context.py': [(
        "    return {c: _w7_text.w7_prompt(c, instruction, frame) for c in W7_CONDITIONS}\n",
        "\n\n"
        "# %s: p1q_text.py is staged next\n"
        "# to this file. Additive: I+PM-g2 is rendered from the same live frame record by p1q_text.p1q_prompt (the release\n"
        "# builder's function); the w7 conditions are unchanged (the rebound w7_prompt_for delegates to the w7 one).\n"
        "import p1q_text as _p1q_text  # noqa: E402\n"
        "P1Q_CONDITIONS = _p1q_text.P1Q_CONDITIONS\n"
        "W7_FRAME_CONDITIONS = W7_FRAME_CONDITIONS + P1Q_CONDITIONS\n"
        "ALL_CONDITIONS = ALL_CONDITIONS + P1Q_CONDITIONS\n"
        "_w7_prompt_for_w7 = w7_prompt_for\n"
        "\n\n"
        "def w7_prompt_for(condition, instruction, ctx, info):\n"
        "    \"\"\"p1q (eval overlay): a p1q condition from the live frame record (p1q_text.p1q_prompt); every w7 condition as\n"
        "    in the w7 overlay (w7_text.w7_prompt).\"\"\"\n"
        "    if condition in P1Q_CONDITIONS:\n"
        "        return _p1q_text.p1q_prompt(condition, instruction, _w7_spatial.frame_record(ctx, info))\n"
        "    return _w7_prompt_for_w7(condition, instruction, ctx, info)\n"
        "\n\n"
        "def w7_all_for(instruction, ctx, info):\n"
        "    \"\"\"p1q (eval overlay): every w7 text and every p1q text of the current frame, from one frame record (online\n"
        "    audit, --context-every-step).\"\"\"\n"
        "    frame = _w7_spatial.frame_record(ctx, info)\n"
        "    out = {c: _w7_text.w7_prompt(c, instruction, frame) for c in W7_CONDITIONS}\n"
        "    out.update({c: _p1q_text.p1q_prompt(c, instruction, frame) for c in P1Q_CONDITIONS})\n"
        "    return out\n" % NOTE)],
    'robomme_eval_w1.py': [(
        '                                            "I+PM-unk", "I+M-ord", "I+M-met", "I+M-g2", "G2",  # w7 (eval overlay '
        'of scripts/w7)\n',
        '                                            "I+PM-g2",  # p1q (eval overlay of scripts/p1q)\n')],
}


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def patched(name, text):
    for i, (anchor, insert) in enumerate(PATCHES[name]):
        if text.count(anchor) != 1:
            raise SystemExit('%s: anchor %d occurs %d times (w7 overlay changed? re-check the patch)'
                             % (name, i, text.count(anchor)))
        text = text.replace(anchor, anchor + insert)
    return text


def build(source_dir=W1, w7_dir=W7_OVERLAY):
    """{name: (live source, w7 overlay text, p1q overlay text)}; refuses unless the w7 overlay on disk is exactly
    make_w7_overlay's patch of the live source."""
    w7 = m7.build(source_dir)
    out = {}
    for name in PATCHES:
        src, w7_text_ = w7[name]
        on_disk = (w7_dir / name).read_text()
        if on_disk != w7_text_:
            raise SystemExit('%s: scripts/w7/eval_overlay differs from make_w7_overlay(live source): the w7 overlay is '
                             'not current' % name)
        out[name] = (src, w7_text_, patched(name, w7_text_))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--check', action='store_true', help='verify the existing overlay against the current sources')
    p.add_argument('--source-dir', type=Path, default=W1, help='tests only: patch these sources instead of scripts/w1')
    p.add_argument('--out', type=Path, default=OUT, help='tests only')
    a = p.parse_args()
    files = build(a.source_dir)
    if a.check:
        rec = json.loads((a.out / 'OVERLAY.json').read_text())
        problems = []
        for name, (src, w7t, new) in files.items():
            if rec['files'][name]['source_sha256'] != sha(src):
                problems.append('%s: live source changed since the overlay was made' % name)
            if rec['files'][name]['w7_overlay_sha256'] != sha(w7t):
                problems.append('%s: w7 overlay changed since the overlay was made' % name)
            if (a.out / name).read_text() != new or rec['files'][name]['overlay_sha256'] != sha(new):
                problems.append('%s: overlay file differs from patch(w7 overlay)' % name)
        print(json.dumps({'ok': not problems, 'problems': problems}, indent=1))
        sys.exit(1 if problems else 0)
    a.out.mkdir(exist_ok=True)
    rec = {'at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'note': NOTE, 'source_dir': str(a.source_dir),
           'w7_overlay_dir': str(W7_OVERLAY), 'make_w7_overlay_sha256': sha((W7DIR / 'make_w7_overlay.py').read_bytes()),
           'files': {}}
    for name, (src, w7t, new) in files.items():
        (a.out / name).write_text(new)
        rec['files'][name] = {'source_sha256': sha(src), 'w7_overlay_sha256': sha(w7t), 'overlay_sha256': sha(new),
                              'patches': [{'anchor': a_, 'text': i_, 'mode': 'after'} for a_, i_ in PATCHES[name]]}
    (a.out / 'OVERLAY.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps({n: {k: v[:16] for k, v in r.items() if k.endswith('sha256')} for n, r in rec['files'].items()},
                     indent=1))


if __name__ == '__main__':
    main()
