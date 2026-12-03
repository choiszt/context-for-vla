#!/usr/bin/env python3
"""Build the wave-w8 evaluation overlay: anchored patches of five live scripts/w1 eval files (Context-for-VLA, 2026-10-17;
project notes). The pattern of scripts/w7/make_w7_overlay.py: the shared scripts/w1 files
are never edited in place; a w8 eval bundle ships patched copies made here from the live sources (each anchor must occur
exactly once; insertions add text, the one replacement keeps the original line and only prefixes a branch).

  w1_data.py           SLUGS gains the w8 slugs
  w1_policy.py         FIELDS gains the w8 line keys; audit_prompt checks a w8 prompt with w8_text.split_lines (S0: any
                       subset of the condition's keys, in order, no empty value) instead of the W1 / W2 parsers
  w1_policy_check.py   the 'overlong prompt is refused' probe adds max_token_len more tokens when max_token_len > 256
                       (I-fact1k runs use 1032; the E1 overlay's fix, scripts/w7l/make_eval_overlay.py)
  robomme_context.py   imports w8_text / w8_state / w8_motion (staged next to it, with w8-tables/pad-1k.json);
                       w8_motion_step(ctx, info) updates the episode's C3 Tracker once per env step; w8_prompt_for(condition,
                       instruction, ctx, info) renders a w8 condition from the live frame (the first call of an episode
                       installs the segmentation hooks and renders the frame once, as the offline replay does at frame 0);
                       w8_all_for(...) renders every w8 text of the frame (online audit)
  robomme_eval_w1.py   --condition accepts the w8 names; at a chunk start a w8 condition is rendered by w8_prompt_for (one
                       `if` in front of the C+PM branch, which becomes `elif`); an I+Mot episode feeds every frame to the
                       motion tracker (w8_motion_step after each ctx.update(), at reset and after every env step);
                       --context-every-step also records context.step_w8 (every w8 text of every step) for the audit
Output: scripts/w8/eval_overlay/<file> + OVERLAY.json. --check verifies the overlay against the live sources.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import w8_text  # noqa: E402

W1 = HERE.parent / 'w1'
OUT = HERE / 'eval_overlay'
NOTE = 'w8 (2026-10-17, eval overlay of scripts/w8, scripts/w8/make_w8_overlay.py)'
W8_SLUGS = repr(dict(w8_text.SLUGS))
W8_FIELDS = repr(dict(w8_text.FIELDS))
NAMES = ', '.join('"%s"' % c for c in w8_text.W8_CONDITIONS)
STEP_W8 = 'step_w8.append(ctxmod.w8_all_for(prompt, ctx, last_info) if hasattr(ctxmod, "w8_all_for") else None)  # w8 overlay\n'

PATCHES = {
    'w1_data.py': [(
        "SLUGS.update({'D0': 'D0', 'D25': 'D25', 'D50': 'D50', 'D100': 'D100', 'C': 'C', 'C+PM': 'CPM', 'I+PM-KV': 'IPMKV'})\n",
        "# %s: the w8 conditions (C[0]+facts, the visible\n"
        "# state C10-C12 and its coordinate version, remaining plan, displacement, motion, ordinal subgoal). Additive.\n"
        "SLUGS.update(%s)\n" % (NOTE, W8_SLUGS), 'after')],
    'w1_policy.py': [
        ("SUBGOAL_LINE_W2 = {('robocasa', 'C'): 'subtask', ('robocasa', 'C+PM'): 'subtask'}\n",
         "# %s: the w8 conditions' line keys (S0: a line\n"
         "# without content is omitted, so a prompt may carry any subset in this order; audit_prompt checks it with\n"
         "# w8_text.split_lines). Additive.\n"
         "import w8_text as _w8_text  # noqa: E402\n"
         "FIELDS.update(%s)\n"
         "_W8_CONDITIONS = tuple(_w8_text.W8_CONDITIONS)\n\n\n"
         "def _w8_template_problems(condition, prompt):\n"
         "    try:\n"
         "        instruction, _ = _w8_text.split_lines(condition, prompt)\n"
         "    except ValueError as e:\n"
         "        return [str(e)]\n"
         "    return [] if instruction.strip() else ['empty instruction line']\n" % (NOTE, W8_FIELDS), 'after'),
        ("        parsed = (split_prompt_w2(prompt, self.env, SUBGOAL_LINE_W2.get((self.env, self.condition), 'subgoal'))\n",
         "        if self.condition in _W8_CONDITIONS:  # w8 overlay: S0 lines checked by w8_text.split_lines\n"
         "            tokens = wd.token_count(self.sp, prompt)\n"
         "            return {'condition': self.condition, 'tokens': tokens, 'max_token_len': self.max_token_len,\n"
         "                    'truncated': tokens > self.max_token_len,\n"
         "                    'template_problems': _w8_template_problems(self.condition, prompt)}\n", 'before')],
    'w1_policy_check.py': [
        ("    long_prompt[0] = long_prompt[0] + ' pick' * 300\n",
         "    if adapter.max_token_len > 256:  # w8 overlay (= the E1 fix): 300 words do not overflow a 1032-token budget\n"
         "        long_prompt[0] = long_prompt[0] + ' pick' * adapter.max_token_len\n", 'after')],
    'robomme_context.py': [
        ("ALL_CONDITIONS = CONDITIONS + NEW_CONDITIONS\n",
         "# %s: w8_text.py / w8_state.py and\n"
         "# w8-tables/pad-1k.json are staged next to this file. Additive: the conditions above are unchanged.\n"
         "import w8_text as _w8_text  # noqa: E402\n"
         "import w8_state as _w8_state  # noqa: E402\n"
         "import w8_motion as _w8_motion  # noqa: E402\n"
         "W8_CONDITIONS = _w8_text.W8_CONDITIONS\n"
         "W8_FRAME_CONDITIONS = _w8_text.FRAME_CONDITIONS\n"
         "W8_MOTION_CONDITIONS = _w8_text.MOTION_CONDITIONS\n"
         "ALL_CONDITIONS = ALL_CONDITIONS + W8_CONDITIONS\n"
         "_W8_PADS = None\n"
         "\n\n"
         "def _w8_pads():\n"
         "    global _W8_PADS\n"
         "    if _W8_PADS is None:\n"
         "        import json as _json\n"
         "        import os as _os\n"
         "        path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'w8-tables', 'pad-1k.json')\n"
         "        with open(path) as f:\n"
         "            _W8_PADS = _json.load(f)['blocks']\n"
         "    return _W8_PADS\n"
         "\n\n"
         "def _w8_frame(ctx, info):\n"
         "    \"\"\"w8 (eval overlay): (scene constants, frame record) of the live frame. The first call of an episode (frame 0,\n"
         "    the first chunk) installs the segmentation hooks and renders the frame once -- the offline replay's frame 0.\"\"\"\n"
         "    if getattr(ctx, '_w8_scene', None) is None:\n"
         "        _w8_state.install_hooks()\n"
         "        _w8_state.render_now(ctx.u)\n"
         "        ctx._w8_scene = _w8_state.scene_info(ctx)\n"
         "    return ctx._w8_scene, _w8_state.frame_record(ctx, info)\n"
         "\n\n"
         "def _w8_step_key(ctx, info):\n"
         "    v = getattr(ctx.u, 'elapsed_steps', None)\n"
         "    try:\n"
         "        return int(v.reshape(-1)[0]) if hasattr(v, 'reshape') else int(v)\n"
         "    except Exception:  # noqa: BLE001\n"
         "        return ('info', id(info))\n"
         "\n\n"
         "def w8_motion_step(ctx, info):\n"
         "    \"\"\"w8 (eval overlay): the episode's C3 motion tracker (w8_motion.Tracker) takes the live frame once per env\n"
         "    step -- the runner calls this after every ctx.update() of an I+Mot episode; a repeated call for the same step\n"
         "    returns the cached text -- and keeps that frame's motion text (the release builder's per-frame path).\"\"\"\n"
         "    key = _w8_step_key(ctx, info)\n"
         "    if getattr(ctx, '_w8_motion_key', None) == key and getattr(ctx, '_w8_motion_text', None) is not None:\n"
         "        return ctx._w8_motion_text\n"
         "    scene, frame = _w8_frame(ctx, info)\n"
         "    if getattr(ctx, '_w8_tracker', None) is None:\n"
         "        ctx._w8_tracker = _w8_motion.Tracker(scene)\n"
         "    ctx._w8_tracker.update(frame)\n"
         "    ctx._w8_motion_text = _w8_motion.motion_text(scene, frame, ctx._w8_tracker)\n"
         "    ctx._w8_motion_key = key\n"
         "    return ctx._w8_motion_text\n"
         "\n\n"
         "def w8_prompt_for(condition, instruction, ctx, info):\n"
         "    \"\"\"w8 (eval overlay): a w8 condition's prompt of the live frame (w8_text.w8_prompt, the release builder's\n"
         "    renderer).\"\"\"\n"
         "    if condition == 'I-fact1k':\n"
         "        return _w8_text.w8_prompt(condition, instruction, pads=_w8_pads(), task=ctx.task)\n"
         "    if condition == 'I+Mot':\n"
         "        return _w8_text.w8_prompt(condition, instruction, motion=w8_motion_step(ctx, info))\n"
         "    motion = w8_motion_step(ctx, info) if condition in W8_MOTION_CONDITIONS else None\n"
         "    scene, frame = _w8_frame(ctx, info)\n"
         "    return _w8_text.w8_prompt(condition, instruction, scene, frame, motion=motion)\n"
         "\n\n"
         "def w8_all_for(instruction, ctx, info):\n"
         "    \"\"\"w8 (eval overlay): every w8 text of the current frame (online audit, --context-every-step).\"\"\"\n"
         "    scene, frame = _w8_frame(ctx, info)\n"
         "    motion = w8_motion_step(ctx, info)\n"
         "    out = {c: _w8_text.w8_prompt(c, instruction, scene, frame,\n"
         "                                 motion=motion if c in W8_MOTION_CONDITIONS else None)\n"
         "           for c in W8_FRAME_CONDITIONS if c != 'I+Mot'}\n"
         "    out['I+Mot'] = _w8_text.w8_prompt('I+Mot', instruction, motion=motion)\n"
         "    out['I-fact1k'] = _w8_text.w8_prompt('I-fact1k', instruction, pads=_w8_pads(), task=ctx.task)\n"
         "    return out\n" % NOTE, 'after'),
        ("    if condition == KV_CONDITION:\n        return kv_prompt(instruction, progress, memory)\n",
         "    if condition in W8_CONDITIONS:  # w8 (eval overlay)\n"
         "        raise ValueError(\"condition %s needs the live frame: use w8_prompt_for(condition, instruction, ctx, info)\"\n"
         "                         % condition)\n", 'after')],
    'robomme_eval_w1.py': [
        ('"D0", "D25", "D50", "D100", "C", "C+PM", "I+PM-KV"], default=None,',
         NAMES + ',  # w8 (eval overlay of scripts/w8)\n'
         '                                            ', 'before'),
        ('    chunk_prompts, chunk_fields, step_fields, chunk_guard, step_subgoal = [], [], [], [], []\n',
         '    step_w8 = []  # w8 overlay: every w8 text of every step (--context-every-step), for the online audit\n', 'after'),
        ('            ctx = ctxmod.EpisodeContext(task, env)\n            ctx.update()\n',
         '            if args.condition in getattr(ctxmod, "W8_MOTION_CONDITIONS", ()):  # w8 overlay: per-step tracker\n'
         '                ctxmod.w8_motion_step(ctx, last_info)\n', 'after'),
        ('            if ctx is not None:\n                ctx.update()\n',
         '                if args.condition in getattr(ctxmod, "W8_MOTION_CONDITIONS", ()):  # w8 overlay: per-step tracker\n'
         '                    ctxmod.w8_motion_step(ctx, last_info)\n', 'after'),
        ('\n                step_subgoal.append(ctxmod.current_subgoal(last_info) if hasattr(ctxmod, "current_subgoal") else None)\n',
         '                ' + STEP_W8, 'after'),
        ('\n                    step_subgoal.append(ctxmod.current_subgoal(last_info) if hasattr(ctxmod, "current_subgoal") else None)\n',
         '                    ' + STEP_W8, 'after'),
        ('                    if args.condition == "C+PM":\n',
         '                    if args.condition in getattr(ctxmod, "W8_CONDITIONS", ()):  # w8 overlay: live frame\n'
         '                        chunk_prompt = ctxmod.w8_prompt_for(args.condition, prompt, ctx, last_info)\n'
         '                    elif args.condition == "C+PM":\n', 'replace'),
        ('                          "step_subgoal": step_subgoal if args.context_every_step else None,  # wave-2 only\n',
         '                          "step_w8": step_w8 if args.context_every_step else None,  # w8 overlay\n', 'after')],
}


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def patched(name, text):
    for i, (anchor, insert, mode) in enumerate(PATCHES[name]):
        if text.count(anchor) != 1:
            raise SystemExit('%s: anchor %d occurs %d times (live source changed? re-check the patch)'
                             % (name, i, text.count(anchor)))
        if mode == 'after':
            text = text.replace(anchor, anchor + insert)
        elif mode == 'before':
            text = text.replace(anchor, insert + anchor)
        elif mode == 'replace':
            text = text.replace(anchor, insert)
        else:
            raise SystemExit('unknown patch mode %r' % mode)
    return text


def build(source_dir=W1):
    out = {}
    for name in PATCHES:
        src = (source_dir / name).read_text()
        out[name] = (src, patched(name, src))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--check', action='store_true', help='verify the existing overlay against the live sources')
    p.add_argument('--source-dir', type=Path, default=W1, help='tests only: patch these sources instead of scripts/w1')
    p.add_argument('--out', type=Path, default=OUT, help='tests only')
    a = p.parse_args()
    files = build(a.source_dir)
    if a.check:
        rec = json.loads((a.out / 'OVERLAY.json').read_text())
        problems = []
        for name, (src, new) in files.items():
            if rec['files'][name]['source_sha256'] != sha(src):
                problems.append('%s: live source changed since the overlay was made' % name)
            if (a.out / name).read_text() != new or rec['files'][name]['overlay_sha256'] != sha(new):
                problems.append('%s: overlay file differs from patch(live source)' % name)
        print(json.dumps({'ok': not problems, 'problems': problems}, indent=1))
        sys.exit(1 if problems else 0)
    a.out.mkdir(exist_ok=True)
    rec = {'at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'note': NOTE, 'source_dir': str(a.source_dir),
           'w8_text_sha256': w8_text.module_sha256(), 'files': {}}
    for name, (src, new) in files.items():
        (a.out / name).write_text(new)
        rec['files'][name] = {'source_sha256': sha(src), 'overlay_sha256': sha(new),
                              'patches': [{'anchor': a_, 'text': i_, 'mode': m_} for a_, i_, m_ in PATCHES[name]]}
    (a.out / 'OVERLAY.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps({n: {k: v[:16] for k, v in r.items() if k.endswith('sha256')} for n, r in rec['files'].items()},
                     indent=1))


if __name__ == '__main__':
    main()
