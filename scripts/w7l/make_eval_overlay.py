#!/usr/bin/env python3
"""Build the W7L (E1) evaluation overlay: additive patches of five live scripts/w1 eval files (2026-10-16).

The eval server, policy check and RoboMME runner are shared code (scripts/w1) and are not edited in place. The W7L eval
bundles (build_w7l_eval_bundle.py: pi0.5 w1-eval-bundle-w7l-v2, GR00T w1-eval-bundle-g16w7l-v1) ship patched copies
instead, made here from the live sources by exact, anchored insertions (each anchor must occur exactly once; nothing is
removed or reworded), as scripts/w4/make_eval_overlay.py did for the nocoord conditions:

  w1_data.py           SLUGS gains the six E1 conditions (canonical_condition knows them; fixture builder, server)
  w1_policy.py         FIELDS: the six conditions use the I+PM / N template [progress, memory] (server template audit,
                       warm-up prompt)
  robomme_context.py   imports w7l_text (staged next to it with caption_slots.py, s2_padding.py and w7l-tables/),
                       ALL_CONDITIONS gains the six, render_prompt renders them: base = the I+PM prompt or the N prompt
                       (null_prompt, as condition N), then w7l_text.transform with the runtime of w7l-tables/ (the
                       bundle's model family: lookup tables, padding blocks, family tokenizer)
  robomme_eval_w1.py   --condition accepts the six; they load the PaliGemma counter (--tokenizer / --pylib, as N); the
                       N-based ones read the N null_template from --null-spec, by default the staged donor manifest
                       (<code>/../donor/robomme/manifest.json = the W7L release manifest); every chunk's w7l_text source
                       is recorded in the episode record (context.w7l.chunk_source, with the runtime's sha256s)
  w1_policy_check.py   (pi0.5 bundle only; v2 of 2026-10-16) the no-weights check's over-budget prompt (fixture prompt +
                       300 x ' pick') is not over a 1,032-token budget for the short conditions (I+PM, x2, x4), so the
                       check -- which every eval shard's probe.sh runs before serving -- failed 'overlong_prompt_refused'
                       (verify of w1-eval-bundle-w7l-v1). Inserted after that line: when max_token_len > 256, append
                       max_token_len more ' pick' tokens, so the prompt is over budget again; budgets <= 256 unchanged

Output: scripts/w7l/eval_overlay/<file> and OVERLAY.json (sha256 of every live source and every output, the patch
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
sys.path.insert(0, str(HERE))
import w7l_text  # noqa: E402

NOTE = 'W7L E1 (2026-10-16, eval overlay of scripts/w7l, scripts/w7l/make_eval_overlay.py)'
CONDS = tuple(w7l_text.W7L_CONDITIONS)
SLUGS = dict(w7l_text.SLUGS)

PATCHES = {
    'w1_data.py': [(
        "SLUGS.update({'D0': 'D0', 'D25': 'D25', 'D50': 'D50', 'D100': 'D100', 'C': 'C', 'C+PM': 'CPM', 'I+PM-KV': 'IPMKV'})\n",
        "# %s: Dense x2/x4 and the\n"
        "# ~1,024-token padded conditions (scripts/w7l/w7l_text.py; release datasets/w7l-robomme-text-20261016). Additive.\n"
        "SLUGS.update(%r)\n" % (NOTE, SLUGS))],
    'w1_policy.py': [(
        "SUBGOAL_LINE_W2 = {('robocasa', 'C'): 'subtask', ('robocasa', 'C+PM'): 'subtask'}\n",
        "# %s: the six E1 conditions keep\n"
        "# the I+PM / N template (progress / memory lines, parsed by w1_data.split_prompt); only the line texts differ. Additive.\n"
        "FIELDS.update({c: ['progress', 'memory'] for c in %r})\n" % (NOTE, CONDS))],
    'robomme_context.py': [
        ("ALL_CONDITIONS = CONDITIONS + NEW_CONDITIONS\n",
         "# %s: w7l_text.py,\n"
         "# caption_slots.py, s2_padding.py and w7l-tables/ are staged next to this file. Additive: the conditions above are\n"
         "# unchanged.\n"
         "import w7l_text as _w7l_text  # noqa: E402\n"
         "W7L_CONDITIONS = _w7l_text.W7L_CONDITIONS\n"
         "W7L_N_BASED = _w7l_text.N_BASED\n"
         "ALL_CONDITIONS = ALL_CONDITIONS + W7L_CONDITIONS\n"
         "_W7L_RUNTIME = []\n"
         "\n"
         "\n"
         "def w7l_runtime(counter=None):\n"
         "    \"\"\"The W7L text runtime (lookup tables, padding blocks, family counter) of w7l-tables/ next to this file.\"\"\"\n"
         "    if not _W7L_RUNTIME:\n"
         "        import os\n"
         "        _W7L_RUNTIME.append(_w7l_text.Runtime(os.path.join(os.path.dirname(os.path.abspath(__file__)),\n"
         "                                                           _w7l_text.TABLES_DIR), getattr(counter, 'sp', None)))\n"
         "    return _W7L_RUNTIME[0]\n" % NOTE),
        ("    if condition == KV_CONDITION:\n        return kv_prompt(instruction, progress, memory)\n",
         "    if condition in W7L_CONDITIONS:  # W7L E1 (eval overlay): the w7l_text function the release builder used\n"
         "        if condition in W7L_N_BASED and (counter is None or null_spec is None):\n"
         "            raise ValueError(\"condition %s needs a PaliGemma token counter and the task's null_template spec\"\n"
         "                             % condition)\n"
         "        base = (null_prompt(instruction, null_spec, counter) if condition in W7L_N_BASED\n"
         "                else pm_prompt(instruction, progress, memory))\n"
         "        return w7l_runtime(counter).render(condition, base, task)\n")],
    'robomme_eval_w1.py': [
        ('"D0", "D25", "D50", "D100", "C", "C+PM", "I+PM-KV"], default=None,',
         '%s,  # W7L E1 (eval overlay of scripts/w7l)\n'
         '                                            ' % ', '.join('"%s"' % c for c in CONDS)),
        ('    needs_tokenizer = args.condition == "N" or args.condition in dose_conditions or args.condition == "C+PM"\n',
         '    needs_tokenizer = needs_tokenizer or args.condition in getattr(ctxmod, "W7L_CONDITIONS", ())  # W7L E1 (eval overlay)\n'),
        ('    if args.condition == "N" or args.condition in dose_conditions:\n        if not args.null_spec:\n',
         '    if args.condition in getattr(ctxmod, "W7L_N_BASED", ()):  # W7L E1 (eval overlay): N + padding block\n'
         '        if not args.null_spec:  # default: the staged donor manifest (the W7L release\'s, with the N null_template)\n'
         '            _donor = (pathlib.Path(args.context_dir or pathlib.Path(__file__).resolve().parent).parent / "donor" /\n'
         '                      "robomme" / "manifest.json")\n'
         '            if _donor.is_file():\n'
         '                args.null_spec = str(_donor)\n'
         '        if not args.null_spec:\n'
         '            raise SystemExit("--condition %s needs --null-spec (release manifest.json with null_template)"\n'
         '                             % args.condition)\n'
         '        _spec = json.loads(pathlib.Path(args.null_spec).read_text())\n'
         '        null_specs = _spec.get("null_template", _spec)\n'),
        ('    chunk_prompts, chunk_fields, step_fields, chunk_guard, step_subgoal = [], [], [], [], []\n',
         '    chunk_w7l_source = []  # W7L E1 (eval overlay): the w7l_text source of every chunk prompt\n'),
        ('                    chunk_fields.append((progress, memory))\n',
         '                    if args.condition in getattr(ctxmod, "W7L_CONDITIONS", ()):  # W7L E1 (eval overlay)\n'
         '                        chunk_w7l_source.append(ctxmod.w7l_runtime().last_source)\n'),
        ('                          "chunk_guard": chunk_guard if args.condition == "C+PM" else None}\n',
         '        if args.condition in getattr(ctxmod, "W7L_CONDITIONS", ()):  # W7L E1 (eval overlay)\n'
         '            rec["context"]["w7l"] = {"chunk_source": chunk_w7l_source, "runtime": ctxmod.w7l_runtime().describe()}\n')],
    'w1_policy_check.py': [(
        "    long_prompt[0] = long_prompt[0] + ' pick' * 300\n",
        "    if adapter.max_token_len > 256:  # W7L E1 (eval overlay): 300 more tokens are not over a 1,032 budget\n"
        "        long_prompt[0] = long_prompt[0] + ' pick' * adapter.max_token_len\n")],
}
# insertion position: after the anchor (True) or before it (False)
AFTER = {('w1_data.py', 0): True, ('w1_policy.py', 0): True, ('robomme_context.py', 0): True,
         ('robomme_context.py', 1): True, ('robomme_eval_w1.py', 0): False, ('robomme_eval_w1.py', 1): True,
         ('robomme_eval_w1.py', 2): False, ('robomme_eval_w1.py', 3): True, ('robomme_eval_w1.py', 4): True,
         ('robomme_eval_w1.py', 5): True, ('w1_policy_check.py', 0): True}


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
        new = patched(name, src)
        compile(new, name, 'exec')
        out[name] = (src, new)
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
           'conditions': list(CONDS), 'slugs': SLUGS, 'files': {}}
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
