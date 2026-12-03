#!/usr/bin/env python3
"""Build the S1j evaluation overlay: anchored patches of five live scripts/w1 eval files (Context-for-VLA, 2026-10-26;
the experiment record). The pattern of scripts/w8/make_w8_overlay.py: the shared scripts/w1 files are never edited in
place; an S1j eval bundle ships patched copies made here from the live sources (each anchor must occur exactly once;
every patch inserts text, nothing of the source is removed) plus scripts/s1j/robomme_s1j.py staged next to them.

  w1_data.py           SLUGS gains I+PM-J -> IPMJ
  w1_policy.py         FIELDS gains I+PM-J (progress, memory); audit_prompt checks an I+PM-J prompt with
                       robomme_s1j.template_problems (the strict decoder) instead of the line parsers of S0 / S1k;
                       10-27: the servers' fixed warm-up text passes (it refused the pi0.5 stub's warm-up)
  w1_policy_check.py   unchanged copy (its overlong-prompt probe lengthens line 0, the instruction, which S1j keeps)
  robomme_context.py   imports robomme_s1j; ALL_CONDITIONS gains I+PM-J; render_prompt renders it with
                       robomme_s1j.render(instruction, progress, memory) -- the W1 fields of EpisodeContext.fields(), the
                       same strings S0 (pm_prompt) and S1k (kv_prompt) are written from
  robomme_eval_w1.py   --condition accepts I+PM-J (rendered at every chunk start through render_prompt, like I+PM-KV)
Output: scripts/s1j/eval_overlay/<file> + robomme_s1j.py + OVERLAY.json. --check verifies the overlay against the live
sources.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import robomme_s1j as S  # noqa: E402

W1 = HERE.parent / 'w1'
OUT = HERE / 'eval_overlay'
NOTE = 'S1j (2026-10-26, eval overlay of scripts/s1j, scripts/s1j/make_s1j_overlay.py)'
COND, SLUG = S.CONDITION, S.SLUG

PATCHES = {
    'w1_data.py': [(
        "SLUGS.update({'D0': 'D0', 'D25': 'D25', 'D50': 'D50', 'D100': 'D100', 'C': 'C', 'C+PM': 'CPM', 'I+PM-KV': 'IPMKV'})\n",
        "# %s: C[0,5,6,7]_F[P2,S1j], the W1 progress /\n"
        "# memory as compact JSON with the fields of S1k (scripts/s1j/robomme_s1j.py). Additive.\n"
        "SLUGS.update({%r: %r})\n" % (NOTE, COND, SLUG), 'after')],
    'w1_policy.py': [
        ("SUBGOAL_LINE_W2 = {('robocasa', 'C'): 'subtask', ('robocasa', 'C+PM'): 'subtask'}\n",
         "# %s: I+PM-J carries the fields of S1k\n"
         "# (progress, memory) as one compact JSON line; audit_prompt checks it with the strict decoder\n"
         "# robomme_s1j.template_problems. Additive.\n"
         "import robomme_s1j as _s1j  # noqa: E402\n"
         "FIELDS.update({_s1j.CONDITION: ['progress', 'memory']})\n"
         "_S1J_CONDITIONS = (_s1j.CONDITION,)\n"
         "# 2026-10-27: the servers' own warm-up request (serve_w1_policy / serve_<family>_policy warmup_prompt: the W1\n"
         "# field lines with 'none' values, sent once before a server reports ready, never an episode prompt) passes\n"
         "_S1J_WARMUP = '\\n'.join(['warm up'] + ['%%s: none' %% f for f in FIELDS[_s1j.CONDITION]])\n\n\n"
         "def _s1j_template_problems(condition, prompt):\n"
         "    if prompt == _S1J_WARMUP:\n"
         "        return []\n"
         "    return _s1j.template_problems(prompt)\n" % NOTE, 'after'),
        ("        parsed = (split_prompt_w2(prompt, self.env, SUBGOAL_LINE_W2.get((self.env, self.condition), 'subgoal'))\n",
         "        if self.condition in _S1J_CONDITIONS:  # S1j overlay: the JSON line checked by robomme_s1j.decode\n"
         "            tokens = wd.token_count(self.sp, prompt)\n"
         "            return {'condition': self.condition, 'tokens': tokens, 'max_token_len': self.max_token_len,\n"
         "                    'truncated': tokens > self.max_token_len,\n"
         "                    'template_problems': _s1j_template_problems(self.condition, prompt)}\n", 'before')],
    'w1_policy_check.py': [],
    'robomme_context.py': [
        ("ALL_CONDITIONS = CONDITIONS + NEW_CONDITIONS\n",
         "# %s: robomme_s1j.py is staged next to\n"
         "# this file. Additive: the conditions above are unchanged.\n"
         "import robomme_s1j as _s1j  # noqa: E402\n"
         "S1J_CONDITIONS = (_s1j.CONDITION,)\n"
         "ALL_CONDITIONS = ALL_CONDITIONS + S1J_CONDITIONS\n" % NOTE, 'after'),
        ("    if condition == KV_CONDITION:\n        return kv_prompt(instruction, progress, memory)\n",
         "    if condition in S1J_CONDITIONS:  # S1j (eval overlay): S1k's fields as compact JSON\n"
         "        return _s1j.render(instruction, progress, memory)\n", 'after')],
    'robomme_eval_w1.py': [
        ('"D0", "D25", "D50", "D100", "C", "C+PM", "I+PM-KV"], default=None,',
         '"%s",  # S1j (eval overlay of scripts/s1j)\n'
         '                                            ' % COND, 'before')],
}
STAGED = ('robomme_s1j.py',)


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
        else:
            raise SystemExit('unknown patch mode %r' % mode)
    return text


def build(source_dir=W1):
    return {name: ((source_dir / name).read_text(), patched(name, (source_dir / name).read_text())) for name in PATCHES}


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
        for name in STAGED:
            if sha((a.out / name).read_bytes()) != sha((HERE / name).read_bytes()) or \
                    rec['staged'][name] != sha((HERE / name).read_bytes()):
                problems.append('%s: staged copy differs from scripts/s1j' % name)
        print(json.dumps({'ok': not problems, 'problems': problems}, indent=1))
        sys.exit(1 if problems else 0)
    a.out.mkdir(exist_ok=True)
    rec = {'at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'note': NOTE, 'source_dir': str(a.source_dir),
           'robomme_s1j_sha256': S.module_sha256(), 'condition': COND, 'slug': SLUG, 'files': {}, 'staged': {}}
    for name, (src, new) in files.items():
        (a.out / name).write_text(new)
        rec['files'][name] = {'source_sha256': sha(src), 'overlay_sha256': sha(new),
                              'patches': [{'anchor': a_, 'text': i_, 'mode': m_} for a_, i_, m_ in PATCHES[name]]}
    for name in STAGED:
        shutil.copyfile(HERE / name, a.out / name)
        rec['staged'][name] = sha((a.out / name).read_bytes())
    (a.out / 'OVERLAY.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps({n: {k: v[:16] for k, v in r.items() if k.endswith('sha256')} for n, r in rec['files'].items()},
                     indent=1))


if __name__ == '__main__':
    main()
