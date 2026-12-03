#!/usr/bin/env python3
"""Slot templates and LLM rewrite requests for "same facts, longer text" (Context-for-VLA, 2026-10-11; dev host).

  python build_requests.py --env all --stage DIR          # build templates + request chunks under DIR (no placing)
  python build_requests.py --env all --stage DIR --place  # then copy DIR/requests/<env>/*.jsonl into the live
                                                          # $ROOT/runs/caption-gen-20261011/requests/<env>/ (.tmp + mv;
                                                          # never overwrites a placed chunk)
  python build_requests.py --env all --check-only         # parse and count only
  python build_requests.py --env all --chain --stage DIR  # 4x by chaining: 2x expansions of accepted 2x rewrites
                                                          # (from tables/<env>-x2.json); place with --place

For every condition table of the env (caption_slots.RELEASES; read-only: prompts-<cond>.json, .npy, episodes.json):
  1. parse every distinct prompt into units (caption_slots.prompt_units; exact round trip or the run stops),
  2. group units by template (field + skeleton): frequency in frames (from the .npy index) and prompt entries,
     tasks, distinct fills, example values, PaliGemma length statistics -> word targets ("rungs") for the rewrites,
  3. add templates the generators can emit but the release never shows (count singular/plural forms, list lengths,
     every RoboCasa item format, every LIBERO goal split), marked observed=false,
  4. write templates/<env>.json and requests/<env>/tpl1-<NNN>.jsonl: one request per template x length x style x rung,
     each asking for ONE rewrite (n samples), in the capgen row format of $ROOT/runs/caption-gen-20261011/README.md:
     {"id", "model": null, "messages", "max_tokens", "temperature", "seed", "n", "presence_penalty", "meta"}.
     "meta" (template, length, style, rung, target words) is copied into every result row by the capgen worker;
     "model" is ignored by that worker and left for dispatching the same rows to other models.
Run with a python that has numpy and sentencepiece (e.g. /tmp/context-vla-hyvla-20261004/venv/bin/python).
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import itertools
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import caption_slots as cs  # noqa: E402

OUT = cs.ROOT / 'runs/caption-gen-20261011'
TOKENS_PER_WORD = 1.25       # PaliGemma pieces per English word of the rewrites' own wording (estimate; selection
                             # uses real token counts)
N_SAMPLES = 2
TEMPERATURE = 0.7
PRESENCE_PENALTY = 0.0      # capgen default is 1.5; the slots must be copied verbatim, so no penalty on reuse
CHUNK_ROWS = 300             # capgen README: 100-500 rows per chunk, about 300 recommended
CALIBRATED = False
STYLE_TEXT = {
    's0': 'Plain descriptive sentences: give the facts an explicit subject and full verb phrases, like a factual log '
          'written in complete sentences (e.g. "the robot has ...", "... has been ...").',
    's1': 'Connective framing: wrap the facts in neutral framing and linking phrases such as "at this point", '
          '"so far", "as of now", "as it stands", "it is the case that", "as recorded".',
    's2': 'Formal status-report register, e.g. "it has been recorded that ...", "the current record shows that ...", '
          '"according to the record, ...".',
}

SYSTEM_PROMPT = """You rewrite short, machine-generated status notes of a robot so that they state exactly the same facts in more words. The longer notes are used to study how the length of a text affects a robot policy, so adding, dropping or changing any fact ruins the data.

You receive a TEMPLATE: a note in which every concrete value was replaced by a slot in curly braces, such as {n1}, {color1}, {pos1}, {obj1}. The request says what each slot stands for and gives real example values. A program later fills your rewrite with the same values.

Make the text longer only through fuller wording and neutral connective phrases: complete sentences with an explicit subject ("the robot has ..."), passive or descriptive forms of the same verb, and framing phrases such as "at this point", "so far", "as of now", "as recorded", "it is the case that", "as it stands".

Hard rules. A program checks every rewrite and discards it if any rule is broken.
1. Slots: copy every slot exactly, for example {n1}; each slot exactly once and in the same order as in the template. Never add, drop, repeat, rename or reorder slots, never write words inside the braces, and never write the example values instead of the slots.
2. No new facts. Do not add objects, places, body parts or tools; colours; numbers or number words (one, two, first, second, once, twice, both, all, each, every, several, only, last, total); directions or spatial words (left, right, top, bottom, front, back, side, near, far, above, below, over, under, behind, next to, inside, outside, around, away, toward); a time order between facts (then, after, before, first, finally, later, next) unless the template already has it; reasons, purposes, goals, success or failure, judgements (correctly, successfully, carefully), plans, advice, commands, predictions (should, must, need, will, try, you); and words about seeing, remembering or time (visible, seen, shown, remember, now, still, again, earlier, already) unless the template or the note type already implies them.
3. Keep every fact. Keep every content word of the template or use an exact synonym: the objects, verbs such as pressed, lifted, picked up, put down, placed, opened, closed, turned on, turned off, slid ... out / in, and words such as none or nothing. Never negate a stated fact, and never turn on into off, open into closed, picked up into put down, done into remaining, or the reverse.
4. Say each fact once: no restating, no "in other words", "that is to say", "namely", "again", "another", "same", "different".
5. The text must read correctly for every listed value. If the values of a slot already start with "the", do not put "the", "a" or "an" before that slot. If the values of a slot start with "in" or "on", do not put another preposition before it.
6. Plain English: one line per rewrite, no lists, no markdown, no quotation marks around the text, no labels such as "progress:" or "memory:", no final period.

Examples of acceptable rewrites (template -> rewrite):
- "pressed the button" -> "the robot has pressed the button"
- "lifted {n1} containers" -> "so far the robot has lifted {n1} containers"
- "the {color1} cube was hidden under the container now at {pos1}" -> "it is the case that the {color1} cube was hidden under the container that is now at {pos1}"
- "picked {obj1}" -> "the robot has picked up the {obj1}"
- "none" -> "nothing so far"

Examples of rejected rewrites (and the reason):
- "the robot has pressed the button again" (adds a repetition)
- "the robot lifted {n1} containers from the table" (adds the table)
- "the robot has lifted two containers" (drops the slot {n1}, adds a number word)
- "{pos1} is where the container hiding the {color1} cube stands now" (slot order changed)
- "the robot has not yet put down {n1} containers" (negates the fact)
- "the robot picked up the {obj1} and then put it down" (adds an action and a time order)
- "the robot lifted {n1} containers and should pick up the next one" (adds a plan)
- "the {color1} cube was hidden under the container now at {pos1}, in other words that container covers the {color1} cube" (repeats the fact and the slots)

Reply with the rewrite only: one line of plain text, without quotation marks, labels or explanations."""


def log(*a):
    print(*a, flush=True)


def stable_seed(text: str) -> int:
    return int(hashlib.sha1(text.encode()).hexdigest()[:8], 16) % (2 ** 31 - 1)


# ------------------------------------------------------------------------------------------ release scanning
def entry_tasks(env: str, idx: np.ndarray, episodes: list, n_entries: int) -> list:
    """Task(s) of every prompt entry (from the frame index and the episode frame ranges)."""
    tasks = [None] * n_entries
    key = 'task' if env != 'libero' else 'instruction'
    for e in episodes:
        for i in np.unique(idx[e['start']:e['end']]):
            i = int(i)
            t = e.get(key)
            if tasks[i] is None:
                tasks[i] = {t}
            else:
                tasks[i].add(t)
    return tasks


def scan_env(env: str) -> dict:
    episodes = cs.load_json(cs.ROOT / cs.EPISODES[env])
    templates = {}           # tid -> record
    conds = {}
    failures = []
    for cond, (stem, fields) in cs.RELEASES[env].items():
        jpath, npath = cs.ROOT / (stem + '.json'), cs.ROOT / (stem + '.npy')
        prompts = cs.load_json(jpath)
        idx = np.asarray(np.load(npath, mmap_mode='r'))
        frames = np.bincount(idx, minlength=len(prompts))
        tasks = entry_tasks(env, idx, episodes, len(prompts))
        units_per_entry = collections.Counter()
        for i, p in enumerate(prompts):
            try:
                instr, fu = cs.prompt_units(env, cond, p)
            except cs.ParseError as e:
                failures.append({'condition': cond, 'entry': i, 'error': str(e)[:300]})
                continue
            nunits = 0
            for f, units in fu:
                for u in units:
                    nunits += 1
                    tid = cs.template_id(env, u.field, u.skeleton)
                    rec = templates.get(tid)
                    if rec is None:
                        rec = templates[tid] = {
                            'id': tid, 'field': u.field, 'prompt_field': f, 'skeleton': u.skeleton,
                            'slots': cs.placeholders(u.skeleton), 'observed': True, 'frames': collections.Counter(),
                            'entries': collections.defaultdict(list), 'fills': collections.Counter(),
                            'tasks': collections.Counter()}
                    rec['frames'][cond] += int(frames[i])
                    if not rec['entries'][cond] or rec['entries'][cond][-1] != i:
                        rec['entries'][cond].append(i)
                    rec['fills'][u.values] += int(frames[i])
                    for t in (tasks[i] or ()):
                        rec['tasks'][t] += int(frames[i])
            units_per_entry[nunits] += 1
        conds[cond] = {'table': str(jpath.relative_to(cs.ROOT)), 'index': str(npath.relative_to(cs.ROOT)),
                       'sha256': cs.sha256_file(jpath), 'entries': len(prompts), 'frames': int(frames.sum()),
                       'fields': list(fields), 'units_per_entry': dict(sorted(units_per_entry.items()))}
        log('%s %s: %d entries, %d frames, %d parse failures so far, %d templates so far' % (
            env, cond, len(prompts), int(frames.sum()), len(failures), len(templates)))
    return {'templates': templates, 'conditions': conds, 'failures': failures}


# ------------------------------------------------------------------------------------- coverage (synthesized)
def _plural_forms(word):
    return [word, word + 's']


def synth_robomme() -> list:
    """(field, skeleton) the RoboMME generator can emit (robomme_context.EpisodeContext + w4_nocoord)."""
    out = [('progress', cs.NONE), ('memory', cs.NONE)]
    for k in (1, 2, 3):
        for forms in itertools.product(('cube', 'cubes'), repeat=k):
            out.append(('progress', 'put into the bin: ' + ', '.join(
                '{n%d} {color%d} %s' % (i + 1, i + 1, w) for i, w in enumerate(forms))))
    for t in ('time', 'times'):
        out += [('progress', 'the cube has reached the target {n1} %s' % t),
                ('progress', 'picked up the cube {n1} %s' % t), ('progress', 'placed it on the target {n1} %s' % t),
                ('progress', 'moved it over the right-side target {n1} %s' % t),
                ('progress', 'moved it over the left-side target {n1} %s' % t), ('progress', 'put it down {n1} %s' % t)]
    out += [('progress', 'picked up the cube'), ('progress', 'put it on the table'), ('progress', 'pressed the button'),
            ('progress', 'picked up the peg')]
    for w in ('button', 'container', 'highlighted cube', 'cube', 'move'):
        for f in _plural_forms(w):
            verb = {'button': 'pressed', 'container': 'lifted', 'highlighted cube': 'picked up', 'cube': 'put down',
                    'move': 'completed'}[w]
            out.append(('progress', '%s {n1} %s' % (verb, f)))
    for f in _plural_forms('container'):
        out.append(('progress', 'put down {n1} %s' % f))
    for coord in (True, False):
        at = ' now at {pos1}' if coord else ''
        out.append(('memory', 'the {color1} cube was hidden under the container' + at))
        for k in (1, 2, 3):
            out.append(('memory', 'highlighted cubes: ' + ', '.join(
                '{color%d} cube%s' % (i + 1, (' at {pos%d}' % (i + 1)) if coord else '') for i in range(k))))
        out.append(('memory', 'the {color1} cube picked up in the video' + (' is now at {pos1}' if coord else '')))
        out.append(('memory', 'the cube picked up in the video' + (' is now at {pos1}' if coord else '')))
        for before, after in [(1, 1), (2, 0), (1, 2), (2, 1), (3, 0), (1, 3), (2, 2), (3, 1), (4, 0)]:
            ev, p = [], 0
            for j in range(before + after + 1):
                if j == before:
                    ev.append('pressed the button')
                else:
                    p += 1
                    ev.append('placed the cube on the target' + ((' now at {pos%d}' % p) if coord else ''))
            out.append(('memory', 'in the video: ' + ', then '.join(ev)))
        out.append(('memory', 'in the video: picked up the peg%s by grasping the {end1} end, then inserted the peg '
                              'from the {side1} side of the box' % (' now at {pos1}' if coord else '')))
    for k in range(1, 9):
        out.append(('memory', cs.MME_PATTERN_PREFIX + ', '.join('{move%d}' % (i + 1) for i in range(k))))
        out.append(('memory', cs.MME_PATH_PREFIX + ', '.join('{side%d} target {turn%d}' % (i + 1, i + 1)
                                                             for i in range(k))))
    return out


RC_SKELETONS = [
    ('progress', cs.NONE), ('memory', cs.NONE),
    ('progress', '{n1} earlier steps'), ('progress', 'ran water at every spout position'),
    ('progress', 'turned on water'), ('progress', 'turned off water'),
    ('progress', 'turned on {burner1} burner'), ('progress', 'turned off {burner1} burner'),
    ('progress', 'pushed down {fixture1} lever'), ('progress', '{fixture1} lever popped up'),
    ('progress', 'slid {fixture1} {rack1} out'), ('progress', 'slid {fixture1} {rack1} in'),
    ('progress', 'water ran at spout {spouts1}'), ('progress', 'set {fixture1} timer'),
    ('progress', 'opened {fixture1}'), ('progress', 'closed {fixture1}'), ('progress', 'turned on {fixture1}'),
    ('progress', '{fixture1} turned off'), ('progress', 'put {obj1} {loc1}'), ('progress', 'picked {obj1}'),
    ('progress', '{obj1} touched {obj2} {dur1}'), ('progress', '{obj1} under water {dur1}'),
    ('progress', '{obj1} moved {loc1}'),
    ('memory', '{obj1} {loc1} (closed)'), ('memory', '{obj1} {loc1}'),
]


def synth_libero() -> list:
    sys.path.insert(0, str(cs.ROOT / 'scripts'))
    import ladder_text as lt
    out = [('scene', '{obj1} or {obj2} is outside the front image'), ('scene', '{obj1} is {rel1} {obj2}'),
           ('scene', '{obj1} is {state1}'), ('holding', 'nothing'), ('holding', '{obj1}'),
           ('holding', '{obj1}, {obj2}')]
    for instr, (_suite, _l1, _l2, goals) in lt.TASKS.items():
        kinds = ['goal' if len(g) == 3 else 'action' for g in goals]
        for mask in itertools.product((0, 1), repeat=len(goals)):
            for clause, want in (('done', 1), ('remaining', 0)):
                ks = [k for k, m in zip(kinds, mask) if m == want]
                if not ks:
                    out.append((clause, '%s - none' % clause))
                    continue
                cnt, sk = collections.Counter(), []
                for k in ks:
                    cnt[k] += 1
                    sk.append('{%s%d}' % (k, cnt[k]))
                out.append((clause, '%s - %s' % (clause, ', '.join(sk))))
    return list(dict.fromkeys(out))


def add_synthesized(env: str, templates: dict) -> int:
    synth = {'robomme': synth_robomme, 'libero': synth_libero, 'robocasa': lambda: list(RC_SKELETONS)}[env]()
    added = 0
    for field, sk in synth:
        tid = cs.template_id(env, field, sk)
        if tid in templates:
            continue
        prompt_field = field if field not in ('done', 'remaining') else 'progress'
        templates[tid] = {'id': tid, 'field': field, 'prompt_field': prompt_field, 'skeleton': sk,
                          'slots': cs.placeholders(sk), 'observed': False, 'frames': collections.Counter(),
                          'entries': collections.defaultdict(list), 'fills': collections.Counter(),
                          'tasks': collections.Counter()}
        added += 1
    return added


# ------------------------------------------------------------------------------------------ examples / lengths
def kind_value_pool(templates: dict) -> dict:
    pool = collections.defaultdict(collections.Counter)
    for rec in templates.values():
        for vals, n in rec['fills'].items():
            for name, v in zip(rec['slots'], vals):
                pool[cs.slot_kind(name)][v] += n
    return pool


def synthetic_fills(rec: dict, pool: dict, k: int = 5) -> list:
    """Fills for a template without observed values: the most frequent values of each slot kind, rotated."""
    per = []
    for name in rec['slots']:
        vals = [v for v, _ in pool[cs.slot_kind(name)].most_common(8)] or ['X']
        per.append(vals)
    out = []
    for j in range(k):
        out.append(tuple(v[(j + i) % len(v)] for i, v in enumerate(per)))
    return list(dict.fromkeys(out))


def length_targets(rec: dict, counter, pool: dict) -> dict:
    """Word targets per length: the template words a rewrite needs so that the FILLED rewrite has ratio * the filled
    original's PaliGemma tokens, over the template's fills (weighted by frames)."""
    fills = list(rec['fills'].items()) or [(f, 1) for f in synthetic_fills(rec, pool)]
    m = len(rec['slots'])
    words_tpl = len(cs.PH.sub('X', rec['skeleton']).split())
    rows = []
    for vals, w in fills:
        o = counter(cs.fill(rec['skeleton'], vals))
        s = sum(counter(v) for v in vals)
        rows.append((o, s, w))
    out = {'template_words': words_tpl, 'orig_tokens': {}, 'slot_tokens': {}}
    ws = [w for _, _, w in rows]
    out['orig_tokens'] = _wquant([o for o, _, _ in rows], ws)
    out['slot_tokens'] = _wquant([s for _, s, _ in rows], ws)
    for length, r in cs.RATIOS.items():
        need = [m + max(1.0, (r * o - s)) / TOKENS_PER_WORD for o, s, _ in rows]
        q = _wquant(need, ws)
        lo, med, hi = q['p05'], q['p50'], q['p95']
        if med < 6:
            tg = [med, med, med + 1]
        elif hi - lo <= max(1.0, 0.15 * med):
            tg = [med * 0.92, med, med * 1.08]
        else:
            tg = [lo, q['p25'], med, q['p75'], hi]
        out[length] = [max(2, int(round(x))) for x in tg]
    return out


def _wquant(xs, ws) -> dict:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    tot = float(sum(ws)) or 1.0
    out, acc, j = {}, 0.0, 0
    qs = [('p05', 0.05), ('p25', 0.25), ('p50', 0.5), ('p75', 0.75), ('p95', 0.95)]
    for i in order:
        acc += ws[i]
        while j < len(qs) and acc / tot >= qs[j][1] - 1e-12:
            out[qs[j][0]] = float(xs[i])
            j += 1
    for name, _ in qs:
        out.setdefault(name, float(xs[order[-1]]))
    out['min'], out['max'] = float(min(xs)), float(max(xs))
    return out


# ---------------------------------------------------------------------------------------------- requests
def slot_lines(rec: dict, pool: dict) -> list:
    lines = []
    fills = [v for v, _ in rec['fills'].most_common()] or synthetic_fills(rec, pool)
    for j, name in enumerate(rec['slots']):
        vals = list(dict.fromkeys(f[j] for f in fills))[:4]
        if len(vals) < 3:
            vals = list(dict.fromkeys(vals + [v for v, _ in pool[cs.slot_kind(name)].most_common(6)]))[:4]
        lines.append('- {%s}: %s; example values: %s' % (name, cs.SLOT_KINDS[cs.slot_kind(name)],
                                                         ', '.join('"%s"' % v for v in vals)))
    return lines


def user_prompt(env: str, rec: dict, length: str, style: str, words: int, pool: dict) -> str:
    r = cs.RATIOS[length]
    fills = [v for v, _ in rec['fills'].most_common(2)] or synthetic_fills(rec, pool, 2)
    sl = slot_lines(rec, pool)
    order = ('The template lists events in time order; keep that order.' if cs.unit_ordered(rec['skeleton'])
             else 'The template states no time order between facts; do not add one.')
    parts = [
        'Note type: %s' % cs.FIELD_NOTES[(env, rec['field'])],
        'Template: "%s"' % rec['skeleton'],
        ('Slots:\n' + '\n'.join(sl)) if sl else 'Slots: none (the template has no slots).',
        'The same note with real values: ' + '; '.join('"%s"' % cs.fill(rec['skeleton'], f) for f in fills[:2]),
        'Length: write about %d words, counting each slot as one word. Filled with real values, that makes the note '
        'about %g times as long as the original note.' % (words, r),
        'Style: ' + STYLE_TEXT[style],
        order,
        'Write one rewrite.',
    ]
    return '\n'.join(parts)


# Calibrated set (tpl1-cal): Qwen3.8-27B's rewrites of the v1 benchmark rows (smoke-bench/real-*) had a median
# length of 1.67x the requested words for targets of 1-3 words, 1.33x for 4-6, 1.1x for 7-10, 0.92x for 11-15,
# 0.71x for 16-32 and 0.48x for 33-65 (the output saturates near 20-30 words).  Short targets are asked shorter; long
# targets are asked as a number of sentences with a minimum word count.
def calibrated_length(words: int) -> tuple:
    """-> (requested words, sentences or None) for a desired rewrite length in words."""
    if words <= 3:
        return max(1, int(round(words / 1.6))), None
    if words <= 7:
        return max(2, int(round(words / 1.3))), None
    if words <= 11:
        return int(round(words / 1.05)), None
    if words <= 16:
        return int(round(words / 0.92)), None
    return words, max(2, int(math.ceil(words / 12.0)))


CAL_EXTRA = ('Do not mention the camera, the image, the scene, the robot\'s memory or its record of positions, and do '
             'not describe what anything looks like.')


def user_prompt_cal(env: str, rec: dict, length: str, style: str, words: int, pool: dict) -> str:
    r = cs.RATIOS[length]
    req, sentences = calibrated_length(words)
    base = user_prompt(env, rec, length, style, words, pool).split('\n')
    out = []
    for line in base:
        if line.startswith('Length:'):
            if sentences is None:
                line = ('Length: write about %d words, counting each slot as one word. Filled with real values, that '
                        'makes the note about %g times as long as the original note.' % (req, r))
            else:
                line = ('Length: write %d sentences with about %d words in total (at least %d words), counting each '
                        'slot as one word; filled with real values, that makes the note about %g times as long as the '
                        'original note. Keep every slot exactly once and in its original order; a sentence without a '
                        'slot may only contain neutral framing, for example "this is the state as it stands at this '
                        'point".' % (sentences, words, int(0.9 * words), r))
        if line == 'Write one rewrite.':
            out.append(CAL_EXTRA)
        out.append(line)
    return '\n'.join(out)


def build_requests(env: str, recs: list, pool: dict, tag: str = '', calibrated: bool = False) -> list:
    """One row per template x length x style x rung (target word count)."""
    rows = []
    for rec in recs:
        for length in cs.LENGTHS:
            for style in cs.STYLES:
                for k, words in enumerate(rec['length'][length]):
                    rid = '%s.%s.%s.k%d%s' % (rec['id'], length, style, k, tag)
                    up = (user_prompt_cal if calibrated else user_prompt)(env, rec, length, style, words, pool)
                    rows.append({
                        'id': rid, 'model': None,
                        'messages': [{'role': 'system', 'content': SYSTEM_PROMPT},
                                     {'role': 'user', 'content': up}],
                        'max_tokens': int(max(160, 96 + 3 * words)) if calibrated else int(max(128, 64 + 3 * words)),
                        'temperature': 0.9 if calibrated else TEMPERATURE, 'presence_penalty': PRESENCE_PENALTY,
                        'seed': stable_seed('%s/%s' % (env, rid)), 'n': N_SAMPLES,
                        'meta': {'env': env, 'template': rec['id'], 'field': rec['field'], 'skeleton': rec['skeleton'],
                                 'length': length, 'ratio': cs.RATIOS[length], 'style': style, 'rung': k,
                                 'target_words': words, 'observed': rec['observed'],
                                 'frames': sum(rec['frames'].values()), 'builder': cs.VERSION,
                                 'set': 'tpl1-cal' if calibrated else 'tpl1',
                                 'requested': list(calibrated_length(words)) if calibrated else [words, None]}})
    return rows


def write_chunks(dirpath: Path, rows: list, prefix: str = 'tpl1-') -> list:
    """Chunks of about CHUNK_ROWS rows, written as <name>.jsonl.tmp then renamed (capgen README rules 2-4)."""
    dirpath.mkdir(parents=True, exist_ok=True)
    nchunk = max(1, math.ceil(len(rows) / CHUNK_ROWS))
    size = math.ceil(len(rows) / nchunk)
    files = []
    for c in range(nchunk):
        part = rows[c * size:(c + 1) * size]
        if not part:
            continue
        f = dirpath / ('%s%03d.jsonl' % (prefix, c))
        if f.exists():
            raise SystemExit('chunk exists, refusing to overwrite: %s' % f)
        tmp = f.with_name(f.name + '.tmp')
        with open(tmp, 'w') as fh:
            for r in part:
                fh.write(json.dumps(r, ensure_ascii=False) + '\n')
        tmp.replace(f)
        files.append({'file': f.name, 'rows': len(part), 'samples': sum(r['n'] for r in part),
                      'sha256': cs.sha256_file(f)})
    return files


def place(stage: Path, live: Path, env: str) -> list:
    """Copy staged chunks into the live requests dir (.tmp + rename); never overwrites a placed chunk."""
    src, dst = stage / 'requests' / env, live / 'requests' / env
    dst.mkdir(parents=True, exist_ok=True)
    placed = []
    for f in sorted(src.glob('*.jsonl')):
        target = dst / f.name
        if target.exists():
            if cs.sha256_file(target) == cs.sha256_file(f):
                continue
            raise SystemExit('a different chunk with this name is already placed: %s' % target)
        tmp = target.with_name(target.name + '.tmp')
        tmp.write_bytes(f.read_bytes())
        tmp.replace(target)
        placed.append(target.name)
    return placed


# ------------------------------------------------------------------------------------------------------- main
def run_env(env: str, out: Path, check_only: bool, counter) -> dict:
    t0 = datetime.datetime.now(datetime.timezone.utc)
    scan = scan_env(env)
    templates = scan['templates']
    if scan['failures']:
        log('PARSE FAILURES (%d), first: %s' % (len(scan['failures']), scan['failures'][:3]))
        if not check_only:
            raise SystemExit('refusing to write templates with parse failures')
    n_obs = len(templates)
    n_syn = add_synthesized(env, templates)
    pool = kind_value_pool(templates)
    lex = cs.entity_lexicon(env, [v for c in pool.values() for v in c])
    for rec in templates.values():
        rec['length'] = length_targets(rec, counter, pool)
        for name in rec['slots']:
            if cs.slot_kind(name) not in cs.SLOT_KINDS:
                raise SystemExit('unknown slot kind in %r' % rec['skeleton'])
    recs = sorted(templates.values(), key=lambda r: (-sum(r['frames'].values()), r['id']))
    # rule check of the original skeletons themselves (an identity rewrite must pass, except for the length)
    self_bad = {r['id']: cs.check_rewrite(env, r['field'], r['skeleton'], r['skeleton'], lex) for r in recs}
    self_bad = {k: v for k, v in self_bad.items() if v}
    if self_bad:
        log('WARNING identity rewrites violating rules: %s' % list(self_bad.items())[:5])
    summary = {'env': env, 'templates': len(recs), 'observed': n_obs, 'synthesized': n_syn,
               'by_field': dict(collections.Counter(r['field'] for r in recs)),
               'parse_failures': len(scan['failures']), 'identity_rule_violations': self_bad}
    if check_only:
        log(json.dumps(summary, indent=1))
        return summary
    tjson = {
        'env': env, 'version': cs.VERSION, 'created_utc': t0.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'code_sha256': {'caption_slots.py': cs.module_sha256(), 'build_requests.py': cs.sha256_file(__file__)},
        'conditions': scan['conditions'], 'slot_kinds': cs.SLOT_KINDS, 'joiners': cs.JOINERS,
        'ratios': cs.RATIOS, 'styles': STYLE_TEXT, 'tokens_per_word': TOKENS_PER_WORD,
        'lexicon': sorted(lex), 'summary': summary,
        'templates': [{
            'id': r['id'], 'field': r['field'], 'prompt_field': r['prompt_field'], 'skeleton': r['skeleton'],
            'slots': [[n, cs.slot_kind(n)] for n in r['slots']], 'ordered': cs.unit_ordered(r['skeleton']),
            'observed': r['observed'], 'frames': dict(r['frames']), 'frames_total': sum(r['frames'].values()),
            'entries_count': {c: len(v) for c, v in r['entries'].items()},
            'distinct_fills': len(r['fills']),
            'top_fills': [[list(v), n] for v, n in r['fills'].most_common(5)],
            'tasks': dict(r['tasks'].most_common()),
            'length': r['length'],
            'entries': {c: v for c, v in r['entries'].items()},
        } for r in recs],
    }
    cs.dump_json(tjson, out / 'templates' / ('%s.json' % env))
    rows = build_requests(env, recs, pool)
    files = write_chunks(out / 'requests' / env, rows)
    if CALIBRATED:
        crows = build_requests(env, recs, pool, tag='.cal', calibrated=True)
        files += write_chunks(out / 'requests' / env, crows, prefix='tpl1-cal-')
        rows = rows + crows
    summary.update({'requests': len(rows), 'samples': sum(r['n'] for r in rows), 'chunks': files,
                    'templates_sha256': cs.sha256_file(out / 'templates' / ('%s.json' % env))})
    log(json.dumps({k: v for k, v in summary.items() if k not in ('identity_rule_violations', 'chunks')}, indent=1))
    return summary


def chain_requests(env: str, templates_doc: dict, x2_table: dict, per_pool: int = 2, tag: str = 'chain1') -> list:
    """4x by chaining: ask for a 2x expansion of accepted 2x rewrites (Qwen follows 2x far better than 4x).  The
    result is checked against the ORIGINAL template at ratio 4 (meta length x4), so nothing about the intermediate
    text is trusted."""
    pc = cs.PaliCounter()
    pool = collections.defaultdict(collections.Counter)
    recs = {}
    for t in templates_doc['templates']:
        fills = collections.Counter({tuple(v): n for v, n in t['top_fills']})
        rec = {'id': t['id'], 'field': t['field'], 'skeleton': t['skeleton'], 'slots': [x[0] for x in t['slots']],
               'fills': fills, 'frames': collections.Counter(t['frames']), 'observed': t['observed'],
               'length': t['length']}
        recs[t['id']] = rec
        for v, n in fills.items():
            for name, val in zip(rec['slots'], v):
                pool[cs.slot_kind(name)][val] += n
    rows = []
    for tid, t in sorted(x2_table['templates'].items()):
        rec = recs.get(tid)
        if rec is None:
            continue
        fill = next(iter(rec['fills']), None) or synthetic_fills(rec, pool, 1)[0]
        o = pc(cs.fill(rec['skeleton'], fill))
        for variant, cands in sorted((t.get('variants') or {}).items()):
            style = variant.rsplit('.', 1)[1]
            # the accepted 2x rewrites nearest 2x at the template's most frequent fill
            ranked = sorted(cands, key=lambda c: abs(pc(cs.fill(c, fill)) - 2 * o))[:per_pool]
            for j, mid in enumerate(ranked):
                mid_words = len(cs.PH.sub('X', mid).split())
                for k, words in enumerate((2 * mid_words, int(round(2.2 * mid_words)))):
                    rid = '%s.x4.%s.c%d.k%d.%s' % (tid, style, j, k, tag)
                    req, sentences = calibrated_length(words)
                    base = user_prompt_cal(env, rec, 'x4', style, words, pool).split('\n')
                    out = []
                    for line in base:
                        if line.startswith('The same note with real values:'):
                            out.append(line)
                            out.append('A longer version of this template that already follows the rules (keep all '
                                       'of its content and wording, and make it longer): "%s"' % mid)
                            continue
                        out.append(line)
                    up = '\n'.join(out).replace('Write one rewrite.', 'Write one rewrite of the longer version, about '
                                                 'twice its length.')
                    rows.append({
                        'id': rid, 'model': None,
                        'messages': [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': up}],
                        'max_tokens': int(max(160, 96 + 3 * words)), 'temperature': 0.9,
                        'presence_penalty': PRESENCE_PENALTY, 'seed': stable_seed('%s/%s' % (env, rid)), 'n': 2,
                        'meta': {'env': env, 'template': tid, 'field': rec['field'], 'skeleton': rec['skeleton'],
                                 'length': 'x4', 'ratio': 4.0, 'style': style, 'rung': 100 + 10 * j + k,
                                 'target_words': words, 'observed': rec['observed'], 'builder': cs.VERSION,
                                 'set': 'tpl1-%s' % tag, 'chain_from': mid, 'chain_variant': variant,
                                 'requested': [req, sentences]}})
    return rows


def _template_content(path: Path):
    d = cs.load_json(path)
    return [(t['id'], t['skeleton'], t['length']) for t in d['templates']]


def place_env(stage: Path, live: Path, env: str) -> dict:
    """Copy one env's staged templates and request chunks into the live run directory.  Placed templates are only
    replaced when their content (ids, skeletons, targets) is unchanged or no chunk of the env is placed yet."""
    src_t, dst_t = stage / 'templates' / ('%s.json' % env), live / 'templates' / ('%s.json' % env)
    if dst_t.exists() and any((live / 'requests' / env).glob('*.jsonl')):
        if _template_content(dst_t) != _template_content(src_t):
            raise SystemExit('live templates/%s.json has different templates and its requests are placed' % env)
        return {'templates': 'kept (same content)', 'placed_chunks': place(stage, live, env)}
    dst_t.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_t.with_name(dst_t.name + '.tmp')
    tmp.write_bytes(src_t.read_bytes())
    tmp.replace(dst_t)
    return {'templates': str(dst_t), 'placed_chunks': place(stage, live, env)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--env', default='all', choices=['all', 'libero', 'robomme', 'robocasa'])
    ap.add_argument('--stage', type=Path, help='absolute staging directory (build writes here)')
    ap.add_argument('--live', type=Path, default=OUT, help='the capgen run directory (default %(default)s)')
    ap.add_argument('--place', action='store_true', help='copy the staged env(s) into --live (no rebuild)')
    ap.add_argument('--check-only', action='store_true', help='parse and count only; write nothing')
    ap.add_argument('--calibrated', action='store_true', help='also write the calibrated set tpl1-cal-NNN')
    ap.add_argument('--chain', action='store_true', help='write 4x-by-chaining requests from accepted 2x rewrites')
    ap.add_argument('--chain-tables', default=str(OUT / 'tables'), help='dir with <env>-x2.json (LLM tables)')
    ap.add_argument('--chain-tag', default='chain1')
    a = ap.parse_args()
    global CALIBRATED
    CALIBRATED = a.calibrated
    envs = ['libero', 'robomme', 'robocasa'] if a.env == 'all' else [a.env]
    if a.chain:
        if not a.stage or not a.stage.is_absolute():
            raise SystemExit('--chain needs an absolute --stage')
        res = {}
        for e in envs:
            tdoc = cs.load_json(a.live / 'templates' / ('%s.json' % e))
            x2 = cs.load_json(Path(a.chain_tables) / ('%s-x2.json' % e))
            rows = chain_requests(e, tdoc, x2, tag=a.chain_tag)
            res[e] = write_chunks(a.stage / 'requests' / e, rows, prefix='tpl1-%s-' % a.chain_tag) if rows else []
        print(json.dumps(res, indent=1))
        return
    if a.place:
        if not a.stage or not a.stage.is_absolute() or not a.live.is_absolute():
            raise SystemExit('--place needs absolute --stage and --live')
        res = {e: place_env(a.stage, a.live, e) for e in envs}
        print(json.dumps(res, indent=1))
        return
    if not a.check_only and (not a.stage or not a.stage.is_absolute()):
        raise SystemExit('build needs an absolute --stage directory')
    counter = cs.PaliCounter()
    res = {e: run_env(e, a.stage, a.check_only, counter) for e in envs}
    if not a.check_only:
        cs.dump_json({'created_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), 'envs': res},
                     a.stage / 'requests' / ('summary-%s.json' % a.env), indent=1)


if __name__ == '__main__':
    main()
