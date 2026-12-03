"""RoboMME progress + memory written as compact JSON: C[0,5,6,7]_F[P2,S1j] (Context-for-VLA).
Python 3.8, standard library only (used next to robomme_context.py).

Ids used here: condition I+PM-J, slug IPMJ.

S1j is S1k in JSON syntax. S1k is the W1 key-value text of the same facts (robomme_context.kv_prompt, condition
I+PM-KV): '<instruction>\\nprogress=<p>\\nmemory=<m>'. S1j writes the same two fields, in the same order, as one compact
JSON object on the line after the instruction:

    <instruction>\\n{"progress":"<p>","memory":"<m>"}

  * fields     exactly S1k's: progress then memory, both always present; <p> and <m> are the W1 field values
               (robomme_context.EpisodeContext.fields(), the strings of S0 / I+PM and S1k) byte for byte. A field with
               nothing in it is written the way S1k writes it: S1k never leaves a key out, it writes the value 'none'
               (nothing has happened yet / nothing is remembered; S0 writes 'progress: none' too), so S1j keeps
               "progress":"none" / "memory":"none" -- no null, no [] (those are the LIBERO S1j template's rule for
               empty fields, not RoboMME's).
  * instruction  line 0 verbatim, as in S0 and S1k (it is not a field of S1k).
  * syntax     json.dumps(separators=(',', ':'), ensure_ascii=True): no space or line break outside the values. The
               W1 values are printable ASCII without '"' or '\\', so every value is its S1k / S0 string byte for byte
               inside the quotes (checked on every corpus string offline).
Information is the same as S0 and S1k: decode(render(i, p, m)) == (i, p, m) for every frame, and render(decode(s)) == s
for every S1j string (canonical); the facts (robomme_context.split_items of progress / memory) are therefore S0's.

decode(text) -> (instruction, progress, memory); raises DecodeError unless the text is exactly one non-empty instruction
line, a line break and the canonical compact object with the keys progress and memory (in this order) and string values.
template_problems(text) -> [] or the decode error (the eval servers' prompt audit).
"""
import hashlib
import json

VERSION = 'robomme-s1j-v1'
CONDITION = 'I+PM-J'
SLUG = 'IPMJ'
NAME = 'C[0,5,6,7]_F[P2,S1j]'
KEYS = ('progress', 'memory')
NONE = 'none'


class DecodeError(ValueError):
    pass


def dumps(obj):
    return json.dumps(obj, separators=(',', ':'), ensure_ascii=True)


def render(instruction, progress, memory):
    """The S1j text of one frame from the W1 fields (instruction, progress, memory) -- the same strings S0 (pm_prompt)
    and S1k (kv_prompt) are written from."""
    for name, value in (('instruction', instruction), ('progress', progress), ('memory', memory)):
        if not isinstance(value, str):
            raise TypeError('%s must be a str, got %r' % (name, type(value).__name__))
    if '\n' in instruction or not instruction.strip():
        raise ValueError('instruction must be one non-empty line: %r' % (instruction[:120],))
    return '%s\n%s' % (instruction, dumps({'progress': progress, 'memory': memory}))


def _pairs(pairs):
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise DecodeError('duplicate keys %s' % keys)
    return dict(pairs)


def decode(text):
    """S1j text -> (instruction, progress, memory). Strict: the inverse of render() on its image only."""
    if not isinstance(text, str):
        raise DecodeError('not a str: %r' % (type(text).__name__,))
    instruction, sep, body = text.partition('\n')
    if not sep:
        raise DecodeError('no JSON line after the instruction: %r' % (text[:120],))
    if '\n' in body:
        raise DecodeError('more than one line after the instruction')
    if not instruction.strip():
        raise DecodeError('empty instruction line')
    try:
        obj = json.loads(body, object_pairs_hook=_pairs)
    except ValueError as error:
        raise DecodeError('not JSON: %s: %r' % (error, body[:120]))
    if not isinstance(obj, dict) or tuple(obj) != KEYS:
        raise DecodeError('keys %r, expected %r' % (list(obj) if isinstance(obj, dict) else type(obj).__name__,
                                                     list(KEYS)))
    if not all(isinstance(obj[k], str) for k in KEYS):
        raise DecodeError('non-string values: %r' % ({k: type(obj[k]).__name__ for k in KEYS},))
    if dumps(obj) != body:
        raise DecodeError('not the canonical compact JSON of its values: %r' % (body[:120],))
    return instruction, obj['progress'], obj['memory']


def template_problems(text):
    """[] when text is an S1j text (decode succeeds), else [the reason] (the eval servers' prompt audit)."""
    try:
        decode(text)
    except DecodeError as error:
        return ['S1j: %s' % error]
    return []


def module_sha256():
    with open(__file__, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()
