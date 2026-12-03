"""C[0,5,6,7]_F[P1·2x2] for RoboMME (Context-for-VLA): the default
progress + memory text C[0,5,6,7]_F[P2] (W1 I+PM) with the memory's object positions written as 2x2 image quadrants, i.e.
the memory line of C[0,6,7]_F[P1·2x2] (w7 I+M-g2) next to the I+PM progress line. A pure renderer (standard library +
scripts/w7/w7_text.py), never edited once a release is built from it (a change bumps VERSION and needs a new release).

  I+PM-g2  (slug IPMg2)  '<instruction>\\nprogress: <p>\\nmemory: <m>'
           p = frame['progress']: the W1 progress text of the frame (robomme_context.EpisodeContext.fields()[0]) -- the
               progress line of W1 I+PM (the I+PM prompt table of the W1 RoboMME release), byte for byte
           m = w7_text.spatial_memory('g2', frame): the W1 memory with every 'at <row, col>' replaced by 'at the top left'
               / 'top right' / 'bottom left' / 'bottom right' of the referenced object in the policy's front image around
                w7_text.G2_SPLIT = (98, 129) (one split for every task) -- the memory line of w7 I+M-g2
                (the I+M-g2 prompt table of the w7 spatial release), byte for byte; 'none' stays 'none'
           Nothing else differs from I+PM: same template, same narration, same line order; only the spatial phrases of the
           memory facts (as I+M-g2 against I+M). Lossy like I+M-g2.

frame = the w7 frame record (scripts/w7/w7_spatial.py frame_record: 'task', 'progress', 'memory', 'refs', 'cands', ...):
offline from the replay records of the w7 release, online from the live simulator frame (robomme_context.py in
the evaluation runner). One code path for both: this function.
"""
from __future__ import annotations

import hashlib

import w7_text

VERSION = 'p1q-robomme-text-v1'
NONE = w7_text.NONE
P1Q = {
    'I+PM-g2': {'slug': 'IPMg2', 'base': 'I+PM', 'fields': ['progress', 'memory'], 'spatial': 'g2',
                'progress_line_of': 'I+PM', 'memory_line_of': 'I+M-g2', 'page': 'C[0,5,6,7]_F[P1·2x2]'},
}
P1Q_CONDITIONS = tuple(P1Q)
FRAME_CONDITIONS = P1Q_CONDITIONS          # every p1q condition needs the w7 frame record
SLUGS = {c: v['slug'] for c, v in P1Q.items()}
FIELDS = {c: list(v['fields']) for c, v in P1Q.items()}


class P1QTextError(ValueError):
    pass


def p1q_prompt(condition: str, instruction: str, frame: dict) -> str:
    """The p1q condition's prompt of one frame (frame: the w7_spatial record; needs 'task', 'progress', 'memory', 'refs',
    'cands')."""
    if condition != 'I+PM-g2':
        raise P1QTextError('not a p1q condition: %r' % (condition,))
    return '%s\nprogress: %s\nmemory: %s' % (instruction, frame['progress'],
                                              w7_text.spatial_memory(P1Q[condition]['spatial'], frame))


def split(condition: str, text: str):
    """Decode a p1q prompt: (instruction, progress, memory); refuses anything that is not exactly the template."""
    if condition not in P1Q:
        raise P1QTextError('not a p1q condition: %r' % (condition,))
    lines = text.split('\n')
    if len(lines) != 3 or not lines[1].startswith('progress: ') or not lines[2].startswith('memory: '):
        raise P1QTextError('%s prompt is not "<instruction>\\nprogress: ..\\nmemory: ..": %r' % (condition, text[:200]))
    memory = lines[2][len('memory: '):]
    if w7_text.SPAN.search(memory) or '<' in memory or '>' in memory:
        raise P1QTextError('%s memory carries a coordinate: %r' % (condition, memory[:200]))
    return lines[0], lines[1][len('progress: '):], memory


def compose(condition: str, pm_text: str, g2_text: str) -> str:
    """The prompt from its two source rows: the W1 I+PM row (instruction + progress) and the w7 I+M-g2 row (memory) of
    the same frame -- the definition the release check verifies every row against."""
    instruction, progress, _ = w7_text.split_pm(pm_text)
    f = w7_text.fields_of('I+M-g2', g2_text)
    if f['instruction'] != instruction:
        raise P1QTextError('I+PM and I+M-g2 rows have different instructions: %r / %r' % (instruction[:80],
                                                                                         f['instruction'][:80]))
    if condition != 'I+PM-g2':
        raise P1QTextError('not a p1q condition: %r' % (condition,))
    return '%s\nprogress: %s\nmemory: %s' % (instruction, progress, f['memory'])


def register(wd):
    """Add the p1q names to w1_data.SLUGS (additive, idempotent) so w1_data.EnvRelease reads prompts-I+PM-g2."""
    for c, s in SLUGS.items():
        if wd.SLUGS.get(c, s) != s:
            raise P1QTextError('w1_data.SLUGS maps %s to %s, expected %s' % (c, wd.SLUGS[c], s))
        wd.SLUGS[c] = s
    return wd


def module_sha256() -> str:
    with open(__file__, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()
