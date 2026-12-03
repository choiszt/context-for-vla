"""R4 training-text noise, runtime part (Context-for-VLA, 2026-11-08, Context-for-VLA).

The text of R4 (pi0.5 C[0,5,6,7]_F[P2] RoboMME, condition I+PM) is the W1 I+PM text with the errors the Part 2 writer
(SFT VLM sft04 + harness v4, arm p2v-sft04) makes in closed loop. Everything episode-level is decided once, at
preparation, by scripts/r4/r4_plan.py and frozen in the plan (scripts/r4/data/r4-plan.json in the code archive); this
module only applies it. Per sample (global sample index i of the run stream, release row r, own I+PM prompt):

  episode   the release episode of r; tasks without a plan entry (the 9 tasks the writer does not serve) keep the
            truth text unchanged, and so does everything outside the 7 planned tasks.
  progress  inside the episode's persistent progress segment [a, b) (frame k = r - start):
              lag       one behind: truth S[j] -> S[j-1] (S = the episode's truth progress sequence)
              lead      the constant next value S[k+1] (segment ends at that value's truth transition)
              missing   'none'
              spurious  the constant value of the segment (a first progress value) while the truth is still none
              other     the constant value of the segment (a value of the task that is not in S)
            outside it, one sporadic error with the task's measured per-chunk rate of short runs, given that the class
            is possible at this frame (spurious: truth none; lag: j >= 1; lead: j <= len(S) - 2; missing: truth set;
            other: truth set and the task has a value outside S): u = unit('sporadic', seed, i) against the
            cumulative rates in the order lag, lead, missing, other, spurious; values S[j-1], S[j+1], 'none', a value
            of the task outside S (by hash), S[0].
  memory    inside the persistent memory segment (PickHighlight 'other'): the truth list with one extra cube entry (a
            real cube of the scene that is not highlighted, chosen at preparation) at its position in the list order;
            then, for any memory with coordinates, the coordinate jitter: with the task's measured share of jittered
            chunks, every '<r, c>' pair moves by an offset drawn from the task's measured per-pair offsets (drawn
            again, at most 16 times, until at least one pair moves), clamped to the 256 x 256 front image.
All draws are sha256 functions of (salt, seed, i, ...) -- a resumed attempt makes exactly the uninterrupted run's
choices -- and the episode-level ones are in the plan. Only the prompt string changes.
"""
import bisect
import hashlib
import json
import re
from pathlib import Path

VERSION = 'r4-noise-v1'
SALT = 'r4-noise-v1'
IMAGE_SIZE = 256
SPAN = re.compile(r'<(-?\d+), (-?\d+)>')
ENTRY = re.compile(r'([A-Za-z]+ cube) at <(-?\d+), (-?\d+)>')
HIGHLIGHT_PREFIX = 'highlighted cubes: '
SPORADIC_ORDER = ('lag', 'lead', 'missing', 'other', 'spurious')
PLAN_MEMBER = 'scripts/r4/data/r4-plan.json'


def unit(*parts):
    """Uniform in [0, 1) from sha256 of the parts (process- and platform-independent)."""
    d = hashlib.sha256('|'.join(str(p) for p in parts).encode()).digest()
    return (int.from_bytes(d[:8], 'little') >> 11) / float(1 << 53)


def index_of(n, *parts):
    d = hashlib.sha256('|'.join(str(p) for p in parts).encode()).digest()
    return (int.from_bytes(d[:8], 'little') >> 1) % n


def split3(prompt):
    """'<instruction>\\nprogress: p\\nmemory: m' -> (instruction, p, m); None if the prompt is not of that shape."""
    lines = prompt.split('\n')
    if len(lines) != 3 or not lines[1].startswith('progress: ') or not lines[2].startswith('memory: '):
        return None
    return lines[0], lines[1][len('progress: '):], lines[2][len('memory: '):]


def join3(instruction, progress, memory):
    return '%s\nprogress: %s\nmemory: %s' % (instruction, progress, memory)


def highlight_entries(memory):
    """'highlighted cubes: red cube at <1, 2>, a cube at <3, 4>' -> [('red cube', 1, 2), ('a cube', 3, 4)]; None if the
    string is not exactly such a list (format(parse(m)) must give m back)."""
    if not memory.startswith(HIGHLIGHT_PREFIX):
        return None
    items = [(c, int(r), int(k)) for c, r, k in ENTRY.findall(memory)]
    return items if items and format_highlight(items) == memory else None


def format_highlight(items):
    return HIGHLIGHT_PREFIX + ', '.join('%s at <%d, %d>' % it for it in items)


def with_extra(memory, extra, insert_at):
    """The truth highlight list with the extra (colour cube, r, c) entry at list position insert_at."""
    items = highlight_entries(memory)
    if items is None:
        return memory
    items.insert(min(int(insert_at), len(items)), tuple(extra))
    return format_highlight(items)


def clamp(v):
    return max(0, min(IMAGE_SIZE - 1, v))


class Noise:
    """The plan (r4_plan.py) applied to samples; plan = the parsed scripts/r4/data/r4-plan.json."""

    def __init__(self, plan):
        if plan.get('version') != 'r4-plan-v1':
            raise ValueError('unknown R4 plan version %r' % plan.get('version'))
        self.plan = plan
        self.seed = int(plan['seed'])
        self.episodes = plan['episodes']
        self.tasks = {}
        for task, t in plan['tasks'].items():
            offs = sorted((int(k.split(',')[0]), int(k.split(',')[1]), int(n)) for k, n in (t.get('offsets') or {}).items())
            cum, acc = [], 0
            for _, _, n in offs:
                acc += n
                cum.append(acc)
            self.tasks[task] = {'sporadic': dict(t.get('sporadic') or {}), 'jitter_rate': t.get('jitter_rate'),
                                'offsets': [(r, c) for r, c, _ in offs], 'cum': cum, 'vocab': list(t['vocab'])}
        self._outside = {}

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def outside(self, episode_id):
        """Sorted values of the episode's task that are not in its truth sequence (cached)."""
        got = self._outside.get(episode_id)
        if got is None:
            ep = self.episodes[episode_id]
            seq = set(ep['seq'])
            got = [v for v in self.tasks[ep['task']]['vocab'] if v not in seq]
            self._outside[episode_id] = got
        return got

    def offset(self, task, index, attempt, pair):
        t = self.tasks[task]
        u = unit(SALT, 'offset', self.seed, index, attempt, pair)
        k = bisect.bisect_right(t['cum'], int(u * t['cum'][-1]))
        return t['offsets'][min(k, len(t['offsets']) - 1)]

    def jitter(self, task, index, memory):
        """(memory, moved pairs) after the coordinate jitter decision of sample index."""
        t = self.tasks[task]
        pairs = SPAN.findall(memory)
        if not pairs or not t['jitter_rate'] or not t['cum'] or unit(SALT, 'jitter', self.seed, index) >= t['jitter_rate']:
            return memory, 0
        for attempt in range(16):
            offs = [self.offset(task, index, attempt, n) for n in range(len(pairs))]
            if any(o != (0, 0) for o in offs):
                break
        else:
            return memory, 0
        it = iter(offs)

        def move(m):
            dr, dc = next(it)
            return '<%d, %d>' % (clamp(int(m.group(1)) + dr), clamp(int(m.group(2)) + dc))
        return SPAN.sub(move, memory), sum(o != (0, 0) for o in offs)

    def apply(self, index, row, prompt, episode_id, start):
        """(prompt, info) of global sample index `index` at release row `row` (episode episode_id starting at start)."""
        ep = self.episodes.get(episode_id)
        if ep is None:
            return prompt, {'planned': False}
        parts = split3(prompt)
        if parts is None:
            raise ValueError('R4: %s row %d is not a three-line I+PM prompt: %r' % (episode_id, row, prompt[:120]))
        if int(ep['start']) != int(start):
            raise ValueError('R4: plan episode %s starts at %s, release at %s' % (episode_id, ep['start'], start))
        instruction, p, m = parts
        k = int(row) - int(start)
        seq, task = ep['seq'], ep['task']
        info = {'planned': True, 'task': task, 'frame': k, 'progress': 'exact', 'memory': 'exact', 'moved_pairs': 0}
        seg = ep.get('progress_segment')
        if seg and seg['a'] <= k < seg['b']:
            ty = seg['type']
            if ty == 'lag':
                j = seq.index(p) if p in seq else -1
                q = seq[j - 1] if j >= 1 else p
            else:
                q = seg['value']
            info['progress'] = 'segment:' + ty
        else:
            q = p
            cands = []
            rates = self.tasks[task]['sporadic']
            if p == 'none':
                if seq:
                    cands.append('spurious')
            else:
                j = seq.index(p)
                if j >= 1:
                    cands.append('lag')
                if j <= len(seq) - 2:
                    cands.append('lead')
                cands.append('missing')
                if self.outside(episode_id):
                    cands.append('other')
            u = unit(SALT, 'sporadic', self.seed, index)
            acc = 0.0
            for c in SPORADIC_ORDER:
                if c not in cands or not rates.get(c):
                    continue
                acc += float(rates[c])
                if u < acc:
                    if c == 'lag':
                        q = seq[j - 1]
                    elif c == 'lead':
                        q = seq[j + 1]
                    elif c == 'missing':
                        q = 'none'
                    elif c == 'other':
                        out = self.outside(episode_id)
                        q = out[index_of(len(out), SALT, 'sporadic-other', self.seed, index)]
                    else:
                        q = seq[0]
                    info['progress'] = 'sporadic:' + c
                    break
        mm = m
        mseg = ep.get('memory_segment')
        if mseg and mseg['a'] <= k < mseg['b'] and m != 'none':
            mm = with_extra(m, mseg['extra'], mseg['insert_at'])
            info['memory'] = 'segment:other'
        mm, moved = self.jitter(task, index, mm)
        if moved:
            info['moved_pairs'] = moved
            if info['memory'] == 'exact':
                info['memory'] = 'jitter'
        return join3(instruction, q, mm), info
