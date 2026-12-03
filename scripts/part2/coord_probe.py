#!/usr/bin/env python3
"""Part 2, step 0a: test-time position-error probes on the RoboMME memory coordinates (Context-for-VLA, 2026-10-26).

Question: how much pointing error does a VLA trained on ground-truth pixel coordinates tolerate, and does the 2x2
quadrant format tolerate more? The part-2 VLM will write the positions the harness puts into memory; this probe
replaces every ground-truth '<row, col>' of the memory text by a perturbed one at test time (no training).

Settings (unit kind 'pev-<setting>' in scripts/part2/eval_coord_probes.py; spec in the runner env P2C_PROBE):
  cn<s>   i.i.d. Gaussian error: each axis of every '<row, col>' gets N(0, s^2) px, drawn anew at every chunk (a VLM
          that re-reads the image at every call); rounded, clamped to the 256 x 256 front image. cn0 = the hook with
          no change (the paired control of the probe runner against the own unit)
  cb<s>   persistent bias: one N(0, s^2) offset per axis for each (episode, span), drawn once and kept at every chunk
          (a VLM that misplaces the same object the same way every time)
  g<k>    grid: each coordinate snapped to the centre of its k-px cell (min(255, k * (v // k) + k // 2))
  q2c     quadrant written as coordinates: each point moved to the centre of its quadrant cell of the quadrant texts
          (w7_text.G2_SPLIT): the information of the quadrant words in the trained coordinate format
Rendering in the format the model was trained on:
  I+PM, I+M   coordinates: 'at <r, c>' -> 'at <r', c'>'
  I+M-g2      quadrant: 'at <r, c>' -> 'at the ' + w7_text.g2_cell(r', c'), i.e. the quadrant model under the same
              position error; with no error this is exactly its own text (checked at every chunk, 'own_match').
Only the coordinates change: the k-th span of the memory is the same object at every chunk of an episode (container
pairs sorted by colour, highlighted cubes in their frozen order, video events in order), so cb keys its offset on
(task, episode, k). Draws depend only on (salt, kind, task, episode, chunk, k, axis): identical for every model at the
same chunk of the same episode, so the coordinate and the quadrant model see the same position errors; they do not
depend on s either, so cn2 ... cn40 scale the same standard-normal draws (common random numbers: the curve over s is
paired point by point).
The runner hook (scripts/part2/eval_overlay/robomme_eval_w1.py) calls EpisodeCoordProbe.serve once per chunk with the
condition's own prompt and the true W1 memory (ctx.fields()); a served prompt longer than the server's max_token_len,
or an own prompt the probe cannot reproduce, falls back to the own prompt (logged, never ends an episode).
Standard library only (RoboMME simulator runtime, Python 3.11; dev-host tests).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re

VERSION = 'p2c-coord-probe-v1'
SALT = 'p2c-coord-probe-20261026'
ENV_SPEC = 'P2C_PROBE'
IMAGE = 256
SPAN = re.compile(r'at <(-?\d+), (-?\d+)>')      # w7_text.SPAN: the spatial phrase of every W1 memory fact
CONDITIONS = {'I+PM': 'coord', 'I+M': 'coord', 'I+M-g2': 'g2'}
MEMORY_TASKS = ['ButtonUnmask', 'VideoUnmask', 'VideoUnmaskSwap', 'ButtonUnmaskSwap', 'PickHighlight', 'VideoRepick',
                'VideoPlaceButton', 'VideoPlaceOrder', 'InsertPeg']   # the tasks whose memory carries coordinates
MAX_DETAILS = 200
_SETTING = re.compile(r'^(?:(cn|cb)(\d+)|g(\d+)|(q2c))$')


def parse_setting(setting):
    """'cn10' -> {'mode': 'noise', 'sigma': 10.0}; 'cb20' -> bias; 'g16' -> grid 16; 'q2c' -> quadrant centres."""
    m = _SETTING.match(str(setting))
    if not m:
        raise ValueError('unknown coordinate probe setting %r' % (setting,))
    if m.group(1):
        return {'setting': setting, 'mode': 'noise' if m.group(1) == 'cn' else 'bias', 'sigma': float(m.group(2))}
    if m.group(3):
        k = int(m.group(3))
        if not 2 <= k <= IMAGE:
            raise ValueError('grid cell %d px out of range' % k)
        return {'setting': setting, 'mode': 'grid', 'cell': k}
    return {'setting': setting, 'mode': 'q2c'}


def uniform(*parts):
    """Deterministic U[0, 1) (sha256 of the parts; the convention of scripts/w1/probes/text_probes.uniform)."""
    digest = hashlib.sha256('|'.join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], 'big') / 2.0 ** 64


def normal(*parts):
    """Deterministic N(0, 1) (Box-Muller on two sha256 uniforms)."""
    u1, u2 = uniform(*(parts + ('u1',))), uniform(*(parts + ('u2',)))
    return math.sqrt(-2.0 * math.log(1.0 - u1)) * math.cos(2.0 * math.pi * u2)


def clamp(v):
    return min(max(int(v), 0), IMAGE - 1)


def g2_split():
    import w7_text  # staged next to this file in the eval bundle (standard library only)
    return tuple(w7_text.G2_SPLIT)


def quadrant_centre(row, col, split):
    r0, c0 = split
    r = (r0 - 1) / 2.0 if row < r0 else (r0 + IMAGE - 1) / 2.0
    c = (c0 - 1) / 2.0 if col < c0 else (c0 + IMAGE - 1) / 2.0
    return int(math.floor(r + 0.5)), int(math.floor(c + 0.5))


def perturb(spec, task, episode, chunk, k, row, col, split=None):
    """The k-th span's position as the probe shows it at this chunk: (row', col')."""
    mode, salt = spec['mode'], spec.get('salt', SALT)
    if mode in ('noise', 'bias'):
        s = float(spec['sigma'])
        if s == 0:
            return row, col
        key = (salt, mode, task, int(episode)) + ((int(chunk),) if mode == 'noise' else ()) + (int(k),)
        return clamp(round(row + s * normal(*(key + ('row',))))), clamp(round(col + s * normal(*(key + ('col',)))))
    if mode == 'grid':
        g = int(spec['cell'])
        return clamp(g * (row // g) + g // 2), clamp(g * (col // g) + g // 2)
    if mode == 'q2c':
        return quadrant_centre(row, col, split or g2_split())
    raise ValueError('unknown mode %r' % (mode,))


def rewrite_memory(memory, positions, render, split=None):
    """memory with its k-th 'at <r, c>' span written at positions[k] in `render` ('coord' or 'g2')."""
    spans = list(SPAN.finditer(memory))
    if len(spans) != len(positions):
        raise ValueError('%d spans, %d positions' % (len(spans), len(positions)))
    out, last = [], 0
    for m, (r, c) in zip(spans, positions):
        if render == 'coord':
            phrase = 'at <%d, %d>' % (r, c)
        elif render == 'g2':
            import w7_text
            phrase = 'at the ' + w7_text.g2_cell('', r, c)
        else:
            raise ValueError('unknown render %r' % (render,))
        out += [memory[last:m.start()], phrase]
        last = m.end()
    out.append(memory[last:])
    return ''.join(out)


def make_spec(setting, condition, salt=SALT):
    if condition not in CONDITIONS:
        raise ValueError('coordinate probes are defined for %s, not %r' % (sorted(CONDITIONS), condition))
    return dict(parse_setting(setting), version=VERSION, salt=salt, condition=condition)


def load_spec(environ=None):
    """The probe spec of this runner process, or None (plain runner behaviour)."""
    environ = os.environ if environ is None else environ
    raw = environ.get(ENV_SPEC, '').strip()
    if not raw:
        return None
    spec = json.loads(raw)
    expected = parse_setting(spec['setting'])
    for k, v in expected.items():
        if spec.get(k) != v:
            raise ValueError('%s %s=%r does not match setting %r' % (ENV_SPEC, k, spec.get(k), spec['setting']))
    if spec.get('condition') not in CONDITIONS:
        raise ValueError('%s condition %r' % (ENV_SPEC, spec.get('condition')))
    spec.setdefault('salt', SALT)
    return spec


def module_sha256():
    with open(__file__, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


class EpisodeCoordProbe:
    """One episode: serve(own_prompt, instruction, memory) once per chunk, in chunk order."""

    def __init__(self, spec, task, episode, condition):
        if condition != spec['condition']:
            raise ValueError('probe condition %s != runner condition %s' % (spec['condition'], condition))
        self.spec, self.task, self.episode, self.condition = spec, task, int(episode), condition
        self.render = CONDITIONS[condition]
        self.split = g2_split() if (self.render == 'g2' or spec['mode'] == 'q2c') else None
        self.chunk = 0
        self.rows = []            # [chunk, spans, changed, sum |dr|+|dc|, quadrant flips]
        self.details = []         # first MAX_DETAILS changed spans: chunk, k, true, served
        self.vetoed, self.mismatch, self.errors = [], [], []
        self.radial = []          # Euclidean displacement of every span (px)

    def _own_memory(self, own_prompt, instruction, memory):
        """The memory part of the own prompt, checked against the template; None if it is not reproduced."""
        head = instruction + '\nmemory: ' if self.condition != 'I+PM' else None
        if self.condition == 'I+PM':
            lines = own_prompt.split('\n')
            if len(lines) != 3 or lines[0] != instruction or not lines[1].startswith('progress: ') \
                    or lines[2] != 'memory: ' + memory:
                return None
            return memory
        if not own_prompt.startswith(head):
            return None
        own_mem = own_prompt[len(head):]
        expect = memory if self.render == 'coord' else rewrite_memory(memory, [(int(m.group(1)), int(m.group(2)))
                                                                               for m in SPAN.finditer(memory)], 'g2')
        return own_mem if own_mem == expect else None

    def serve(self, own_prompt, instruction, memory, counter=None, max_tokens=None):
        c = self.chunk
        self.chunk += 1
        try:
            if self._own_memory(own_prompt, instruction, memory) is None:
                self.mismatch.append(c)
                self.rows.append([c, 0, 0, 0, 0])
                return own_prompt
            spans = [(int(m.group(1)), int(m.group(2))) for m in SPAN.finditer(memory)]
            served = [perturb(self.spec, self.task, self.episode, c, k, r, col, self.split)
                      for k, (r, col) in enumerate(spans)]
            moved = sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(spans, served))
            flips = 0
            if self.split is not None:
                import w7_text
                flips = sum(w7_text.g2_cell('', *a) != w7_text.g2_cell('', *b) for a, b in zip(spans, served))
            for k, (a, b) in enumerate(zip(spans, served)):
                self.radial.append(round(math.hypot(a[0] - b[0], a[1] - b[1]), 2))
                if a != b and len(self.details) < MAX_DETAILS:
                    self.details.append([c, k, list(a), list(b)])
            new_mem = rewrite_memory(memory, served, self.render)
            if self.condition == 'I+PM':
                alt = own_prompt[:len(own_prompt) - len(memory)] + new_mem
            else:
                alt = instruction + '\nmemory: ' + new_mem
            changed = int(alt != own_prompt)
            if changed and counter is not None and max_tokens:
                n = counter(alt)
                if n > int(max_tokens):
                    self.vetoed.append({'chunk': c, 'tokens': n, 'max_token_len': int(max_tokens)})
                    self.rows.append([c, len(spans), 0, moved, flips])
                    return own_prompt
            self.rows.append([c, len(spans), changed, moved, flips])
            return alt
        except Exception as exc:  # noqa: BLE001  (the probe never ends an episode)
            if len(self.errors) < 5:
                self.errors.append({'chunk': c, 'error': repr(exc)[:300]})
            self.rows.append([c, 0, 0, 0, 0])
            return own_prompt

    def summary(self):
        spans = sum(r[1] for r in self.rows)
        rad = sorted(self.radial)
        return {'version': VERSION, 'module_sha256': module_sha256(), 'spec': self.spec, 'render': self.render,
                'chunks': len(self.rows), 'chunks_with_spans': sum(1 for r in self.rows if r[1]),
                'changed_chunks': sum(r[2] for r in self.rows), 'spans': spans,
                'quadrant_flips': sum(r[4] for r in self.rows) if self.split is not None else None,
                'radial_px': {'mean': round(sum(rad) / len(rad), 2) if rad else None,
                              'median': rad[len(rad) // 2] if rad else None, 'max': rad[-1] if rad else None},
                'per_chunk_fields': ['chunk', 'spans', 'changed', 'l1_px', 'quadrant_flips'], 'per_chunk': self.rows,
                'details': self.details, 'vetoed': self.vetoed[:50], 'vetoed_chunks': len(self.vetoed),
                'own_mismatch_chunks': self.mismatch[:50], 'own_mismatch': len(self.mismatch), 'errors': self.errors}
