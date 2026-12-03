#!/usr/bin/env python3
"""RoboCasa365 side of the test-time text probes (Context-for-VLA, 2026-10-03). Runs in the RoboCasa sim venv next
to robocasa_context.py (passed in by the runner); only reads EpisodeContext state and extract() rows.

premature (progress claims the next step is already done)
  The next step is the online subtask estimate the C/C+PM runners already use (robocasa_context.SubtaskTracker,
  updated every frame): stage 'pick' of object X -> append "picked X"; stage 'place' of the held X with a known
  target location L (X touching/inside L) -> the pending "picked X" item becomes "put X <in/on L>" (the context
  generator's own wording, EpisodeContext._where). Stage done/other, or a place without a known target -> unchanged.
  The tracker is a heuristic (it guesses the nearest unmoved object), so 'next step' means 'the next step the online
  estimate would name'; the stage of every changed chunk is logged.
wrong referent (drawn per chunk)
  One object or fixture mention in the shown fields is replaced by another task object (receptacle by receptacle,
  other objects by other objects when possible) or another fixture of the scene. RoboCasa memory is non-'none' in
  only 0-13% of chunks, so unlike RoboMME the progress items' referents are included (both fields of I+PM).
counterfactual: not defined for RoboCasa (no task whose fields point to an alternative feasible behaviour with a
  crisp behavioural proxy); the driver plans no cf units for RoboCasa.
"""
from __future__ import annotations

import re


class RobocasaProbeAdapter:
    def __init__(self, ctxmod, ctx, task, episode, spec, shown):
        self.C, self.ctx, self.task, self.episode, self.spec = ctxmod, ctx, task, int(episode), spec
        self.shown = tuple(shown)
        self.tracker = ctxmod.SubtaskTracker() if spec.get('type') == 'prem' else None
        self.row = None
        self.counts = {'premature_noop': 0, 'premature_stage': {}, 'wref_noop': 0}
        spec_ = ctx.spec
        self.obj_words = {o: spec_.lang[o] for o in spec_.objects}
        self.receptacles = set(getattr(spec_, 'receptacles', []) or [])
        self.fx_words = sorted({w for w in spec_.fx_lang.values() if w}, key=len, reverse=True)
        words = [(w, 'obj', o) for o, w in self.obj_words.items()] + [(w, 'fx', None) for w in self.fx_words]
        words.sort(key=lambda x: -len(x[0]))     # longest first: "left steak" before "steak"
        self._mentions = words

    def observe_step(self, row, success):
        self.row = row
        if self.tracker is not None:
            self.tracker.update(self.ctx, row, success)

    # ---------------------------------------------------------------------------------------------- premature
    def premature(self, progress, memory):
        tr, ctx, C = self.tracker, self.ctx, self.C
        stage = tr.stage if tr is not None else None
        self.counts['premature_stage'][stage] = self.counts['premature_stage'].get(stage, 0) + 1
        items = C.split_items(progress)
        o = tr.object if tr is not None else None
        if stage == 'pick' and o is not None:
            claim = 'picked %s' % ctx.spec.lang[o]
            if not items or items[-1] != claim:
                return '; '.join(items + [claim]), {'advanced': 1, 'stage': 'pick', 'claim': claim}
        elif stage == 'place' and o is not None and self.row is not None:
            loc = (self.row.get('objects', {}).get(o) or {}).get('loc')
            if loc and loc != 'gripper':
                claim = 'put %s %s' % (ctx.spec.lang[o], ctx._where(o, loc))
                pending = 'picked %s' % ctx.spec.lang[o]
                if pending in items:
                    i = len(items) - 1 - items[::-1].index(pending)
                    new = items[:i] + [claim] + items[i + 1:]
                else:
                    new = items + [claim]
                if new != items:
                    return '; '.join(new), {'advanced': 1, 'stage': 'place', 'claim': claim}
        self.counts['premature_noop'] += 1
        return progress, {'advanced': 0, 'stage': stage}

    # ---------------------------------------------------------------------------------------------- wrong referent
    def _find_mentions(self, text):
        """[(start, end, word, kind, object)] of non-overlapping object/fixture mentions, longest match first."""
        taken, out = [], []
        for word, kind, obj in self._mentions:
            for m in re.finditer(r'(?<![A-Za-z0-9])%s(?![A-Za-z0-9])' % re.escape(word), text):
                if any(m.start() < e and s < m.end() for s, e in taken):
                    continue
                taken.append((m.start(), m.end()))
                out.append((m.start(), m.end(), word, kind, obj))
        return sorted(out)

    def _alternative(self, kind, obj, word, w):
        if kind == 'fx':
            alts = [x for x in self.fx_words if x != word]
        else:
            same_role = [o for o in self.obj_words if o != obj and (o in self.receptacles) == (obj in self.receptacles)
                         and self.obj_words[o] != word]
            alts = [self.obj_words[o] for o in same_role] or [x for o, x in self.obj_words.items()
                                                              if o != obj and x != word]
        alts = sorted(set(alts))
        if not alts:
            return None
        return alts[min(int(w * len(alts)), len(alts) - 1)]

    def wrong_referent(self, progress, memory, w):
        fields = {'progress': progress, 'memory': memory}
        cands = []
        for f in self.shown:
            items = self.C.split_items(fields[f])
            for i, item in enumerate(items):
                for m in self._find_mentions(item):
                    cands.append((f, i, m))
        if not cands:
            self.counts['wref_noop'] += 1
            return progress, memory, {'code': -1, 'noop': 'no object or fixture mention'}
        k = min(int(w * len(cands)), len(cands) - 1)
        f, i, (s, e, word, kind, obj) = cands[k]
        alt = self._alternative(kind, obj, word, (w * 9973.0) % 1.0)
        if alt is None:
            self.counts['wref_noop'] += 1
            return progress, memory, {'code': -1, 'noop': 'no alternative %s' % kind}
        items = self.C.split_items(fields[f])
        items[i] = items[i][:s] + alt + items[i][e:]
        fields[f] = '; '.join(items)
        return fields['progress'], fields['memory'], {'code': k, 'field': f, 'item': i, 'from': word, 'to': alt,
                                                      'kind': kind}

    def summary(self, cf_active=False):
        return {'counts': self.counts}
