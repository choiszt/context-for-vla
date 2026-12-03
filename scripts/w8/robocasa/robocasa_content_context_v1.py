"""Unreleased C2 runner adapter. No legacy W2Extension dispatch is exported.

The candidate and its full dependency set must pass the release manifest gates
before use in training/evaluation. This module never truncates an overlong plan.
"""
import copy

from robocasa_plan_v1 import EpisodePlan, PlanState
from robocasa_context_v23 import PromptTokenizer

VERSION = 'robocasa-content-causal-candidate-v1'
CONDITIONS = ('I', 'I+Plan')
TRAINABLE_CONDITIONS = ()
GUARD_VERSION = 'content-reject-overflow-v1'


def render_prompt(condition, instruction, plan):
    if condition == 'I':
        return instruction
    if condition == 'I+Plan':
        return instruction + ('\nremaining plan: ' + plan if plan else '')
    raise ValueError('unsupported candidate condition: ' + condition)


class EpisodeContext(EpisodePlan):
    @property
    def t(self):
        return self.state.t

    @property
    def events(self):
        return self.state.events

    @classmethod
    def from_metadata(cls, meta):
        """Pure record path; it cannot render or inspect a simulator."""
        obj = cls.__new__(cls)
        obj.state = PlanState(meta)
        obj.entities = list(meta['entities'])
        obj.plan = copy.deepcopy(meta['plan'])
        obj.px = None
        obj.render_calls = 0
        return obj

    def observe(self, env, pixels=None):
        import numpy as np
        import w8rc_state as ws
        if pixels is None:
            pixels = ws.entity_pixels(env, self.emap)
            self.render_calls += 3
        record = super().observe(env, pixels=pixels)
        self.px = np.asarray(pixels).copy()
        return record

    def advance(self, record):
        self.state.advance(record)
        return self.fields()

    def fields(self):
        return {'plan': self.state.fields()['plan']}

    def prompt(self, condition, n_tokens=None, tokenizer=None):
        return render_prompt(condition, self.state.meta['instruction'], self.fields()['plan'])

    def prompt_guarded(self, condition, max_tokens, tokenizer, n_tokens=None):
        text = self.prompt(condition)
        if tokenizer is None:
            raise ValueError('a bound tokenizer is required for the content length gate')
        tokens = tokenizer.count(text)
        if max_tokens and tokens > max_tokens:
            raise ValueError('content prompt has %d tokens > max_token_len %d; truncation refused'
                             % (tokens, max_tokens))
        return text, dict(fired=False, dropped_memory=0, dropped_progress=0,
                          tokens_before=tokens, tokens=tokens)
