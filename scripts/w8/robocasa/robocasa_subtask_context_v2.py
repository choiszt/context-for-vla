"""Unreleased C1 runner entrypoint. Intentionally no CONDITIONS_W2 export."""
from robocasa_subtask_v2 import EpisodeSubtask
from robocasa_context_v23 import PromptTokenizer

VERSION = 'robocasa-causal-subtask-context-candidate-v2'
GUARD_VERSION = 'subtask-reject-overflow-v1'
CONDITIONS = ('I', 'I+Step')
TRAINABLE_CONDITIONS = ()


class EpisodeContext(EpisodeSubtask):
    @property
    def t(self):return self.state.t

    @property
    def events(self):return self.state.events

    def prompt(self, condition, n_tokens=None, tokenizer=None):
        instruction=self.state.meta['instruction']
        if condition=='I':return instruction
        if condition=='I+Step':return instruction+'\nsubtask: '+self.fields()['subtask']
        raise ValueError('unsupported C1 condition: '+condition)

    def prompt_guarded(self, condition, max_tokens, tokenizer, n_tokens=None):
        text=self.prompt(condition)
        if tokenizer is None:raise ValueError('bound tokenizer required')
        count=tokenizer.count(text)
        if max_tokens and count>max_tokens:
            raise ValueError('C1 prompt exceeds token cap; truncation refused')
        return text,dict(fired=False,dropped_memory=0,dropped_progress=0,
                         tokens_before=count,tokens=count)
