"""New L4 presentation adapter over the immutable accepted C4 observer.

No additional render or state reads. Empty baseline displacement remains empty.
Which texts are trained is fixed by the published release, not by this module.
"""
import robocasa_c4c10_displacement_v4 as source
from c4c10_length_text_v1 import expand, decode, MARKER

VERSION='robocasa-c4c10-length-l4-v1'
GUARD_VERSION='c4c10-length-reject-overflow-v1'
CONDITIONS=('I','I+Disp-L4')
TRAINABLE_CONDITIONS=()
PromptTokenizer=source.PromptTokenizer


class LengthPresentation:
    def original_prompt(self):
        instruction=self.metadata['instruction'].strip()
        value=self.result['displacement']
        return instruction+(MARKER+value if value else '')

    def fields(self):
        if self.result is None:raise ValueError('observe before rendering')
        prompt=expand(self.original_prompt())
        return {'displacement':prompt.split(MARKER,1)[1] if MARKER in prompt else ''}

    def prompt(self,condition,n_tokens=None,tokenizer=None):
        if condition not in CONDITIONS:raise ValueError('unknown length condition: '+condition)
        if condition=='I':return self.metadata['instruction'].strip()
        return expand(self.original_prompt())

    def prompt_guarded(self,condition,max_tokens,tokenizer,n_tokens=None):
        if tokenizer is None:raise ValueError('bound tokenizer required')
        prompt=self.prompt(condition);count=tokenizer.count(prompt)
        if max_tokens and count>max_tokens:raise ValueError('L4 prompt exceeds cap; truncation refused')
        return prompt,dict(fired=False,dropped_memory=0,dropped_progress=0,tokens_before=count,tokens=count)


class RecordContext(LengthPresentation,source.RecordContext):pass
class EpisodeContext(LengthPresentation,source.EpisodeContext):pass
