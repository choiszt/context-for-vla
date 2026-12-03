"""RoboCasa365 C9: category-derived properties of observed task objects.

No actions, demo stage boundaries, future frames, contacts or hidden predicates
are read. Category metadata is consulted only for already observed objects.
The frozen v24 visibility and causal name assignment are reused read-only.
Static facts persist once observed; output never changes with hidden state.
C8 is deliberately not exposed by this C9 candidate until its own gates pass.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

VERSION = 'robocasa-c8c9-c9-v1'
CONDITIONS = ('I', 'C9')
CONDITION_NAMES = {'I': 'C[0]', 'C9': 'C[0,9]'}
PROPERTIES = ('washable', 'microwavable')
TABLE = Path(__file__).with_name('c8c9-category-properties.json')
V24_SHA256 = '3cd49095684c7aae6716001329fb102836e6c157a7c6fa704c6b6daf04425448'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def v24():
    import robocasa_context_v24 as module
    if sha(module.__file__) != V24_SHA256:
        raise ValueError('C9 requires the accepted frozen v24 module')
    return module


def read_properties(path=TABLE):
    data = json.loads(Path(path).read_text())
    if data['version'] != 'c8c9-category-properties-v1':
        raise ValueError('wrong property table')
    for cat, row in data['categories'].items():
        if any(type(row.get(k)) is not bool for k in PROPERTIES):
            raise ValueError('missing category property: ' + cat)
    return data['categories']


def is_task_object(name):
    return not any(p in name.lower() for p in ('distr', 'dstr'))


def display_category(cat):
    cat = cat.replace('_', ' ')
    return {'kettle non electric': 'kettle', 'kettle electric': 'electric kettle',
            'bread flat': 'bread', 'oil and vinegar bottle': 'oil bottle',
            'salt and pepper shaker': 'shaker', 'jug wide opening': 'jug'}.get(cat, cat)


def assets_from_env(env):
    out = {}
    for cfg in env.object_cfgs:
        name = cfg['name']; info = cfg.get('info', {})
        if name not in env.objects:
            continue
        if not info.get('cat'):
            raise ValueError('missing category: ' + name)
        out[name] = dict(category=info['cat'], task_object=is_task_object(name),
                         model=info.get('mjcf_path', ''))
    return out


class C9State:
    """Record interface with independent causal naming, not saved text replay."""
    def __init__(self, metadata, assets, properties=None, context=None):
        self.context = context if context is not None else v24().EpisodeContext.from_metadata(metadata)
        self.assets = copy.deepcopy(assets)
        self.properties = read_properties() if properties is None else properties
        self.instruction = metadata['instruction']
        self.entities = list(metadata['entities'])
        self.t = -1
        self.seen = {}
        self.facts = {}
        self.visible = set()
        self.last_input = None
        # Do not resolve hidden categories here. A missing/changed hidden asset
        # must not alter any prefix text before that asset is first observed.

    def advance(self, pixels, name_x):
        import numpy as np
        px = np.asarray(pixels)
        if px.shape != (len(self.entities), 3) or px.dtype.kind not in 'iu' or (px < 0).any() or (px > 65536).any():
            raise ValueError('invalid segmentation counts')
        self.t += 1
        c = self.context; c.t = self.t
        self.visible = {e for e, values in zip(self.entities, px) if max(values) >= 20}
        visible_objects = {o for o in c.spec.objects if 'obj:' + o in self.visible}
        c._name_x = {o: float(name_x[o]) for o in visible_objects}
        c._assign_names(None, {'objects': {o: {'visible': o in visible_objects} for o in c.spec.objects}})
        for o in c.spec.objects:
            if o not in visible_objects or o in self.seen or not is_task_object(o):
                continue
            asset = self.assets[o]
            if asset['task_object'] is not True:
                raise ValueError('task-object classification differs: ' + o)
            cat = asset['category']
            if display_category(cat) != c.spec.cat[o]:
                raise ValueError('raw/display category differs: ' + o)
            flags = self.properties[cat]
            self.facts[o] = tuple((key, flags[key]) for key in PROPERTIES)
            self.seen[o] = self.t
        self.last_input = dict(px=px.tolist(), name_x=dict(c._name_x))
        return self.prompt('C9')

    def prompt(self, condition='C9'):
        if condition == 'I':
            return self.instruction
        if condition != 'C9':
            raise ValueError('unimplemented or unreleased condition: ' + condition)
        entries = []
        for obj in self.context.spec.objects:
            if obj not in self.seen:
                continue
            words = [key if value else 'not ' + key for key, value in self.facts[obj]]
            entries.append('the ' + self.context.spec.lang[obj] + ' is ' + ' and '.join(words))
        if not entries:
            return self.instruction
        return self.instruction.rstrip().rstrip('.') + '. Object properties: ' + '; '.join(entries) + '.'

    def snapshot(self):
        return dict(prompt=self.prompt(), names=dict(self.context.spec.lang), seen=dict(self.seen),
                    facts={k: list(v) for k, v in self.facts.items()}, visible=sorted(self.visible))


class EpisodeContext:
    """Live evaluation adapter. Reuses supplied same-frame segmentation counts.

    Without supplied counts this makes exactly the existing three segmentation
    renders, with the frozen no-MSAA implementation. It does not render RGB.
    C9 updates only visibility and names, avoiding all C5/C6 event extraction.
    """
    def __init__(self, env, instruction, properties=None):
        self.base = v24().EpisodeContext(env, instruction)
        self.state = C9State(self.base.metadata(), assets_from_env(env), properties, self.base)
        self.render_calls = 0

    def observe(self, env, pixels=None):
        if pixels is None:
            pixels = v24().base._w8rc_state.entity_pixels(env, self.base.entity_map(env))
            self.render_calls += 3
        visible = {e for e, p in zip(self.state.entities, pixels) if max(p) >= 20}
        xs = {o: self.base.spec.base_x(env.sim, o) for o in self.base.spec.objects if 'obj:' + o in visible}
        return self.state.advance(pixels, xs)

    def prompt(self, condition='C9'):
        return self.state.prompt(condition)

    def prompt_guarded(self, condition, max_tokens, tokenizer, **kwargs):
        text = self.prompt(condition); count = tokenizer.count(text)
        if count > max_tokens:
            raise ValueError('C9 text exceeds configured cap; truncation is not authorized: %d > %d' % (count, max_tokens))
        return text, dict(fired=False, tokens=count, tokens_before=count)

    def metadata(self):
        return dict(version=VERSION, v24=self.base.metadata(), assets=copy.deepcopy(self.state.assets))
