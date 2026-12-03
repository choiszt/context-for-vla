"""RoboCasa365 observable displacement (C4) and state, location and robot text (C10--C12).

Reuses the frozen v24 causal observer and the frozen current-state wording.
Legacy records supply only geometry/proprioception, never names/held/locations.
C4 consumes an external, audited causal target selector. An absent or unseen
target produces no displacement line. It never chooses the nearest object.
"""
from __future__ import annotations

import copy
import math

import robocasa_context_v24 as rc
import w8rc_state as st
import w8rc_text as text

VERSION = 'robocasa-c4c10-observable-v1'
GUARD_VERSION = 'c4c10-full-items-eval-only-v1'
PromptTokenizer = rc.PromptTokenizer
CONDITIONS = ('I', 'I+Disp', 'I+St')
TRAINABLE_CONDITIONS = ()
DISPLAY_NAMES = {'I+Disp': 'C[0,4]_F[P2·cm]', 'I+St': 'C[0,10,11,12]'}
AXES = (('forward', 'back'), ('left', 'right'), ('up', 'down'))
MIN_CM = 2.0


def displacement(vector_m):
    """Same axis threshold, rounding and wording as RoboMME w8_text.P2."""
    if len(vector_m) != 3 or not all(math.isfinite(float(x)) for x in vector_m):
        raise ValueError('invalid target-minus-eef vector')
    parts = []
    for m, (positive, negative) in zip(vector_m, AXES):
        cm = float(m) * 100
        if abs(cm) < MIN_CM:
            continue
        parts.append('%d cm %s' % (int(math.floor(abs(cm) + .5)), positive if cm > 0 else negative))
    return 'move ' + text.join_and(parts) if parts else 'stay at the target'


def rotate_world_vector_to_base(rotation9, vector):
    if len(rotation9) != 9 or len(vector) != 3:
        raise ValueError('invalid rotation/vector dimensions')
    if not all(math.isfinite(float(x)) for x in list(rotation9) + list(vector)):
        raise ValueError('nonfinite geometry')
    # Same fixed evaluation order as w8rc_state._rel; no rounding before cm.
    return st._rel(rotation9, (0., 0., 0.), vector)


def geometry_from_prior(prior_frame):
    """Whitelist only measured geometry; discard legacy loc, held and names."""
    return {'projection': {k:list(v[:3]) for k,v in prior_frame['obj'].items()},
            'fing': list(prior_frame['fing']), 'eef': list(prior_frame['eef'])}


def scene_schema(prior_scene):
    """Immutable class/feature metadata only; never take final-episode names."""
    return {'fixtures': [{k:copy.deepcopy(f[k]) for k in ('key','word','cls','features','rack_words')}
                         for f in prior_scene['fixtures']]}


class RecordContext:
    def __getattr__(self, name):
        return getattr(object.__getattribute__(self,'ctx'),name)

    def __init__(self, metadata, schema):
        self.ctx = rc.EpisodeContext.from_metadata(metadata)
        self.schema = copy.deepcopy(schema)
        expected = list(metadata['fixtures'])
        if [f['key'] for f in schema['fixtures']] != expected:
            raise ValueError('fixture order differs from accepted metadata')
        for f in schema['fixtures']:
            if f['word'] != metadata['fixtures'][f['key']] or list(f['features']) != list(metadata['features'][f['key']]):
                raise ValueError('fixture schema mismatch')
        self.scene = self.frame = self.geometry = None
        self.target = None

    def advance(self, record, geometry, target=None):
        self.ctx.advance(record['raw'], record['px'], record['name_x'])
        return self._after_observe(geometry, target)

    def _after_observe(self, geometry, target):
        c = self.ctx
        self.geometry = copy.deepcopy(geometry)
        self.target = copy.deepcopy(target)
        visible = {e for e,v in c.entity_visible.items() if v}
        objects = []
        entries = {}
        for o in c.spec.objects:
            if 'obj:' + o not in visible:
                continue
            if o not in c.spec.lang or c.named_at[o] > c.t:
                raise ValueError('visible object lacks a causal name')
            row, col, inside = geometry['projection'][o]
            if inside and (row is None or col is None or not (0 <= row < 256 and 0 <= col < 256)):
                raise ValueError('invalid in-image projection')
            loc = c.obj[o]['loc'].value
            if loc not in (None, 'gripper') and loc not in visible:
                loc = None
            entries[o] = [row,col,inside,loc,int(bool(c.obj[o]['held']))]
            objects.append({'key':o,'lang':c.spec.lang[o],'cat':c.spec.cat[o]})
        fx = {}
        for (ref,feat), deb in sorted(c.fx.items(), key=lambda x:(str(x[0][0]),str(x[0][1]))):
            if 'fx:' + str(ref) not in visible or not c.spec.features.get(ref):
                continue
            if hasattr(deb,'value') and deb.value is not None:
                fx.setdefault(ref,{})[feat] = st._plain(deb.value)
        self.scene = dict(entities=list(c._entities),vis_min_px=20,objects=objects,
                          fixtures=copy.deepcopy(self.schema['fixtures']))
        self.frame = dict(px=c.px.tolist(),obj=entries,fx=fx,fing=list(geometry['fing']),eef=list(geometry['eef']))
        if len(self.frame['fing']) != 2 or not all(math.isfinite(float(x)) for x in self.frame['fing']):
            raise ValueError('invalid finger observations')
        return self.fields()

    def _displacement(self):
        target = self.target
        if target is None:
            return ''
        # The selector must bind its evidence to the SAME current prefix. Its
        # provenance/semantic acceptance remains an independent release gate.
        required = ('entity','observed_at','selector_version','point_world','base_rotation9','skill')
        if any(k not in target for k in required):
            raise ValueError('incomplete causal target contract')
        if target['observed_at'] != self.ctx.t:
            raise ValueError('target is not current-frame bound')
        entity = target['entity']
        if not self.ctx.entity_visible.get(entity,False):
            return ''
        if not target['selector_version']:
            raise ValueError('unversioned target selector')
        if entity.startswith('obj:') and entity[4:] not in self.ctx.spec.lang:
            raise ValueError('unnamed target')
        eef = self.ctx.last_raw_row['eef']
        delta = [float(p)-float(q) for p,q in zip(target['point_world'],eef)]
        vector = list(rotate_world_vector_to_base(target['base_rotation9'],delta))
        # Explicit mode, same above-target convention as RoboMME's 'top of'.
        if target.get('above_target',False):
            vector[2] = 0.
        return displacement(vector)

    def fields(self):
        if self.scene is None:
            raise ValueError('observe before rendering')
        return {'status':text.status(self.scene,self.frame),
                'layout':text.layout(self.scene,self.frame,'P1'),
                'robot':text.robot(self.scene,self.frame,'P0'),
                'displacement':self._displacement()}

    def prompt(self, condition):
        if condition not in CONDITIONS:
            raise ValueError('unknown c4c10 condition '+condition)
        f = self.fields()
        keys = {'I':(), 'I+Disp':('displacement',), 'I+St':('status','layout','robot')}[condition]
        return text.lines_prompt(self.ctx.instruction.strip(),[(k,f[k]) for k in keys])

    def prompt_guarded(self, condition, max_tokens, tokenizer, n_tokens=None):
        count=tokenizer.count if hasattr(tokenizer,'count') else tokenizer
        if condition=='I+St':
            return text.fit_prompt(condition,self.ctx.instruction,self.scene,self.frame,max_tokens,count)
        prompt=self.prompt(condition);n=count(prompt) if count else None
        if max_tokens and n>max_tokens:
            raise ValueError('c4c10 prompt exceeds policy token budget')
        return prompt,dict(fired=False,dropped_memory=0,dropped_progress=0,tokens_before=n,tokens=n)

    def snapshot(self):
        return {'frame':self.ctx.t,'fields':self.fields(),
                'prompts':{k:self.prompt(k) for k in CONDITIONS},
                'names':dict(self.ctx.spec.lang),'named_at':dict(self.ctx.named_at)}


class EpisodeContext(RecordContext):
    """Live adapter; callers may share the current frame's segmentation counts.

    Without shared pixels this performs exactly three additional segmentation
    passes per observe. Does not render RGB. No future demonstration is used.
    """
    def __init__(self, env, instruction):
        self.ctx = rc.EpisodeContext(env,instruction)
        self.schema = scene_schema(st.scene_info(env,self.ctx,self.ctx.entity_map(env)))
        self.scene = self.frame = self.geometry = self.target = None
        self.render_calls = 0

    def observe(self, env, pixels=None, target=None):
        if pixels is None:
            self.render_calls += 3
        self.ctx.observe(env,pixels=pixels)
        c = self.ctx
        emap = c.entity_map(env)
        projection = {}
        for o in c.spec.objects:
            if c.entity_visible.get('obj:'+o,False):
                projection[o] = list(st.base_pixel(env.sim,emap.cam_ids[0],st._floats(env.sim.data.body_xpos[c.spec.body_id[o]])))
        geometry = dict(projection=projection,
                        fing=[round(float(env.sim.data.qpos[a]),st.ROUND) for a in c.spec.finger_qpos],
                        eef=st.eef_in_base(env,c.spec))
        return self._after_observe(geometry,target)
