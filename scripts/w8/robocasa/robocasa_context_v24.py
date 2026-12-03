"""Observable C5/C6 adapter over the frozen v2.3 detector and text formats.

The simulator supplies predicates; only visible entities may update the causal
tracker. Appliance visibility authorizes its component predicates.
Hidden held/pose/contact/fixture values never update text state. Naming uses the
objects observed so far, never a forced name or the future category population.
The v2.3 implementation, thresholds and existing releases remain unchanged.

advance(row, pixels, name_x) is also the record-driven interface for independent
prefix/hidden-state audits. Its row is extract() output, NOT legacy smoothed
w8rc records. Using the latter would silently preserve hidden-state history.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import robocasa_context_v23 as base

BASE_SHA256 = 'f8b4958a80887ee99ab4061b2839dbddc81d043d1866545f1bc3b2ed56c9d766'
if hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest() != BASE_SHA256:
    raise RuntimeError('v2.4 requires the frozen v2.3 source')
VERSION = 'robocasa-observable-c5c6-v2.4'
OBSERVABILITY_VERSION = 'visible-only-updates-appliance20-v1'
VIS_MIN_PX = base.VIS_MIN_PX
CONDITIONS = ('I', 'I+P', 'I+M', 'I+PM')
GUARD_VERSION = base.GUARD_VERSION
NONE = base.NONE
render_prompt = base.render_prompt
fit_prompt = base.fit_prompt
PromptTokenizer = base.PromptTokenizer
split_items = base.split_items


class UnobservedNameError(ValueError):
    pass


class EpisodeContext(base.EpisodeContext):
    def __init__(self, env, instruction):
        super().__init__(env, instruction)
        self.spec.receptacles = [o for o in self.spec.objects if base.receptacle_cats_fixed(self.spec.cat[o])]
        self._setup_observable_state()
        emap = self.entity_map(env)
        if emap.missing:
            raise ValueError('unmapped segmentation entities: %r' % emap.missing)
        self._entities = list(emap.entities)
        # An alias is accepted only with the existing root-body proof and the
        # narrow static-fixture class restriction. It never becomes a new event.
        for owner, alias in emap.shared:
            if not owner.startswith('fx:') or not alias.startswith('fx:'):
                raise ValueError('non-fixture shared segmentation root')
            a,b = owner[3:],alias[3:]
            fa,fb = self.spec.fixtures[a],self.spec.fixtures[b]
            if type(fa).__name__ != type(fb).__name__ or type(fa).__name__ not in ('Counter','Stool'):
                raise ValueError('unverified dynamic/shared fixture alias')
            if self.spec.features[a] or self.spec.features[b]:
                raise ValueError('static alias has dynamic features')
            if owner in self._aliases or alias in self._aliases:
                raise ValueError('alias chain or duplicate')
            self._aliases[alias] = owner

    def _setup_observable_state(self):
        self._entities = []
        self._aliases = {}
        self._name_x = {}
        self.last_raw_row = None
        self.last_observed_row = None
        self.memory_sources = []
        self.rejected_hidden_targets = 0

    def metadata(self):
        s = self.spec
        return dict(version=VERSION, instruction=self.instruction, objects=list(s.objects),
                    categories=dict(s.cat), radii=dict(s.size_radius), fixtures=dict(s.fx_lang),
                    features=copy.deepcopy(s.features), containers=list(s.containers),
                    rack_words=[[r,f,w] for (r,f),w in s.rack_word.items()],
                    entities=list(self._entities), aliases=dict(self._aliases))

    @classmethod
    def from_metadata(cls, meta):
        if meta['version'] != VERSION:
            raise ValueError('wrong observable-record version')
        c = cls.__new__(cls)
        objects = list(meta['objects']); groups = {}
        for o in objects: groups.setdefault(meta['categories'][o],[]).append(o)
        c.spec = SimpleNamespace(objects=objects, cat=dict(meta['categories']), groups=groups,
                                 size_radius=dict(meta['radii']), lang={}, fx_lang=dict(meta['fixtures']),
                                 fixtures={r:None for r in meta['fixtures']}, features=copy.deepcopy(meta['features']),
                                 containers={r:None for r in meta['containers']},
                                 rack_word={(r,f):w for r,f,w in meta['rack_words']},
                                 receptacles=[o for o in objects if base.receptacle_cats_fixed(meta['categories'][o])])
        c.instruction = meta['instruction']; c.t = -1; c.events=[]; c.items=[]
        c.obj = {o:dict(held=False, grasp_run=0, free_run=0, loc=base._Debounce(base.LOC_STABLE), pending=None,
                        last_seen=None, seen=False, water_steps=0, touch={}, rest=None,
                        last_held_t=-10**9, placed_t=-10**9, placed_pos=None, adjust=None,
                        vis=base._Debounce(base.VIS_STABLE), vis_now=False, last_vis_t=-1,
                        last_seen_pos=None, first_vis_t=None, visible=False) for o in objects}
        c.fx={};c.door_ext={};c.door_armed={};c.spouts=set();c._fields=(NONE,NONE)
        c._progress_items=[];c._memory_items=[];c._memory_vis_t=[]
        c.named_at={};c.forced={};c.group_style={};c.fx_seen={};c.fx_last_closed={}
        c.px=None;c.entity_visible={};c._emap=None;c._env=None
        c._setup_observable_state();c._entities=list(meta['entities']);c._aliases=dict(meta['aliases'])
        return c

    def observe(self, env, pixels=None):
        """Live path; validated cached pixels are allowed for state-only replay."""
        self._env = env
        emap = self.entity_map(env)
        if list(emap.entities) != self._entities:
            raise ValueError('entity map changed within episode')
        px = base._w8rc_state.entity_pixels(env, emap) if pixels is None else pixels
        visible = {e for e,p in zip(self._entities,px) if max(p)>=VIS_MIN_PX}
        row = self.extract_observed(env, visible)
        xs = {o:self.spec.base_x(env.sim,o) for o in self.spec.objects if 'obj:'+o in visible}
        for o,r in row['objects'].items():
            r['under_water_by_fixture']={}
            if 'obj:'+o not in visible:continue
            for ref,fx in self.spec.fixtures.items():
                if 'fx:'+ref in visible and 'water' in self.spec.features.get(ref,()):
                    r['under_water_by_fixture'][ref]=bool(fx.check_obj_under_water(env,o))
        return self.advance(row, px, xs)

    def extract_observed(self, env, visible):
        # Mask before resolving contacts/containers, not after selecting a
        # hidden target: otherwise moving an unseen bowl could steal a visible
        # object's location from the counter. Preserve entity indices.
        spec = copy.copy(self.spec)
        spec.geom_entity = spec.geom_entity.copy()
        for i, entity in enumerate(spec.entities):
            if entity != 'gripper' and self._aliases.get(entity,entity) not in visible:
                spec.geom_entity[spec.geom_entity == i] = -1
        spec.receptacles = [o for o in spec.receptacles if 'obj:'+o in visible]
        spec.int_regions = {r:v for r,v in spec.int_regions.items()
                            if self._aliases.get('fx:'+r,'fx:'+r) in visible}
        spec.features = {r:v for r,v in spec.features.items() if 'fx:'+r in visible}
        return base.extract(env, spec)

    def advance(self, row, pixels, name_x):
        """Advance from one complete, causally available raw predicate record."""
        px = np.asarray(pixels)
        if px.shape != (len(self._entities),3) or px.dtype.kind not in 'iu' or np.any(px<0) or np.any(px>65536):
            raise ValueError('invalid per-entity pixel counts')
        self.t += 1; self.px = px.copy();self._name_x = dict(name_x)
        self.entity_visible = {e:bool(max(p)>=VIS_MIN_PX) for e,p in zip(self._entities,px)}
        self.last_raw_row = copy.deepcopy(row)
        projected = copy.deepcopy(row)
        projected['fixtures_visible'] = {r:self.entity_visible.get('fx:'+r,False) for r in self.spec.fixtures}
        for r,v in projected['fixtures_visible'].items():
            if v:self.fx_seen.setdefault(r,self.t)
        visible = {o for o in self.spec.objects if self.entity_visible.get('obj:'+o,False)}
        # Read no hidden object predicate at all: replace its entire row. This
        # makes hidden perturbation tests cover missing as well as altered keys.
        projected['objects'] = {o:copy.deepcopy(row['objects'][o]) if o in visible else {'visible':False}
                                for o in self.spec.objects}
        projected['fixtures'] = {r:copy.deepcopy(v) for r,v in row['fixtures'].items()
                                 if projected['fixtures_visible'].get(r,False)}
        for o in visible:
            r = projected['objects'][o];r['visible']=True
            r['held_contacts']=[q for q in r['held_contacts'] if q in visible]
            r['under_water']=any(bool(v) and projected['fixtures'].get(ref,{}).get('water',False)
                                 for ref,v in r.get('under_water_by_fixture',{}).items())
            loc=self._aliases.get(r.get('loc'),r.get('loc'))
            if loc not in (None,'gripper') and not self.entity_visible.get(loc,False):
                loc=None;self.rejected_hidden_targets+=1
            r['loc']=loc
        self._assign_names(None,projected)
        self._update_fixtures(projected)
        self._update_fixture_observations(projected)
        self._update_objects(projected)
        self.last_observed_row=projected
        self._fields=(self._render_progress(),self._render_memory(projected))
        return projected

    def _assign_names(self, env, row):
        new=[o for o in self.spec.objects if o not in self.spec.lang and row['objects'][o]['visible']]
        for cat,members in self.spec.groups.items():
            first=[o for o in members if o in new]
            if first:self._name_group(cat,first,None,forced=False)

    def _name_group(self, cat, new, sim, forced):
        if forced:raise UnobservedNameError('cannot force an unseen object name')
        known=[o for o in self.spec.objects if o in self.spec.lang and self.spec.cat[o]==cat]
        order=sorted(new,key=lambda o:(self._name_x[o],self.spec.objects.index(o))) if len(new)>1 else list(new)
        if known:
            for j,o in enumerate(order,len(known)+1):
                self.spec.lang[o]='%s %d'%(cat,j);self.named_at[o]=self.t
            return
        # Reuse v2.3's size/LR/numeric rules, with ONLY the presently observed
        # members. A future hidden object cannot turn today's sole cup into cup 1.
        oldgroup=self.spec.groups[cat];oldx=getattr(self.spec,'base_x',None)
        self.spec.groups[cat]=list(order);self.spec.base_x=lambda _sim,o:self._name_x[o]
        try:super()._name_group(cat,list(order),sim,forced=False)
        finally:
            self.spec.groups[cat]=oldgroup
            if oldx is None:del self.spec.base_x
            else:self.spec.base_x=oldx

    def _name(self, o):
        if o not in self.spec.lang:raise UnobservedNameError('unobserved object '+o)
        return self.spec.lang[o]

    def _update_objects(self, row):
        all_objects=self.spec.objects
        visible=[o for o in all_objects if row['objects'][o]['visible']]
        # v2.3's event thresholds and update equations run on visible entities
        # only. Hidden state is frozen; visibility debounce still advances.
        self.spec.objects=visible
        try:super()._update_objects(row)
        finally:self.spec.objects=all_objects
        for o in all_objects:
            if o in visible:continue
            st=self.obj[o];st['visible']=False
            _,st['vis_now']=st['vis'].update(False)
            # Candidates must be supported by consecutive *observed* frames.
            st['loc'].candidate=None;st['loc'].count=0
            st['grasp_run']=0;st['free_run']=0

    def _update_fixtures(self, row):
        for key,deb in self.fx.items():
            if hasattr(deb,'candidate') and not row['fixtures_visible'].get(key[0],False):
                deb.candidate=None;deb.count=0
        super()._update_fixtures(row)

    def _render_memory(self, row):
        facts=[];ages=[];sources=[]
        for o in self.spec.objects:
            st=self.obj[o];loc=st['last_seen']
            # Current hidden held is deliberately NOT consulted. Last observed
            # gripper location already suppresses a last-seen-held memory fact.
            if st['vis_now'] or not st['seen'] or loc in (None,'gripper'):continue
            if loc.startswith('obj:') and loc[4:] not in self.spec.lang:continue
            if loc.startswith('fx:') and loc[3:] not in self.fx_seen:continue
            where=self._where(o,loc)
            if loc.startswith('fx:') and loc[3:] in self.spec.containers and self.fx_last_closed.get(loc[3:]):
                where+=' (closed)'
            facts.append(self._name(o)+' '+where);ages.append(st['last_vis_t'])
            sources.append(dict(object=o,location=loc,observed_at=st['last_vis_t']))
        self._memory_items=facts[:base.MAX_MEMORY_FACTS];self._memory_vis_t=ages[:base.MAX_MEMORY_FACTS]
        self.memory_sources=sources[:base.MAX_MEMORY_FACTS]
        return '; '.join(self._memory_items) if facts else NONE
