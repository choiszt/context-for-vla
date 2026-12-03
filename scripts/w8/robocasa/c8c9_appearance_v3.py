"""Candidate C8 formatting and causal state; not a released condition.

L2 gives primary color(s); L3 adds primary shape and material(s), matching the
one-shape-clause LIBERO default. L4 adds the currently visible orientation and
open/closed/on/off state. No pose is remembered through occlusion. No positions,
contacts or relations are accepted by this interface. Missing seen appearance
or visible pose is an error, never a silently dropped object.
"""
from __future__ import annotations
import copy
import math
import hashlib
from pathlib import Path
import numpy as np

VERSION='robocasa-c8c9-appearance-candidate-v3'
CONDITIONS={'OB2':2,'OB3':3,'OB4':4}
NAMES={k:'C[0,8]_F[L%d]'%v for k,v in CONDITIONS.items()}
MATERIAL={'paper_cardboard':'cardboard','wood':'wooden','food':'food', 'unclear':'uncertain material'}
SHAPE={'spherical':'spherical','round':'round','oval':'oval','cylindrical':'cylindrical',
       'conical':'conical','tapered':'tapered','boxy':'boxy','rectangular':'rectangular',
       'flat':'flat','thin':'thin','elongated':'elongated','curved':'curved','bowl_shaped':'bowl shaped','irregular':'irregular'}
SUPPORT_WORDS={'counter','dining table','table','stool'}

V24_SHA256='3cd49095684c7aae6716001329fb102836e6c157a7c6fa704c6b6daf04425448'


def is_task_object(name):
    return not any(part in name.lower() for part in ('distr','dstr'))


def asset_path(path):
    return path.split('/assets/',1)[-1]


def fixture_word(reference, word, info):
    # The accepted v24 fixture alias is an implementation name, not user text.
    # Only this proven unique-Sink alias is normalized here, in C8 alone.
    if reference=='init_robot_base_ref':
        if info.get('cls')!='Sink':raise ValueError('unproven C8 sink alias')
        return 'sink'
    return word


def quat_matrix(quaternion):
    q=np.asarray(quaternion,dtype=float)
    if q.shape!=(4,) or not np.isfinite(q).all() or abs(float(q@q)-1)>1e-5:
        raise ValueError('invalid observed quaternion')
    q=q/np.linalg.norm(q);w,x,y,z=q
    return np.asarray([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                       [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                       [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


class ObservedNames:
    """Use v24 causal naming without computing C9 property facts or C5/C6."""
    def __init__(self, metadata, context=None):
        import robocasa_context_v24 as v24
        if hashlib.sha256(Path(v24.__file__).read_bytes()).hexdigest()!=V24_SHA256:
            raise ValueError('C8 requires the frozen accepted v24')
        self.context=context if context is not None else v24.EpisodeContext.from_metadata(metadata)
        self.entities=list(metadata['entities']);self.t=-1;self.visible=set()

    def advance(self,pixels,name_x):
        px=np.asarray(pixels)
        if px.shape!=(len(self.entities),3) or px.dtype.kind not in 'iu' or (px<0).any() or (px>65536).any():
            raise ValueError('invalid segmentation counts')
        self.t+=1;c=self.context;c.t=self.t
        self.visible={e for e,p in zip(self.entities,px) if max(p)>=20}
        observed={o for o in c.spec.objects if 'obj:'+o in self.visible}
        c._name_x={o:float(name_x[o]) for o in observed}
        if not all(np.isfinite(x) for x in c._name_x.values()):raise ValueError('nonfinite visible naming coordinate')
        c._assign_names(None,{'objects':{o:{'visible':o in observed} for o in c.spec.objects}})


def static_phrase(name,asset,level):
    colors=asset['colors'];mats=asset['materials'];shapes=asset['shape']
    if not colors or not mats or not shapes:raise ValueError('incomplete static appearance')
    color=' and '.join(colors)
    if level==2:return 'the '+color+' '+name
    shape=SHAPE[shapes[0]]
    shape_article='an' if shape[0] in 'aeiou' else 'a'
    material=' and '.join(MATERIAL.get(m,m) for m in mats)
    if 'unclear' in mats:
        # Do not turn disagreement/uncertainty into a confident material label.
        return 'the '+color+' '+name+' with '+shape_article+' '+shape+' shape and uncertain material'
    return 'the '+color+' '+material+' '+name+' with '+shape_article+' '+shape+' shape'

def orientation(quaternion,canonical_up):
    import numpy as np
    up=np.asarray(canonical_up,dtype=float)
    if up.shape!=(3,) or not np.isclose(np.linalg.norm(up),1):raise ValueError('invalid asset up axis')
    z=float((quat_matrix(quaternion)@up)[2])
    return 'upright' if z>=math.sqrt(.5) else 'upside down' if z<=-math.sqrt(.5) else 'lying on its side'

def fixture_details(row,features):
    text=[]
    for key,value in row.items():
        if key in ('open','closed','on','water') or key.startswith(('on:', 'burner:')):
            if type(value) is not bool:raise ValueError('nonboolean fixture predicate: '+key)
    if 'door' in features:
        if not all(k in row for k in ('open','closed')):raise ValueError('missing observed door state')
        if row['open'] and row['closed']:raise ValueError('conflicting door predicates')
        text.append('open' if row['open'] else 'closed' if row['closed'] else 'partly open')
    if 'turned_on' in features:
        keys=[k for k in row if k=='on' or k.startswith('on:')]
        if not keys:raise ValueError('missing observed on/off state')
        for key in sorted(keys):
            part='' if key=='on' else key.split(':',1)[1].replace('_',' ')+' '
            text.append(part+('on' if row[key] else 'off'))
    if 'water' in features:
        if 'water' not in row:raise ValueError('missing observed faucet state')
        text.append('faucet on' if row['water'] else 'faucet off')
    # Burner and toaster key spelling must be supplied by the pinned v24 raw
    # record; rack/position words are deliberately not part of C8.
    for key,value in sorted(row.items()):
        if key.startswith('burner:'):
            text.append(key.split(':',1)[1].replace('_',' ')+' burner '+('on' if value else 'off'))
        elif key.startswith('lever:'):
            if value not in ('down','up','mid'):raise ValueError('unknown observed toaster lever state')
            text.append(key.split(':',1)[1].replace('_',' ')+' lever '+dict(down='lowered',up='raised',mid='partly lowered')[value])
    if 'burners' in features and not any(k.startswith('burner:') for k in row):
        raise ValueError('missing observed burner states')
    if 'toaster_lever' in features and not any(k.startswith('lever:') for k in row):
        raise ValueError('missing observed lever states')
    return text

class AppearanceState:
    def __init__(self,metadata,objects,fixtures,table,context=None):
        self.naming=ObservedNames(metadata,context)
        self.metadata=copy.deepcopy(metadata);self.objects=copy.deepcopy(objects);self.fixtures=copy.deepcopy(fixtures)
        self.table=table;self.static={};self.seen={};self.current={};self.t=-1
        self.entities=list(metadata['entities'])
        self.selected_objects=[o for o in metadata['objects'] if is_task_object(o)]
        # Named task appliances/containers; static support surfaces are spatial
        # reference backgrounds, not new C8 targets.
        self.selected_fixtures=[r for r,w in metadata['fixtures'].items() if w not in SUPPORT_WORDS and fixtures.get(r,{}).get('cls') not in ('Counter','Stool')]

    def advance(self,pixels,name_x,quaternions=None,fixture_states=None):
        self.naming.advance(pixels,name_x);self.t=self.naming.t;visible=self.naming.visible
        self.current={};quaternions=quaternions or {};fixture_states=fixture_states or {}
        for o in self.selected_objects:
            e='obj:'+o
            if e not in visible:continue
            if e not in self.seen:
                asset=self.table[asset_path(self.objects[o]['model'])]
                self.static[e]=copy.deepcopy(asset);self.seen[e]=self.t
            self.current[e]=None if o not in quaternions else [orientation(quaternions[o],self.static[e]['canonical_up_axis'])]
        for ref in self.selected_fixtures:
            e='fx:'+ref
            if e not in visible:continue
            if e not in self.seen:
                asset=self.table[asset_path(self.fixtures[ref]['model'])]
                self.static[e]=copy.deepcopy(asset);self.seen[e]=self.t
            features=self.metadata['features'][ref]
            self.current[e]=None if features and ref not in fixture_states else fixture_details(fixture_states.get(ref,{}),features)

    def prompt(self,condition):
        level=CONDITIONS[condition];entries=[]
        ordered=[('obj:'+o,self.naming.context.spec.lang.get(o)) for o in self.selected_objects]
        ordered += [('fx:'+r,fixture_word(r,self.metadata['fixtures'][r],self.fixtures[r]))
                    for r in self.selected_fixtures if 'fx:'+r in self.seen]
        for entity,name in ordered:
            if entity not in self.seen:continue
            if not name:raise ValueError('missing observed name')
            phrase=static_phrase(name,self.static[entity],level)
            if level==4 and entity in self.current:
                if self.current[entity] is None:raise ValueError('visible L4 dynamic evidence missing: '+entity)
                if self.current[entity]:phrase+=', '+', '.join(self.current[entity])
            entries.append(phrase)
        instruction=self.metadata['instruction']
        return instruction if not entries else instruction.rstrip().rstrip('.')+'. Objects: '+'; '.join(entries)+'.'
