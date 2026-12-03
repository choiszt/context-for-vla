"""Audit-only fixture topology and current selected-target geometry.

These are candidate metric anchors, not accepted target choices. No generic
name match or centre is promoted to a production C4 anchor. Geometry is read
only after a same-frame, unique, currently visible causal target is bound.
"""
from robocasa_c4c10_displacement_v1 import target_gate


def fixture_inventory(env,selector):
    model=env.sim.model;parent=list(map(int,model.body_parentid));out={}
    for ref,fx in selector.scene.spec.fixtures.items():
        entity='fx:'+ref
        if entity not in selector.entities:continue
        root=int(model.body_name2id(fx.root_body));owned={root}
        for b in range(root+1,int(model.nbody)):
            if parent[b] in owned:owned.add(b)
        row=dict(entity=entity,fixture_class=type(fx).__name__,root_body=fx.root_body,
                 naming_prefix=fx.naming_prefix,sites=[],geoms=[],bodies=[],joints=[])
        for b in sorted(owned):row['bodies'].append(dict(id=b,name=model.body_id2name(b),parent=parent[b]))
        for kind,count,owners in [('site',int(model.nsite),model.site_bodyid),
                                  ('geom',int(model.ngeom),model.geom_bodyid),('joint',int(model.njnt),model.jnt_bodyid)]:
            names=getattr(model,kind+'_id2name')
            for i,b in enumerate(owners):
                if int(b) not in owned:continue
                item=dict(id=i,name=names(i),body=int(b))
                if kind=='joint':item['qpos_address']=int(model.jnt_qposadr[i])
                else:
                    item['local_pos']=[float(v) for v in getattr(model,kind+'_pos')[i]]
                    item['size']=[float(v) for v in getattr(model,kind+'_size')[i]]
                row[{'site':'sites','geom':'geoms','joint':'joints'}[kind]].append(item)
        out[entity]=row
    return out


def current_fixture_candidates(env,target,record,inventory):
    reason=target_gate(target,set(record['visible']),record['t'])
    if reason or not target['entity'].startswith('fx:'):return None
    entity=target['entity'];schema=inventory[entity];data=env.sim.data
    return dict(entity=entity,component=target.get('component'),frame=record['t'],
        sites={str(x['id']):[float(v) for v in data.site_xpos[x['id']]] for x in schema['sites']},
        geoms={str(x['id']):[float(v) for v in data.geom_xpos[x['id']]] for x in schema['geoms']},
        bodies={str(x['id']):[float(v) for v in data.body_xpos[x['id']]] for x in schema['bodies']},
        accepted_anchor=None,status='inventory_only_not_a_metric_target')
