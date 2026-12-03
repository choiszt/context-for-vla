"""C8 fixture identity from actual authored visual assets; no simulator dynamics."""
import hashlib
import json


def asset_path(p):
    return p.split('/assets/', 1)[-1]


def fixture_signature(fx):
    """Resolve actual per-geom material/texture joins, ignoring instance names."""
    rows = []
    for g in fx['visual_geoms']:
        rgba = [float(x) for x in g.get('rgba', '1 1 1 1').split()]
        if len(rgba) == 4 and rgba[3] == 0:
            continue
        mat = dict(fx['materials'][g['material']]) if g.get('material') else {}
        tex = dict(fx['textures'][mat['texture']]) if mat.get('texture') else {}
        mesh = dict(fx['meshes'][g['mesh']]) if g.get('mesh') else {}
        for value in (mat, tex, mesh):
            value.pop('name', None)
        mat.pop('texture', None)
        rows.append(dict(type=g.get('type'), size=g.get('size'), rgba=g.get('rgba'),
                         mesh=mesh, material=mat, texture=tex))
    assert rows
    value = dict(cls=fx['cls'], geoms=sorted(rows, key=lambda x: json.dumps(x, sort_keys=True)))
    key = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return key, value



def descriptor_from_fixture(fixture):
    root=fixture.root
    geoms=[dict(g.attrib) for g in root.iter('geom') if g.get('group')=='1']
    materials={x.get('name'):dict(x.attrib) for x in root.findall('./asset/material')}
    textures={x.get('name'):dict(x.attrib) for x in root.findall('./asset/texture')}
    meshes={x.get('name'):dict(x.attrib) for x in root.findall('./asset/mesh')}
    mats={g['material'] for g in geoms if g.get('material')}
    material_rows={k:materials[k] for k in sorted(mats)}
    texs={x['texture'] for x in material_rows.values() if x.get('texture')}
    mshs={g['mesh'] for g in geoms if g.get('mesh')}
    def normalize(items,keys):
        return {k:{a:asset_path(v) if a=='file' else v for a,v in items[k].items()} for k in sorted(keys)}
    return dict(cls=type(fixture).__name__,visual_geoms=geoms,materials=material_rows,
                textures=normalize(textures,texs),meshes=normalize(meshes,mshs))
