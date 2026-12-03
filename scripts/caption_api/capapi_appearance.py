#!/usr/bin/env python3
"""Third independent appearance pass with the rewriting LLM (2026-10-18; runs on the Mac, next to the credentials).

Same renders, same closed-vocabulary schema and the same prompt (variant A, canonical image order) as pass 1 of the
10-11 the labelling LLM run (scripts/caption_assets/label_spec.py, project notes); a different
model (the rewriting LLM) makes it the third independent label. Only the rendered images and neutral text (a category noun and
the size) are sent.

  python3 capapi_appearance.py build --ids IDS.txt --app DIR --out REQ.jsonl [--schema]
  python3 run_requests.py REQ.jsonl RESP.jsonl --workers 6
  python3 capapi_appearance.py score --app DIR --responses RESP.jsonl --out DIR/pass3   # labels, 3-way resolution

DIR holds renders/<env>/<asset_id>/ and asset_labels.jsonl (the 10-11 table with pass 1 / pass 2).
"""
import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'caption_assets'))
import label_spec as LS  # noqa: E402

FAMILY = {'gray': 'gray', 'silver': 'gray', 'yellow': 'yellow', 'gold': 'yellow', 'brown': 'brown', 'beige': 'brown',
          'white': 'white', 'clear': 'white'}


def fam(c):
    return FAMILY.get(c, c)


def load_assets(app):
    out = {}
    for line in open(os.path.join(app, 'asset_labels.jsonl')):
        d = json.loads(line)
        out[d['asset_id']] = d
    return out


def asset_dir(app, a):
    for env in ('robocasa', 'libero'):
        p = os.path.join(app, 'renders', env, a)
        if os.path.isdir(p):
            return p
    return None


def roles_for(asset, adir, meta):
    files = dict(LS.ROLE_FILES)
    if asset.get('kind') == 'surface':
        roles = ['frame512', 'frame256']
    else:
        roles = ['az045', 'az135', 'az225', 'az315', 'top']
        if meta.get('views_open'):
            roles += ['open_az045', 'open_az315']
        if os.path.exists(os.path.join(adir, 'scene.json')) or (meta.get('scene') or {}).get('visible_px'):
            roles.append('crop')
    if not all(os.path.exists(os.path.join(adir, files[r])) for r in roles):
        return None
    return roles


def cmd_build(a):
    assets = load_assets(a.app)
    ids = [l.split()[0] for l in open(a.ids) if l.strip() and not l.startswith('#')]
    rows, missing = [], []
    files = dict(LS.ROLE_FILES)
    for aid in ids:
        asset = assets.get(aid)
        adir = asset_dir(a.app, aid)
        if asset is None or adir is None:
            missing.append(aid)
            continue
        meta = json.load(open(os.path.join(adir, 'meta.json')))
        roles = roles_for(asset, adir, meta)
        if not roles:
            missing.append(aid)
            continue
        size = [100.0 * v for v in meta.get('bbox_size_m') or asset.get('bbox_size_m') or [0, 0, 0]]
        scene_kind = 'kitchen' if asset['env'] == 'robocasa' else 'tabletop'
        prompt = LS.build_prompt(asset, size, roles, scene_kind, 'A')
        with_crop = 'crop' in roles or asset.get('kind') == 'surface'
        extra = {}
        if a.schema:
            extra['response_format'] = {'type': 'json_schema', 'json_schema': {
                'name': 'asset_label', 'strict': True, 'schema': LS.schema(with_crop)}}
        rows.append({'id': 'app3.' + aid, 'messages': [{'role': 'system', 'content': LS.SYSTEM},
                                                       {'role': 'user', 'content': prompt}],
                     'images': [os.path.join(adir, files[r]) for r in roles], 'extra': extra,
                     'meta': {'asset_id': aid, 'roles': roles, 'with_crop': with_crop, 'spec': LS.SPEC_VERSION,
                              'prompt_variant': 'A'}})
    with open(a.out, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    print('requests %d, missing %d %s' % (len(rows), len(missing), missing[:5]))


def vote(vals):
    """Majority of 3 labels (None = missing) -> (value or None, n agreeing)."""
    c = collections.Counter(v for v in vals if v is not None)
    if not c:
        return None, 0
    v, n = c.most_common(1)[0]
    return (v if n >= 2 else None), n


def cmd_score(a):
    assets = load_assets(a.app)
    os.makedirs(a.out, exist_ok=True)
    labels, bad = {}, {}
    rows = [json.loads(line) for line in open(a.responses)]
    rows.sort(key=lambda r: r['id'].startswith(('app3r.', 'app3f.')))   # relabels / final retries are read last
    for r in rows:
        aid = r['meta']['asset_id']
        if not r.get('ok'):
            if aid not in labels:
                bad[aid] = 'request failed'
            continue
        if aid in labels:            # keep the first valid label; a relabel only replaces an invalid one
            continue
        try:
            obj = LS.parse_json(r.get('content'))
        except Exception as e:  # noqa: BLE001
            bad[aid] = 'parse: %s' % e
            continue
        changed = LS.normalize_label(obj)
        errs = LS.validate(obj, r['meta']['with_crop'])
        if errs:
            bad[aid] = 'invalid: %s' % errs
            continue
        bad.pop(aid, None)
        labels[aid] = {'label': obj, 'normalized': changed, 'latency_s': r.get('latency_s'), 'usage': r.get('usage'),
                       'roles': r['meta']['roles'], 'request': r['id']}
    rows, conflicts = [], []
    agree = collections.Counter()
    for aid, rec in sorted(labels.items()):
        d = assets[aid]
        p1, p2, p3 = d.get('pass1') or {}, d.get('pass2') or {}, rec['label']
        meta = {'bbox_size_m': d.get('bbox_size_m'), 'size_class': d.get('size_class')}
        checks3 = LS.sim_checks(d, meta, p3, (d.get('render') or {}).get('scene'))
        dom = [(p.get('dominant_colors') or [None])[0] for p in (p1, p2, p3)]
        domf = [fam(x) if x else None for x in dom]
        mat = [(p.get('materials') or [None])[0] for p in (p1, p2, p3)]
        cat = [p.get('matches_category') for p in (p1, p2, p3)]
        res = {}
        res['dominant_color'], n_dom = vote(dom)
        res['dominant_family'], n_domf = vote(domf)
        res['material'], n_mat = vote(mat)
        res['matches_category'], n_cat = vote(cat)
        for k, (x1, x2, x3) in {'dom': dom, 'domf': domf, 'mat': mat, 'cat': cat}.items():
            agree[k + '_p3_eq_p1'] += int(x3 == x1)
            agree[k + '_p3_eq_p2'] += int(x3 == x2)
            agree[k + '_p1_eq_p2'] += int(x1 == x2)
            agree[k + '_all3'] += int(x1 == x2 == x3)
        agree['n'] += 1
        unresolved = [k for k in ('dominant_family', 'material', 'matches_category') if res[k] is None]
        doubted = res['matches_category'] in ('no', 'unsure')
        row = {'asset_id': aid, 'env': d['env'], 'kind': d['kind'], 'category': d['category'], 'pass3': p3,
               'checks_pass3': checks3, 'votes': {'dominant': dom, 'material': mat, 'matches_category': cat},
               'resolved': res, 'unresolved': unresolved, 'category_doubted_by_majority': doubted,
               'in_10_11_human_review': bool(d.get('human_review')), 'status_10_11': d.get('status')}
        rows.append(row)
        if unresolved or doubted:
            conflicts.append(row)
    with open(os.path.join(a.out, 'pass3_labels.jsonl'), 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(os.path.join(a.out, 'human_review_pass3.jsonl'), 'w') as f:
        for r in conflicts:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    n = max(1, agree['n'])
    summ = {'labelled': len(labels), 'failed': bad, 'n': agree['n'],
            'agreement': {k: round(v / n, 3) for k, v in sorted(agree.items()) if k != 'n'},
            'unresolved_any': sum(1 for r in rows if r['unresolved']),
            'unresolved_by_field': collections.Counter(k for r in rows for k in r['unresolved']),
            'category_doubted_by_majority': sum(1 for r in rows if r['category_doubted_by_majority']),
            'for_human_review': len(conflicts),
            'normalized': sum(1 for v in labels.values() if v['normalized'])}
    json.dump(summ, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summ, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    b = sp.add_parser('build')
    b.add_argument('--ids', required=True)
    b.add_argument('--app', required=True)
    b.add_argument('--out', required=True)
    b.add_argument('--schema', action='store_true')
    s = sp.add_parser('score')
    s.add_argument('--app', required=True)
    s.add_argument('--responses', required=True)
    s.add_argument('--out', required=True)
    a = ap.parse_args()
    {'build': cmd_build, 'score': cmd_score}[a.cmd](a)


if __name__ == '__main__':
    main()
