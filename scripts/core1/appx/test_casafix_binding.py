"""In-memory test of prepare_casafix.py's release binding and GR00T length gate (2026-10-31): a stub appx_common
backed by dicts; no file outside this process is read or written."""
import contextlib, json, sys, types
from pathlib import Path
FILES, SHAS = {}, {}
ac = types.ModuleType('appx_common')
ac.ROOT, ac.RUNS, ac.HEAVY_LOCK = Path('/fake'), Path('/fake/runs'), '/tmp/none.lock'
ac.ENV_RANK, ac.MODEL_RANK = {'CASA': 3}, {'Pi05': 1, 'Gr00t': 2, 'Hy': 3}
ac.load = lambda p, default=None: json.loads(json.dumps(FILES[str(p)])) if str(p) in FILES else default
ac.save = lambda p, o: FILES.__setitem__(str(p), json.loads(json.dumps(o)))
ac.sha = lambda p: SHAS.get(str(p), 'sha-of-' + str(p))
ac.now = lambda: 'now'
ac.local_lock = contextlib.nullcontext
ac.doc_name = lambda paper, env, pct, tag: '%s_%s_%d_%s' % (paper, env, pct, tag)
ac.gpu_prefix_key = lambda run: 'exclude_gpu_uuid_prefixes'
sys.modules['appx_common'] = ac
sys.path.insert(0, 'scripts/core1/appx')
import prepare_casafix as pc

def release(tag, sha, fixture=False, trainable=('I+M',), rmax=None):
    rec = {'tag': tag, 'path': '/fake/rel-' + tag, 'manifest_sha256': sha, 'conditions': ['I', 'I+M'],
           'trainable': list(trainable), 'fixture': fixture, 'pass': True,
           'run_max_token_len': rmax or {'I': 152, 'I+M': 152}}
    SHAS[str(Path(rec['path']) / 'manifest.json')] = sha
    return rec

out = {}
cur = release('c6', 'S-current')
stale = release('c6-old', 'S-old')
fix = release('fixture-c6', 'S-fixture', fixture=True)
FILES[str(pc.RELEASES)] = {'c6': cur, 'c6-old': stale, 'fixture-c6': fix}
g = pc.SPECS['groot-IM-d100']
p5 = pc.SPECS['pi05-IM-d100']
trun_g, trun_p = {'condition': 'I+M'}, {'condition': 'I+M', 'max_token_len': 152}
# 1. GR00T length gate
out['groot_no_token_check'] = pc.admissible(g, cur, trun_g)
def tokens(rec_r, fits=True, cap=8192):
    SHAS['/fake/rep-%s' % rec_r['tag']] = 'R'
    return {'identity': pc.identity(rec_r), 'ok': fits, 'fits': {'I+M': fits}, 'cap': cap,
            'report': '/fake/rep-%s' % rec_r['tag'], 'report_sha256': 'R'}
FILES[str(pc.GROOT_TOKENS)] = {'c6': tokens(cur)}
out['groot_token_check_same_release'] = pc.admissible(g, cur, trun_g)
FILES[str(pc.GROOT_TOKENS)] = {'c6': tokens(stale)}
out['groot_token_check_from_old_release'] = pc.admissible(g, cur, trun_g)
FILES[str(pc.GROOT_TOKENS)] = {'c6': tokens(cur, fits=False, cap=152)}
out['groot_token_check_too_long'] = pc.admissible(g, cur, trun_g)
need160 = release('c6-long', 'S-long', rmax={'I': 152, 'I+M': 160})
out['pi05_need_160_cap_152'] = pc.admissible(p5, need160, trun_p)
out['pi05_need_152_cap_152'] = pc.admissible(p5, cur, trun_p)
out['not_trainable'] = pc.admissible(pc.SPECS['pi05-IP-d100'], cur, {'condition': 'I+P', 'max_token_len': 152})
# 2. derived-artifact binding (GR00T dataset / pi0.5 bundle records)
for name, made_from in (('same_release', cur), ('stale_release', stale), ('stale_fixture', fix)):
    out['groot_dataset_' + name] = pc.bound('GR00T dataset', {'identity': pc.identity(made_from)}, cur)
    out['pi05_bundle_' + name] = pc.bound('pi0.5 bundle', {'identity': pc.identity(made_from)}, cur)
out['old_style_record_without_identity'] = pc.bound('GR00T dataset', {'release_manifest_sha256': 'S-current'}, cur)
json.dump(out, sys.stdout, indent=1, ensure_ascii=False)
print()
ok = (out['groot_no_token_check'] and out['groot_token_check_same_release'] is None and out['groot_token_check_from_old_release']
      and out['groot_token_check_too_long'] and out['pi05_need_160_cap_152'] and out['pi05_need_152_cap_152'] is None
      and out['not_trainable'] and out['groot_dataset_same_release'] is None and out['pi05_bundle_same_release'] is None
      and all(out[k] for k in ('groot_dataset_stale_release', 'groot_dataset_stale_fixture', 'pi05_bundle_stale_release',
                               'pi05_bundle_stale_fixture', 'old_style_record_without_identity')))
print('BINDING_TEST_%s' % ('PASS' if ok else 'FAIL'))
