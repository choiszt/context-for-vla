#!/usr/bin/env python3
"""Job-view CPU data check of the prepared RoboMME C[0,9] (I+Prop) Hy run (Context-for-VLA, 2026-11-16; a copy of
scripts/pc2x2/check_pc_hy_data.py with the iprop entry / adapter and the composite parts -- text mix, unknown table --
replaced by the plain single-table checks). For each run:

  * the job's data view: every stage-manifest entry under data/ symlinked at its staged destination in a temp
    LOCAL_ROOT (the worker copies exactly these sources, sha256-checked); the run's frozen code/ imported;
  * data source exactly as the job builds it (iprop_hy_data.install(), then cvla_hyvla_data.make_source with run.json);
  * RoboMME: stream fingerprint == run.json b2.expected_stream_fingerprint (= the pi0.5 runs of that subset);
  * the staged prompts-I+Prop.json / .npy == the release's (sha256), the source's prompt table == the release table;
  * prompts of the first 4,096 global samples (+ 4,096 spread over the run): every prompt <= max_text_tokens Hy tokens
    and decoding verbatim (prompt + assistant tag), hyvla_model.tokenize's rule; and every string of the table;
  * two complete samples through the job's dataset class (K-frame images, action window, normalization, task).
Hy runtime python:
  /tmp/context-vla-hyvla-20261004/venv/bin/python scripts/iprop1116/check_iprop_hy_data.py RUN_ID ... --out FILE
Exit 0 iff every run passes; records data_check_pass per group in the batch-2 manifest and, per run, the sha256 of
the run.json it checked (the dry run accepts the check only for that run.json).
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(('$CVLA_ROOT/scripts/core1/b2').replace("$CVLA_ROOT", CVLA_ROOT))))
import b2_common as ac  # noqa: E402

HYREPO = '/tmp/context-vla-hyvla-20261004/Hy-Embodied-0.5-VLA'
TAG = '<｜hy_Assistant｜>'
WEIGHTS = ac.ROOT / 'weights/Hy-Embodied-0.5-VLA-UMI'
RELEASE = ac.ROOT / 'datasets/iprop-robomme-text-20261116'
ENTRY = '{RUN_DIR}/code/train_hyvla_iprop.py'


def build_view(run_dir, root):
    stage = ac.load(run_dir / 'stage-manifest.json')
    n = 0
    for f in stage['files']:
        d = f['destination']
        if not d.startswith('data/'):
            continue
        dst = root / d
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(f['source'], dst)
        n += 1
    return n


def fresh_modules(code_dir):
    for name in ('cvla_hyvla_data', 'w1_data', 'ladder_dataset', 'iprop_hy_data', 'iprop_conds'):
        sys.modules.pop(name, None)
    while str(code_dir) in sys.path:
        sys.path.remove(str(code_dir))
    sys.path.insert(0, str(code_dir))


def check_run(rid, tok, n_head=4096, n_spread=4096):
    import numpy as np
    run_dir = ac.RUNS / rid
    run = ac.load(run_dir / 'run.json')
    env = run['env']
    rec = {'run': rid, 'env': env, 'condition': run['condition'], 'subset': run['subset'],
           'max_text_tokens': run['hyvla']['max_text_tokens'], 'problems': []}
    tmp = Path(tempfile.mkdtemp(prefix='iprop-hy-view-'))
    try:
        rec['view_links'] = build_view(run_dir, tmp)
        fresh_modules(run_dir / 'code')
        if HYREPO not in sys.path:
            sys.path.append(HYREPO)
        cd = importlib.import_module('cvla_hyvla_data')
        wd = importlib.import_module('w1_data')
        if run['hyvla'].get('entry') != ENTRY:
            raise ValueError('unexpected iprop Hy entry %r' % run['hyvla'].get('entry'))
        if run.get('text_mix'):
            raise ValueError('unexpected text_mix in an iprop run')
        adapter = importlib.import_module('iprop_hy_data')
        if Path(adapter.__file__).resolve().parent != (run_dir / 'code').resolve():
            raise ValueError('Hy check did not load the frozen run adapter')
        adapter.install()  # Same registration and data path as the frozen training entry.
        rec['adapter_sha256'] = ac.sha(Path(adapter.__file__))
        if wd.SLUGS.get(run['condition']) != run['slug']:
            rec['problems'].append('w1_data.SLUGS[%s] = %r != run slug %r' % (run['condition'], wd.SLUGS.get(run['condition']),
                                                                           run['slug']))

        def sub(x):
            return str(x).replace('{LOCAL_ROOT}', str(tmp)).replace('{RUN_ID}', rid)
        run_res = dict(run, hyvla=dict(run['hyvla'], data={k: sub(v) for k, v in run['hyvla']['data'].items()}))
        total = (int(run['recipe']['steps']) + 1) * int(run['recipe']['global_batch_size'])
        t0 = time.time()
        source = cd.make_source(env, run_res, tmp, sample_count=total)
        if type(source).__name__ != 'IpropSource':
            rec['problems'].append('source class %s, not iprop_hy_data.IpropSource' % type(source).__name__)
        if env == 'robomme':
            fp = wd.stream_fingerprint(source.dataset)
            want = (run.get('b2') or {}).get('expected_stream_fingerprint')
            rec['stream_fingerprint'] = fp
            if fp != want:
                rec['problems'].append('stream fingerprint %s != expected %s' % (fp[:12], str(want)[:12]))
        # the staged table is the release's (job view == release, byte for byte)
        data_dir = Path(sub(run['hyvla']['data']['release']))
        for ext in ('json', 'npy'):
            n = 'prompts-%s.%s' % (run['condition'], ext)
            if ac.sha(data_dir / n) != ac.sha(RELEASE / n):
                rec['problems'].append('staged %s differs from %s' % (n, RELEASE))
        rng = np.random.default_rng(0)
        idx = list(range(n_head)) + sorted(int(x) for x in rng.integers(n_head, total - 1, size=n_spread))
        prompts = [source.prompt(source.row(i)) for i in idx]
        table = json.loads((RELEASE / ('prompts-%s.json' % run['condition'])).read_text())
        table_set = set(table)
        notin = sum(1 for p in prompts if p not in table_set)
        if notin:
            rec['problems'].append('%d sampled prompts are not strings of the release table' % notin)
        rec['prompts_checked'] = len(prompts)
        rec['prompts_with_properties_line'] = sum(1 for p in prompts if '\nproperties: ' in p)
        enc = tok([p + TAG for p in prompts], add_special_tokens=False, padding=False, truncation=False)['input_ids']
        cap = int(run['hyvla']['max_text_tokens'])
        over = [len(e) for e in enc if len(e) > cap]
        bad = sum(1 for p, e in zip(prompts[:512], enc[:512]) if tok.decode(e) != p + TAG)
        lens = [len(e) for e in enc]
        rec['tokens'] = {'max': max(lens), 'mean': round(sum(lens) / len(lens), 1), 'over_cap': len(over),
                         'not_verbatim_of_512': bad}
        if over or bad:
            rec['problems'].append('%d prompts over the cap / %d not verbatim' % (len(over), bad))
        # the condition's whole table: every string under the cap and verbatim
        tenc = tok([s + TAG for s in table], add_special_tokens=False)['input_ids']
        longest = max(len(e) for e in tenc)
        tbad = sum(1 for s, e in zip(table, tenc) if tok.decode(e) != s + TAG)
        rec['tokens']['table_max'] = longest
        rec['tokens']['table_strings'] = len(table)
        rec['tokens']['table_not_verbatim'] = tbad
        if longest > cap or tbad:
            rec['problems'].append('table: longest %d tokens (cap %d), %d not verbatim' % (longest, cap, tbad))
        stats = json.loads(Path(sub(run['hyvla']['action_stats'])).read_text())
        r_ = run['recipe']
        builder = cd.SampleBuilder(env, stats, int(r_['horizon']), int(r_['history']), int(r_['spacing']),
                                   augment=bool(r_.get('augment', True)), seed=int(run['seed']))
        ds = cd.StreamDataset(source, builder)
        samples = []
        for i in (0, idx[-1]):
            s = ds[i]
            want_task = source.prompt(s['row'])
            samples.append({'index': i, 'row': s['row'], 'images': {k: list(v.shape) for k, v in s['images'].items()},
                            'action': list(s['action'].shape), 'task_ok': s['task'] == want_task,
                            'task_head': s['task'][:160]})
            if s['task'] != want_task:
                rec['problems'].append('dataset sample %d task differs from the source rule' % i)
        rec['samples'] = samples
        rec['seconds'] = round(time.time() - t0, 1)
    except Exception as error:  # noqa: BLE001
        rec['problems'].append('exception: %r' % error)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    rec['pass'] = not rec['problems']
    rec['run_json_sha256'] = ac.sha(run_dir / 'run.json')
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(WEIGHTS), trust_remote_code=False)
    out = ac.load(a.out, {}) or {}
    out.setdefault('runs', {})
    out['at'] = ac.now()
    for rid in a.runs:
        rec = check_run(rid, tok)
        out['runs'][rid] = rec
        print(json.dumps({k: rec.get(k) for k in ('run', 'pass', 'problems', 'stream_fingerprint', 'tokens', 'seconds',
                                                  'prompts_with_properties_line')}),
              flush=True)
        ac.save(a.out, out)
    m = ac.manifest()
    groups = []
    for rid in a.runs:
        rec = out['runs'][rid]
        g = (m['runs'].get(rid) or {}).get('group')
        if g:
            groups.append({'group': g, 'data_check_pass': rec['pass'], 'data_check_at': ac.now(),
                           'data_check_file': str(a.out)})
    ac.record(groups=groups)
    bad = [r for r in a.runs if not out['runs'][r]['pass']]
    print('IPROP_HY_DATA_%s %s' % ('PASS' if not bad else 'FAIL', bad), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
