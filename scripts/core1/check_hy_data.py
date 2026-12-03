#!/usr/bin/env python3
"""CPU data check of prepared core-wave-1 Hy RoboMME runs, from the job's point of view (Context-for-VLA, 2026-10-17;
project notes). For each run:

  * builds the job's data view: every stage-manifest entry under data/ symlinked at its staged destination in a temp
    LOCAL_ROOT (the worker copies exactly these sources, sha256-checked), and imports the run's frozen code/;
  * data source exactly as the job builds it (core1_hy_data.install() when run.json hyvla.entry is
    train_hyvla_core1.py, else cvla_hyvla_data.make_source);
  * stream: w1_data.stream_fingerprint(source.dataset) == run.json core1.expected_stream_fingerprint (= the pi0.5 runs
    of that subset: d100 eb272cc8, d050 e942772e, d010 86791ef9);
  * prompts of the first 4,096 global samples (+ 4,096 spread over the run): the job's prompt (text mix applied);
    with text_mix, equal to what the pi0.5 run's W7Dataset (built on the NAS W1 release, same text_mix block) gives
    for the same global index; affected fraction / mix shares reported; every prompt <= max_text_tokens Hy tokens and
    decoding verbatim (prompt + assistant tag), exactly hyvla_model.tokenize's rule;
  * two complete samples through the job's dataset class (K-frame images, action window, normalization, task).
Hy runtime python:
  /tmp/context-vla-hyvla-20261004/venv/bin/python scripts/core1/check_hy_data.py RUN_ID ... --out FILE
Exit 0 iff every run passes; writes the per-run records into logs/core-wave1-20261017/groot-hy-manifest.json
(groups' data_check_pass).
"""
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
import core1_common as cc  # noqa: E402

HYREPO = '/tmp/context-vla-hyvla-20261004/Hy-Embodied-0.5-VLA'
TAG = '<｜hy_Assistant｜>'
WEIGHTS = cc.ROOT / 'weights/Hy-Embodied-0.5-VLA-UMI'
W1MME = cc.ROOT / 'datasets/w1-robomme-20260929'


def build_view(run_dir, root):
    stage = cc.load(run_dir / 'stage-manifest.json')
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
    for name in ('cvla_hyvla_data', 'core1_hy_data', 'w1_data', 'w4_data', 'w4_nocoord', 'w7_text', 'w7_data',
                 'ladder_dataset', 'train_hyvla_core1'):
        sys.modules.pop(name, None)
    while str(code_dir) in sys.path:
        sys.path.remove(str(code_dir))
    sys.path.insert(0, str(code_dir))


def check_run(rid, tok, n_head=4096, n_spread=4096):
    import numpy as np
    run_dir = cc.RUNS / rid
    run = cc.load(run_dir / 'run.json')
    rec = {'run': rid, 'condition': run['condition'], 'subset': run['subset'], 'entry': run['hyvla']['entry'],
           'max_text_tokens': run['hyvla']['max_text_tokens'], 'problems': []}
    tmp = Path(tempfile.mkdtemp(prefix='core1-hy-view-'))
    try:
        rec['view_links'] = build_view(run_dir, tmp)
        fresh_modules(run_dir / 'code')
        if HYREPO not in sys.path:
            sys.path.append(HYREPO)
        cd = importlib.import_module('cvla_hyvla_data')
        core1 = run['hyvla']['entry'].endswith('train_hyvla_core1.py')
        if core1:
            c1 = importlib.import_module('core1_hy_data')
            c1.install()
        wd = importlib.import_module('w1_data')

        def sub(x):
            return str(x).replace('{LOCAL_ROOT}', str(tmp)).replace('{RUN_ID}', rid)
        run_res = dict(run, hyvla=dict(run['hyvla'], data={k: sub(v) for k, v in run['hyvla']['data'].items()}))
        total = (int(run['recipe']['steps']) + 1) * int(run['recipe']['global_batch_size'])
        t0 = time.time()
        source = cd.make_source('robomme', run_res, tmp, sample_count=total)
        fp = wd.stream_fingerprint(source.dataset)
        want = (run.get('core1') or {}).get('expected_stream_fingerprint')
        rec['stream_fingerprint'] = fp
        if fp != want:
            rec['problems'].append('stream fingerprint %s != expected %s' % (fp[:12], str(want)[:12]))
        rng = np.random.default_rng(0)
        idx = list(range(n_head)) + sorted(int(x) for x in rng.integers(n_head, total - 1, size=n_spread))
        tm = run.get('text_mix')
        ref = None
        if tm:
            sys.path.insert(0, str(cc.ROOT / 'scripts/w7'))
            w7 = importlib.import_module('w7_data')
            rel = wd.EnvRelease(W1MME, 'robomme', W1MME)
            ref = w7.W7Dataset({'robomme': rel}, 'robomme', 'I+PM', run['subset'], int(run['seed']), total,
                               int(run['recipe']['global_batch_size']), start_sample=0, text_mix=tm)
        kinds, lens, mism = {}, [], 0
        prompts = []
        for i in idx:
            row = source.row(i)
            if tm:
                text, kind = source.prompt_at(i, row)
                rtext, rkind = ref.prompt_for(i, ref.identity(i)[1])
                if (text, kind) != (rtext, rkind) or ref.identity(i)[1] != row:
                    mism += 1
                kinds[kind] = kinds.get(kind, 0) + 1
            else:
                text = source.prompt(row)
            prompts.append(text)
        rec['prompts_checked'] = len(prompts)
        if tm:
            rec['text_mix'] = {'mode': tm['mode'], 'kinds': kinds, 'mismatch_vs_pi05_w7dataset': mism}
            if mism:
                rec['problems'].append('%d prompts differ from the pi0.5 W7Dataset' % mism)
        enc = tok([p + TAG for p in prompts], add_special_tokens=False, padding=False, truncation=False)['input_ids']
        cap = int(run['hyvla']['max_text_tokens'])
        over = [len(e) for e in enc if len(e) > cap]
        bad = sum(1 for p, e in zip(prompts[:512], enc[:512]) if tok.decode(e) != p + TAG)
        lens = [len(e) for e in enc]
        rec['tokens'] = {'max': max(lens), 'mean': round(sum(lens) / len(lens), 1), 'over_cap': len(over),
                         'not_verbatim_of_512': bad}
        if over or bad:
            rec['problems'].append('%d prompts over the cap / %d not verbatim' % (len(over), bad))
        # two complete samples through the job's dataset class
        stats = json.loads(Path(sub(run['hyvla']['action_stats'])).read_text())
        rec_ = run['recipe']
        builder = cd.SampleBuilder('robomme', stats, int(rec_['horizon']), int(rec_['history']), int(rec_['spacing']),
                                   augment=bool(rec_.get('augment', True)), seed=int(run['seed']))
        ds = cd.StreamDataset(source, builder)
        samples = []
        for i in (0, idx[-1]):
            s = ds[i]
            want_task = source.prompt_at(i, s['row'])[0] if tm else source.prompt(s['row'])
            samples.append({'index': i, 'row': s['row'], 'images': {k: list(v.shape) for k, v in s['images'].items()},
                            'action': list(s['action'].shape), 'task_ok': s['task'] == want_task,
                            'task_head': s['task'][:80]})
            if s['task'] != want_task:
                rec['problems'].append('dataset sample %d task differs from the source rule' % i)
        rec['samples'] = samples
        rec['seconds'] = round(time.time() - t0, 1)
    except Exception as error:  # noqa: BLE001
        rec['problems'].append('exception: %r' % error)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    rec['pass'] = not rec['problems']
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(WEIGHTS), trust_remote_code=False)
    out = {'at': cc.now(), 'runs': {}}
    for rid in a.runs:
        rec = check_run(rid, tok)
        out['runs'][rid] = rec
        print(json.dumps({k: rec.get(k) for k in ('run', 'pass', 'problems', 'stream_fingerprint', 'tokens', 'text_mix',
                                                    'seconds')}), flush=True)
        cc.save(a.out, out)
    m = cc.manifest()
    groups = []
    for rid, rec in out['runs'].items():
        g = (m['runs'].get(rid) or {}).get('group')
        if g:
            groups.append({'group': g, 'data_check_pass': rec['pass'], 'data_check_at': cc.now(),
                           'data_check_file': str(a.out)})
    cc.record(groups=groups)
    bad = [r for r, x in out['runs'].items() if not x['pass']]
    print('CORE1_HY_DATA_%s %s' % ('PASS' if not bad else 'FAIL', bad), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
