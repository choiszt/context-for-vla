#!/usr/bin/env python3
"""Dev-host CPU checks of X-VLA +blind (Context-for-VLA, 2026-11-05; a project note).
Evidence goes to --out (logs/blind-libero-20261105/xvla/).

data   (check 1, training input; the prepared run's own code/ and staged sources, linked into a test local root)
  D1  builder equivalence on the real LIBERO release: for stream samples of the run (step 0 and late steps), the blind
      builder (train_xvla_blind.BlindSampleBuilder, installed by train_xvla_blind.install as in the job) and the visible
      cvla_xvla_data.SampleBuilder give identical actions, token ids, lengths, prompt strings, rows and view masks; the
      visible images are all distinct, every blind image tensor is the same all-zero tensor;
  D2  the real entry code/train_xvla_blind.py -> train_xvla_ctx.main (--cpu, tiny random X-VLA, global batch 256 =
      micro 32 x accumulation 8, DataLoader workers forked as in the job, 2 optimizer steps): every micro-batch reaching
      xvla_model.normalize_images (CVLA_BLIND_TRACE) is all zeros with one normalized sample tensor (hash recorded), the
      launch record carries the blind block; the entry refuses a run.json without the +blind record.
serve  (check 2; --code-dir = scripts/xvla of the blind eval bundle, --base-code-dir = that of its base bundle)
  S1  serve_xvla_policy.build() of the bundle code (the exact adapter the server runs; CPU, fp32) on a +blind view of
      a published checkpoint (the weights of a visible run, sidecar with the +blind record): one LIBERO observation with
      two different real image pairs (+ a random-noise pair) -> bit-identical actions; the flow-matching noise is the
      server's own paired noise, fixed by the control block (stable_seed(experiment_seed 7, task 3, init 4, chunk 0)),
      identical for every request (noise sha256 recorded); the model input equals the training tensor of D2;
  S2  negative control: the visible checkpoint through the same code -> the two image pairs give different actions;
  S3  blind off is inert: the base bundle's xvla_policy.py and the blind one give bit-identical actions on the visible
      checkpoint;
  S4  refusals (stub model): +blind run.json with a visible checkpoint, visible run.json with a +blind checkpoint.
Usage (dev host, X-VLA runtime):
  XVLA_REPO=/tmp/context-vla-xvla-20261006/X-VLA /tmp/context-vla-xvla-20261006/venv/bin/python test_xvla_blind_cpu.py \
      data --run-dir runs/xvblind-libero-L5-d100-s0 --work /tmp/xvblind-work/data --out logs/blind-libero-20261105/xvla
  ... serve --code-dir <blind bundle>/scripts/xvla --base-code-dir <base bundle>/scripts/xvla \
      --checkpoint runs/xv-libero-L3-d100-s0/checkpoints/30000 --visible-run-json runs/xv-libero-L3-d100-s0/run.json \
      --blind-run-json runs/xvblind-libero-L3-d100-s0/run.json --release-run-dir runs/xvblind-libero-L3-d100-s0 \
      --work /tmp/xvblind-work/serve --out logs/blind-libero-20261105/xvla
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RESULTS = []
# never leave bytecode in a prepared run's code/ or a bundle tree (this process and every subprocess it starts)
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'


def record(name, ok, detail=None):
    RESULTS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    print('%s %s %s' % ('PASS' if ok else 'FAIL', name, '' if detail is None else json.dumps(detail, default=str)[:600]),
          flush=True)


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_report(out, name, extra):
    out.mkdir(parents=True, exist_ok=True)
    rep = dict(extra, at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), checks=RESULTS,
               ok=bool(RESULTS) and all(r['ok'] for r in RESULTS), host=os.uname().nodename)
    (out / name).write_text(json.dumps(rep, indent=1, default=str) + '\n')
    print('XVLA_BLIND_%s_%s %d/%d -> %s' % (name.split('.')[0].upper().replace('-', '_'), 'PASS' if rep['ok'] else 'FAIL',
                                           sum(r['ok'] for r in RESULTS), len(RESULTS), out / name), flush=True)
    return rep['ok']


# ------------------------------------------------------------------------------------------------------ data
def local_root(work, run_dir):
    """A local root laid out as the job stages it: every non-HDF5 stage-manifest file linked to its source, the corpus
    directory linked whole (the loader opens only the subset's training episodes)."""
    lr = work / 'local'
    if lr.exists():
        shutil.rmtree(lr)
    stage = json.loads((run_dir / 'stage-manifest.json').read_text())['files']
    corpus = None
    for f in stage:
        d = f['destination']
        if d.startswith('data/libero-corpus/'):  # destination data/libero-corpus/<h5 path> <- <corpus root>/<h5 path>
            rel = d[len('data/libero-corpus/'):]
            corpus = corpus or Path(str(f['source'])[:-len(rel)])
            continue
        if d.startswith('weights/') or d == 'runtime-xvla.tar.gz':
            continue
        p = lr / d
        p.parent.mkdir(parents=True, exist_ok=True)
        p.symlink_to(f['source'])
    (lr / 'data/libero-corpus').symlink_to(corpus)
    (lr / 'weights').mkdir(parents=True)
    (lr / 'weights/X-VLA-Pt').symlink_to(ROOT / 'weights/X-VLA-Pt')
    return lr


def cmd_data(a):
    run_dir = a.run_dir.resolve()
    code = run_dir / 'code'
    run = json.loads((run_dir / 'run.json').read_text())
    work = a.work
    work.mkdir(parents=True, exist_ok=True)
    lr = local_root(work, run_dir)
    sys.path.insert(0, str(code))
    os.environ.setdefault('XVLA_REPO', '/tmp/context-vla-xvla-20261006/X-VLA')
    import numpy as np
    import cvla_xvla_data as cd
    visible_cls = cd.SampleBuilder
    import train_xvla_blind as tb
    import cvla_xvla_blind as blind
    tc = tb.install(run)
    import xvla_model as xm
    blind_cls = cd.SampleBuilder
    record('install: cvla_xvla_data.SampleBuilder := BlindSampleBuilder, data version marked',
           blind_cls is tb.BlindSampleBuilder and blind_cls.__mro__[2] is visible_cls
           and cd.VERSION == 'xvla-data-v1+xvla-blind-v1' and tc.launch_record.__name__ == 'launch_record',
           {'data_version': cd.VERSION, 'mro': [c.__name__ for c in blind_cls.__mro__]})
    rec, xv = run['recipe'], run['xvla']
    stats = json.loads((lr / xv['action_stats'].replace('{LOCAL_ROOT}/', '')).read_text())
    tok = xm.load_tokenizer(ROOT / 'weights/X-VLA-Pt')
    kw = dict(augment=bool(rec.get('augment', True)), seed=int(run['seed']), tokenizer=tok,
              max_tokens=int(xv['max_text_tokens']), image_aug=rec.get('image_aug') or None)
    vis = visible_cls(run['env'], stats, int(rec['horizon']), **kw)
    bl = blind_cls(run['env'], stats, int(rec['horizon']), **kw)
    data = {k: str(v).replace('{LOCAL_ROOT}', str(lr)) for k, v in xv['data'].items()}
    run_res = dict(run, xvla=dict(xv, data=data))
    total, gb = int(rec['steps']), int(rec['global_batch_size'])
    source = cd.make_source(run['env'], run_res, lr, sample_count=(total + 1) * gb)
    idx = list(range(0, 48)) + [gb * 4999 + k for k in range(8)] + [gb * 29999 + k for k in range(8)]
    same, vis_h, bl_h, rows, texts = [], set(), set(), [], set()
    for i in idx:
        row = source.row(i)
        sv = vis.build(source, row, ('stream', i))
        sb = bl.build(source, row, ('stream', i))
        same.append(all([np.array_equal(sv['action'], sb['action']), np.array_equal(sv['ids'], sb['ids']),
                         sv['length'] == sb['length'], sv['task'] == sb['task'], sv['row'] == sb['row'],
                         np.array_equal(sv['mask'], sb['mask'])]))
        vis_h.add(sha_bytes(sv['images'].tobytes()))
        bl_h.add(sha_bytes(sb['images'].tobytes()))
        rows.append(int(row))
        texts.add(sv['task'])
        if sb['images'].any():
            same[-1] = False
    zero = np.zeros((3, 224, 224, 3), np.uint8)
    record('D1 blind and visible builders: same actions / token ids / lengths / prompt / row / view mask on %d stream '
           'samples' % len(idx), all(same), {'samples': len(idx), 'rows_first': rows[:8], 'distinct_prompts': len(texts),
                                             'mismatch_at': [idx[k] for k, s in enumerate(same) if not s][:5]})
    record('D1 visible images all distinct, every blind image tensor the same all-zero tensor',
           len(vis_h) == len(idx) and bl_h == {sha_bytes(zero.tobytes())},
           {'visible_distinct': len(vis_h), 'blind_distinct': len(bl_h), 'blind_sample_sha256': sorted(bl_h)})

    # D2: the real entry on CPU
    t = json.loads((run_dir / 'run.json').read_text())
    t['run_id'] = run['run_id'] + '-cputest'
    t['steps'] = 2
    t['eval_checkpoints'], t['publish_state_steps'] = [], []
    t['gpu'] = 1
    t['recipe'] = dict(t['recipe'], steps=2, gpus=1, per_device_batch_size=32, gradient_accumulation_steps=8,
                       num_workers=4, log_every=1, eval_checkpoints=[], publish_state_steps=[])
    t['xvla'] = dict(t['xvla'], repo=os.environ['XVLA_REPO'], tiny=True)
    tj = work / 'cputest.run.json'
    tj.write_text(json.dumps(t, indent=1) + '\n')
    out = work / 'output'
    if out.exists():
        shutil.rmtree(out)
    trace = work / 'blind-trace.jsonl'
    if trace.exists():
        trace.unlink()
    env = dict(os.environ, OMP_NUM_THREADS='4', CVLA_BLIND_TRACE=str(trace), CVLA_METRICS_JSONL=str(work / 'metrics.jsonl'),
               PYTHONPATH=os.pathsep.join([str(code), os.environ['XVLA_REPO']]), PYTHONNOUSERSITE='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    cmd = [sys.executable, str(code / 'train_xvla_blind.py'), '--run-json', str(tj), '--local-root', str(lr),
           '--output-dir', str(out), '--cpu']
    t0 = time.time()
    r = subprocess.run(cmd, env=env, cwd=str(code), capture_output=True, text=True, timeout=3600)
    (work / 'entry.log').write_text(r.stdout + '\n--- stderr ---\n' + r.stderr)
    lines = [json.loads(x) for x in trace.read_text().splitlines()] if trace.exists() else []
    norm = {h for x in lines for h in x['normalized_sample_sha256']}
    launch = json.loads((out / 'context_vla_launch.json').read_text()) if (out / 'context_vla_launch.json').exists() else {}
    bl_rec = launch.get('blind') or {}
    # 16 micro-batches of the 2 steps + the launch record's own normalize_images call on the first batch
    ok = (r.returncode == 0 and 'CVLA_TRAIN_DONE 2' in r.stdout and len(lines) == 17
          and all(x['nonzero_pixels'] == 0 and x['dtype'] == 'uint8' and x['shape'] == [32, 3, 224, 224, 3]
                  and x['normalized_distinct_sample_tensors'] == 1 for x in lines) and len(norm) == 1
          and {tuple(map(tuple, x['mask_rows'])) for x in lines} == {((True, True, False),)}
          and len({x['uint8_sha256'] for x in lines}) == 1)
    record('D2 real entry (train_xvla_blind.py -> train_xvla_ctx.main, CPU, tiny model, 2 steps x 8 micro-batches of 32, '
           '4 forked loader workers): every micro-batch all zeros, one normalized sample tensor, view mask (T, T, F)', ok,
           {'exit': r.returncode, 'seconds': round(time.time() - t0, 1), 'normalize_calls': len(lines),
            'uint8_batch_sha256': sorted({x['uint8_sha256'] for x in lines}), 'normalized_sample_sha256': sorted(norm),
            'log_tail': (r.stdout + r.stderr)[-600:] if r.returncode else None})
    record('D2 launch record: blind block (all zero, 1 sample tensor), data_version marked, recipe blind = SPEC, text '
           'verbatim', bl_rec.get('all_zero') is True and bl_rec.get('distinct_sample_tensors') == 1
           and bl_rec.get('normalized_distinct_sample_tensors') == 1 and launch.get('data_version') == 'xvla-data-v1+xvla-blind-v1'
           and (launch.get('recipe') or {}).get('blind') == blind.SPEC and not launch.get('problems'),
           {k: bl_rec.get(k) for k in ('sample_tensor_sha256', 'normalized_sha256', 'normalized_view_values',
                                        'view_mask_rows')})
    v = json.loads((run_dir / 'run.json').read_text())
    v.pop('blind', None)
    v['recipe'].pop('blind', None)
    vj = work / 'visible.run.json'
    vj.write_text(json.dumps(v) + '\n')
    r2 = subprocess.run([sys.executable, str(code / 'train_xvla_blind.py'), '--run-json', str(vj), '--local-root', str(lr),
                         '--output-dir', str(work / 'out-refused'), '--cpu'], env=env, cwd=str(code), capture_output=True,
                        text=True, timeout=600)
    record('D2 the entry refuses a run.json without the +blind record', r2.returncode != 0
           and 'no +blind record' in (r2.stdout + r2.stderr), (r2.stdout + r2.stderr)[-200:])
    return write_report(a.out, 'check1-training-input.json',
                        {'run': run['run_id'], 'run_dir': str(run_dir), 'code_sha256': {
                            n: sha_file(code / n) for n in ('train_xvla_blind.py', 'cvla_xvla_blind.py', 'train_xvla_ctx.py',
                                                            'cvla_xvla_data.py', 'xvla_model.py')},
                         'entry_log': str(work / 'entry.log'), 'trace': str(trace),
                         'normalized_sample_sha256': sorted(norm), 'blank_sha256': blind.BLANK_SHA256})


# ------------------------------------------------------------------------------------------------------ serve
def blind_view(src, dst, spec, version):
    """A +blind view of a published checkpoint: every file linked except the sidecar, which gains the record the blind
    trainer writes (recipe blind, data_version '+xvla-blind-v1')."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for p in sorted(Path(src).iterdir()):
        if p.name != 'cvla_xvla.json':
            (dst / p.name).symlink_to(p)
    side = json.loads((Path(src) / 'cvla_xvla.json').read_text())
    side['recipe'] = dict(side.get('recipe') or {}, blind=spec)
    side['data_version'] = '%s+%s' % (side.get('data_version'), version)
    (dst / 'cvla_xvla.json').write_text(json.dumps(side, indent=1) + '\n')
    return dst


def cmd_serve_one(a):
    """One server build from --code-dir and the requests of --obs; writes --result (actions per request)."""
    import numpy as np
    sys.path.insert(0, str(a.code_dir))
    sys.dont_write_bytecode = True
    import serve_xvla_policy as sv
    import xvla_policy as sp
    import torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    ns = argparse.Namespace(run_json=a.run_json, env='libero', condition=a.condition, probe=None, donor_release=None,
                            checkpoint=a.checkpoint, exec_steps=5, stub_model=a.stub, max_token_len=0,
                            paligemma_tokenizer=None, require_prompt_budget=False, xvla_repo=Path(os.environ['XVLA_REPO']),
                            device='cpu', fp32=True, allow_truncation=False, served_horizon=0, step=a.step, run_id=None,
                            instance_id='xvblind-serve-check')
    res = {'code_dir': str(a.code_dir), 'xvla_policy_sha256': sha_file(Path(a.code_dir) / 'xvla_policy.py'),
           'checkpoint': str(a.checkpoint), 'run_json': str(a.run_json)}
    try:
        adapter, ident, _ = sv.build(ns)
    except (SystemExit, ValueError) as error:
        res['build_error'] = repr(error)
        Path(a.result).write_text(json.dumps(res, indent=1) + '\n')
        return 0
    obs = np.load(a.obs)
    C = sp.CONTROL_KEY
    out = []
    for k in range(int(obs['n'])):
        key = 'blind-check-%d' % k
        adapter.infer({C: {'protocol': adapter.protocol, 'command': 'reset', 'episode_key': key}})
        req = {'observation/image': obs['image_%d' % k], 'observation/wrist_image': obs['wrist_%d' % k],
               'observation/state': obs['state'], 'prompt': str(obs['prompt']),
               C: {'protocol': adapter.protocol, 'command': 'infer', 'episode_key': key, 'chunk_index': 0,
                   'experiment_seed': 7, 'task_id': 3, 'init_id': 4}}
        t = time.time()
        r = adapter.infer(req)
        views = adapter.last_input['views']
        x, _ = adapter.model.xm.views_to_input([views]) if hasattr(adapter.model, 'xm') else (None, None)
        np.save(Path(a.result).with_suffix('.actions%d.npy' % k), r['actions'])
        out.append({'request': k, 'actions_sha256': sha_bytes(np.ascontiguousarray(r['actions']).tobytes()),
                    'actions_first_row': [float(v) for v in r['actions'][0]], 'seconds': round(time.time() - t, 1),
                    'noise_sha256': r['context_audit']['noise_sha256'], 'noise_seed': r['context_audit'].get('noise_seed'),
                    'views_sha256': [sha_bytes(np.ascontiguousarray(v).tobytes()) for v in views],
                    'model_input_sample_sha256': None if x is None else sha_bytes(x[0].cpu().numpy().tobytes()),
                    'request_images_sha256': [sha_bytes(obs['image_%d' % k].tobytes()), sha_bytes(obs['wrist_%d' % k].tobytes())]})
    res.update(identity_blind=ident.get('blind'), identity_image_preprocessing=ident.get('image_preprocessing'),
               adapter_blind=adapter.blind if hasattr(adapter, 'blind') else 'n/a (base code)', requests=out,
               sidecar_sha256=ident.get('sidecar_sha256'), weights_sha256=ident.get('weights_sha256'))
    Path(a.result).write_text(json.dumps(res, indent=1, default=str) + '\n')
    return 0


def make_obs(work, release_run_dir):
    """Two real LIBERO image pairs (agentview + wrist, two tasks, as the runner sends them: resize_with_pad to 224) and a
    random-noise pair; one prompt and one state for all."""
    import numpy as np
    code = Path(release_run_dir) / 'code'
    sys.path.insert(0, str(code))
    import cvla_xvla_data as cd
    run = json.loads((Path(release_run_dir) / 'run.json').read_text())
    lr = local_root(work, Path(release_run_dir))
    data = {k: str(v).replace('{LOCAL_ROOT}', str(lr)) for k, v in run['xvla']['data'].items()}
    source = cd.make_source('libero', dict(run, xvla=dict(run['xvla'], data=data)), lr, sample_count=1 << 20)
    rows = [source.row(0), source.row(1000)]
    if source.prompt(rows[0]) == source.prompt(rows[1]):
        rows[1] = source.row(2000)
    pairs = []
    for row in rows:
        f = source.frames([row])
        pairs.append((cd.resize_with_pad(f['image'][0]), cd.resize_with_pad(f['wrist_image'][0])))
    rng = np.random.default_rng(20261105)
    pairs.append((rng.integers(0, 256, (224, 224, 3), dtype=np.uint8), rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)))
    arrs = {'n': np.int64(len(pairs)), 'prompt': np.array(source.prompt(rows[0])),
            'state': np.asarray(source.arrays()['state'][rows[0]], np.float32)}
    for k, (im, wr) in enumerate(pairs):
        arrs['image_%d' % k], arrs['wrist_%d' % k] = np.ascontiguousarray(im, np.uint8), np.ascontiguousarray(wr, np.uint8)
    path = work / 'obs.npz'
    np.savez(path, **arrs)
    return path, {'rows': [int(r) for r in rows], 'prompt': str(arrs['prompt']),
                  'pairs_sha256': [[sha_bytes(arrs['image_%d' % k].tobytes()), sha_bytes(arrs['wrist_%d' % k].tobytes())]
                                   for k in range(len(pairs))]}


def cmd_serve(a):
    work = a.work
    work.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(a.code_dir))
    import cvla_xvla_blind as blind
    obs, obs_info = make_obs(work, a.release_run_dir)
    bview = blind_view(a.checkpoint, work / 'ckpt-blind-view', blind.SPEC, blind.VERSION)
    env = dict(os.environ, OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '6'), PYTHONNOUSERSITE='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')

    def one(tag, code_dir, ckpt, run_json, stub=None):
        result = work / ('%s.json' % tag)
        cmd = [sys.executable, __file__, 'serve-one', '--code-dir', str(code_dir), '--checkpoint', str(ckpt), '--run-json',
               str(run_json), '--obs', str(obs), '--result', str(result), '--condition', a.condition, '--step', str(a.step)]
        if stub:
            cmd += ['--stub', stub]
        t = time.time()
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600)
        (work / ('%s.log' % tag)).write_text(r.stdout + '\n--- stderr ---\n' + r.stderr)
        res = json.loads(result.read_text()) if result.exists() else {'error': (r.stdout + r.stderr)[-800:]}
        res['exit'], res['seconds'] = r.returncode, round(time.time() - t, 1)
        return res

    cases = {}
    cases['blind'] = one('S1-blind', a.code_dir, bview, a.blind_run_json)
    req = cases['blind'].get('requests') or []
    acts = {x['actions_sha256'] for x in req}
    noise = {x['noise_sha256'] for x in req}
    inputs = {x['model_input_sample_sha256'] for x in req}
    record('S1 blind bundle server, +blind checkpoint view: %d requests with one prompt / state / noise and different '
           'images (2 real LIBERO pairs of two tasks, a random-noise pair) -> bit-identical actions' % len(req),
           cases['blind'].get('exit') == 0 and len(req) == 3 and len(acts) == 1 and len(noise) == 1
           and len({tuple(x['request_images_sha256']) for x in req}) == 3,
           {'actions_sha256': sorted(acts), 'noise_sha256': sorted(noise), 'noise_seed': req[0]['noise_seed'] if req else None,
            'identity_blind': (cases['blind'].get('identity_blind') or {}).get('version'),
            'error': cases['blind'].get('build_error') or cases['blind'].get('error')})
    want = a.train_normalized_sha256
    record('S1 the server model input (normalized views) is the training tensor of check 1',
           len(inputs) == 1 and (not want or inputs == {want}) and all(set(x['views_sha256']) == {blind.BLANK_SHA256}
                                                                     for x in req),
           {'serve_model_input_sha256': sorted(i for i in inputs if i), 'train_normalized_sample_sha256': want,
            'views_sha256': sorted({v for x in req for v in x['views_sha256']})})
    cases['visible'] = one('S2-visible', a.code_dir, a.checkpoint, a.visible_run_json)
    vreq = cases['visible'].get('requests') or []
    record('S2 negative control: the visible checkpoint through the same code -> the image pairs give different actions',
           cases['visible'].get('exit') == 0 and len(vreq) == 3 and len({x['actions_sha256'] for x in vreq}) == 3
           and cases['visible'].get('identity_blind') is None,
           {'actions_sha256': [x['actions_sha256'][:16] for x in vreq],
            'first_rows': [x['actions_first_row'][:3] for x in vreq]})
    cases['base'] = one('S3-base-visible', a.base_code_dir, a.checkpoint, a.visible_run_json)
    breq = cases['base'].get('requests') or []
    record('S3 blind off is inert: base bundle xvla_policy.py and the blind one give bit-identical actions on the visible '
           'checkpoint', cases['base'].get('exit') == 0 and len(breq) == 3
           and [x['actions_sha256'] for x in breq] == [x['actions_sha256'] for x in vreq],
           {'base_xvla_policy_sha256': cases['base'].get('xvla_policy_sha256'),
            'blind_xvla_policy_sha256': cases['visible'].get('xvla_policy_sha256')})
    cases['refuse1'] = one('S4-blindrun-visibleckpt', a.code_dir, a.checkpoint, a.blind_run_json, stub='zeros')
    cases['refuse2'] = one('S4-visiblerun-blindckpt', a.code_dir, bview, a.visible_run_json, stub='zeros')
    record('S4 refusals: +blind run.json with a visible checkpoint and a visible run.json with a +blind checkpoint',
           'blind mismatch' in str(cases['refuse1'].get('build_error')) and 'blind mismatch' in str(cases['refuse2'].get('build_error')),
           [cases['refuse1'].get('build_error'), cases['refuse2'].get('build_error')])
    return write_report(a.out, 'check2-serving.json', {'obs': obs_info, 'checkpoint': str(a.checkpoint),
                                                        'blind_view': str(bview), 'cases': cases,
                                                        'code_dir': str(a.code_dir), 'base_code_dir': str(a.base_code_dir),
                                                        'noise_control': 'the server\'s paired LIBERO noise: numpy PCG64 '
                                                        'default_rng(stable_seed(experiment_seed, task_id, init_id, '
                                                        'chunk_index)).standard_normal((30, 7)), the same control block '
                                                        '(7, 3, 4, 0) on every request, passed to X-VLA as the Euler '
                                                        'start x1; eval mode, CPU fp32, so the forward is deterministic'})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest='cmd', required=True)
    d = sp.add_parser('data')
    d.add_argument('--run-dir', type=Path, required=True)
    d.add_argument('--work', type=Path, required=True)
    d.add_argument('--out', type=Path, required=True)
    s = sp.add_parser('serve')
    for k in ('--code-dir', '--base-code-dir', '--checkpoint', '--visible-run-json', '--blind-run-json', '--release-run-dir',
              '--work', '--out'):
        s.add_argument(k, type=Path, required=True)
    s.add_argument('--condition', default='L3')
    s.add_argument('--step', type=int, default=30000)
    s.add_argument('--train-normalized-sha256', default=None)
    o = sp.add_parser('serve-one')
    for k in ('--code-dir', '--checkpoint', '--run-json', '--obs', '--result'):
        o.add_argument(k, type=Path, required=True)
    o.add_argument('--condition', default='L3')
    o.add_argument('--step', type=int, default=30000)
    o.add_argument('--stub', default=None)
    a = p.parse_args()
    if a.cmd == 'serve-one':
        return cmd_serve_one(a)
    ok = cmd_data(a) if a.cmd == 'data' else cmd_serve(a)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
