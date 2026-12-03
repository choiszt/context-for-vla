#!/usr/bin/env python3
"""CPU checks of the OpenVLA-OFT +blind runs (Context-for-VLA 2026-11-05; a project note).
OFT runtime python on the dev host. Evidence -> --out (default
$ROOT/logs/blind-libero-20261105/oft/). Exit 0 only if every check passes.

  data   CHECK 1, training input: the prepared run's own code/ (the +blind cvla_oft_data.py) and run.json (recipe: micro 8,
         global batch 256 on 8 ranks, image_aug true, seed 0, blind true) over the run's staged layout (LOCAL_ROOT =
         symlinks to every stage-manifest source: the real d100 release, corpus HDF5, statistics, base tokenizer and
         processor), built exactly as train_oft_ctx.py builds it (OftSampleBuilder, Collator, StreamDataset,
         StreamBatchSampler, a DataLoader with forked workers): every sample's pixel_values tensor of several micro-batches
         of ranks 0 and 5 is the blank tensor (sha256 recorded); the uint8 images entering the processor after the
         augmentation step are the all-zero image; the same samples through the v1 builder (the reference's code/) have
         the same rows, input ids, labels and actions and differing images; OFT's augmentation applied to the blank frame
         would vary (why the +blind builder skips it)
  loop   the run's code/ with a tiny random OpenVLA (real tokenizer / processor / data), 2-process torchrun (gloo) on CPU,
         3 steps: launch record (first batch = blank), every micro-batch checked (metrics blind_batches_checked), the v1
         publisher publishes the checkpoints whose sidecar says blind; with the v1 data module the trainer refuses
  serve  CHECK 2, serving: the scripts/oft of the eval bundle the reference cells' family uses
         (oftlad-eval-bundle-v1-u1-v5-dyn1, extracted) with the three +blind server files over it; the tiny blind
         checkpoint of `loop`: oft_policy_check check passes (blind switch, blank pipeline, two-image check);
         serve_oft_policy.build() (the server's own build path: run.json blind -> OftAdapter) on CPU, one LIBERO
         observation sent twice with two different random images: model images, pixel_values, prompt ids and actions
         bit-identical; the same model non-blind: inputs and actions differ; the served blank tensor = the training blank
         tensor; run.json / sidecar mismatch refused
Usage: /tmp/context-vla-oft-20261006/venv/bin/python scripts/oft/blind/test_oftblind_cpu.py data|loop|serve|all
           [--run-dir runs/oftblind-libero-L5-d100-s0] [--batches 6]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True  # never write __pycache__ into a prepared run's code/ (or the scripts tree)
ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
HERE = Path(__file__).resolve().parent
RT = Path('/tmp/context-vla-oft-20261006')
PY, TORCHRUN, OFT_REPO = RT / 'venv/bin/python', RT / 'venv/bin/torchrun', RT / 'openvla-oft'
WORK = Path(os.environ.get('OFTBLIND_WORK', '/tmp/oftblind-work'))
BUNDLE_SCRIPTS = WORK / 'dyn1-scripts/scripts'  # tar -xzf runs/oftlad-eval-bundle-v1-u1-v5-dyn1/code.tar.gz scripts/{oft,w1,hyvla}
SERVER_FILES = ('oft_policy.py', 'serve_oft_policy.py', 'oft_policy_check.py')
SMALL = ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'tokenizer.model', 'special_tokens_map.json',
         'added_tokens.json', 'preprocessor_config.json', 'processor_config.json', 'generation_config.json')
CHECKS = []


def record(name, ok, detail=None):
    CHECKS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    print('%s %s %s' % ('PASS' if ok else 'FAIL', name, '' if detail is None else json.dumps(detail, default=str)[:400]),
          flush=True)
    return bool(ok)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''):
            h.update(b)
    return h.hexdigest()


def tsha(t):
    return hashlib.sha256(t.detach().to('cpu').contiguous().numpy().tobytes()).hexdigest()


def asha(a):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def staged_layout(run_dir, local):
    """LOCAL_ROOT of a run without copying: <local>/<destination> -> the stage-manifest source (data/, weights/)."""
    m = json.loads((run_dir / 'stage-manifest.json').read_text())
    n = 0
    for f in m['files']:
        d = f['destination']
        if not (d.startswith('data/') or d.startswith('weights/')):
            continue
        p = local / d
        if p.is_symlink() and os.readlink(p) == f['source']:
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists() or p.is_symlink():
            p.unlink()
        os.symlink(f['source'], p)
        n += 1
    return n


def fake_base(dst):
    """Small real base files (no weights) + MANIFEST.json: the tiny model is built from config (as test_oft_cpu.py)."""
    if (dst / 'MANIFEST.json').is_file():
        return dst
    dst.mkdir(parents=True, exist_ok=True)
    files = []
    for name in SMALL:
        shutil.copyfile(ROOT / 'weights/openvla-7b' / name, dst / name)
        files.append({'file': name, 'bytes': (dst / name).stat().st_size, 'sha256': sha_file(dst / name)})
    (dst / 'MANIFEST.json').write_text(json.dumps({'repo_id': 'openvla/openvla-7b (small files only, CPU test)',
                                                   'revision': 'test', 'files': files}, indent=1) + '\n')
    return dst


def oft_env(paths):
    return dict(os.environ, PYTHONPATH=os.pathsep.join(str(p) for p in paths), OFT_REPO=str(OFT_REPO),
                HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                CVLA_OFT_PLATFORM='CVLA_LIBERO', OMP_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1')


class _Oft:
    def __init__(self, U, om, action_tokenizer):
        self.U, self.om, self.action_tokenizer = U, om, action_tokenizer


# ------------------------------------------------------------------------------------------------ CHECK 1: data


def cmd_data(a):
    run_dir = a.run_dir
    run = json.loads((run_dir / 'run.json').read_text())
    code = run_dir / 'code'
    local = WORK / ('local-' + run_dir.name)
    links = staged_layout(run_dir, local)
    os.environ.update(CVLA_OFT_PLATFORM='CVLA_LIBERO', OFT_REPO=str(OFT_REPO), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      TOKENIZERS_PARALLELISM='false')
    sys.path.insert(0, str(code))
    import numpy as np
    import torch
    import oft_model as om
    import cvla_oft_data as cd
    import cvla_hyvla_data as hyd
    v1 = load_module('cvla_oft_data_v1_reference', ROOT / 'runs' / run['appx']['reference'] / 'code/cvla_oft_data.py')
    rec_info = {'run': run['run_id'], 'code_dir': str(code), 'data_module': cd.__file__, 'data_version': cd.VERSION,
                'data_module_sha256': sha_file(cd.__file__), 'v1_module_sha256': sha_file(v1.__file__),
                'local_root': str(local), 'symlinks_made': links}
    record('the run\'s code/cvla_oft_data.py is the +blind data module and run.json blind is true',
           getattr(cd, 'BLIND', None) is not None and run.get('blind') is True, rec_info)
    oft, rec = run['oft'], run['recipe']

    def sub(x):
        return str(x).replace('{LOCAL_ROOT}', str(local)).replace('{RUN_ID}', run['run_id'])
    U = om.import_oft('libero', repo=str(OFT_REPO))
    base = Path(sub(oft['base']))
    tok = om.load_tokenizer(base)
    improc = om.load_image_processor(U, base)
    at = U.action_tokenizer.ActionTokenizer(tok)
    stats = json.loads(Path(sub(oft['action_stats'])).read_text())
    seed, B, micro = int(run['seed']), int(rec['global_batch_size']), int(rec['per_device_batch_size'])
    world, total = int(run['gpu']), int(rec['steps'])
    data = {k: sub(x) for k, x in oft['data'].items()}
    run_res = dict(run, oft=dict(oft, data=data))
    # exactly as train_oft_ctx.py (+blind) builds its data
    builder = cd.OftSampleBuilder('libero', stats, tok, improc.apply_transform, _Oft(U, om, at),
                                  augment=bool(rec.get('image_aug', True)), seed=seed,
                                  max_prompt_tokens=int(oft['max_prompt_tokens']), blind=bool(run.get('blind')))
    ref_builder = v1.OftSampleBuilder('libero', stats, tok, improc.apply_transform, _Oft(U, om, at),
                                      augment=bool(rec.get('image_aug', True)), seed=seed,
                                      max_prompt_tokens=int(oft['max_prompt_tokens']))
    collate = cd.Collator(tok.pad_token_id, tok.model_max_length, U.IGNORE_INDEX)
    source = cd.make_source('libero', run_res, local, sample_count=(total + 1) * B)
    dataset = cd.StreamDataset(source, builder)
    blank = cd.blank_pixel_values(improc.apply_transform, om.NUM_IMAGES['libero'])
    blank_sha = tsha(blank)
    out = {'blank_pixel_values_sha256': blank_sha, 'blank_shape': list(blank.shape),
           'blank_per_channel_value': [float(blank[c, 0, 0]) for c in range(blank.shape[0])],
           'blank_is_constant_per_channel': bool(all(torch.all(blank[c] == blank[c, 0, 0]) for c in range(blank.shape[0]))),
           'recipe': {k: rec[k] for k in ('image_aug', 'per_device_batch_size', 'gradient_accumulation_steps',
                                          'global_batch_size', 'steps')}, 'batches': []}
    t0 = time.time()
    all_shas, samples, ok_equal = set(), [], True
    for rank, n in ((0, a.batches), (5, 2)):
        sampler = hyd.StreamBatchSampler(0, total, B, world, rank, micro)
        loader = torch.utils.data.DataLoader(dataset, batch_sampler=sampler, num_workers=2, collate_fn=collate,
                                             generator=torch.Generator().manual_seed(cd.stable_int('oft-loader', seed, rank, 0)
                                                                                     % (1 << 63)))
        for k, batch in enumerate(loader):
            if k >= n:
                break
            pv = batch['pixel_values']
            shas = [tsha(pv[i]) for i in range(pv.shape[0])]
            all_shas.update(shas)
            same = torch.equal(pv, blank.expand_as(pv))  # the trainer's per-batch check
            ok_equal &= same and set(shas) == {blank_sha}
            out['batches'].append({'rank': rank, 'micro_batch': k, 'indices': batch['cvla_index'], 'rows': batch['cvla_row'],
                                   'pixel_values_shape': list(pv.shape), 'unique_sample_sha256': sorted(set(shas)),
                                   'trainer_check_equal_blank': bool(same)})
            samples += [(int(i), batch['input_ids'][j][batch['attention_mask'][j]].tolist(), batch['actions'][j],
                         batch['labels'][j][batch['attention_mask'][j]].tolist(), batch['cvla_text'][j])
                        for j, i in enumerate(batch['cvla_index'])]
    out['seconds'] = round(time.time() - t0, 1)
    n_samples = len(samples)
    record('CHECK 1: every training pixel_values tensor (%d samples, %d micro-batches of ranks 0 and 5, DataLoader with '
           '2 forked workers) is the blank tensor %s' % (n_samples, len(out['batches']), blank_sha[:16]),
           ok_equal and all_shas == {blank_sha} and n_samples >= 8 * (a.batches + 2),
           {'unique_sha256': sorted(all_shas), 'samples': n_samples})
    # the uint8 images entering the processor after the augmentation step (captured inside builder.images)
    seen = []

    def capture(transform):
        def f(img):
            seen.append(np.asarray(img).copy())
            return transform(img)
        return f
    post = []
    for idx, _, _, _, _ in samples[:16]:
        row = source.row(idx)
        frames = source.frames([row])
        seen.clear()
        builder.image_transform = capture(improc.apply_transform)
        builder.images(frames, ('stream', idx))
        builder.image_transform = improc.apply_transform
        post.append({'index': idx, 'row': row, 'raw_frame_shapes': {c: list(np.asarray(v[0]).shape) for c, v in frames.items()},
                     'raw_frame_nonzero': {c: bool(np.asarray(v[0]).any()) for c, v in frames.items()},
                     'post_aug_uint8': [{'shape': list(x.shape), 'dtype': str(x.dtype), 'max': int(x.max()),
                                         'sha256': asha(x)} for x in seen]})
    zero_sha = asha(np.zeros((224, 224, 3), np.uint8))
    record('CHECK 1: after the augmentation step every image is the all-zero 224x224x3 uint8 image (%s), raw frames were '
           'real (non-zero)' % zero_sha[:16],
           all(len(p['post_aug_uint8']) == 2 and all(x['sha256'] == zero_sha for x in p['post_aug_uint8'])
               and all(p['raw_frame_nonzero'].values()) for p in post), post[0])
    out['post_augmentation'] = post
    out['post_augmentation_zero_sha256'] = zero_sha
    # the same samples through the reference (v1) builder: same rows / text / labels / actions, real images
    ref_shas, same_rest = set(), True
    for idx, ids, actions, labels, text in samples:
        s = ref_builder.build(source, source.row(idx), ('stream', idx))
        ref_shas.add(tsha(s['pixel_values']))
        n = len(s['input_ids'])
        same_rest &= (s['input_ids'].tolist() == ids[:n] and len(ids) == n and s['labels'].tolist() == labels
                      and np.array_equal(s['actions'], actions.numpy()) and s['text'] == text)
    record('the same samples through the reference v1 builder: identical rows, prompt text, input ids, labels, actions; '
           'only the images differ (%d distinct v1 pixel tensors)' % len(ref_shas),
           same_rest and len(ref_shas) > n_samples // 2 and blank_sha not in ref_shas, {'v1_distinct': len(ref_shas)})
    # why the augmentation is skipped: OFT's augmentation of the blank 224 frame
    levels = []
    for s in range(200):
        img = cd.oft_augment(np.zeros((224, 224, 3), np.uint8), np.random.default_rng(cd.stable_int('oft-aug', 0, s, 0)))
        levels.append(sorted(set(np.unique(img).tolist())))
    distinct = sorted({tuple(x) for x in levels})
    out['augmentation_of_blank'] = {'draws': 200, 'distinct_outputs': len(distinct),
                                    'nonzero_fraction': sum(1 for x in levels if x != [0]) / 200.0,
                                    'constant_per_image': all(len(x) == 1 for x in levels),
                                    'gray_levels': sorted({x[0] for x in levels if len(x) == 1})}
    record('OFT image augmentation of the blank frame varies (random gray level per sample and camera): the +blind '
           'builder must skip it', len(distinct) > 1, {k: out['augmentation_of_blank'][k] for k in
                                                     ('distinct_outputs', 'nonzero_fraction', 'constant_per_image')})
    return out


# ------------------------------------------------------------------------------------------------ loop


def loop_run(src_run, code, rid, local_data, base):
    run = json.loads(json.dumps(src_run))
    run.update(run_id=rid, wave='oftblind-cputest', steps=3, eval_checkpoints=[1, 3], publish_state_steps=[2], gpu=2)
    run['recipe'].update(steps=3, per_device_batch_size=2, gradient_accumulation_steps=2, global_batch_size=8,
                         eval_checkpoints=[1, 3], publish_state_steps=[2], num_workers=2, log_every=1, decay_step=2)
    run['oft'].update(base=str(base), base_nas=str(base), tiny={'seed': 0},
                      action_stats=str(local_data / 'data/oft-stats' / Path(src_run['oft']['action_stats']).name),
                      data={'release': str(local_data / 'data/libero-release'),
                            'episodes_root': str(local_data / 'data/libero-corpus')})
    rd = WORK / 'loop/runs' / rid
    if rd.exists():
        shutil.rmtree(rd)
    (rd / 'code').mkdir(parents=True)
    for p in code.iterdir():
        if p.is_file():
            shutil.copy2(p, rd / 'code' / p.name)
    (rd / 'run.json').write_text(json.dumps(run, indent=1) + '\n')
    return rd


def torchrun(rd, local, log):
    out = local / 'output' / rd.name
    cmd = [str(TORCHRUN), '--nnodes', '1', '--nproc-per-node', '2', '--master-addr', '127.0.0.1', '--master-port',
           str(24000 + os.getpid() % 5000), str(rd / 'code/train_oft_ctx.py'), '--run-json', str(rd / 'run.json'),
           '--local-root', str(local), '--output-dir', str(out), '--cpu']
    e = oft_env([rd / 'code'])
    e.update(CVLA_METRICS_JSONL=str(rd / 'metrics.jsonl'), CVLA_ATTEMPT='cpu')
    with open(log, 'w') as f:
        return subprocess.run(cmd, env=e, stdout=f, stderr=subprocess.STDOUT, timeout=3600, cwd=str(rd / 'code')).returncode, out


def publish(rd, local, out):
    stop = local / 'publisher.stop'
    stop.parent.mkdir(parents=True, exist_ok=True)
    stop.write_text('stop\n')
    r = subprocess.run([str(PY), str(rd / 'code/oft_publisher.py'), '--output-dir', str(out), '--run-dir', str(rd),
                        '--local-root', str(local), '--stop-file', str(stop), '--receipt', str(local / 'receipt.json'),
                        '--poll-s', '1'], env=oft_env([rd / 'code']), capture_output=True, text=True, timeout=900)
    return r.returncode, (r.stdout + r.stderr)[-400:]


def cmd_loop(a):
    src = json.loads((a.run_dir / 'run.json').read_text())
    local_data = WORK / ('local-' + a.run_dir.name)
    staged_layout(a.run_dir, local_data)
    base = fake_base(WORK / 'fakebase')
    rd = loop_run(src, a.run_dir / 'code', 'oftblindcpu-libero-%s-d100-s0' % src['condition'], local_data, base)
    local = WORK / 'loop/local' / rd.name
    shutil.rmtree(local, ignore_errors=True)
    t = time.time()
    code, out = torchrun(rd, local, WORK / 'loop/train.log')
    record('tiny blind training with the run\'s code/ (2-process torchrun, gloo, 3 steps) exits 0', code == 0,
           {'exit': code, 'seconds': round(time.time() - t, 1), 'log': str(WORK / 'loop/train.log')})
    launch = json.loads((out / 'context_vla_launch.json').read_text()) if (out / 'context_vla_launch.json').is_file() else {}
    b = launch.get('blind') or {}
    record('launch record: blind, first batch all blank (%s), no problems' % str(b.get('blank_pixel_values_sha256'))[:16],
           b.get('blind') is True and b.get('first_batch_equals_blank') is True and not launch.get('problems')
           and b.get('first_batch_sample_sha256') == [b.get('blank_pixel_values_sha256')], b)
    m = [json.loads(x) for x in (rd / 'metrics.jsonl').read_text().splitlines() if x.strip()] \
        if (rd / 'metrics.jsonl').is_file() else []
    record('every micro-batch checked against the blank input (rank 0: steps x accumulation)',
           [x.get('blind_batches_checked') for x in m] == [2, 4, 6], [x.get('blind_batches_checked') for x in m])
    pc, tail = publish(rd, local, out)
    side = rd / 'checkpoints/3/cvla_oft.json'
    sc = json.loads(side.read_text()) if side.is_file() else {}
    record('v1 publisher: eval checkpoints 1 and 3 (weights) and train state 2 published; sidecar blind true',
           pc == 0 and all((rd / 'checkpoints' / s / 'transfer-manifest.json').is_file() for s in ('1', '3'))
           and (rd / 'train-state/2/transfer-manifest.json').is_file() and sc.get('blind') is True
           and (sc.get('blind_record') or {}).get('blind') is True,
           {'exit': pc, 'sidecar_blind': sc.get('blind'), 'blind_record': sc.get('blind_record'), 'tail': tail[-200:]})
    # the trainer refuses blind with the v1 data module
    rd2 = loop_run(src, a.run_dir / 'code', 'oftblindcpu-v1data-libero-%s-d100-s0' % src['condition'], local_data, base)
    shutil.copy2(ROOT / 'scripts/oft/cvla_oft_data.py', rd2 / 'code/cvla_oft_data.py')
    local2 = WORK / 'loop/local' / rd2.name
    shutil.rmtree(local2, ignore_errors=True)
    code2, _ = torchrun(rd2, local2, WORK / 'loop/train-v1data.log')
    text = (WORK / 'loop/train-v1data.log').read_text()
    record('blind run.json with the v1 data module: the trainer refuses', code2 != 0 and 'not the +blind data module' in text,
           {'exit': code2})
    return {'run_dir': str(rd), 'launch_blind': b, 'metrics': m, 'sidecar_blind_record': sc.get('blind_record')}


# ------------------------------------------------------------------------------------------------ CHECK 2: serve


def server_dir():
    """scripts/{oft,w1,hyvla} of the reference cells' bundle with the three +blind server files over scripts/oft."""
    d = WORK / 'serve-scripts'
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(BUNDLE_SCRIPTS, d / 'scripts')
    replaced = {}
    for n in SERVER_FILES:
        replaced[n] = {'bundle_sha256': sha_file(d / 'scripts/oft' / n), 'blind_sha256': sha_file(HERE / n)}
        shutil.copy2(HERE / n, d / 'scripts/oft' / n)
    return d / 'scripts', replaced


def cmd_serve(a):
    import numpy as np
    loop_rd = WORK / 'loop/runs' / ('oftblindcpu-libero-%s-d100-s0' % json.loads((a.run_dir / 'run.json').read_text())
                                    ['condition'])
    step = loop_rd / 'checkpoints/3'
    scripts, replaced = server_dir()
    oftd = scripts / 'oft'
    same_v1 = {n: sha_file(oftd / n) == sha_file(ROOT / 'scripts/oft' / n) for n in
               ('cvla_oft_data.py', 'oft_model.py')}
    record('server scripts = the dyn1 bundle\'s scripts/oft (v1 cvla_oft_data / oft_model) + the +blind oft_policy, '
           'serve_oft_policy, oft_policy_check', all(same_v1.values()), {'replaced': replaced, 'v1_equal': same_v1})
    paths = [oftd, scripts / 'w1', scripts / 'hyvla']
    r = subprocess.run([str(PY), str(oftd / 'oft_policy_check.py'), 'check', '--checkpoint', str(step), '--run-json',
                        str(loop_rd / 'run.json'), '--step', '3', '--env', 'libero', '--exec-steps', '5', '--processor',
                        'require', '--paligemma-tokenizer', str(ROOT / 'cache/big_vision/paligemma_tokenizer.model'),
                        '--out', str(WORK / 'policy-check-blind.json')], env=oft_env(paths), capture_output=True, text=True)
    pc = json.loads((WORK / 'policy-check-blind.json').read_text()) if (WORK / 'policy-check-blind.json').is_file() else {}
    blind_checks = [c for c in pc.get('checks', []) if 'blind' in c['check']]
    record('eval preflight oft_policy_check check (+blind) on the tiny blind checkpoint passes, incl. the blind checks',
           r.returncode == 0 and len(blind_checks) >= 3 and all(c['ok'] for c in blind_checks),
           {'last': r.stdout.strip().splitlines()[-1:], 'blind_checks': [c['check'] for c in blind_checks]})
    # the server's own build path, in process
    os.environ.update(CVLA_OFT_PLATFORM='CVLA_LIBERO', OFT_REPO=str(OFT_REPO), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    sys.path[:0] = [str(p) for p in paths]
    import torch
    import serve_oft_policy as ssp
    import oft_policy as sp
    import cvla_oft_data as cd_serve
    import oft_model as om
    record('in-process server modules are the bundle-overlay files',
           Path(sp.__file__).resolve() == (oftd / 'oft_policy.py').resolve()
           and Path(cd_serve.__file__).resolve() == (oftd / 'cvla_oft_data.py').resolve(),
           {'oft_policy': sp.__file__, 'cvla_oft_data': cd_serve.__file__})

    def args(run_json):
        return argparse.Namespace(run_json=run_json, env='libero', condition=json.loads(Path(run_json).read_text())['condition'],
                                  probe=None, donor_release=None, checkpoint=step, exec_steps=5, stub_model=None,
                                  base_dir=None, max_token_len=0,
                                  paligemma_tokenizer=ROOT / 'cache/big_vision/paligemma_tokenizer.model',
                                  require_prompt_budget=False, device='cpu', no_merge=False, allow_truncation=False,
                                  no_center_crop=False, step=None, run_id=None, instance_id='oftblind-cpu-check')
    adapter, identity, _ = ssp.build(args(loop_rd / 'run.json'))
    record('serve_oft_policy.build(): run.json blind -> adapter.blind, identity blind true (tiny model, LoRA merged)',
           adapter.blind is True and identity.get('blind') is True and identity.get('sidecar_blind') is True,
           {k: identity.get(k) for k in ('blind', 'sidecar_blind', 'version', 'image_preprocessing', 'lora_merged')})
    model = adapter.model
    rel = Path(json.loads((loop_rd / 'run.json').read_text())['oft']['data']['release'])
    strings = json.loads((rel / ('prompts-%s.json' % identity['train_condition'])).read_text())
    prompt = next(s for s in sorted(strings[:2000], key=len, reverse=True) if not adapter.budget_audit(s)['truncated'])
    C = sp.CONTROL_KEY

    def observation(seed):
        rng = np.random.default_rng(seed)
        obs = {k: rng.integers(0, 256, shape, dtype=np.uint8) for k, shape in sp.REQUEST_IMAGES['libero'].items()}
        obs['observation/state'] = np.linspace(-0.5, 0.5, sp.STATE_DIM['libero']).astype(np.float32)
        obs['prompt'] = prompt
        return obs

    def serve_twice(ad, key):
        ad.infer({C: {'protocol': ad.protocol, 'command': 'reset', 'episode_key': key}})
        res = []
        for seed in (101, 202):
            obs = observation(seed)
            out = ad.infer({**obs, C: {'protocol': ad.protocol, 'command': 'infer', 'episode_key': key, 'chunk_index': 0,
                                       'experiment_seed': 7, 'task_id': 3, 'init_id': 4}})
            images = [x.copy() for x in ad.last_input['images']]
            pv = cd_serve.pixel_values(model.image_transform, images)
            ids = om.prompt_ids(model.U, model.tokenizer, ad.last_input['prompt'])
            res.append({'obs': obs, 'out': out, 'images': images, 'pv': pv, 'ids': ids})
        return res
    b = serve_twice(adapter, 'blind-ep')
    obs_differ = all(not np.array_equal(b[0]['obs'][f], b[1]['obs'][f]) for f in sp.IO['libero']['images'])
    img_same = all(np.array_equal(x, y) for x, y in zip(b[0]['images'], b[1]['images']))
    img_zero = all(not x.any() for x in b[0]['images'])
    pv_same = torch.equal(b[0]['pv'], b[1]['pv'])
    ids_same = b[0]['ids'] == b[1]['ids']
    act_same = np.array_equal(b[0]['out']['actions'], b[1]['out']['actions'])
    ev = {'observation_images_sha256': [[asha(r['obs'][f]) for f in sp.IO['libero']['images']] for r in b],
          'model_images_sha256': [[asha(x) for x in r['images']] for r in b],
          'pixel_values_sha256': [tsha(r['pv']) for r in b], 'prompt_ids_len': len(b[0]['ids']),
          'actions_sha256': [asha(r['out']['actions']) for r in b], 'actions_first_row': b[0]['out']['actions'][0].tolist(),
          'prompt': prompt}
    record('CHECK 2: one observation with two different images -> bit-identical model images (all zero), pixel_values, '
           'prompt ids and actions (+blind server, tiny model)', obs_differ and img_same and img_zero and pv_same
           and ids_same and act_same, {k: ev[k] for k in ('pixel_values_sha256', 'actions_sha256')})
    # control: the same model and observations with blind off
    plain = sp.OftAdapter('libero', model, adapter.condition, adapter.budget, adapter.exec_steps, counter=adapter.counter,
                          blind=False)
    c = serve_twice(plain, 'plain-ep')
    ctrl = {'model_images_differ': not all(np.array_equal(x, y) for x, y in zip(c[0]['images'], c[1]['images'])),
            'pixel_values_differ': not torch.equal(c[0]['pv'], c[1]['pv']),
            'actions_differ': not np.array_equal(c[0]['out']['actions'], c[1]['out']['actions']),
            'actions_max_abs_diff': float(np.abs(c[0]['out']['actions'] - c[1]['out']['actions']).max())}
    record('control: the same model and observations with blind off -> model inputs and actions differ (images reach '
           'the model)', ctrl['model_images_differ'] and ctrl['pixel_values_differ'] and ctrl['actions_differ'], ctrl)
    # the served blank input = the training blank input (same transform of the same base processor files)
    cd_train = load_module('cvla_oft_data_blind_train', loop_rd / 'code/cvla_oft_data.py')
    train_blank = cd_train.blank_pixel_values(model.image_transform, 2)
    launch = json.loads((WORK / 'loop/local' / loop_rd.name / 'output' / loop_rd.name / 'context_vla_launch.json').read_text())
    record('the served blank tensor = the training blank tensor (same sha256 as the trainer\'s launch record)',
           torch.equal(train_blank, b[0]['pv']) and tsha(b[0]['pv']) == launch['blind']['blank_pixel_values_sha256'],
           {'served': tsha(b[0]['pv']), 'trainer': launch['blind']['blank_pixel_values_sha256']})
    # mismatch refused
    bad = WORK / 'loop/run-blind-false.json'
    rj = json.loads((loop_rd / 'run.json').read_text())
    rj['blind'] = False
    bad.write_text(json.dumps(rj) + '\n')
    try:
        ssp.build(args(bad))
        refused = None
    except SystemExit as error:
        refused = str(error)
    record('run.json blind=false with a blind-trained checkpoint: the server refuses', refused is not None
           and 'blind switch' in refused, refused)
    return {'server_scripts': str(scripts), 'replaced': replaced, 'identity_blind': identity.get('blind'),
            'blind_pair': ev, 'control': ctrl, 'policy_check': pc,
            'model': 'tiny random OpenVLA (timm vit_tiny x2 + 2-layer Llama, real OpenVLA-7B tokenizer / processor), '
                     'LoRA r32 + L1 head trained 3 CPU steps by the +blind trainer on LIBERO data, LoRA merged as served'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('data', 'loop', 'serve', 'all'))
    ap.add_argument('--run-dir', type=Path, default=ROOT / 'runs/oftblind-libero-L5-d100-s0')
    ap.add_argument('--batches', type=int, default=6, help='micro-batches of rank 0 (rank 5: 2)')
    ap.add_argument('--out', type=Path, default=ROOT / 'logs/blind-libero-20261105/oft')
    a = ap.parse_args()
    a.run_dir = a.run_dir.resolve()
    WORK.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.cmd == 'all':  # one process per command (the serve check must import the bundle's modules, not the run's)
        codes = [subprocess.run([sys.executable, __file__, cmd, '--run-dir', str(a.run_dir), '--batches', str(a.batches),
                                 '--out', str(a.out)]).returncode for cmd in ('data', 'loop', 'serve')]
        print('OFTBLIND_CPU_ALL %s %s' % ('PASS' if not any(codes) else 'FAIL', codes), flush=True)
        sys.exit(1 if any(codes) else 0)
    report = {'at_unix': time.time(), 'cmd': a.cmd, 'run_dir': str(a.run_dir), 'host': os.uname().nodename,
              'test_sha256': sha_file(__file__), 'python': sys.executable}
    try:
        report[a.cmd] = {'data': cmd_data, 'loop': cmd_loop, 'serve': cmd_serve}[a.cmd](a)
    except Exception:  # noqa: BLE001
        import traceback
        record('%s ran' % a.cmd, False, traceback.format_exc()[-1500:])
    report['checks'] = CHECKS
    report['ok'] = all(c['ok'] for c in CHECKS)
    name = {'data': 'check1-training-input', 'serve': 'check2-serving', 'loop': 'loop-tiny-training'}[a.cmd]
    path = a.out / ('%s-%s.json' % (name, a.run_dir.name))
    path.write_text(json.dumps(report, indent=1, default=str) + '\n')
    print('OFTBLIND_CPU_%s %d/%d -> %s' % ('PASS' if report['ok'] else 'FAIL', sum(c['ok'] for c in CHECKS), len(CHECKS),
                                          path), flush=True)
    sys.exit(0 if report['ok'] else 1)


if __name__ == '__main__':
    main()
