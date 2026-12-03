#!/usr/bin/env python3
"""CPU tests of the OpenVLA-OFT integration on the dev host (Context-for-VLA 2026-10-06), OFT runtime python, a tiny
random OpenVLA (small timm ViTs, 2-layer Llama) with the real tokenizer, processor and data. Run under
flock /tmp/context-vla-heavy.lock.

  data ENV   real-data pipeline of one environment (LIBERO also with L0): stream rows = pi0.5's, prompt ids decode to
             the release text inside the upstream template, label layout H*D + stop and OFT's masks, normalized action
             range, deterministic augmentation, pixel layout; DataLoader with 2 forked workers
  loop       2-process torchrun (gloo) training: crash after the step-2 save, publish (eval + train state, base hard
             links), plan -> resume 2, resume to step 4, publish; an uninterrupted reference run to 4; losses and final
             LoRA/head tensors must be identical; trainable groups and gradients reach LoRA (vision, projector, LLM) and
             the action head
  serve      the step-4 checkpoint: oft_policy_check check (stub protocol + checkpoint tokenizer), OftModel merged and
             unmerged on CPU: actions == upstream unnormalization of the action head on the training forward of the same
             input, merged vs unmerged difference, determinism
  all        data libero, data robomme, data robocasa, loop, serve
Writes /tmp/oft-cpu-test/report-<cmd>.json; exit 0 only if every check passes.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
HERE = Path(__file__).resolve().parent
TEST = Path(os.environ.get('OFT_CPU_TEST', '/tmp/oft-cpu-test'))
RT = Path('/tmp/context-vla-oft-20261006')
PY = RT / 'venv/bin/python'
TORCHRUN = RT / 'venv/bin/torchrun'
BASE = Path(os.environ.get('OFT_TEST_BASE', '/tmp/oft-20261006-build/openvla-7b'))
SMALL = ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'tokenizer.model', 'special_tokens_map.json',
         'added_tokens.json', 'preprocessor_config.json', 'processor_config.json', 'generation_config.json')
PATHS = [str(HERE), str(HERE / 'vendor'), str(ROOT / 'scripts/hyvla'), str(ROOT / 'scripts'), str(ROOT / 'scripts/w1')]
CHECKS = []


def record(name, ok, detail=None):
    CHECKS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    print('%s %s %s' % ('PASS' if ok else 'FAIL', name, '' if detail is None else json.dumps(detail, default=str)[:300]),
          flush=True)
    return bool(ok)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fake_base():
    """Small real base files (no weights) + a MANIFEST.json over them: the tiny model is built from config, so the
    publisher's base hard links and the server's base dir work without the 15 GB weights."""
    d = TEST / 'fakebase'
    if (d / 'MANIFEST.json').is_file():
        return d
    d.mkdir(parents=True, exist_ok=True)
    files = []
    for name in SMALL:
        shutil.copyfile(BASE / name, d / name)
        files.append({'file': name, 'bytes': (d / name).stat().st_size, 'sha256': sha(d / name)})
    (d / 'MANIFEST.json').write_text(json.dumps({'repo_id': 'openvla/openvla-7b (small files only, CPU test)',
                                                 'revision': 'test', 'files': files}, indent=1) + '\n')
    return d


def stats_path(env, subset):
    return ROOT / ('datasets/oft-stats-20261006/%s-%s-h10.json' % (env, subset))


DATA = {
    'libero': {'release': str(ROOT / 'datasets/ladder-20260926-v3'),
               'episodes_root': str(ROOT / 'datasets/libero_context_regenerated/20260920-v1')},
    'robomme': {'release': str(ROOT / 'datasets/w1-robomme-20260929'), 'data_root': str(ROOT / 'datasets/w1-robomme-20260929')},
    'robocasa': {'release': str(ROOT / 'datasets/w1-robocasa-20260929'),
                 'data_root': str(ROOT / 'datasets/robocasa365-target/v1.0/target/composite')},
}


def make_run(run_dir, env, cond, subset, steps, evals, states, micro=2, accum=2, gpus=2, decay=3, gc=False):
    base = fake_base()
    run = {'run_id': run_dir.name, 'wave': 'oft-cputest', 'model': 'openvla-oft', 'model_family': 'openvla-oft', 'env': env,
           'mode': env, 'condition': cond, 'subset': subset, 'seed': 0, 'steps': steps, 'eval_checkpoints': evals,
           'publish_state_steps': states, 'gpu': gpus, 'max_token_len': {'libero': 200, 'robomme': 120, 'robocasa': 152}[env],
           'exec_steps': 5,
           'recipe': {'steps': steps, 'per_device_batch_size': micro, 'gradient_accumulation_steps': accum,
                      'global_batch_size': micro * accum * gpus, 'learning_rate': 5e-4, 'decay_step': decay,
                      'warmup_steps': 0, 'betas': [0.9, 0.999], 'eps': 1e-8, 'weight_decay': 0.01, 'horizon': 10,
                      'image_aug': True, 'num_workers': 2, 'log_every': 1, 'window_anchors': 8, 'window_buffer': 2,
                      'grad_checkpointing': bool(gc)},
           'oft': {'torchrun': str(TORCHRUN), 'repo': str(RT / 'openvla-oft'), 'python': str(PY),
                   'entry': '{RUN_DIR}/code/train_oft_ctx.py', 'base': str(base), 'base_nas': str(base),
                   'action_stats': str(stats_path(env, subset)), 'max_prompt_tokens': 320, 'data': DATA[env],
                   'tiny': {'seed': 0}, 'env': {}}}
    (run_dir / 'code').mkdir(parents=True, exist_ok=True)
    (run_dir / 'run.json').write_text(json.dumps(run, indent=1) + '\n')
    return run


def env_vars(env):
    import oft_model as om
    return dict(os.environ, PYTHONPATH=os.pathsep.join(PATHS), OFT_REPO=str(RT / 'openvla-oft'), HF_HUB_OFFLINE='1',
                TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', CVLA_OFT_PLATFORM=om.PLATFORMS[env],
                OMP_NUM_THREADS='4')


# ------------------------------------------------------------------------------------------------ data


def cmd_data(env):
    sys.path[:0] = PATHS
    import numpy as np
    import torch
    import oft_model as om
    import cvla_oft_data as cd
    import cvla_hyvla_data as hyd
    U = om.import_oft(env)
    tok = om.load_tokenizer(BASE)
    improc = om.load_image_processor(U, BASE)
    at = U.action_tokenizer.ActionTokenizer(tok)
    o = type('O', (), {})()
    o.U, o.om, o.action_tokenizer = U, om, at
    conds = {'libero': [('L0', 'd010'), ('L5', 'd010')], 'robomme': [('I+PM', 'd025')], 'robocasa': [('I+PM', 'd025')]}[env]
    for cond, subset in conds:
        stats = json.loads(stats_path(env, subset).read_text())
        builder = cd.OftSampleBuilder(env, stats, tok, improc.apply_transform, o, seed=0, max_prompt_tokens=320)
        run = {'condition': cond, 'subset': subset, 'seed': 0, 'recipe': {'global_batch_size': 256}, 'oft': {'data': DATA[env]}}
        src = cd.make_source(env, run, None, sample_count=4096)
        coll = cd.Collator(tok.pad_token_id, tok.model_max_length, U.IGNORE_INDEX)
        t = time.time()
        if env == 'robocasa':
            it = cd.OftRobocasaWindows(src, builder, coll, micro=4, rank=0, world=1, start_step=0, anchors=8, buffer_windows=2)
            loader = torch.utils.data.DataLoader(it, batch_size=None, num_workers=2)
        else:
            ds = cd.StreamDataset(src, builder)
            sampler = hyd.StreamBatchSampler(0, 2, 8, 2, 0, 4)  # rank 0 of 2, micro 4: samples [0,4) and [8,12)
            loader = torch.utils.data.DataLoader(ds, batch_sampler=sampler, num_workers=2, collate_fn=coll)
        batches = []
        for b in loader:
            batches.append(b)
            if len(batches) == 2:
                break
        dt = time.time() - t
        b = batches[0]
        tag = '%s %s/%s' % (env, cond, subset)
        n_img = om.NUM_IMAGES[env]
        record('%s batch shapes (pixel 6x%d channels, H=10 x D=%d actions)' % (tag, n_img, U.D),
               list(b['pixel_values'].shape[1:]) == [6 * n_img, 224, 224] and list(b['actions'].shape[1:]) == [10, U.D],
               {k: list(v.shape) for k, v in b.items() if hasattr(v, 'shape')})
        if env != 'robocasa':
            rows = [src.row(i) for i in list(range(0, 4)) + list(range(8, 12))]
            got = batches[0]['cvla_row'] + batches[1]['cvla_row']
            record('%s rows = the pi0.5 stream identity (rank 0 slices of global batches)' % tag, got == rows, got[:4])
        ok, worst = True, None
        for i in range(len(b['cvla_text'])):
            ids = b['input_ids'][i][b['attention_mask'][i]].tolist()
            lab = b['labels'][i][b['attention_mask'][i]].tolist()
            n_act = sum(1 for x in lab if x != U.IGNORE_INDEX) - 1
            prompt = ids[:len(ids) - n_act - 1]
            want_text = src.prompt(b['cvla_row'][i])
            dec = tok.decode(prompt[1:-1])
            good = (dec == om.prompt_string(U, want_text).rstrip(' ') and b['cvla_text'][i] == want_text
                    and n_act == U.H * U.D and lab[-1] == U.STOP_INDEX and prompt[-1] == om.EMPTY_TOKEN)
            if not good:
                ok, worst = False, (dec[-80:], want_text[-80:], n_act)
        record('%s model text = release prompt verbatim in the upstream template; labels = %d action tokens + stop'
               % (tag, U.H * U.D), ok, worst or b['cvla_text'][0][:100])
        if cond == 'L0':
            record('%s empty L0 prompt kept as a training sample' % tag, all(t == '' for t in b['cvla_text']),
                   b['cvla_text'][:2])
        lab = b['labels'][:, 1:]
        m = U.train_utils.get_current_action_mask(lab) | U.train_utils.get_next_actions_mask(lab)
        record('%s OFT action masks select exactly H*D=%d positions per sample' % (tag, U.H * U.D),
               bool((m.sum(1) == U.H * U.D).all()), m.sum(1).tolist())
        a = b['actions']
        record('%s normalized actions in [-1, 1]' % tag, float(a.abs().max()) <= 1.0 + 1e-6,
               [float(a.min()), float(a.max())])
        # augmentation determinism and the center crop geometry
        frames = src.frames([b['cvla_row'][0]])
        p1 = builder.images(frames, ('stream', 123))
        p2 = builder.images(frames, ('stream', 123))
        p3 = builder.images(frames, ('stream', 124))
        record('%s augmentation deterministic per sample key, differs across keys' % tag,
               torch.equal(p1, p2) and not torch.equal(p1, p3), None)
        record('%s two batches through 2 forked DataLoader workers' % tag, len(batches) == 2, {'seconds': round(dt, 1)})
    # TF-semantics helpers
    img = (np.arange(224 * 224 * 3) % 251).astype(np.uint8).reshape(224, 224, 3)
    full = cd.tf_crop_and_resize(cd.to_float(img), (0, 0, 1, 1), 224, 224)
    record('tf_crop_and_resize identity box reproduces the image', np.allclose(full, cd.to_float(img), atol=1e-6), None)
    hsv = cd.rgb_to_hsv(cd.to_float(img))
    record('rgb->hsv->rgb round trip', np.allclose(cd.hsv_to_rgb(hsv), cd.to_float(img), atol=1e-5), None)
    from PIL import Image
    t1 = improc.apply_transform(Image.fromarray(img))
    x = torch.from_numpy(cd.to_float(img)).permute(2, 0, 1)
    want = torch.cat([(x - torch.tensor(p['mean'])[:, None, None]) / torch.tensor(p['std'])[:, None, None]
                      for p in improc.tvf_normalize_params])
    record('base image transform at 224 = per-backbone normalization only (the resize is a no-op), 6 channels',
           list(t1.shape) == [6, 224, 224] and torch.allclose(t1, want, atol=1e-5), float((t1 - want).abs().max()))


# ------------------------------------------------------------------------------------------------ loop


def run_torchrun(run_dir, local, out, resume=None, crash=None, log=None, env='libero'):
    cmd = [str(TORCHRUN), '--nnodes', '1', '--nproc-per-node', '2', '--master-addr', '127.0.0.1', '--master-port',
           str(23000 + (os.getpid() % 5000)), str(HERE / 'train_oft_ctx.py'), '--run-json', str(run_dir / 'run.json'),
           '--local-root', str(local), '--output-dir', str(out), '--cpu']
    if resume:
        cmd += ['--resume-dir', str(out / ('checkpoint-%d' % resume)), '--resume-step', str(resume)]
    e = env_vars(env)
    e['CVLA_METRICS_JSONL'] = str(run_dir / 'metrics.jsonl')
    e['CVLA_ATTEMPT'] = 'cpu'
    if crash:
        e['CVLA_TEST_EXIT_AFTER_STEP'] = str(crash)
    with open(log, 'w') as f:
        return subprocess.run(cmd, env=e, stdout=f, stderr=subprocess.STDOUT, timeout=3600).returncode


def publish(run_dir, local, out):
    stop = local / 'publisher.stop'
    stop.parent.mkdir(parents=True, exist_ok=True)
    stop.write_text('stop\n')
    r = subprocess.run([str(PY), str(HERE / 'oft_publisher.py'), '--output-dir', str(out), '--run-dir', str(run_dir),
                        '--local-root', str(local), '--stop-file', str(stop), '--receipt', str(local / 'receipt.json'),
                        '--poll-s', '1'], env=env_vars('libero'), capture_output=True, text=True, timeout=600)
    return r.returncode, r.stdout[-400:] + r.stderr[-400:]


def tensors(step_dir):
    """{file:key: sha256 of the tensor's raw bytes} of the LoRA adapter and the action head. Tensor bytes, not file bytes:
    safetensors writes the metadata dict in arbitrary key order, so two files with bit-identical tensors can differ."""
    import torch
    from safetensors.torch import load_file
    out = {}
    for name in ('lora_adapter/adapter_model.safetensors', 'action_head.safetensors'):
        for k, v in load_file(str(step_dir / name)).items():
            raw = v.contiguous().view(torch.int16 if v.element_size() == 2 else torch.int32).numpy().tobytes()
            out[name + ':' + k] = (str(v.dtype), tuple(v.shape), hashlib.sha256(raw).hexdigest())
    return out


def cmd_loop():
    runs = TEST / 'runs'
    for d in ('runs', 'local'):
        shutil.rmtree(TEST / d, ignore_errors=True)
    rid, ref = runs / 'oftcpu-libero-L5-d010-s0', runs / 'oftcpu-ref-libero-L5-d010-s0'
    for r in (rid, ref):
        make_run(r, 'libero', 'L5', 'd010', steps=4, evals=[2, 4], states=[2])
    local, out = TEST / 'local/a01', TEST / 'local/a01/output' / rid.name
    t = time.time()
    code = run_torchrun(rid, local, out, crash=2, log=TEST / 'loop-a01.log')
    record('attempt 1: simulated crash after the step-2 save (non-zero exit)', code != 0 and (out / 'checkpoint-2/cvla-save-complete.json').is_file(),
           {'exit': code, 'seconds': round(time.time() - t, 1)})
    code, tail = publish(rid, local, out)
    pub2 = rid / 'checkpoints/2/transfer-manifest.json'
    record('publish step 2: eval checkpoint (+ base hard links) and train state', code == 0 and pub2.is_file()
           and (rid / 'train-state/2/transfer-manifest.json').is_file(), tail[-200:])
    if pub2.is_file():
        m = json.loads(pub2.read_text())
        base_ino = (fake_base() / 'config.json').stat().st_ino
        record('published base/ files are hard links to the base dir (no copy)',
               (rid / 'checkpoints/2/base/config.json').stat().st_ino == base_ino, m.get('base'))
        r = subprocess.run([str(PY), str(HERE / 'oft_policy_check.py'), 'validate-publish', str(rid / 'checkpoints/2'),
                            '--hash'], env=env_vars('libero'), capture_output=True, text=True)
        record('validate-publish checkpoints/2 --hash (base shards are absent in the fake base, so only those are listed)',
               all('base/model-' in p or 'safetensors shards' in p for p in json.loads(r.stdout).get('problems', [])),
               json.loads(r.stdout).get('problems'))
    local2 = TEST / 'local/a02'
    att2 = TEST / 'local/a02-attempt'
    att2.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([str(PY), str(HERE / 'oft_plan.py'), '--run-dir', str(rid), '--local-root', str(local2),
                        '--attempt-dir', str(att2)], capture_output=True, text=True)
    record('plan: resume 2 from the published train state (sha256 checked)', r.stdout.split() == ['resume', '2'], r.stdout)
    out2 = local2 / 'output' / rid.name
    code = run_torchrun(rid, local2, out2, resume=2, log=TEST / 'loop-a02.log')
    record('attempt 2: resumed at 2, trained to 4', code == 0, {'exit': code})
    code, tail = publish(rid, local2, out2)
    record('publish step 4', code == 0 and (rid / 'checkpoints/4/transfer-manifest.json').is_file(), tail[-200:])
    lref = TEST / 'local/ref'
    code = run_torchrun(ref, lref, lref / 'output' / ref.name, log=TEST / 'loop-ref.log')
    code2, _ = publish(ref, lref, lref / 'output' / ref.name)
    record('reference run 0 -> 4 uninterrupted', code == 0 and code2 == 0, {'exit': code})
    m1 = [json.loads(l) for l in (rid / 'metrics.jsonl').read_text().splitlines() if l.strip()]
    m2 = [json.loads(l) for l in (ref / 'metrics.jsonl').read_text().splitlines() if l.strip()]
    l1 = {m['step']: m['loss'] for m in m1 if m['attempt'] == 'cpu'}
    l2 = {m['step']: m['loss'] for m in m2}
    record('losses of steps 1-4 identical (crash + resume vs uninterrupted)', l1 == l2, {'resumed': l1, 'reference': l2})
    a, b = tensors(rid / 'checkpoints/4'), tensors(ref / 'checkpoints/4')
    same = set(a) == set(b) and all((x == b[k]).all() if hasattr(x, 'shape') else x == b[k] for k, x in a.items())
    record('step-4 LoRA adapter and action head identical (resumed vs uninterrupted)', same, len(a))
    launch = json.loads((out / 'context_vla_launch.json').read_text())
    record('launch record: trainable = LoRA (vision, projector, LLM) + full action head; text verbatim; SDPA attention',
           not launch['problems'] and set(launch['trainable']['groups']) >= {'action_head (full)', 'lora: language model (Llama-2)',
                                                                             'lora: projector', 'lora: vision featurizer (DINOv2)',
                                                                             'lora: vision fused_featurizer (SigLIP)'}
           and launch['attention'] == ['LlamaSdpaAttention'], launch['trainable'])
    sync = json.loads(next(out.glob('rank-sync-step*.json')).read_text())
    record('after the step-2 update both ranks hold identical LoRA and action-head parameters (head grads all-reduced)',
           sync['identical'], sync['sums'])
    g = json.loads(next(out.glob('grad-report-step*.json')).read_text())
    record('gradients at step 2 reach every group (LoRA A and B in vision/projector/LLM, action head)',
           all(g.get(k, {}).get('with_grad', 0) > 0 for k in ('vision lora_A', 'vision lora_B', 'projector lora_A',
                                                             'projector lora_B', 'language_model lora_A',
                                                             'language_model lora_B', 'action_head')),
           {k: [v['with_grad'], v['tensors'], v['no_grad_examples'][:3]] for k, v in g.items()})


def cmd_gc():
    """Activation checkpointing (recipe grad_checkpointing, the RoboCasa speed option) under 2-process DDP: runs, and
    gives the same losses and weights as the run without it."""
    runs = TEST / 'runs-gc'
    shutil.rmtree(runs, ignore_errors=True)
    shutil.rmtree(TEST / 'local-gc', ignore_errors=True)
    out = {}
    for gc in (False, True):
        r = runs / ('oftcpu-gc%d-libero-L5-d010-s0' % int(gc))
        make_run(r, 'libero', 'L5', 'd010', steps=3, evals=[3], states=[], gc=gc)
        local = TEST / 'local-gc' / r.name
        code = run_torchrun(r, local, local / 'output', log=TEST / ('gc%d.log' % int(gc)))
        pc, _ = publish(r, local, local / 'output')
        out[gc] = (code, [json.loads(l)['loss'] for l in (r / 'metrics.jsonl').read_text().splitlines() if l.strip()],
                   tensors(r / 'checkpoints/3') if (r / 'checkpoints/3').is_dir() else None)
    record('grad_checkpointing under DDP (2 processes): runs to the end', out[True][0] == 0, out[True][1])
    record('grad_checkpointing: losses and step-3 LoRA/head identical to the run without it',
           out[True][1] == out[False][1] and out[True][2] == out[False][2], {'gc': out[True][1], 'plain': out[False][1]})


# ------------------------------------------------------------------------------------------------ serve


def cmd_serve():
    sys.path[:0] = PATHS
    import numpy as np
    import torch
    rid = TEST / 'runs/oftcpu-libero-L5-d010-s0'
    step = rid / 'checkpoints/4'
    r = subprocess.run([str(PY), str(HERE / 'oft_policy_check.py'), 'check', '--checkpoint', str(step), '--run-json',
                        str(rid / 'run.json'), '--step', '4', '--env', 'libero', '--exec-steps', '5', '--processor', 'require',
                        '--paligemma-tokenizer', str(ROOT / 'cache/big_vision/paligemma_tokenizer.model'),
                        '--out', str(TEST / 'policy-check-libero.json')],
                       env=env_vars('libero'), capture_output=True, text=True)
    record('oft_policy_check check on the trained tiny checkpoint (base files present)', r.returncode == 0
           or all('base/model-' in c['detail'] for c in json.loads((TEST / 'policy-check-libero.json').read_text())['checks']
                  if not c['ok'] and isinstance(c['detail'], str)), r.stdout.strip().splitlines()[-1:])
    import oft_model as om
    import oft_policy as sp
    import cvla_oft_data as cd
    U = om.import_oft('libero')
    merged = sp.OftModel(step, 'libero', device='cpu', merge=True, base_dir=fake_base())
    plain = sp.OftModel(step, 'libero', device='cpu', merge=False, base_dir=fake_base())
    rng = np.random.default_rng(0)
    images = [rng.integers(0, 255, (224, 224, 3), dtype=np.uint8) for _ in range(2)]
    prompt = 'put the bowl on the plate. Scene: the bowl is on the table.'
    a1, ms = merged.predict(images, prompt)
    a2, _ = merged.predict(images, prompt)
    b1, _ = plain.predict(images, prompt)
    record('served chunk deterministic (same request twice -> identical)', np.array_equal(a1, a2), a1.shape)
    record('LoRA merged vs unmerged on CPU: max |diff| (report only)', True, float(np.abs(a1 - b1).max()))
    # the serving path = action head on the training forward of the same input, unnormalized by upstream's rule
    tok, at = plain.tokenizer, U.action_tokenizer.ActionTokenizer(plain.tokenizer)
    ids, labels = om.training_ids(U, tok, at, prompt, np.zeros((10, 7)))
    pv = cd.pixel_values(plain.image_transform, images)[None]
    batch = {'input_ids': torch.tensor(ids)[None], 'attention_mask': torch.ones(1, len(ids), dtype=torch.bool),
             'labels': torch.tensor(labels)[None], 'pixel_values': pv, 'actions': torch.zeros(1, 10, 7)}
    with torch.inference_mode():
        _, _, pred = om.l1_forward(U, plain.vla, plain.head, batch, 'cpu', om.num_patches(plain.vla), autocast=False)
        _, _, pred_ac = om.l1_forward(U, plain.vla, plain.head, batch, 'cpu', om.num_patches(plain.vla))
    want = cd.unnormalize(pred[0].float().numpy(), plain.stats, U.norm)
    record('serving (upstream predict_action) == training forward (no autocast, as upstream inference) + upstream '
           'unnormalization (unmerged)', np.allclose(b1, want, atol=1e-5), float(np.abs(b1 - want).max()))
    record('training forward under bf16 autocast vs inference without: max |normalized diff| (report only)', True,
           float((pred_ac - pred).abs().max()))
    up = plain.vla._unnormalize_actions(pred[0].float().numpy(), 'cvla')
    record('cvla_oft_data.unnormalize == OpenVLAForActionPrediction._unnormalize_actions', np.allclose(up, want, atol=1e-6),
           float(np.abs(up - want).max()))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'all'
    TEST.mkdir(parents=True, exist_ok=True)
    started = time.time()
    if cmd == 'data':
        cmd_data(sys.argv[2])
    elif cmd == 'loop':
        cmd_loop()
    elif cmd == 'serve':
        cmd_serve()
    elif cmd == 'gc':
        cmd_gc()
    elif cmd == 'all':
        codes = []
        for sub in (['data', 'libero'], ['data', 'robomme'], ['data', 'robocasa'], ['loop'], ['serve']):
            codes.append(subprocess.run([str(PY), __file__] + sub, env=dict(os.environ)).returncode)
        print('OFT_CPU_TESTS %s %s' % ('PASS' if not any(codes) else 'FAIL', codes), flush=True)
        return 0 if not any(codes) else 1
    name = '-'.join(sys.argv[1:])
    (TEST / ('report-%s.json' % name)).write_text(json.dumps({'checks': CHECKS, 'seconds': round(time.time() - started, 1)},
                                                             indent=1, default=str) + '\n')
    ok = all(c['ok'] for c in CHECKS)
    print('OFT_CPU %s %s %d/%d' % (name, 'PASS' if ok else 'FAIL', sum(c['ok'] for c in CHECKS), len(CHECKS)), flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
