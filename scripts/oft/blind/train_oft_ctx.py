#!/usr/bin/env python3
"""Context-for-VLA training entry for OpenVLA-OFT (2026-10-06), one process per GPU under torchrun (DDP, as upstream
vla-scripts/finetune.py). The recipe is upstream's L1-regression OFT fine-tune; differences, all recorded in run.json
recipe.deviations and context_vla_launch.json:

  * data: cvla_oft_data (pi0.5's sample stream for LIBERO/RoboMME: step s = samples [s*B, (s+1)*B); RoboCasa GOP-window
    sampling with the same distribution) instead of the RLDS pipeline; verbatim text (no lower-casing), empty L0 kept;
  * chunk H=10 (pi0.5 / runner protocol; upstream LIBERO 8), native action spaces, no proprio, no FiLM;
  * global batch 256 = per-GPU micro x accumulation x GPUs (upstream LIBERO: 8 x 8 GPUs = 64, no accumulation),
    30k steps (pi0.5's 7.68M samples), MultiStepLR x0.1 at recipe decay_step;
  * gradient accumulation under DDP no_sync() (one all-reduce per optimizer step; upstream all-reduces every
    micro-batch -- same sum, different bf16 rounding order);
  * explicit seeds (LoRA init, action head init, per-sample augmentation); upstream seeds nothing;
  * checkpoints: <output>/checkpoint-<N>/model (LoRA adapter + action head + sidecar + statistics) at eval_checkpoints,
    + checkpoint-<N>/state (optimizer, scheduler, per-rank RNG) at publish_state_steps; cvla-save-complete.json last;
  * resume (--resume-dir): LoRA/head weights strict, optimizer + scheduler state, the stream continues at step x B.
Kept exactly: base load in bf16 (fork SDPA = bidirectional attention), LoRA r32 / alpha 16 / dropout 0 / all-linear /
gaussian, L1RegressionActionHead(4096, 4096, D) in bf16, AdamW(lr 5e-4, torch defaults: betas 0.9/0.999, eps 1e-8,
weight decay 0.01) over LoRA + action head, bf16 autocast forward, nn.L1Loss on the normalized chunk, no grad clipping,
no warm-up (lr_warmup_steps 0), DDP find_unused_parameters=True for the VLA (the last ViT blocks are unused).
Bookkeeping: $CVLA_METRICS_JSONL lines every log_every steps (rank 0). CPU tests: --cpu (gloo, tiny model via run.json
oft.tiny).

+blind version (2026-11-05, a project note; scripts/oft/blind/): scripts/oft/
train_oft_ctx.py (v1, sha256 ba4ad88d...) plus the run.json "blind" switch, nothing else:
  * run.json "blind": true -> cvla_oft_data.OftSampleBuilder(blind=True) (the blind data module in code/: every camera
    frame replaced by the constant all-zero image at the raw-frame level, no augmentation of blank frames);
  * every micro-batch of every step is checked to equal the blank model input (cvla_oft_data.blank_pixel_values) bit for
    bit before the forward; training stops at the first one that does not (and when the data module is not the blind
    one); context_vla_launch.json records the blank tensor's sha256, metrics lines blind_batches_checked;
  * the checkpoint sidecar (cvla_oft.json) carries "blind" (the eval server refuses a run.json / sidecar mismatch).
Without "blind" (or false) it trains exactly as v1 (the sidecar then records blind false).
"""
import argparse
import contextlib
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-json', type=Path, required=True)
    ap.add_argument('--local-root', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--resume-dir', type=Path)
    ap.add_argument('--resume-step', type=int, default=0)
    ap.add_argument('--cpu', action='store_true')
    a = ap.parse_args()

    run = json.loads(a.run_json.read_text())
    oft, rec = run['oft'], run['recipe']

    def sub(x):
        return str(x).replace('{LOCAL_ROOT}', str(a.local_root)).replace('{RUN_ID}', run['run_id'])

    env, seed = run['env'], int(run['seed'])
    import oft_model as om
    os.environ['CVLA_OFT_PLATFORM'] = om.PLATFORMS[env]
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    import cvla_oft_data as cd
    import cvla_hyvla_data as hyd

    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    if world > 1:
        dist.init_process_group('gloo' if a.cpu else 'nccl')
    device = torch.device('cpu') if a.cpu else torch.device('cuda', local_rank)
    if not a.cpu:
        torch.cuda.set_device(local_rank)
    micro, accum, B = int(rec['per_device_batch_size']), int(rec['gradient_accumulation_steps']), int(rec['global_batch_size'])
    if micro * accum * world != B:
        raise SystemExit('per-device %d x accumulation %d x world %d != global batch %d' % (micro, accum, world, B))
    total, start = int(rec['steps']), int(a.resume_step)
    eval_steps = sorted(int(s) for s in run['eval_checkpoints'])
    state_steps = sorted(int(s) for s in run.get('publish_state_steps', []))

    t0 = time.time()
    U = om.import_oft(env, repo=sub(oft['repo']))
    base_dir = Path(sub(oft['base']))
    tok = om.load_tokenizer(base_dir)
    improc = om.load_image_processor(U, base_dir)
    action_tokenizer = U.action_tokenizer.ActionTokenizer(tok)
    stats_path = Path(sub(oft['action_stats']))
    stats = json.loads(stats_path.read_text())
    stats_sha = hashlib.sha256(stats_path.read_bytes()).hexdigest()
    vla = om.load_base(U, base_dir, device=device, tiny=oft.get('tiny'))
    vla = om.add_lora(vla, seed)
    head = om.make_action_head(U, vla.llm_dim, seed).to(device)
    loaded = om.load_trained(vla, head, a.resume_dir / 'model') if a.resume_dir else None
    if rec.get('grad_checkpointing'):
        om.enable_grad_checkpointing(vla)
    report = om.trainable_report(vla, head)
    n_patches = om.num_patches(vla)
    build_s = time.time() - t0
    if world > 1:
        vla = DDP(vla, device_ids=None if a.cpu else [local_rank], find_unused_parameters=True, gradient_as_bucket_view=True)
        head = DDP(head, device_ids=None if a.cpu else [local_rank], gradient_as_bucket_view=True)
    params = [p for p in vla.parameters() if p.requires_grad] + [p for p in head.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=float(rec['learning_rate']), betas=tuple(rec['betas']), eps=float(rec['eps']),
                                  weight_decay=float(rec['weight_decay']))
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[int(rec['decay_step'])], gamma=0.1)
    if a.resume_dir:
        st = torch.load(str(a.resume_dir / 'state' / 'optim.pt'), map_location=device)
        if int(st['step']) != start:
            raise SystemExit('train state is step %s, asked to resume at %d' % (st['step'], start))
        optimizer.load_state_dict(st['optimizer'])
        scheduler.load_state_dict(st['scheduler'])
        rng = a.resume_dir / 'state' / ('rng-rank%d.pt' % rank)
        if rng.is_file():
            restore_rng(torch.load(str(rng), map_location='cpu'), a.cpu)
        if rank == 0:
            print('CVLA_RESUMED from %s at step %d (lr %g)' % (a.resume_dir, start, scheduler.get_last_lr()[0]), flush=True)
    else:
        if int(rec.get('warmup_steps', 0)):
            raise SystemExit('warm-up is not part of the OFT LIBERO recipe used here')

    # ---- data
    data = {k: sub(v) for k, v in oft['data'].items()}
    run_res = dict(run, oft=dict(oft, data=data))
    blind = bool(run.get('blind'))
    if blind and getattr(cd, 'BLIND', None) is None:
        raise SystemExit('run.json blind is set but code/cvla_oft_data.py is not the +blind data module (%s)'
                         % getattr(cd, 'VERSION', '?'))
    blank = cd.blank_pixel_values(improc.apply_transform, om.NUM_IMAGES[env]) if blind else None
    blind_rec = {'blind': blind, 'data_version': cd.VERSION, 'images': getattr(cd, 'BLIND', None) if blind else None,
                 'blank_pixel_values_sha256': _tensor_sha(blank) if blind else None,
                 'blank_pixel_values_shape': list(blank.shape) if blind else None}
    builder = cd.OftSampleBuilder(env, stats, tok, improc.apply_transform,
                                  _Oft(U, om, action_tokenizer), augment=bool(rec.get('image_aug', True)), seed=seed,
                                  max_prompt_tokens=int(oft['max_prompt_tokens']), blind=blind)
    collate = cd.Collator(tok.pad_token_id, tok.model_max_length, U.IGNORE_INDEX)
    workers = int(rec.get('num_workers', 6))
    loader_rng = torch.Generator().manual_seed(cd.stable_int('oft-loader', seed, rank, start) % (1 << 63))
    if env == 'robocasa':
        source = cd.make_source(env, run_res, a.local_root, sample_count=1 << 40)
        iterable = cd.OftRobocasaWindows(source, builder, collate, micro, rank, world, start,
                                         anchors=int(rec.get('window_anchors', 32)),
                                         buffer_windows=int(rec.get('window_buffer', 8)))
        loader = torch.utils.data.DataLoader(iterable, batch_size=None, num_workers=workers, pin_memory=not a.cpu,
                                             persistent_workers=workers > 0, prefetch_factor=4 if workers else None,
                                             generator=loader_rng)
        sampling = 'robocasa windows (task-balanced, %d anchors per GOP window, buffer %d windows)' % (
            iterable.anchors, iterable.buffer_windows)
    else:
        source = cd.make_source(env, run_res, a.local_root, sample_count=(total + 1) * B)
        dataset = cd.StreamDataset(source, builder)
        sampler = hyd.StreamBatchSampler(start, total, B, world, rank, micro)
        loader = torch.utils.data.DataLoader(dataset, batch_sampler=sampler, num_workers=workers, collate_fn=collate,
                                             pin_memory=not a.cpu, persistent_workers=workers > 0,
                                             prefetch_factor=4 if workers else None, generator=loader_rng)
        sampling = "pi0.5 stream (%s), step s = samples [s*%d, (s+1)*%d)" % (
            'LadderDataset' if env == 'libero' else 'W1Dataset', B, B)
    batches = iter(loader)

    metrics_path = os.environ.get('CVLA_METRICS_JSONL')
    attempt = os.environ.get('CVLA_ATTEMPT')
    exit_after = int(os.environ.get('CVLA_TEST_EXIT_AFTER_STEP', '0') or 0)
    # LoRA B starts at zero, so lora_A receives no gradient before the first update: check at the second step
    grad_check_step = int(os.environ.get('CVLA_GRAD_CHECK_STEP', str(start + 2)) or 0)
    log_every = int(rec.get('log_every', 50))
    out = a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    vla.train()
    head.train()
    acc = {'loss': [], 'curr_action_l1': [], 'next_actions_l1': []}
    data_s, step_t, launched = 0.0, time.time(), False
    blind_checked = 0
    sidecar_base = {'run': run, 'trainable': report, 'stats_sha': stats_sha}
    for step in range(start, total):
        lr = scheduler.get_last_lr()[0]
        for k in range(accum):
            t = time.time()
            batch = next(batches)
            data_s += time.time() - t
            if blind:  # +blind: every sample's model input is the blank tensor, bit for bit
                pv = batch['pixel_values']
                if tuple(pv.shape[1:]) != tuple(blank.shape) or not torch.equal(pv, blank.expand_as(pv)):
                    raise SystemExit('+blind: step %d micro-batch %d has pixel_values other than the blank input '
                                     '(sha256 %s)' % (step + 1, k, _tensor_sha(pv[0])))
                blind_checked += 1
            if not launched:
                launched = True
                if rank == 0:
                    launch_record(out, run, batch, U, om, tok, report, loaded, build_s, stats_sha, sampling, a, lr, start,
                                  n_patches, world, micro, accum, vla, device, blind_rec=blind_rec, blank=blank)
            sync = contextlib.nullcontext() if (k == accum - 1 or world == 1) else _no_sync(vla, head)
            with sync:
                loss, m, _ = om.l1_forward(U, vla, head, batch, device, n_patches)
                (loss / accum).backward()
            for key in acc:
                acc[key].append(m[key])
        done = step + 1
        if done == grad_check_step and rank == 0:
            g = om.grad_report(getattr(vla, 'module', vla), getattr(head, 'module', head))
            (out / ('grad-report-step%d.json' % done)).write_text(json.dumps(g, indent=1) + '\n')
            print('CVLA_GRADS ' + json.dumps({k: [v['with_grad'], v['tensors'], v['params_with_grad']] for k, v in g.items()}),
                  flush=True)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        if done == grad_check_step and world > 1:  # every rank holds the same LoRA and head after the update
            sums = torch.tensor([sum(float(p.detach().double().sum()) for p in getattr(m, 'module', m).parameters()
                                     if p.requires_grad) for m in (vla, head)], dtype=torch.float64, device=device)
            gathered = [torch.zeros_like(sums) for _ in range(world)]
            dist.all_gather(gathered, sums)
            same = all(torch.equal(x, gathered[0]) for x in gathered)
            if rank == 0:
                print('CVLA_RANK_SYNC ' + json.dumps({'step': done, 'identical_across_ranks': same,
                                                      'lora_head_sums': [x.tolist() for x in gathered[:2]]}), flush=True)
                (out / ('rank-sync-step%d.json' % done)).write_text(json.dumps({'identical': same, 'sums': [
                    x.tolist() for x in gathered]}) + '\n')
            if not same:
                raise SystemExit('trainable parameters differ across ranks after step %d' % done)
        if done % log_every == 0 or done == total or done == start + 1:
            vals = torch.tensor([float(np.mean(acc[k])) for k in acc], device=device)
            if world > 1:
                dist.all_reduce(vals)
                vals /= world
            now = time.time()
            n = max(1, len(acc['loss']) // accum)
            if rank == 0:
                line = {'step': done, 'at_unix': now, 'attempt': attempt, 'loss': float(vals[0]),
                        'curr_action_l1': float(vals[1]), 'next_actions_l1': float(vals[2]), 'lr': lr,
                        'step_s': (now - step_t) / n, 'data_s': data_s / n}
                if blind:
                    line['blind_batches_checked'] = blind_checked  # rank 0's micro-batches since this attempt began
                if not a.cpu:
                    line['gpu_max_alloc_gb'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
                    line['gpu_max_reserved_gb'] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)
                print('CVLA_STEP ' + json.dumps(line), flush=True)
                if metrics_path:
                    with open(metrics_path, 'a') as f:
                        f.write(json.dumps(line) + '\n')
            acc = {k: [] for k in acc}
            data_s, step_t = 0.0, time.time()
        if done in eval_steps or done in state_steps:
            save(out, done, done in state_steps, vla, head, optimizer, scheduler, run, U, om, stats, stats_sha, rank, world,
                 dist, a.cpu, report)
        if exit_after and done == exit_after:
            if world > 1:
                dist.barrier()
            print('CVLA_TEST_EXIT_AFTER_STEP %d: simulated crash after the checkpoint save' % done, flush=True)
            sys.stderr.flush()
            os._exit(17)
    if world > 1:
        dist.barrier()
    if rank == 0:
        print('CVLA_TRAIN_DONE %d' % total, flush=True)
    # no interpreter teardown: the persistent DataLoader workers can deadlock a graceful shutdown (Hy CPU loop test)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


class _Oft:
    def __init__(self, U, om, action_tokenizer):
        self.U, self.om, self.action_tokenizer = U, om, action_tokenizer


def _tensor_sha(t):
    """sha256 of a CPU float tensor's raw bytes (+blind records)."""
    return hashlib.sha256(t.detach().to('cpu').contiguous().numpy().tobytes()).hexdigest()


def blind_sidecar(run):
    """The checkpoint's +blind record (cvla_oft.json "blind"; the eval server compares it with run.json "blind")."""
    import cvla_oft_data as cd
    blind = bool(run.get('blind'))
    return {'blind': blind, 'images': getattr(cd, 'BLIND', None) if blind else None, 'data_version': cd.VERSION}


@contextlib.contextmanager
def _no_sync(*modules):
    with contextlib.ExitStack() as stack:
        for m in modules:
            if hasattr(m, 'no_sync'):
                stack.enter_context(m.no_sync())
        yield


def rng_state(cpu):
    import numpy as np
    import torch
    rec = {'torch': torch.get_rng_state(), 'numpy': np.random.get_state(), 'random': random.getstate()}
    if not cpu:
        rec['cuda'] = torch.cuda.get_rng_state()
    return rec


def restore_rng(rec, cpu):
    import numpy as np
    import torch
    torch.set_rng_state(rec['torch'])
    np.random.set_state(rec['numpy'])
    random.setstate(rec['random'])
    if not cpu and 'cuda' in rec:
        torch.cuda.set_rng_state(rec['cuda'])


def save(out, step, state, vla, head, optimizer, scheduler, run, U, om, stats, stats_sha, rank, world, dist, cpu, report):
    import torch
    ck = out / ('checkpoint-%d' % step)
    if world > 1:
        dist.barrier()
    t = time.time()
    if state:
        (ck / 'state').mkdir(parents=True, exist_ok=True)
        torch.save(rng_state(cpu), str(ck / 'state' / ('rng-rank%d.pt' % rank)))
    if rank == 0:
        bs = blind_sidecar(run)
        side = om.sidecar_record(run, run['env'], U, stats_sha, step,
                                 extra={'recipe': run['recipe'], 'train_state_saved': bool(state), 'trainable': report,
                                        'tiny': run['oft'].get('tiny'), 'blind': bs['blind'], 'blind_record': bs})
        om.save_eval_checkpoint(ck / 'model', getattr(vla, 'module', vla), getattr(head, 'module', head), side, stats)
        if state:
            torch.save({'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'step': step},
                       str(ck / 'state' / 'optim.pt'))
    if world > 1:
        dist.barrier()
    if rank == 0:
        (ck / 'cvla-save-complete.json').write_text(json.dumps({'step': step, 'state': bool(state),
                                                                 'seconds': round(time.time() - t, 1),
                                                                 'at_unix': time.time()}) + '\n')
        print('CVLA_SAVED ' + json.dumps({'step': step, 'state': bool(state), 'seconds': round(time.time() - t, 1)}),
              flush=True)


def launch_record(out, run, batch, U, om, tok, report, loaded, build_s, stats_sha, sampling, a, lr, start, n_patches,
                  world, micro, accum, vla, device, blind_rec=None, blank=None):
    """First batch: the text reaching the model is the release prompt verbatim inside the upstream template, the label
    layout is H*D action tokens + stop, the action-token positions match OFT's masks; written to
    context_vla_launch.json (training stops on any problem). +blind: every sample's pixel_values = the blank input."""
    import numpy as np
    import torch
    import transformers
    problems, samples = [], []
    labels = batch['labels']
    for i in range(min(6, len(batch['cvla_text']))):
        text = batch['cvla_text'][i]
        ids = batch['input_ids'][i][batch['attention_mask'][i]].tolist()
        lab = labels[i][batch['attention_mask'][i]].tolist()
        n_act = sum(1 for x in lab if x != U.IGNORE_INDEX) - 1
        prompt = ids[:len(ids) - n_act - 1]
        decoded = tok.decode(prompt[1:-1])
        want = om.prompt_string(U, text).rstrip(' ')
        ok = decoded == want and prompt[0] == tok.bos_token_id and prompt[-1] == om.EMPTY_TOKEN
        if not ok:
            problems.append('sample %d prompt not verbatim: %r' % (i, decoded[-100:]))
        if n_act != U.H * U.D or lab[-1] != U.STOP_INDEX or not all(x > U.ACTION_TOKEN_BEGIN_IDX for x in lab[-1 - n_act:-1]):
            problems.append('sample %d label layout: %d action labels (want %d)' % (i, n_act, U.H * U.D))
        samples.append({'index': batch['cvla_index'][i], 'row': batch['cvla_row'][i], 'text': text,
                        'model_text': decoded, 'prompt_tokens': len(prompt), 'verbatim': ok})
    lab = labels[:, 1:]
    m = U.train_utils.get_current_action_mask(lab) | U.train_utils.get_next_actions_mask(lab)
    if not bool((m.sum(1) == U.H * U.D).all()):
        problems.append('OFT action masks count %s per sample, want %d' % (m.sum(1).tolist(), U.H * U.D))
    shapes = {k: list(v.shape) for k, v in batch.items() if isinstance(v, torch.Tensor)}
    if shapes['pixel_values'][1] != 6 * om.NUM_IMAGES[run['env']]:
        problems.append('pixel_values channels %s' % shapes['pixel_values'])
    blind_rec = dict(blind_rec or {'blind': False})
    if blind_rec.get('blind'):
        pv = batch['pixel_values']
        shas = sorted({_tensor_sha(pv[i]) for i in range(pv.shape[0])})
        blind_rec.update(first_batch_sample_sha256=shas, first_batch_samples=int(pv.shape[0]),
                         first_batch_equals_blank=bool(torch.equal(pv, blank.expand_as(pv))))
        if shas != [blind_rec['blank_pixel_values_sha256']] or not blind_rec['first_batch_equals_blank']:
            problems.append('+blind: first-batch pixel_values are not all the blank input (%s)' % shas[:3])
    model = getattr(vla, 'module', vla)
    rec = {'at_unix': time.time(), 'run_id': run['run_id'], 'env': run['env'], 'condition': run['condition'],
           'seed': run['seed'], 'resume_step': start, 'first_lr': lr, 'sampling': sampling, 'world': world,
           'micro': micro, 'accumulation': accum, 'num_patches': n_patches, 'trainable': report, 'resume_loaded': loaded,
           'attention': om.attention_classes(model), 'constants': {'H': U.H, 'D': U.D, 'norm': U.norm,
                                                                  'platform': U.constants.ROBOT_PLATFORM},
           'upstream_files_sha256': U.files_sha256, 'build_s': round(build_s, 1), 'batch_shapes': shapes,
           'samples': samples, 'problems': problems, 'action_stats_sha256': stats_sha, 'blind': blind_rec,
           'data_version': blind_rec.get('data_version') or 'oft-data-v1',
           'model_version': om.VERSION, 'torch': torch.__version__, 'transformers': transformers.__version__,
           'recipe': run['recipe'], 'tensorflow_imported': 'tensorflow' in sys.modules,
           'actions_range': [float(batch['actions'].min()), float(batch['actions'].max())]}
    (out / 'context_vla_launch.json').write_text(json.dumps(rec, indent=1, default=str) + '\n')
    print('CVLA_LAUNCH ' + json.dumps({k: rec[k] for k in ('trainable', 'problems', 'batch_shapes', 'sampling', 'attention',
                                                           'constants', 'blind')}, default=str), flush=True)
    if problems:
        raise SystemExit('launch checks failed: %s' % problems)


if __name__ == '__main__':
    main()
