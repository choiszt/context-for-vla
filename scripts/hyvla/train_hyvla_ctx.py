#!/usr/bin/env python3
"""Context-for-VLA training entry for Hy-Embodied-0.5-VLA (2026-10-04), launched by `accelerate launch` (one process per
GPU; DeepSpeed ZeRO-2, bf16). Follows upstream hy_vla/train.py (pinned af57e750): the model cast to bf16, every batch
tensor in bf16, AdamW over all trainable parameters, flow-matching loss, `accelerator.backward`. Changes, all recorded
in context_vla_launch.json:

  * data: cvla_hyvla_data (pi0.5's sample stream; RoboCasa window sampling), K-frame history, H-step chunk, no state;
    global step s = pi0.5's global batch s (StreamBatchSampler) for LIBERO/RoboMME;
  * model patches: hyvla_model (verbatim text, native action dim, video encoder on, expert lm_head dropped);
  * learning rate set explicitly every optimizer step from the documented upstream SFT schedule (linear warmup to
    5e-5 over 1k optimizer steps, cosine to 5e-6 over 150k, then flat): upstream instead multiplies the scheduler
    steps by the process count and hands the scheduler to accelerate/DeepSpeed, whose stepping differs by backend;
  * gradient clipping 1.0 inside DeepSpeed (upstream's accelerator.clip_grad_norm_ is a no-op under DeepSpeed and its
    zero2.json sets no clipping; the yaml asks for max_grad_norm 1.0);
  * flow-matching noise/time RNG seeded per rank (seed, rank); upstream seeds every rank identically;
  * checkpoints: <output>/checkpoint-<N>/model (slim eval checkpoint, hyvla_model.save_checkpoint) at run.json
    eval_checkpoints, plus <output>/checkpoint-<N>/state (accelerator.save_state: DeepSpeed shards, RNG) at
    publish_state_steps; checkpoint-<N>/cvla-save-complete.json is written last (the publisher waits for it);
  * resume (--resume-dir): weights from <dir>/model, then accelerator.load_state(<dir>/state); the stream continues at
    sample (step x global batch) (RoboCasa: windows reseeded with the resume step);
  * bookkeeping: $CVLA_METRICS_JSONL lines {step, at_unix, attempt, loss, lr, step_s, data_s, gpu_max_alloc_gb} every
    log_every steps (rank 0); context_vla_launch.json after the first batch (verbatim-text check on it).
CPU tests: --no-deepspeed --cpu (plain accelerate, float RNG, tiny model via run.json hyvla.tiny).
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def lr_at(step, peak, warmup, decay, floor):
    """Upstream LambdaLR shape in optimizer steps: linear warmup, cosine decay to `floor`, then flat."""
    if step < warmup:
        return peak * step / max(1, warmup)
    if step < warmup + decay:
        progress = (step - warmup) / float(max(1, decay))
        return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return floor


def sha_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-json', type=Path, required=True)
    ap.add_argument('--local-root', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--ds-config', type=Path)
    ap.add_argument('--resume-dir', type=Path)
    ap.add_argument('--resume-step', type=int, default=0)
    ap.add_argument('--no-deepspeed', action='store_true')
    ap.add_argument('--cpu', action='store_true')
    a = ap.parse_args()

    run = json.loads(a.run_json.read_text())
    hy, rec = run['hyvla'], run['recipe']

    def sub(x):
        return str(x).replace('{LOCAL_ROOT}', str(a.local_root)).replace('{RUN_ID}', run['run_id'])

    os.environ.setdefault('HYVLA_REPO', sub(hy['repo']))
    import numpy as np
    import torch
    from accelerate import Accelerator
    from accelerate.utils import DeepSpeedPlugin, set_seed
    import cvla_hyvla_data as cd
    import hyvla_model as hm
    hm.ensure_hy_importable(sub(hy['repo']))
    if a.cpu:
        hm.install_cpu_flash_shim()

    env, seed = run['env'], int(run['seed'])
    H, K, S = int(rec['horizon']), int(rec['history']), int(rec['spacing'])
    micro, accum, global_batch = int(rec['per_device_batch_size']), int(rec['gradient_accumulation_steps']), \
        int(rec['global_batch_size'])
    total, start = int(rec['steps']), int(a.resume_step)
    eval_steps = sorted(int(s) for s in run['eval_checkpoints'])
    state_steps = sorted(int(s) for s in run.get('publish_state_steps', []))

    kwargs = dict(gradient_accumulation_steps=accum, mixed_precision='no' if a.cpu else 'bf16')
    if not a.no_deepspeed:
        kwargs['deepspeed_plugin'] = DeepSpeedPlugin(hf_ds_config=str(a.ds_config))
    if a.cpu:
        kwargs['cpu'] = True
    accelerator = Accelerator(**kwargs)
    world, rank = accelerator.num_processes, accelerator.process_index
    if micro * accum * world != global_batch:
        raise SystemExit('per-device %d x accumulation %d x world %d != global batch %d' % (micro, accum, world, global_batch))
    set_seed(seed)  # model construction identical on every rank (upstream)

    stats = json.loads(Path(sub(hy['action_stats'])).read_text())
    stats_sha = hashlib.sha256(Path(sub(hy['action_stats'])).read_bytes()).hexdigest()
    base_dir = Path(sub(hy['weights']))
    resume_weights = (a.resume_dir / 'model' / hm.WEIGHTS_FILE) if a.resume_dir else None
    t0 = time.time()
    policy, load_report = hm.build_policy(base_dir, env, H, K, int(hy['max_text_tokens']), cd.ENV_SPEC[env]['action_dim'],
                                          recipe=rec, tiny=bool(hy.get('tiny')), weights=resume_weights)
    policy = policy.to(torch.bfloat16)
    speed = hm.apply_speed_options(policy, rec)  # recipe vit_checkpointing / sync_free_routing (numerics unchanged)
    if rank == 0 and speed:
        print('CVLA_SPEED_OPTIONS ' + json.dumps(speed), flush=True)
    n_total = sum(p.numel() for p in policy.parameters())
    n_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    frozen = [n for n, p in policy.named_parameters() if not p.requires_grad]
    build_s = time.time() - t0
    optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=float(rec['learning_rate']),
                                  betas=tuple(rec['betas']), eps=float(rec['eps']), weight_decay=float(rec['weight_decay']))
    engine, optimizer = accelerator.prepare(policy, optimizer)
    acc_info = {'accelerator': int(accelerator.gradient_accumulation_steps), 'world': world, 'micro': micro,
                'global_batch': global_batch}
    if hasattr(engine, 'gradient_accumulation_steps') and callable(engine.gradient_accumulation_steps):
        acc_info.update(deepspeed=int(engine.gradient_accumulation_steps()), ds_train_batch=int(engine.train_batch_size()),
                        ds_micro=int(engine.train_micro_batch_size_per_gpu()),
                        ds_clip=float(engine.gradient_clipping() or 0.0))
        if (acc_info['deepspeed'], acc_info['ds_train_batch'], acc_info['ds_micro']) != (accum, global_batch, micro):
            raise SystemExit('DeepSpeed batch geometry mismatch: %s' % acc_info)
    if acc_info['accelerator'] != accum:
        raise SystemExit('accumulation mismatch: %s' % acc_info)
    if a.resume_dir:
        # restores the DeepSpeed optimizer/model states and each rank's torch/CUDA/numpy/random RNG as saved after the
        # step: the flow-matching noise/time stream continues exactly as in an uninterrupted run (the RoboMME/LIBERO
        # sample stream is step-indexed too; RoboCasa windows are reseeded with the resume step)
        accelerator.load_state(str(a.resume_dir / 'state'))
        accelerator.print('CVLA_RESUMED from %s at step %d' % (a.resume_dir, start))
    else:
        # per-rank RNG for the flow-matching noise/time
        torch.manual_seed(cd.stable_int('hyvla-train-rng', seed, rank, start) % (1 << 63))

    # ---- data
    data = hy['data']
    data_resolved = {k: sub(v) for k, v in data.items()}
    builder = cd.SampleBuilder(env, stats, H, K, S, augment=bool(rec.get('augment', True)), seed=seed)
    workers = int(rec.get('num_workers', 6))
    run_res = dict(run, hyvla=dict(hy, data=data_resolved))
    # the loader's worker base seed comes from its own generator, not the global torch RNG, so creating the iterator
    # does not shift the restored RNG stream of a resumed attempt (samples/augmentation are seeded explicitly anyway)
    loader_rng = torch.Generator().manual_seed(cd.stable_int('hyvla-loader', seed, rank, start) % (1 << 63))
    if env == 'robocasa':
        source = cd.make_source(env, run_res, a.local_root, sample_count=1 << 40)
        iterable = cd.RobocasaWindows(source, builder, micro, rank, world, start,
                                      anchors=int(rec.get('window_anchors', 32)),
                                      buffer_windows=int(rec.get('window_buffer', 8)))
        loader = torch.utils.data.DataLoader(iterable, batch_size=None, num_workers=workers, pin_memory=not a.cpu,
                                             persistent_workers=workers > 0, prefetch_factor=4 if workers else None,
                                             generator=loader_rng)
        sampling = 'robocasa windows (task-balanced, %d anchors per GOP window, buffer %d windows)' % (
            iterable.anchors, iterable.buffer_windows)
    else:
        source = cd.make_source(env, run_res, a.local_root, sample_count=(total + 1) * global_batch)
        dataset = cd.StreamDataset(source, builder)
        sampler = cd.StreamBatchSampler(start, total, global_batch, world, rank, micro)
        loader = torch.utils.data.DataLoader(dataset, batch_sampler=sampler, num_workers=workers, collate_fn=cd.collate,
                                             pin_memory=not a.cpu, persistent_workers=workers > 0,
                                             prefetch_factor=4 if workers else None, generator=loader_rng)
        sampling = "pi0.5 stream (%s), step s = samples [s*%d, (s+1)*%d)" % (
            'LadderDataset' if env == 'libero' else 'W1Dataset', global_batch, global_batch)
    batches = iter(loader)
    device = accelerator.device
    dtype = torch.float32 if a.cpu else torch.bfloat16
    if a.cpu:
        engine = engine.to(torch.bfloat16)

    metrics_path = os.environ.get('CVLA_METRICS_JSONL')
    attempt = os.environ.get('CVLA_ATTEMPT')
    exit_after = int(os.environ.get('CVLA_TEST_EXIT_AFTER_STEP', '0') or 0)
    log_every = int(rec.get('log_every', 50))
    out = a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    peak, warm, decay, floor = (float(rec['learning_rate']), int(rec['warmup_steps']), int(rec['decay_steps']),
                                float(rec['decay_lr']))
    losses, data_s, step_t = [], 0.0, time.time()
    launched = False
    for step in range(start, total):
        lr = lr_at(step, peak, warm, decay, floor)
        for group in optimizer.param_groups:
            group['lr'] = lr
        for _ in range(accum):
            t = time.time()
            batch = next(batches)
            data_s += time.time() - t
            if not launched:
                launched = True
                if rank == 0:
                    launch_record(out, run, batch, engine, accelerator, hm, cd, acc_info, sampling, n_total, n_train,
                                  frozen, load_report, build_s, stats_sha, a, lr, start)
            batch.pop('cvla_index', None), batch.pop('cvla_row', None), batch.pop('cvla_valid', None)
            batch = hm.batch_to(batch, device, torch.bfloat16)
            with accelerator.accumulate(engine):
                loss = engine(batch)['loss']
                accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad()
            losses.append(float(loss.detach().float()))
        done = step + 1
        if done % log_every == 0 or done == total or done == start + 1:
            mean = torch.tensor([float(np.mean(losses))], device=device)
            mean = float(accelerator.reduce(mean, reduction='mean').item()) if world > 1 else float(mean.item())
            now = time.time()
            if rank == 0:
                line = {'step': done, 'at_unix': now, 'attempt': attempt, 'loss': mean, 'lr': lr,
                        'step_s': (now - step_t) / max(1, len(losses) // accum), 'data_s': data_s / max(1, len(losses) // accum)}
                if torch.cuda.is_available():
                    line['gpu_max_alloc_gb'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
                print('CVLA_STEP ' + json.dumps(line), flush=True)
                if metrics_path:
                    with open(metrics_path, 'a') as f:
                        f.write(json.dumps(line) + '\n')
            losses, data_s, step_t = [], 0.0, time.time()
        if done in eval_steps or done in state_steps:
            save(out, done, done in eval_steps or done in state_steps, done in state_steps, engine, accelerator, hm, run,
                 base_dir, stats, stats_sha, env, H, K, S, hy, cd, rec)
        if exit_after and done == exit_after:
            accelerator.wait_for_everyone()
            print('CVLA_TEST_EXIT_AFTER_STEP %d: simulated crash after the checkpoint save' % done, flush=True)
            sys.stderr.flush()
            os._exit(17)
    accelerator.wait_for_everyone()
    accelerator.end_training()
    if rank == 0:
        print('CVLA_TRAIN_DONE %d' % total, flush=True)
    # Exit without interpreter teardown: the infinite DataLoader iterator's worker processes (persistent, blocked on a
    # full prefetch queue) can deadlock a graceful shutdown (seen in the CPU loop test). Everything is saved by now.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def save(out, step, model_ckpt, state, engine, accelerator, hm, run, base_dir, stats, stats_sha, env, H, K, S, hy, cd, rec):
    ck = out / ('checkpoint-%d' % step)
    accelerator.wait_for_everyone()
    t = time.time()
    if state:
        accelerator.save_state(str(ck / 'state'))
    if accelerator.is_main_process:
        model = accelerator.unwrap_model(engine)
        side = hm.sidecar_record(run, env, H, K, S, int(hy['max_text_tokens']), cd.ENV_SPEC[env]['action_dim'], stats_sha,
                                 step=step, extra={'recipe': rec, 'train_state_saved': bool(state),
                                                   'tiny_vit': bool(hy.get('tiny'))})
        hm.save_checkpoint(model, ck / 'model', base_dir, side, stats)
        (ck / 'cvla-save-complete.json').write_text(json.dumps({'step': step, 'state': bool(state),
                                                                  'seconds': round(time.time() - t, 1),
                                                                  'at_unix': time.time()}) + '\n')
        print('CVLA_SAVED ' + json.dumps({'step': step, 'state': bool(state), 'seconds': round(time.time() - t, 1)}),
              flush=True)
    accelerator.wait_for_everyone()


def launch_record(out, run, batch, engine, accelerator, hm, cd, acc_info, sampling, n_total, n_train, frozen,
                  load_report, build_s, stats_sha, a, lr, start):
    import torch
    import transformers
    model = accelerator.unwrap_model(engine)
    tok = model.language_tokenizer
    samples, problems = [], []
    max_tokens = model.cvla_max_text_tokens
    for i, text in enumerate(batch['task'][:6]):
        ids, masks, _ = hm.tokenize(tok, [text], max_tokens)
        used = [t for t, m in zip(ids[0], masks[0]) if m]
        decoded = tok.decode(used)
        ok = decoded == text + hm.TAG
        if not ok:
            problems.append('sample %d text not verbatim: %r' % (i, decoded[-80:]))
        samples.append({'index': batch['cvla_index'][i], 'row': batch['cvla_row'][i], 'text': text,
                        'hy_tokens': len(used), 'verbatim': ok, 'valid_slots': batch['cvla_valid'][i].tolist()})
    shapes = {k: list(v.shape) for k, v in batch.items() if isinstance(v, torch.Tensor)}
    rec = {'at_unix': time.time(), 'run_id': run['run_id'], 'env': run['env'], 'condition': run['condition'],
           'seed': run['seed'], 'resume_step': start, 'first_lr': lr, 'sampling': sampling,
           'accumulation': acc_info, 'parameters': {'total': n_total, 'trainable': n_train, 'frozen': frozen[:20],
                                                     'n_frozen': len(frozen)},
           'weights_load': load_report, 'build_s': round(build_s, 1), 'batch_shapes': shapes, 'samples': samples,
           'problems': problems, 'action_stats_sha256': stats_sha, 'data_version': cd.VERSION,
           'model_version': hm.VERSION, 'torch': torch.__version__, 'transformers': transformers.__version__,
           'hyvla_commit': os.environ.get('HYVLA_COMMIT'), 'recipe': run['recipe'],
           'deepspeed_config': json.loads(a.ds_config.read_text()) if a.ds_config else None}
    (out / 'context_vla_launch.json').write_text(json.dumps(rec, indent=1, default=str) + '\n')
    print('CVLA_LAUNCH ' + json.dumps({k: rec[k] for k in ('accumulation', 'parameters', 'problems', 'batch_shapes',
                                                           'sampling')}, default=str), flush=True)
    if problems:
        raise SystemExit('launch checks failed: %s' % problems)


if __name__ == '__main__':
    main()
