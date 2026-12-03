#!/usr/bin/env python3
"""Context-for-VLA training entry for X-VLA (2026-10-06), launched by `accelerate launch --mixed_precision bf16` (one
process per GPU, DDP), as upstream train.py (2toINF/X-VLA 6bc2513f): fp32 weights under bf16 autocast, AdamW over the
upstream parameter groups (vlm / transformer_core / soft_prompts / action_heads) with the upstream per-group learning
rates (VLM and soft prompts x learning_coef), the two-step adaptation (first freeze_steps: only the new domain's soft
prompts and action heads move), gradient clipping 1.0, flow-matching loss. Changes, all recorded in
context_vla_launch.json and the run.json recipe:

  * data: cvla_xvla_data (pi0.5's sample stream through Hy's loaders; RoboCasa window sampling), one frame per camera,
    H=30 chunk, no state; global step s = pi0.5's global batch s (StreamBatchSampler) for LIBERO/RoboMME;
  * model: xvla_model.CvlaXVLA (verbatim uncapped text with the pretrained token positions, fresh domain id, native
    action space zero-padded to 20 channels, zero proprio);
  * schedule: after the freeze phase a linear warmup of every group over warmup_steps, then constant (paper App. H;
    upstream's script only warms up together with its optional cosine decay); weight decay 0.01 (paper; script default 0);
  * flow-matching noise/time and dropout RNG seeded per rank (seed, rank);
  * checkpoints: <output>/checkpoint-<N>/model (eval checkpoint, xvla_model.save_checkpoint) at run.json
    eval_checkpoints, plus <output>/checkpoint-<N>/state (accelerator.save_state: weights, AdamW, every rank's RNG) at
    publish_state_steps; checkpoint-<N>/cvla-save-complete.json is written last (the publisher waits for it);
  * resume (--resume-dir): accelerator.load_state(<dir>/state); the stream continues at sample (step x global batch)
    (RoboCasa: windows reseeded with the resume step);
  * bookkeeping: $CVLA_METRICS_JSONL lines {step, at_unix, attempt, loss, lr, grad_norm, step_s, data_s,
    gpu_max_alloc_gb} every log_every steps (rank 0); context_vla_launch.json after the first batch (verbatim-text check).
Additions 2026-10-11 (all off unless the run.json sets them):
  * recipe image_aug: cvla_xvla_data pixel augmentation (SampleBuilder image_aug);
  * run.json xvla.init {weights, sidecar, step} + recipe init_from {run_id, step, rewarmup_steps}: a fresh attempt starts
    from a published eval checkpoint of another run (same env, domain id, text cap and action statistics, checked) at
    step init_from.step with a new AdamW, every group's lr scaled by min(1, (step - init + 1) / rewarmup_steps); a
    resume (--resume-dir) restores its own train state as before and ignores init;
  * run.json probe_checkpoints: extra model-only checkpoints (published to <run>/probe-checkpoints/<N>/)
    for the render-gap check.
CPU tests: --cpu (no autocast, tiny model via run.json xvla.tiny).
"""
import argparse
import hashlib
import json
import os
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
    xv, rec = run['xvla'], run['recipe']

    def sub(x):
        return str(x).replace('{LOCAL_ROOT}', str(a.local_root)).replace('{RUN_ID}', run['run_id'])

    os.environ.setdefault('XVLA_REPO', sub(xv['repo']))
    import numpy as np
    import torch
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    import cvla_xvla_data as cd
    import xvla_model as xm
    xm.ensure_xvla_importable(sub(xv['repo']))

    env, seed = run['env'], int(run['seed'])
    H = int(rec['horizon'])
    micro, accum, global_batch = int(rec['per_device_batch_size']), int(rec['gradient_accumulation_steps']), \
        int(rec['global_batch_size'])
    total, start = int(rec['steps']), int(a.resume_step)
    eval_steps = sorted(int(s) for s in run['eval_checkpoints'])
    state_steps = sorted(int(s) for s in run.get('publish_state_steps', []))
    probe_steps = sorted(int(s) for s in run.get('probe_checkpoints', []))
    init_from = rec.get('init_from') or None
    init = xv.get('init') if (init_from and not a.resume_dir) else None
    if init_from and not xv.get('init'):
        raise SystemExit('recipe init_from without run.json xvla.init')
    if init:
        if start:
            raise SystemExit('init_from with --resume-step %d but no --resume-dir' % start)
        start = int(init_from['step'])
        if int(init['step']) != start:
            raise SystemExit('xvla.init step %s != recipe init_from step %s' % (init['step'], start))
    init_step = int(init_from['step']) if init_from else 0
    rewarm = int(init_from.get('rewarmup_steps', 0)) if init_from else 0

    def lrs_at(step):
        lrs = xm.group_lrs(step, rec)
        if rewarm and step >= init_step:
            scale = min(1.0, (step - init_step + 1) / rewarm)
            lrs = {k: v * scale for k, v in lrs.items()}
        return lrs
    accelerator = Accelerator(gradient_accumulation_steps=accum, mixed_precision='no' if a.cpu else 'bf16', cpu=a.cpu)
    world, rank = accelerator.num_processes, accelerator.process_index
    if micro * accum * world != global_batch:
        raise SystemExit('per-device %d x accumulation %d x world %d != global batch %d' % (micro, accum, world, global_batch))
    if H != xm.NUM_ACTIONS:
        raise SystemExit('recipe horizon %d != X-VLA num_actions %d' % (H, xm.NUM_ACTIONS))
    set_seed(seed)  # model construction identical on every rank

    stats = json.loads(Path(sub(xv['action_stats'])).read_text())
    stats_sha = hashlib.sha256(Path(sub(xv['action_stats'])).read_bytes()).hexdigest()
    base_dir = Path(sub(xv['weights']))
    action_dim = cd.ENV_SPEC[env]['action_dim']
    t0 = time.time()
    if init:
        # same env / action layout / domain row / text cap / statistics as this run: only the weights are taken over
        side = json.loads(Path(sub(init['sidecar'])).read_text())
        want = {'env': env, 'action_dim': action_dim, 'domain_id': int(xv['domain_id']),
                'max_text_tokens': int(xv['max_text_tokens']), 'action_stats_sha256': stats_sha, 'step': start}
        got = {k: side.get(k) for k in want}
        if got != want:
            raise SystemExit('init checkpoint does not fit this run: %s != %s' % (got, want))
        policy, load_report = xm.build_policy(base_dir, env, action_dim, int(xv['max_text_tokens']),
                                              tiny=bool(xv.get('tiny')), weights=Path(sub(init['weights'])),
                                              domain_id=int(xv['domain_id']))
        load_report['init_from'] = {'run_id': side.get('run_id'), 'step': side.get('step'), 'weights': sub(init['weights']),
                                    'rewarmup_steps': rewarm}
        if rank == 0:
            print('CVLA_INIT_FROM ' + json.dumps(load_report['init_from']), flush=True)
    else:
        policy, load_report = xm.build_policy(base_dir, env, action_dim, int(xv['max_text_tokens']),
                                              tiny=bool(xv.get('tiny')))
    speed = xm.apply_speed_options(policy, rec)  # recipe activation_checkpointing (numerics unchanged)
    if rank == 0 and speed:
        print('CVLA_SPEED_OPTIONS ' + json.dumps(speed), flush=True)
    load_report['speed_options'] = speed
    n_total = sum(p.numel() for p in policy.parameters())
    groups = xm.lr_groups(policy)
    build_s = time.time() - t0
    lrs0 = lrs_at(start)
    optimizer = torch.optim.AdamW([{'name': k, 'params': v, 'lr': lrs0[k]} for k, v in groups.items()],
                                  betas=tuple(rec['betas']), eps=float(rec['eps']), weight_decay=float(rec['weight_decay']))
    engine, optimizer = accelerator.prepare(policy, optimizer)
    if a.resume_dir:
        # restores the weights, AdamW moments and each rank's torch/CUDA/numpy/random RNG as saved after the step: the
        # flow-matching noise/time and dropout streams continue exactly as in an uninterrupted run (the RoboMME/LIBERO
        # sample stream is step-indexed too; RoboCasa windows are reseeded with the resume step)
        accelerator.load_state(str(a.resume_dir / 'state'))
        accelerator.print('CVLA_RESUMED from %s at step %d' % (a.resume_dir, start))
    else:
        torch.manual_seed(cd.stable_int('xvla-train-rng', seed, rank, start) % (1 << 63))

    # ---- data
    data_resolved = {k: sub(v) for k, v in xv['data'].items()}
    run_res = dict(run, xvla=dict(xv, data=data_resolved))
    builder = cd.SampleBuilder(env, stats, H, augment=bool(rec.get('augment', True)), seed=seed,
                               tokenizer=policy.tokenizer, max_tokens=int(xv['max_text_tokens']),
                               image_aug=rec.get('image_aug') or None)
    workers = int(rec.get('num_workers', 6))
    loader_rng = torch.Generator().manual_seed(cd.stable_int('xvla-loader', seed, rank, start) % (1 << 63))
    if env == 'robocasa':
        source = cd.make_source(env, run_res, a.local_root, sample_count=1 << 40)
        iterable = cd.RobocasaWindows(source, builder, micro, rank, world, start, anchors=int(rec.get('window_anchors', 32)),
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
    tokenizer = accelerator.unwrap_model(engine).tokenizer
    max_tokens = int(xv['max_text_tokens'])

    metrics_path = os.environ.get('CVLA_METRICS_JSONL')
    attempt = os.environ.get('CVLA_ATTEMPT')
    exit_after = int(os.environ.get('CVLA_TEST_EXIT_AFTER_STEP', '0') or 0)
    log_every = int(rec.get('log_every', 50))
    out = a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    losses, norms, data_s, step_t = [], [], 0.0, time.time()
    launched = False
    engine.train()
    for step in range(start, total):
        lrs = lrs_at(step)
        for group in optimizer.param_groups:
            group['lr'] = lrs[group['name']]
        for _ in range(accum):
            t = time.time()
            batch = next(batches)
            data_s += time.time() - t
            if not launched:
                launched = True
                if rank == 0:
                    launch_record(out, run, batch, accelerator, engine, tokenizer, max_tokens, sampling, n_total, groups,
                                  load_report, build_s, stats_sha, lrs, start, xm, cd)
            # tokenized verbatim in the loader workers; cut to the 50-slot window + the overflow some prompt uses
            ids, lengths = xm.batch_text(batch['input_ids'].to(device, non_blocking=True), batch['lengths'].to(device))
            image_input, image_mask = xm.normalize_images(batch['images'], batch['mask'], device)
            action = batch['action'].to(device, non_blocking=True)
            with accelerator.accumulate(engine):
                loss = engine(ids, lengths, image_input, image_mask, action)['loss']
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    norms.append(float(accelerator.clip_grad_norm_(engine.parameters(), float(rec['max_grad_norm']))))
                optimizer.step()
                optimizer.zero_grad()
            losses.append(float(loss.detach().float()))
        done = step + 1
        if done % log_every == 0 or done == total or done == start + 1:
            mean = torch.tensor([float(np.mean(losses))], device=device)
            mean = float(accelerator.reduce(mean, reduction='mean').item()) if world > 1 else float(mean.item())
            now = time.time()
            if rank == 0:
                n_steps = max(1, len(losses) // accum)
                line = {'step': done, 'at_unix': now, 'attempt': attempt, 'loss': mean, 'lr': lrs['transformer_core'],
                        'lr_vlm': lrs['vlm'], 'lr_soft': lrs['soft_prompts'], 'lr_heads': lrs['action_heads'],
                        'grad_norm': float(np.mean(norms)) if norms else None,
                        'step_s': (now - step_t) / n_steps, 'data_s': data_s / n_steps}
                if torch.cuda.is_available():
                    line['gpu_max_alloc_gb'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
                print('CVLA_STEP ' + json.dumps(line), flush=True)
                if metrics_path:
                    with open(metrics_path, 'a') as f:
                        f.write(json.dumps(line) + '\n')
            losses, norms, data_s, step_t = [], [], 0.0, time.time()
        if done in eval_steps or done in state_steps or done in probe_steps:
            save(out, done, done in state_steps, engine, accelerator, xm, run, base_dir, stats, stats_sha, env, xv, rec,
                 action_dim)
        if exit_after and done == exit_after:
            accelerator.wait_for_everyone()
            print('CVLA_TEST_EXIT_AFTER_STEP %d: simulated crash after the checkpoint save' % done, flush=True)
            sys.stderr.flush()
            os._exit(17)
    accelerator.wait_for_everyone()
    accelerator.end_training()
    if rank == 0:
        print('CVLA_TRAIN_DONE %d' % total, flush=True)
    # Exit without interpreter teardown: persistent DataLoader workers blocked on a full prefetch queue can deadlock a
    # graceful shutdown (Hy CPU loop test). Everything is saved by now.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def save(out, step, state, engine, accelerator, xm, run, base_dir, stats, stats_sha, env, xv, rec, action_dim):
    ck = out / ('checkpoint-%d' % step)
    accelerator.wait_for_everyone()
    t = time.time()
    if state:
        accelerator.save_state(str(ck / 'state'))
    if accelerator.is_main_process:
        model = accelerator.unwrap_model(engine)
        side = xm.sidecar_record(run, env, action_dim, int(xv['max_text_tokens']), model.domain_id, stats_sha, step=step,
                                 extra={'recipe': rec, 'train_state_saved': bool(state), 'tiny': bool(xv.get('tiny'))})
        xm.save_checkpoint(model, ck / 'model', base_dir, side, stats)
        (ck / 'cvla-save-complete.json').write_text(json.dumps({'step': step, 'state': bool(state),
                                                                  'seconds': round(time.time() - t, 1),
                                                                  'at_unix': time.time()}) + '\n')
        print('CVLA_SAVED ' + json.dumps({'step': step, 'state': bool(state), 'seconds': round(time.time() - t, 1)}),
              flush=True)
    accelerator.wait_for_everyone()


def launch_record(out, run, batch, accelerator, engine, tokenizer, max_tokens, sampling, n_total, groups, load_report,
                  build_s, stats_sha, lrs, start, xm, cd):
    import torch
    import transformers
    samples, problems = [], []
    for i, text in enumerate(batch['task'][:6]):
        n = int(batch['lengths'][i])
        ids = batch['input_ids'][i].tolist()
        used = ids[:n]
        ok = (used[0] == tokenizer.bos_token_id and used[-1] == tokenizer.eos_token_id
              and tokenizer.decode(used[1:-1]) == text and all(t == tokenizer.pad_token_id for t in ids[n:]))
        if not ok:
            problems.append('sample %d text not verbatim: %r' % (i, tokenizer.decode(used)[-80:]))
        samples.append({'index': batch['cvla_index'][i], 'row': batch['cvla_row'][i], 'text': text,
                        'xvla_tokens': n, 'overflow_tokens': max(0, n - xm.WINDOW), 'verbatim': ok})
    shapes = {k: list(v.shape) for k, v in batch.items() if isinstance(v, torch.Tensor)}
    model = accelerator.unwrap_model(engine)
    rec = {'at_unix': time.time(), 'run_id': run['run_id'], 'env': run['env'], 'condition': run['condition'],
           'seed': run['seed'], 'resume_step': start, 'first_lrs': lrs, 'sampling': sampling,
           'world': accelerator.num_processes, 'mixed_precision': accelerator.mixed_precision,
           'distributed_type': str(accelerator.distributed_type),
           'parameters': {'total': n_total, 'groups': {k: sum(p.numel() for p in v) for k, v in groups.items()}},
           'domain_id': model.domain_id, 'max_text_tokens': max_tokens,
           'florence_attention': type(model.xvla.vlm.language_model.model.encoder.layers[0].self_attn).__name__,
           'weights_load': load_report, 'build_s': round(build_s, 1), 'batch_shapes': shapes, 'samples': samples,
           'problems': problems, 'action_stats_sha256': stats_sha, 'data_version': cd.VERSION,
           'model_version': xm.VERSION, 'torch': torch.__version__, 'transformers': transformers.__version__,
           'xvla_commit': os.environ.get('XVLA_COMMIT'), 'recipe': run['recipe']}
    (out / 'context_vla_launch.json').write_text(json.dumps(rec, indent=1, default=str) + '\n')
    print('CVLA_LAUNCH ' + json.dumps({k: rec[k] for k in ('world', 'parameters', 'problems', 'batch_shapes', 'sampling',
                                                           'domain_id', 'florence_attention')}, default=str), flush=True)
    if problems:
        raise SystemExit('launch checks failed: %s' % problems)


if __name__ == '__main__':
    main()
