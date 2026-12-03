#!/usr/bin/env python3
"""Checks of GR00T +dyn runs (Context-for-VLA, 2026-10-26; the experiment record, wave g16dyn).

  verify  --run-dir RUN [--report FILE]
      after a run, from what it published (stdlib only; dev host): weights at exactly run.json eval_checkpoints (no
      optimizer files), every publish_state_steps state published once (publisher receipts) and at the end exactly the
      keep_state_steps states left (rolling ones removed, kept ones all there; DeepSpeed
      shards of every rank, RNG states, scheduler inside the engine state, trainer_state.json), every checkpoint's
      context_vla_progress.json (optimizer updates = step, samples seen = step x global batch, passes over the subset
      frames and training steps, learning rate of every parameter group = peak x lambda(step), data-stream record,
      trainable LLM layers), the learning rate HF logged at every logging step of trainer_state.json against
      constant_with_warmup (peak x (s - 1) / warmup during the warmup, the peak after it), the experiment config's
      lr_scheduler_type and save interval, and the publisher receipts (version, nothing unpublished).
  prepare-resume  --run-dir RUN --shadow DIR --from-step S --local-a DIR --local-b DIR --attempt-b DIR
      (smoke worker, phase B) a shadow run that only has the run's published full state at S (symlinked), its run.json
      (copy) and code/ (symlinked), and a job-local root linking phase A's staged data and weights.
  compare  --run-dir RUN --a-output DIR --b-output DIR --from-step S --report FILE
      (smoke worker, GR00T runtime python with torch) continuous run A against run B resumed from A's published state at
      S, both at the last step: exactly equal -- step counters, trainer_state learning rates after S, every rank's RNG
      states, DeepSpeed scheduler / step / sample counters, optimizer step counts, per-step batch fingerprints and
      learning-rate traces after S, progress sidecars; weights and optimizer moments: max |A - B| and the drift
      |A - B| / |A - state(S)| (GPU kernels are not deterministic; a lost optimizer state or another data stream gives
      a drift of order 1); plus verify of the run. Exit 0 only when everything passes.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

PUBLISHER_VERSION = 'g16dyn-publisher-v1'
PROGRESS = 'context_vla_progress.json'
DRIFT_MAX = 0.5  # |A - B| / |A - state(S)| above this is not GPU non-determinism


def load(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def lr_of_update(step, peak, warmup):
    """constant_with_warmup as transformers 4.51.3 computes it: update `step` (1-based) runs at peak * lambda(step - 1),
    lambda(s) = s / max(1, warmup) while s < warmup, else 1."""
    s = step - 1
    return peak * (float(s) / float(max(1, warmup)) if s < warmup else 1.0)


def close(x, y, rel=1e-9):
    return x is not None and y is not None and abs(x - y) <= rel * max(abs(x), abs(y), 1e-30)


def subset_of(run_dir, run):
    """(frames, episodes) of the run's view from the NAS dataset next to the staged tar (stage-manifest.json)."""
    sm = load(Path(run_dir) / 'stage-manifest.json') or {'files': []}
    cli = run['groot']['cli']
    view = cli[cli.index('--dataset-path') + 1].replace('{LOCAL_ROOT}/data/', '')
    for f in sm['files']:
        if f['destination'].startswith('data/') and f['destination'].endswith('.tar'):
            ds = Path(f['source'][:-len('.tar')]).parent / view
            info = load(ds / 'meta/info.json')
            if info:
                return int(info['total_frames']), int(info['total_episodes'])
    return None, None


def verify(run_dir):
    run_dir = Path(run_dir)
    run = load(run_dir / 'run.json')
    dyn = run['dyn']
    p, rep = [], {'run': run_dir.name}
    peak = float(run['recipe']['learning_rate'])
    warm = int(dyn['warmup_steps'])
    gbs = int(run['recipe']['global_batch_size'])
    frames, episodes = subset_of(run_dir, run)
    rep['subset'] = {'frames': frames, 'episodes': episodes}
    ck = sorted(int(x.name) for x in (run_dir / 'checkpoints').iterdir()
                if x.name.isdigit() and (x / 'transfer-manifest.json').is_file()) if (run_dir / 'checkpoints').is_dir() else []
    st = sorted(int(x.name) for x in (run_dir / 'train-state').iterdir()
                if x.name.isdigit() and (x / 'transfer-manifest.json').is_file()) if (run_dir / 'train-state').is_dir() else []
    rep['published_checkpoints'], rep['published_states'] = ck, st
    if ck != list(dyn['save_steps']):
        p.append('published checkpoints %s != save steps %s' % (ck, dyn['save_steps']))
    if st != list(dyn['keep_state_steps']):
        p.append('published states %s != keep_state_steps %s' % (st, dyn['keep_state_steps']))
    world = int(run['gpu'])
    sidecars = {}
    for s in ck:
        man = load(run_dir / 'checkpoints' / str(s) / 'transfer-manifest.json') or {}
        names = {f['path'] for f in man.get('files', [])}
        bad = sorted(n for n in names if 'optim' in n or n.startswith('global_step') or n.startswith('rng_state'))
        need = {'trainer_state.json', PROGRESS, 'config.json', 'experiment_cfg/config.yaml'}
        if bad or not need <= names or not any(n.endswith('.safetensors') for n in names):
            p.append('checkpoint %d: files missing %s or not weights-only %s' % (s, sorted(need - names), bad[:3]))
        sc = load(run_dir / 'checkpoints' / str(s) / PROGRESS) or {}
        sidecars[s] = sc
        want_lr = lr_of_update(s + 1, peak, warm)  # what the optimizer holds after update s (for update s + 1)
        lrs = [g.get('lr') for g in (sc.get('lr') or {}).get('param_groups', [])]
        ok = (sc.get('optimizer_updates') == s and sc.get('samples_seen') == s * gbs and sc.get('global_batch_size') == gbs
              and (frames is None or close(sc.get('passes_over_subset_frames'), s * gbs / frames))
              and sc.get('passes_over_subset_steps') and lrs and all(close(x, want_lr) for x in lrs)
              and (sc.get('lr') or {}).get('scheduler_last_epoch') == s
              and close(((sc.get('lr') or {}).get('lr_of_last_update') or [None])[0], lr_of_update(s, peak, warm))
              and (sc.get('data_stream') or {}).get('resumable') is True
              and (sc.get('data_stream') or {}).get('consumed_batches_per_rank') == s)
        if not ok:
            p.append('checkpoint %d: progress sidecar %s' % (s, {k: sc.get(k) for k in ('optimizer_updates', 'samples_seen',
                                                                                     'passes_over_subset_frames')}))
        if (sc.get('trainable') or {}).get('trainable_llm_layers') != [12, 13, 14, 15]:
            p.append('checkpoint %d: trainable LLM layers %s (top 4 of 16 expected)' % (s, (sc.get('trainable') or {})
                                                                                        .get('trainable_llm_layers')))
        cfg = (run_dir / 'checkpoints' / str(s) / 'experiment_cfg/config.yaml')
        text = cfg.read_text() if cfg.is_file() else ''
        if 'lr_scheduler_type: %s' % dyn['lr_scheduler_type'] not in text or 'save_steps: %d' % dyn['trainer_save_steps'] not in text:
            p.append('checkpoint %d: experiment_cfg/config.yaml lacks lr_scheduler_type / save_steps of the run' % s)
    rep['sidecar_fields'] = sorted(sidecars[ck[-1]]) if ck else []
    rep['progress'] = {s: {k: sidecars[s].get(k) for k in ('optimizer_updates', 'deepspeed_global_steps', 'samples_seen',
                                                         'passes_over_subset_frames', 'passes_over_subset_steps')}
                       for s in ck}
    for s in st:
        man = load(run_dir / 'train-state' / str(s) / 'transfer-manifest.json') or {}
        names = {f['path'] for f in man.get('files', [])}
        need = {'trainer_state.json', 'latest', 'scheduler.pt', PROGRESS, 'global_step%d/mp_rank_00_model_states.pt' % s}
        need |= {'rng_state_%d.pth' % r for r in range(world)}
        shards = {r: [n for n in names if n.startswith('global_step%d/' % s)
                      and n.endswith('zero_pp_rank_%d_mp_rank_00_optim_states.pt' % r)] for r in range(world)}
        if not need <= names or man.get('placeholder') or any(len(v) != 1 for v in shards.values()):
            p.append('state %d: missing %s, optimizer shards %s' % (s, sorted(need - names)[:6],
                                                                   [r for r, v in shards.items() if len(v) != 1]))
        latest = run_dir / 'train-state' / str(s) / 'latest'
        if latest.is_file() and latest.read_text().strip() != 'global_step%d' % s:
            p.append('state %d: latest = %r' % (s, latest.read_text().strip()))
        ts = load(run_dir / 'train-state' / str(s) / 'trainer_state.json') or {}
        if ts.get('global_step') != s:
            p.append('state %d: trainer_state global_step %s' % (s, ts.get('global_step')))
    last = max(ck + st) if ck + st else None
    src = (run_dir / 'checkpoints' / str(last)) if last in ck else (run_dir / 'train-state' / str(last)) if last else None
    ts = load(src / 'trainer_state.json') if src else None
    logged, bad = 0, []
    for e in (ts or {}).get('log_history', []):
        if 'learning_rate' in e and 'step' in e:
            logged += 1
            want = lr_of_update(int(e['step']), peak, warm)
            if not close(float(e['learning_rate']), want):
                bad.append((e['step'], e['learning_rate'], want))
    flat = [e['learning_rate'] for e in (ts or {}).get('log_history', []) if 'learning_rate' in e and e['step'] > warm]
    rep['lr_log'] = {'logged_steps': logged, 'mismatches': bad[:5], 'after_warmup_values': sorted(set(flat)),
                     'warmup_steps': warm, 'peak': peak}
    if ts is None or bad or not logged or (flat and set(flat) != {peak}):
        p.append('trainer_state learning rates: %d logged, %d off the constant_with_warmup schedule, after warmup %s'
                 % (logged, len(bad), sorted(set(flat))[:4]))
    receipts = sorted(run_dir.glob('attempts/*/publisher-receipt.json'))
    rep['publisher_receipts'] = []
    states_published = sorted({int(x) for r in receipts for x in ((load(r) or {}).get('state') or {})})
    rep['states_ever_published'] = states_published
    rep['rolling_state_steps'] = dyn.get('rolling_state_steps')
    if receipts and not set(dyn['state_steps']) <= set(states_published):
        p.append('states never published: %s (rolling ones are removed later, but each must have landed)'
                 % sorted(set(dyn['state_steps']) - set(states_published)))
    for r in receipts:
        rec = load(r) or {}
        rep['publisher_receipts'].append({'attempt': r.parent.name, 'version': rec.get('version'),
                                          'unpublished': rec.get('unpublished'), 'eval': sorted(rec.get('eval', {})),
                                          'state': sorted(rec.get('state', {}))})
        if rec.get('version') != PUBLISHER_VERSION or rec.get('unpublished'):
            p.append('%s: publisher %s, unpublished %s' % (r.relative_to(run_dir), rec.get('version'), rec.get('unpublished')))
    rep['problems'] = p
    rep['pass'] = not p
    return rep


# ------------------------------------------------------------------------------------------------ smoke phase B


def prepare_resume(a):
    run_dir, shadow = a.run_dir.resolve(), a.shadow.resolve()
    src = run_dir / 'train-state' / str(a.from_step)
    man = load(src / 'transfer-manifest.json')
    if not man or man.get('placeholder') or not any(f['path'] == 'trainer_state.json' for f in man['files']):
        raise SystemExit('no published full state at %d in %s' % (a.from_step, run_dir))
    if shadow.exists():
        if not (shadow / 'resume-check.json').is_file():
            raise SystemExit('%s exists and is not a resume-check shadow' % shadow)
        shutil.rmtree(shadow)
    (shadow / 'train-state').mkdir(parents=True)
    (shadow / 'checkpoints').mkdir()
    shutil.copy2(run_dir / 'run.json', shadow / 'run.json')
    (shadow / 'code').symlink_to(run_dir / 'code')
    (shadow / 'train-state' / str(a.from_step)).symlink_to(src)
    lb = a.local_b.resolve()
    if lb.exists():
        shutil.rmtree(lb)
    lb.mkdir(parents=True)
    for d in ('data', 'weights'):
        (lb / d).symlink_to(a.local_a.resolve() / d)
    a.attempt_b.mkdir(parents=True, exist_ok=True)
    rec = {'at_unix': time.time(), 'run_dir': str(run_dir), 'from_step': a.from_step, 'state': str(src),
           'local_a': str(a.local_a), 'local_b': str(lb)}
    (shadow / 'resume-check.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps(rec), flush=True)


def tensor_walk(a, b, base=None, path='', out=None):
    """Walk two loaded checkpoint objects: tensors -> diff stats (and drift against base), others -> exact equality
    (objects by their attributes)."""
    import numpy as np
    import torch
    out = out if out is not None else {'exact_mismatch': [], 'tensors': 0, 'max_abs': 0.0, 'num': 0.0, 'den': 0.0,
                                       'diff_sq': 0.0, 'ref_sq': 0.0, 'worst': None}
    if hasattr(a, '__dict__') and not isinstance(a, (torch.Tensor, np.ndarray, type)) and type(a).__module__ != 'builtins':
        if type(a) is not type(b):
            out['exact_mismatch'].append(path + ' (type)')
            return out
        return tensor_walk(vars(a), vars(b), vars(base) if hasattr(base, '__dict__') else None, path, out)
    if isinstance(a, dict):
        if not isinstance(b, dict) or sorted(map(str, a)) != sorted(map(str, b)):
            out['exact_mismatch'].append(path + ' (keys)')
            return out
        for k in a:
            tensor_walk(a[k], b[k], base.get(k) if isinstance(base, dict) else None, '%s/%s' % (path, k), out)
    elif isinstance(a, (list, tuple)) and not (len(a) and isinstance(a[0], (int, float))):
        if not isinstance(b, (list, tuple)) or len(a) != len(b):
            out['exact_mismatch'].append(path + ' (length)')
            return out
        for i, (x, y) in enumerate(zip(a, b)):
            tensor_walk(x, y, base[i] if isinstance(base, (list, tuple)) and len(base) == len(a) else None,
                        '%s[%d]' % (path, i), out)
    elif isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or a.shape != b.shape or a.dtype != b.dtype:
            out['exact_mismatch'].append(path + ' (tensor shape / dtype)')
            return out
        if not a.is_floating_point() or a.numel() <= 1:  # integer tensors and scalar counters (Adam step): exact
            if not torch.equal(a, b):
                out['exact_mismatch'].append(path)
            return out
        x, y = a.float(), b.float()
        d = (x - y)
        out['tensors'] += 1
        m = float(d.abs().max()) if d.numel() else 0.0
        if m > out['max_abs']:
            out['max_abs'], out['worst'] = m, path
        out['diff_sq'] += float((d.double() ** 2).sum())
        out['ref_sq'] += float((x.double() ** 2).sum())
        if isinstance(base, torch.Tensor) and base.shape == a.shape:
            out['num'] += float((d.double() ** 2).sum())
            out['den'] += float(((x - base.float()).double() ** 2).sum())
    elif isinstance(a, np.ndarray):
        if not isinstance(b, np.ndarray) or not np.array_equal(a, b):
            out['exact_mismatch'].append(path)
    else:
        if a != b and not (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)):
            out['exact_mismatch'].append('%s (%r != %r)' % (path, a, b) if len(repr(a)) < 80 else path)
    return out


def summary(w):
    return {'tensors': w['tensors'], 'max_abs_diff': w['max_abs'], 'worst': w['worst'],
            'rel_l2_diff': math.sqrt(w['diff_sq'] / w['ref_sq']) if w['ref_sq'] else 0.0,
            'drift_vs_update_since_resume': math.sqrt(w['num'] / w['den']) if w['den'] else None,
            'exact_mismatches': w['exact_mismatch'][:8], 'n_exact_mismatches': len(w['exact_mismatch'])}


def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).is_file() else []


def compare(a):
    import torch

    run = load(a.run_dir / 'run.json')
    last, s0, world = int(run['steps']), int(a.from_step), int(run['gpu'])
    A, B = a.a_output / ('checkpoint-%d' % last), a.b_output / ('checkpoint-%d' % last)
    S = a.b_output / ('checkpoint-%d' % s0)  # the state B resumed from (restored from A's published state, sha256-checked)
    p, rep = [], {'run': run['run_id'], 'from_step': s0, 'last_step': last, 'a': str(A), 'b': str(B), 'state': str(S)}
    ta, tb = load(A / 'trainer_state.json') or {}, load(B / 'trainer_state.json') or {}
    rep['global_step'] = (ta.get('global_step'), tb.get('global_step'))
    if ta.get('global_step') != last or tb.get('global_step') != last:
        p.append('global_step %s' % (rep['global_step'],))
    la = {e['step']: e for e in ta.get('log_history', []) if 'loss' in e and e['step'] > s0}
    lb = {e['step']: e for e in tb.get('log_history', []) if 'loss' in e and e['step'] > s0}
    rep['logged_after_resume'] = {
        'steps': sorted(la), 'same_steps': sorted(la) == sorted(lb),
        'learning_rate_equal': all(la[k]['learning_rate'] == lb.get(k, {}).get('learning_rate') for k in la),
        'loss_max_abs_diff': max((abs(la[k]['loss'] - lb[k]['loss']) for k in la if k in lb), default=None),
        'loss': {k: (la[k]['loss'], lb.get(k, {}).get('loss')) for k in sorted(la)}}
    if not (la and rep['logged_after_resume']['same_steps'] and rep['logged_after_resume']['learning_rate_equal']):
        p.append('logged steps / learning rates after the resume differ')
    rng = []
    for r in range(world):
        x = torch.load(A / ('rng_state_%d.pth' % r), weights_only=False)
        y = torch.load(B / ('rng_state_%d.pth' % r), weights_only=False)
        w = tensor_walk(x, y)
        if w['exact_mismatch'] or w['diff_sq']:
            rng.append({'rank': r, 'mismatch': w['exact_mismatch'][:4], 'diff_sq': w['diff_sq']})
    rep['rng_states_equal'] = not rng
    if rng:
        p.append('RNG states differ: %s' % rng[:2])
    lat = ((A / 'latest').read_text().strip(), (B / 'latest').read_text().strip())
    rep['deepspeed_latest'] = lat
    if lat[0] != lat[1] or lat[0] != 'global_step%d' % last:
        p.append('DeepSpeed latest %s' % (lat,))
    gs = 'global_step%d' % last
    ma = torch.load(A / gs / 'mp_rank_00_model_states.pt', map_location='cpu', weights_only=False, mmap=True)
    mb = torch.load(B / gs / 'mp_rank_00_model_states.pt', map_location='cpu', weights_only=False, mmap=True)
    m0 = torch.load(S / ('global_step%d' % s0) / 'mp_rank_00_model_states.pt', map_location='cpu', weights_only=False,
                    mmap=True)
    counters = {k: (ma.get(k), mb.get(k)) for k in ('global_steps', 'global_samples', 'skipped_steps')}
    rep['deepspeed_counters'] = counters
    if any(x != y for x, y in counters.values()) or counters['global_steps'][0] != last:
        p.append('DeepSpeed counters %s' % counters)
    # HF keeps its LambdaLR outside the DeepSpeed engine (scheduler.pt; the engine's lr_scheduler entry stays None)
    sa_, sb_ = (torch.load(X / 'scheduler.pt', weights_only=False) for X in (A, B))
    keys = ('last_epoch', '_step_count', '_last_lr', 'base_lrs')
    rep['scheduler'] = {'a': {k: sa_.get(k) for k in keys}, 'b': {k: sb_.get(k) for k in keys},
                        'engine_lr_scheduler': (ma.get('lr_scheduler') is None, mb.get('lr_scheduler') is None)}
    if tensor_walk(sa_, sb_)['exact_mismatch'] or sa_.get('last_epoch') != last:
        p.append('scheduler state %s' % rep['scheduler'])
    rep['module'] = summary(tensor_walk(ma['module'], mb['module'], m0['module'], 'module'))
    del ma, mb, m0
    cat = {c: {'exact_mismatch': [], 'tensors': 0, 'max_abs': 0.0, 'num': 0.0, 'den': 0.0, 'diff_sq': 0.0,
               'ref_sq': 0.0, 'worst': None} for c in ('fp32_master_weights', 'exp_avg', 'exp_avg_sq', 'param_groups_and_steps')}
    shards = []
    for r in range(world):
        name = [x.name for x in (A / gs).glob('*zero_pp_rank_%d_mp_rank_00_optim_states.pt' % r)]  # bf16_ under bf16
        if len(name) != 1:
            p.append('rank %d: optimizer shard %s' % (r, name))
            continue
        name = name[0]
        oa, ob, o0 = (torch.load(X / g / name, map_location='cpu', weights_only=False, mmap=True)['optimizer_state_dict']
                      for X, g in ((A, gs), (B, gs), (S, 'global_step%d' % s0)))
        shards.append(name)
        try:
            sa, sb, s0_ = (o['base_optimizer_state']['state'] for o in (oa, ob, o0))
            ks = sorted(sa)
            for c in ('exp_avg', 'exp_avg_sq'):
                tensor_walk([sa[k][c] for k in ks], [sb[k][c] for k in ks], [s0_[k][c] for k in ks], 'rank%d/%s' % (r, c),
                            cat[c])
            tensor_walk(oa['single_partition_of_fp32_groups'], ob['single_partition_of_fp32_groups'],
                        o0['single_partition_of_fp32_groups'], 'rank%d/fp32' % r, cat['fp32_master_weights'])
            tensor_walk({'groups': oa['base_optimizer_state']['param_groups'], 'steps': [sa[k].get('step') for k in ks]},
                        {'groups': ob['base_optimizer_state']['param_groups'], 'steps': [sb[k].get('step') for k in ks]},
                        None, 'rank%d' % r, cat['param_groups_and_steps'])
        except (KeyError, TypeError, AttributeError) as error:
            p.append('rank %d: optimizer state layout %r' % (r, error))
        del oa, ob, o0
    rep['optimizer'] = {c: summary(w) for c, w in cat.items()}
    rep['optimizer']['shards'] = shards
    drift = [rep['module']['drift_vs_update_since_resume']] + \
        [rep['optimizer'][c]['drift_vs_update_since_resume'] for c in ('fp32_master_weights', 'exp_avg', 'exp_avg_sq')]
    rep['drift_max'] = max((d for d in drift if d is not None), default=None)
    if rep['optimizer']['param_groups_and_steps']['n_exact_mismatches'] or rep['module']['n_exact_mismatches'] \
            or any(rep['optimizer'][c]['n_exact_mismatches'] for c in ('fp32_master_weights', 'exp_avg', 'exp_avg_sq')):
        p.append('optimizer param groups / Adam steps / shapes differ: %s'
                 % rep['optimizer']['param_groups_and_steps']['exact_mismatches'][:3])
    if rep['drift_max'] is None or rep['drift_max'] > DRIFT_MAX:
        p.append('weights / optimizer moments drift %s > %s of the update since the resume' % (rep['drift_max'], DRIFT_MAX))
    fp = []
    for r in range(world):
        fa = {e['step']: e['sha256'] for e in jsonl(a.a_output / ('context_vla_fingerprints.rank%d.jsonl' % r))}
        fb = {e['step']: e['sha256'] for e in jsonl(a.b_output / ('context_vla_fingerprints.rank%d.jsonl' % r))}
        want = list(range(s0 + 1, last + 1))
        same = [s for s in want if s in fa and fa[s] == fb.get(s)]
        fp.append({'rank': r, 'steps': len(want), 'equal': len(same), 'first_differing': next((s for s in want if s not in same), None)})
    rep['batch_fingerprints'] = fp
    if any(x['equal'] != x['steps'] for x in fp):
        p.append('batch fingerprints differ after the resume: %s' % [x for x in fp if x['equal'] != x['steps']][:2])
    ta_tr = {e['step']: e for e in jsonl(a.a_output / 'context_vla_lr_trace.jsonl') if 'event' not in e}
    tb_tr = {e['step']: e for e in jsonl(a.b_output / 'context_vla_lr_trace.jsonl') if 'event' not in e}
    lr_bad = [s for s in range(s0 + 1, last + 1) if s in ta_tr and
              [g['lr'] for g in ta_tr[s]['param_groups']] != [g['lr'] for g in (tb_tr.get(s) or {}).get('param_groups', [])]]
    rep['lr_trace'] = {'steps_compared': len([s for s in range(s0 + 1, last + 1) if s in ta_tr]), 'differing': lr_bad[:5],
                       'groups_at_last': ta_tr.get(last, {}).get('param_groups')}
    if lr_bad or not rep['lr_trace']['steps_compared']:
        p.append('per-group learning rates after the resume differ at %s' % lr_bad[:5])
    sa, sb = load(A / PROGRESS) or {}, load(B / PROGRESS) or {}
    keys = ('optimizer_updates', 'deepspeed_global_steps', 'samples_seen', 'passes_over_subset_frames',
            'passes_over_subset_steps', 'data_stream')
    rep['sidecars'] = {'a': {k: sa.get(k) for k in keys + ('resumed_from_step',)},
                       'b': {k: sb.get(k) for k in keys + ('resumed_from_step',)}}
    if any(sa.get(k) != sb.get(k) for k in keys) or sb.get('resumed_from_step') != s0 or sa.get('resumed_from_step') != 0:
        p.append('progress sidecars differ: %s' % rep['sidecars'])
    rep['verify'] = verify(a.run_dir)
    if not rep['verify']['pass']:
        p += ['verify: ' + x for x in rep['verify']['problems']]
    rep['problems'] = p
    rep['pass'] = not p
    a.report.write_text(json.dumps(rep, indent=1, default=str) + '\n')
    print(json.dumps({'pass': rep['pass'], 'problems': p[:6], 'drift_max': rep['drift_max'],
                      'fingerprints_equal': all(x['equal'] == x['steps'] for x in fp), 'rng_equal': rep['rng_states_equal'],
                      'counters': counters}, default=str), flush=True)
    return 0 if not p else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    v = sp.add_parser('verify')
    v.add_argument('--run-dir', type=Path, required=True)
    v.add_argument('--report', type=Path)
    r = sp.add_parser('prepare-resume')
    for n in ('--run-dir', '--shadow', '--local-a', '--local-b', '--attempt-b'):
        r.add_argument(n, type=Path, required=True)
    r.add_argument('--from-step', type=int, required=True)
    c = sp.add_parser('compare')
    for n in ('--run-dir', '--a-output', '--b-output', '--report'):
        c.add_argument(n, type=Path, required=True)
    c.add_argument('--from-step', type=int, required=True)
    a = ap.parse_args()
    if a.cmd == 'verify':
        rep = verify(a.run_dir)
        if a.report:
            a.report.write_text(json.dumps(rep, indent=1, default=str) + '\n')
        print(json.dumps({'run': rep['run'], 'pass': rep['pass'], 'problems': rep['problems'][:6],
                          'checkpoints': rep['published_checkpoints'], 'states': rep['published_states'],
                          'lr_log': {k: rep['lr_log'][k] for k in ('logged_steps', 'after_warmup_values')}}, default=str))
        sys.exit(0 if rep['pass'] else 1)
    if a.cmd == 'prepare-resume':
        prepare_resume(a)
        return
    sys.exit(compare(a))


if __name__ == '__main__':
    os.environ.setdefault('PYTHONHASHSEED', '0')
    main()
