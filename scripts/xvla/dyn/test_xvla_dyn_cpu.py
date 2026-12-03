#!/usr/bin/env python3
"""CPU test of the X-VLA +dyn settings (Context-for-VLA 2026-10-26, the experiment record): the exact-resume
test of scripts/xvla/test_xvla_train_cpu.py (its helpers, tiny random X-VLA, real LIBERO data, 2-process torchrun with
gloo) extended to the publish / plan / resume loop, on a run.json scaled from the +dyn schedule and published by the
keep-aware scripts/xvla/dyn/xvla_publisher.py.

Schedule = scripts/core1/appx/prepare_appx_xvoft.dyn_schedule(8, 2, grid=(1, 2, 3, 5, 8), keep_at=(3,)): eval
checkpoints 1 2 3 5 8; train states 3 (the 30k analogue) and 8 (the last step), kept, and 2 4 6 (rolling resume states,
the 10k cadence scaled; 2 is also a checkpoint step); freeze 1 + warmup 2 (the scaled 1k + 1k of the recipe).
  publisher  fabricated checkpoints, no training: v1 keeps only the newest train state, the keep-aware one keeps 3 and 8;
             every transfer manifest carries progress {optimizer_updates, samples_seen, passes, ...}
  loop       reference: continuous 0 -> 8. Resume A: attempt 1 crashes after the step-6 save -> publish (states 3 6: the
             rolling 2 and 4 removed as newer states landed) -> plan resume 6 (the newest) -> attempt 2 to 8 -> publish
             (states 3 8). Resume B: a run dir holding only the published kept state
             3 -> plan resume 3 (read back, sha256 checked) -> 3 to 8. At step 8 both equal the reference exactly: losses,
             weights, the accelerate state (AdamW moments and per-parameter step, every group's lr, model), every rank's
             RNG (python / numpy / torch), step counters; the resumed attempt's first batch = the stream samples of its
             start step; every group's lr at every step = xvla_model.group_lrs
  schedule   the real training entry (tiny model) with the recipe's own freeze 1000 / warmup 1000 / lr 1e-4 / coef 0.1:
             a continuous window over updates 0..RAMP (every update of the frozen phase and the warmup) and single
             updates at 20000 and 30000 (--resume-step): every group's logged lr = group_lrs; table at 0 500 999 1000
             1500 2000 20000 30000; the prepared runs/xvdyn-libero-*/run.json: group_lrs constant from 2000 to the end
Usage (dev host, X-VLA runtime):
  XVLA_REPO=/tmp/context-vla-xvla-20261006/X-VLA /tmp/context-vla-xvla-20261006/venv/bin/python \
      scripts/xvla/dyn/test_xvla_dyn_cpu.py --work /tmp/xvla-dyn-cpu-test [--only publisher,loop,schedule] [--ramp 2002]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / 'core1' / 'appx')]
import test_xvla_train_cpu as T  # noqa: E402
import prepare_xvla_runs as P  # noqa: E402
import prepare_appx_xvoft as PX  # noqa: E402

ROOT = T.ROOT
DYN_PUB, V1_PUB = HERE / 'xvla_publisher.py', HERE.parent / 'xvla_publisher.py'
S = PX.dyn_schedule(8, 2, grid=(1, 2, 3, 5, 8), keep_at=(3,))
FRAMES = PX.subset_train_frames(ROOT / 'datasets/ladder-20260926-v3', 'd010')
TABLE_STEPS = (0, 500, 999, 1000, 1500, 2000, 20000, 30000)
GROUPS = ('vlm', 'transformer_core', 'soft_prompts', 'action_heads')
LOGGED = {'vlm': 'lr_vlm', 'transformer_core': 'lr', 'soft_prompts': 'lr_soft', 'action_heads': 'lr_heads'}
record = T.record


def dyn_run(run_dir, **over):
    rec = dict(P.RECIPE, steps=S['steps'], per_device_batch_size=2, gradient_accumulation_steps=1, gpus=2,
               global_batch_size=4, eval_checkpoints=S['eval_checkpoints'], publish_state_steps=S['publish_state_steps'],
               keep_state_steps=S['keep_state_steps'], num_workers=2, log_every=1, freeze_steps=1, warmup_steps=2,
               window_anchors=8, window_buffer=2)
    rec.update(over)
    run = {'run_id': run_dir.name, 'wave': 'xvla-dyn-cpu-test', 'model_family': 'x-vla', 'env': 'libero', 'mode': 'libero',
           'condition': 'L5', 'subset': 'd010', 'seed': 0, 'steps': rec['steps'], 'eval_checkpoints': rec['eval_checkpoints'],
           'publish_state_steps': rec['publish_state_steps'], 'keep_state_steps': rec['keep_state_steps'],
           'subset_train_frames': FRAMES, 'recipe': rec, 'gpu': 2,
           'xvla': {'repo': os.environ['XVLA_REPO'], 'weights': '{LOCAL_ROOT}/weights/X-VLA-Pt',
                    'action_stats': '{LOCAL_ROOT}/data/xvla-stats/libero-d010-h30.json', 'max_text_tokens': 256,
                    'domain_id': rec['domain_ids']['libero'], 'data': dict(P.ENV_CONFIG['libero']['data']), 'tiny': True}}
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'run.json').write_text(json.dumps(run, indent=1) + '\n')
    return run_dir / 'run.json'


def publish(run_dir, out, publisher=DYN_PUB):
    stop = out.parent / (out.name + '.publisher.stop')
    stop.write_text('stop\n')
    r = subprocess.run([sys.executable, str(publisher), '--output-dir', str(out), '--run-dir', str(run_dir), '--stop-file',
                        str(stop), '--receipt', str(out.parent / (out.name + '.receipt.json')), '--poll-s', '1'],
                       capture_output=True, text=True, timeout=600)
    return r.returncode, r.stdout[-400:] + r.stderr[-400:]


def published(run_dir, kind):
    d = run_dir / kind
    return sorted(int(p.name) for p in d.glob('*') if p.name.isdigit() and (p / 'transfer-manifest.json').is_file()) \
        if d.is_dir() else []


def plan(run_dir, local):
    att = local.with_name(local.name + '-attempt')
    att.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, str(HERE.parent / 'xvla_plan.py'), '--run-dir', str(run_dir), '--local-root',
                        str(local), '--attempt-dir', str(att)], capture_output=True, text=True)
    return r.stdout.split()


def progress_ok(run_dir, batch):
    """Every published manifest records the native optimizer updates (= its step), samples seen, passes."""
    bad = []
    for kind in ('checkpoints', 'train-state'):
        for s in published(run_dir, kind):
            p = json.loads((run_dir / kind / str(s) / 'transfer-manifest.json').read_text()).get('progress') or {}
            want = {'optimizer_updates': s, 'global_batch_size': batch, 'samples_seen': s * batch,
                    'subset_train_frames': FRAMES, 'passes': round(s * batch / FRAMES, 4)}
            if p != want:
                bad.append((kind, s, p))
    return bad


def diffs(a, b, path='', out=None):
    """Paths where two nested torch / numpy / python states differ (exact comparison)."""
    import numpy as np
    import torch
    out = [] if out is None else out
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.dtype == b.dtype
                and a.shape == b.shape and torch.equal(a, b)):
            out.append(path)
    elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)):
            out.append(path)
    elif isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            out.append(path + '{keys}')
        for k in sorted(set(a) & set(b), key=str):
            diffs(a[k], b[k], '%s/%s' % (path, k), out)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            out.append(path + '[len]')
        for i, (x, y) in enumerate(zip(a, b)):
            diffs(x, y, '%s[%d]' % (path, i), out)
    elif a != b:
        out.append(path)
    return out


def final_state(run_dir):
    import torch
    d = run_dir / 'train-state' / str(S['steps'])
    opt = torch.load(str(d / 'state/optimizer.bin'), map_location='cpu', weights_only=False)
    rng = {r: torch.load(str(d / ('state/random_states_%d.pkl' % r)), map_location='cpu', weights_only=False) for r in (0, 1)}
    side = json.loads((d / 'model/cvla_xvla.json').read_text())
    return opt, rng, side, d


def lr_rows(metrics, rec):
    """(step, logged lrs per group, group_lrs of the update index step - 1) for every metrics line."""
    import xvla_model as xm
    return [(m['step'], {g: m[LOGGED[g]] for g in GROUPS}, xm.group_lrs(m['step'] - 1, rec)) for m in metrics]


def compare_to_reference(tag, ms, mr, rid, ref, k, out, rj, lr):
    """The run resumed at step k, at step 8, against the continuous reference: everything a continuation depends on."""
    l1, l2 = {m['step']: m['loss'] for m in ms}, {m['step']: m['loss'] for m in mr}
    l2 = {s: x for s, x in l2.items() if s in l1}
    record('%s: losses of steps %d-8 identical to the reference (all logged steps of the run)' % (tag, min(l1 or [0])),
           l1 == l2 and set(range(k + 1, 9)) <= set(l1) and max(l1) == 8, {'resumed': l1, 'reference': l2})
    wa, wb = rid / 'checkpoints/8/model.safetensors', ref / 'checkpoints/8/model.safetensors'
    record('%s: step-8 weights bitwise equal' % tag, wa.is_file() and wb.is_file() and T.sha(wa) == T.sha(wb), None)
    (o1, r1, s1, d1), (o2, r2, s2, d2) = final_state(rid), final_state(ref)
    d_opt = diffs(o1, o2, 'optimizer')
    steps = sorted({float(x['step']) for x in o1['state'].values()})
    record('%s: step-8 AdamW state identical (%d parameter tensors: exp_avg, exp_avg_sq, step %s; param_groups with '
           'every group\'s lr)' % (tag, len(o1['state']), steps), not d_opt and steps == [8.0], d_opt[:5])
    lrs = {g['name']: g['lr'] for g in o1['param_groups']}
    rec = json.loads(rj.read_text())['recipe']
    import xvla_model as xm
    record('%s: saved param_groups lr = group_lrs(7), the last update\'s %s' % (tag, lrs), lrs == xm.group_lrs(7, rec), None)
    d_rng = diffs(r1, r2, 'rng')
    record('%s: RNG streams of both ranks identical after step 8 (accelerate: python random, numpy, torch)' % tag,
           not d_rng and {'random_state', 'numpy_random_seed', 'torch_manual_seed'} <= set(r1[0]), d_rng[:5])
    sa, sb = d1 / 'state/model.safetensors', d2 / 'state/model.safetensors'
    record('%s: step-8 train-state model bitwise equal; step counters 8 (sidecar step, AdamW step, metrics)' % tag,
           T.sha(sa) == T.sha(sb) and s1['step'] == s2['step'] == 8 and max(l1) == 8, {'sidecar': s1['step']})
    # data position: the resumed attempt's first batch (rank 0) = stream samples [k*B, k*B + m) of step k
    import cvla_xvla_data as cd
    run = json.loads(rj.read_text())
    run_res = dict(run, xvla=dict(run['xvla'], data={x: str(v).replace('{LOCAL_ROOT}', str(lr))
                                                      for x, v in run['xvla']['data'].items()}))
    B, m = int(rec['global_batch_size']), int(rec['per_device_batch_size'])
    src = cd.make_source('libero', run_res, lr, sample_count=(S['steps'] + 1) * B)
    want = [(k * B + i, int(src.row(k * B + i))) for i in range(m)]
    launch = json.loads((out / 'context_vla_launch.json').read_text())
    got = [(s['index'], s['row']) for s in launch['samples']]
    record('%s: data position: first batch of the resumed attempt = stream samples of step %d %s' % (tag, k, want),
           launch['resume_step'] == k and got == want, {'got': got, 'resume_step': launch['resume_step']})
    bad = [(s, got_, want_) for s, got_, want_ in lr_rows(ms, rec) if got_ != want_]
    record('%s: every group\'s lr at every logged step = group_lrs (freeze 1, warmup 2)' % tag, not bad, bad[:3])


def check_publisher(work):
    """Fabricated checkpoints (small files, no training) through v1 and the keep-aware publisher."""
    for name, pub, want in (('v1', V1_PUB, [S['steps']]), ('keep', DYN_PUB, S['keep_state_steps'])):
        base = work / ('pub-' + name)
        shutil.rmtree(base, ignore_errors=True)
        rid = base / 'runs' / 'xvdyncpu-pub-libero-L5-d010-s0'
        rj = dyn_run(rid)
        out = base / 'output' / rid.name
        for s in sorted(set(S['eval_checkpoints']) | set(S['publish_state_steps'])):
            ck = out / ('checkpoint-%d' % s)
            (ck / 'model').mkdir(parents=True)
            (ck / 'model' / 'model.safetensors').write_text('weights %d\n' % s)
            if s in S['publish_state_steps']:
                (ck / 'state').mkdir()
                (ck / 'state' / 'optimizer.bin').write_text('adamw %d\n' % s)
            (ck / 'cvla-save-complete.json').write_text(json.dumps({'step': s}) + '\n')
        code, tail = publish(rid, out, pub)
        record('publisher %s: train states left after publishing %s = %s, eval checkpoints %s'
               % (name, S['publish_state_steps'], want, S['eval_checkpoints']),
               code == 0 and published(rid, 'train-state') == want and published(rid, 'checkpoints') == S['eval_checkpoints'],
               {'exit': code, 'train-state': published(rid, 'train-state'), 'checkpoints': published(rid, 'checkpoints'),
                'tail': tail[-160:]})
        if name == 'keep':
            bad = progress_ok(rid, json.loads(rj.read_text())['recipe']['global_batch_size'])
            record('publisher keep: every transfer manifest records progress {optimizer_updates, global_batch_size, '
                   'samples_seen, subset_train_frames, passes}', not bad, bad[:3])


def check_loop(work):
    lr = T.local_root(work)
    keep, crash = S['keep_state_steps'], 6
    runs = work / 'runs'
    for d in ('runs', 'a01', 'a02', 'a02-attempt', 'a03', 'a03-attempt', 'ref', 'kept', 'kept-attempt'):
        shutil.rmtree(work / d, ignore_errors=True)
    rid, ref, kept = (runs / ('xvdyncpu-%s-libero-L5-d010-s0' % t) for t in ('crash', 'ref', 'kept'))
    rj, rjr, rjk = dyn_run(rid), dyn_run(ref), dyn_run(kept)
    record('schedule: eval %s, train states %s, kept %s' % (S['eval_checkpoints'], S['publish_state_steps'], keep),
           S['eval_checkpoints'] == [1, 2, 3, 5, 8] and S['publish_state_steps'] == [2, 3, 4, 6, 8] and keep == [3, 8], S)
    outr = work / 'ref' / 'output' / ref.name
    code, secs = T.launch(work, rjr, lr, outr, log=work / 'dyn-ref.log')
    code2, _ = publish(ref, outr)
    lp = outr / 'context_vla_launch.json'
    launch_rec = json.loads(lp.read_text()) if lp.is_file() else {}
    record('reference: continuous run 0 -> 8 (launch record without problems), published (train states = the kept %s)'
           % keep, code == 0 and code2 == 0 and not launch_rec.get('problems') and published(ref, 'train-state') == keep,
           {'exit': code, 'seconds': secs, 'train-state': published(ref, 'train-state')})
    if code:
        print((work / 'dyn-ref.log').read_text()[-3000:])
        return
    out1 = work / 'a01' / 'output' / rid.name
    code, secs = T.launch(work, rj, lr, out1, env_extra={'CVLA_TEST_EXIT_AFTER_STEP': str(crash)}, log=work / 'dyn-a01.log')
    record('A attempt 1: simulated crash after the step-%d save (non-zero exit, no step %d)' % (crash, crash + 1),
           code != 0 and (out1 / ('checkpoint-%d/cvla-save-complete.json' % crash)).is_file()
           and not (out1 / ('checkpoint-%d' % (crash + 1))).exists(), {'exit': code, 'seconds': secs})
    code, tail = publish(rid, out1)
    record('A publish 1: eval checkpoints 1 2 3 5; train states 3 (kept) and 6 (rolling 2 removed when 3 landed, 4 when 6)',
           code == 0 and published(rid, 'checkpoints') == [1, 2, 3, 5] and published(rid, 'train-state') == [3, 6],
           {'checkpoints': published(rid, 'checkpoints'), 'train-state': published(rid, 'train-state'), 'tail': tail[-160:]})
    p = plan(rid, work / 'a02')
    record('A plan: resume 6 (the newest published train state, restored with sha256 checks)', p == ['resume', '6'], p)
    out2 = work / 'a02' / 'output' / rid.name
    code, secs = T.launch(work, rj, lr, out2, extra=['--resume-dir', str(out2 / 'checkpoint-6'), '--resume-step', '6'],
                          log=work / 'dyn-a02.log')
    record('A attempt 2: resumed at 6, trained to 8', code == 0, {'exit': code, 'seconds': secs})
    code, tail = publish(rid, out2)
    record('A publish 2: every eval checkpoint; train states = the kept %s (3 survived 4, 6 and 8)' % keep,
           code == 0 and published(rid, 'checkpoints') == S['eval_checkpoints'] and published(rid, 'train-state') == keep,
           {'checkpoints': published(rid, 'checkpoints'), 'train-state': published(rid, 'train-state'), 'tail': tail[-160:]})
    p = plan(rid, work / 'a03')
    record('A plan after the last publish: complete 8', p == ['complete', '8'], p)
    mr = T.metrics(outr)
    compare_to_reference('A (resumed at 6)', T.metrics(out1) + T.metrics(out2), mr, rid, ref, crash, out2, rj, lr)
    # resume B: the published kept state 3 (the 30k analogue) read back and resumed in a run dir that holds only it
    shutil.copytree(rid / 'train-state/3', kept / 'train-state/3')
    p = plan(kept, work / 'kept')
    record('B plan: a run dir holding only the kept state 3 resumes at 3 (read back, every file sha256-checked)',
           p == ['resume', '3'], p)
    outk = work / 'kept' / 'output' / kept.name
    code, secs = T.launch(work, rjk, lr, outk, extra=['--resume-dir', str(outk / 'checkpoint-3'), '--resume-step', '3'],
                          log=work / 'dyn-kept.log')
    code2, _ = publish(kept, outk)
    record('B: resumed from the kept state 3, trained to 8, published', code == 0 and code2 == 0
           and published(kept, 'train-state') == keep, {'exit': code, 'seconds': secs,
                                                        'train-state': published(kept, 'train-state')})
    compare_to_reference('B (resumed from the kept state 3)', T.metrics(outk), mr, kept, ref, 3, outk, rjk, lr)
    for r in (rid, ref, kept):
        bad = progress_ok(r, 4)
        record('%s: every published manifest records progress = (updates, updates x 4, updates x 4 / %d frames)'
               % (r.name, FRAMES), not bad, bad[:3])


def check_schedule(work, ramp):
    """The real entry, tiny model, the recipe's own schedule constants: logged lr of every group vs group_lrs."""
    import xvla_model as xm
    lr = T.local_root(work)
    sched = work / 'sched'
    shutil.rmtree(sched, ignore_errors=True)
    rows = {}
    windows = [(0, ramp)] + [(s, s + 1) for s in TABLE_STEPS if s >= ramp]
    for start, total in windows:
        rd = sched / ('xvdyncpu-sched%d-libero-L5-d010-s0' % start)
        rj = dyn_run(rd, steps=total, eval_checkpoints=[], publish_state_steps=[], keep_state_steps=[],
                     freeze_steps=P.RECIPE['freeze_steps'], warmup_steps=P.RECIPE['warmup_steps'])
        out = sched / ('out%d' % start)
        code, secs = T.launch(work, rj, lr, out, extra=['--resume-step', str(start)] if start else [],
                              log=sched / ('sched%d.log' % start))
        ms = T.metrics(out)
        rec = json.loads(rj.read_text())['recipe']
        got = lr_rows(ms, rec)
        bad = [(s, g, w) for s, g, w in got if g != w]
        record('schedule window updates %d..%d (real entry, freeze %d, warmup %d): every group\'s logged lr = group_lrs at '
               'every update' % (start, total - 1, rec['freeze_steps'], rec['warmup_steps']),
               code == 0 and len(got) == total - start and not bad, {'exit': code, 'seconds': secs, 'bad': bad[:3]})
        rows.update({s - 1: g for s, g, _ in got})
    table = {s: rows.get(s) for s in TABLE_STEPS}
    print('X-VLA lr per group (update index: vlm / transformer_core / soft_prompts / action_heads; measured = group_lrs)')
    for s, g in table.items():
        print('  %6d  %s' % (s, '  '.join('%.2e' % g[x] for x in GROUPS) if g else 'missing'))
    want = {s: xm.group_lrs(s, P.RECIPE) for s in TABLE_STEPS}
    record('table at %s: measured = intended (frozen phase: vlm / core 0, soft prompts 1e-5, heads 1e-4; 1000: all 0, '
           'then linear to vlm / soft 1e-5, core / heads 1e-4 at 2000, constant after)' % (list(TABLE_STEPS),),
           table == want, table)
    runs = sorted(ROOT.glob('runs/xvdyn-libero-*-s0/run.json'))
    record('prepared xvdyn runs found', len(runs) == 8, [p.parent.name for p in runs])
    for p in runs:
        run = json.loads(p.read_text())
        rec = run['recipe']
        start = int(rec['freeze_steps']) + int(rec['warmup_steps'])
        after = {tuple(sorted(xm.group_lrs(s, rec).items())) for s in range(start, int(run['steps']))}
        record('%s: recipe schedule = the family\'s (freeze %s, warmup %s, lr %s, coef %s); group lrs constant over updates '
               '%d-%d: %s' % (p.parent.name, rec['freeze_steps'], rec['warmup_steps'], rec['learning_rate'],
                              rec['learning_coef'], start, run['steps'] - 1, sorted(after)),
               len(after) == 1 and all(rec[k] == P.RECIPE[k] for k in ('freeze_steps', 'warmup_steps', 'learning_rate',
                                                                        'learning_coef')), None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--only', default='publisher,loop,schedule')
    ap.add_argument('--ramp', type=int, default=2002, help='continuous schedule window: updates 0..RAMP-1')
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for part in a.only.split(','):
        if part == 'schedule':
            check_schedule(a.work, a.ramp)
        else:
            {'publisher': check_publisher, 'loop': check_loop}[part](a.work)
    rep = {'at_unix': time.time(), 'seconds': round(time.time() - started, 1), 'schedule': S, 'checks': T.RESULTS,
           'ok': bool(T.RESULTS) and all(r['ok'] for r in T.RESULTS)}
    (a.out or a.work / 'report-dyn.json').write_text(json.dumps(rep, indent=1, default=str) + '\n')
    print('XVLA_DYN_CPU_TEST %s %d/%d' % ('PASS' if rep['ok'] else 'FAIL', sum(r['ok'] for r in T.RESULTS), len(T.RESULTS)))
    return 0 if rep['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
