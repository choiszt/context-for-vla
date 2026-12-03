#!/usr/bin/env python3
"""CPU test of the OpenVLA-OFT +dyn settings (Context-for-VLA 2026-10-26, the experiment record): the loop
test of scripts/oft/test_oft_cpu.py (its helpers, tiny random OpenVLA, real tokenizer / processor / LIBERO data, 2-process
torchrun with gloo) on a run.json scaled from the +dyn schedule, published by the keep-aware scripts/oft/dyn/oft_publisher.py.

Schedule = scripts/core1/appx/prepare_appx_xvoft.dyn_schedule(8, 2, grid=(1, 2, 3, 5, 8), keep_at=(3, 5)): eval
checkpoints 1 2 3 5 8; train states 3 (the 30k analogue) 5 (the 90k analogue of OFT d100) 8 (the last step), all kept,
and 2 4 6 (rolling resume states, the 10k cadence scaled; 2 is also a checkpoint step); decay_step DYN_DECAY_STEP (the
scaled family recipe would decay at 3).
  publisher  fabricated checkpoints, no training: v1 keeps only the newest train state, the keep-aware one keeps 3 5 8;
             every transfer manifest carries progress {optimizer_updates, samples_seen, passes, ...}
  loop       reference: continuous 0 -> 8. Resume A: attempt 1 crashes after the step-6 save -> publish (states 3 5 6:
             the rolling 2 and 4 removed as newer states landed) -> plan resume 6 (the newest; with 6 gone a copy plans 5)
             -> attempt 2 to 8 -> publish (states 3 5 8). Resume B: a run dir holding only the published
             kept state 3 (the 30k analogue) -> plan resume 3 (read back, sha256 checked) -> 3 to 8. At step 8 both
             equal the reference exactly: the losses of every step, LoRA / head, the AdamW state (moments, per-parameter
             step), the scheduler (last_epoch, lr), every rank's RNG (torch / numpy / python), the step counters; the
             resumed attempt's first batch = the stream samples of its start step (data position); lr 5e-4 every step
  schedule   the prepared runs/oftdyn-libero-*/run.json: torch MultiStepLR as train_oft_ctx.py builds it, stepped over the
             whole run (the lr of the single LoRA + action-head group): 5e-4 at every step (the family recipe: 5e-5 from
             20000); table at steps 0 500 999 1000 1500 2000 20000 30000 (+ 90000 and the last for d100)
Usage (dev host, OFT runtime python):
  /tmp/context-vla-oft-20261006/venv/bin/python scripts/oft/dyn/test_oft_dyn_cpu.py [all|publisher|loop|schedule]
Writes $OFT_CPU_TEST/report-dyn-<cmd>.json (default /tmp/oft-dyn-cpu-test); exit 0 only if every check passes.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault('OFT_CPU_TEST', '/tmp/oft-dyn-cpu-test')  # never the directory of test_oft_cpu.py's own runs
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / 'core1' / 'appx')]
import test_oft_cpu as T  # noqa: E402
import prepare_appx_xvoft as PX  # noqa: E402

TEST, PY, ROOT = T.TEST, T.PY, T.ROOT
DYN_PUB, V1_PUB = HERE / 'oft_publisher.py', HERE.parent / 'oft_publisher.py'
S = PX.dyn_schedule(8, 2, grid=(1, 2, 3, 5, 8), keep_at=(3, 5))
FRAMES = PX.subset_train_frames(ROOT / 'datasets/ladder-20260926-v3', 'd010')
TABLE_STEPS = (0, 500, 999, 1000, 1500, 2000, 20000, 30000)
record = T.record


def dyn_run(run_dir):
    run = T.make_run(run_dir, 'libero', 'L5', 'd010', steps=S['steps'], evals=S['eval_checkpoints'],
                     states=S['publish_state_steps'], decay=PX.DYN_DECAY_STEP)
    run.update(keep_state_steps=list(S['keep_state_steps']), subset_train_frames=FRAMES)
    run['recipe'].update(keep_state_steps=list(S['keep_state_steps']), eval_checkpoints=S['eval_checkpoints'],
                         publish_state_steps=S['publish_state_steps'])
    (run_dir / 'run.json').write_text(json.dumps(run, indent=1) + '\n')
    return run


def publish(run_dir, local, out, publisher=DYN_PUB):
    stop = local / 'publisher.stop'
    stop.parent.mkdir(parents=True, exist_ok=True)
    stop.write_text('stop\n')
    r = subprocess.run([str(PY), str(publisher), '--output-dir', str(out), '--run-dir', str(run_dir), '--local-root',
                        str(local), '--stop-file', str(stop), '--receipt', str(local / 'receipt.json'), '--poll-s', '1'],
                       env=T.env_vars('libero'), capture_output=True, text=True, timeout=600)
    return r.returncode, r.stdout[-400:] + r.stderr[-400:]


def published(run_dir, kind):
    d = run_dir / kind
    return sorted(int(p.name) for p in d.glob('*') if p.name.isdigit() and (p / 'transfer-manifest.json').is_file()) \
        if d.is_dir() else []


def plan(run_dir, local):
    att = local.with_name(local.name + '-attempt')
    att.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([str(PY), str(HERE.parent / 'oft_plan.py'), '--run-dir', str(run_dir), '--local-root', str(local),
                        '--attempt-dir', str(att)], capture_output=True, text=True)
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


def load_rng(state_dir):
    import torch
    return {r: torch.load(str(state_dir / 'state' / ('rng-rank%d.pt' % r)), map_location='cpu', weights_only=False)
            for r in (0, 1)}


def final_state(run_dir):
    import torch
    d = run_dir / 'train-state' / str(S['steps']) / 'state'
    opt = torch.load(str(d / 'optim.pt'), map_location='cpu', weights_only=False)
    side = json.loads((run_dir / 'train-state' / str(S['steps']) / 'model' / 'cvla_oft.json').read_text())
    return opt, load_rng(d.parent), side


def compare_to_reference(tag, rid, ref, k, out, run, src_rng):
    """The run resumed at step k, at step 8, against the continuous reference: everything a continuation depends on.
    src_rng: the per-rank RNG record of the train state it resumed from."""
    m1 = [json.loads(x) for x in (rid / 'metrics.jsonl').read_text().splitlines() if x.strip()]
    m2 = [json.loads(x) for x in (ref / 'metrics.jsonl').read_text().splitlines() if x.strip()]
    l1 = {m['step']: m['loss'] for m in m1}
    l2 = {m['step']: m['loss'] for m in m2 if m['step'] in l1}
    record('%s: losses of steps %d-8 identical to the reference (all logged steps of the run)' % (tag, min(l1 or [0])),
           l1 == l2 and set(range(k + 1, 9)) <= set(l1) and max(l1) == 8, {'resumed': l1, 'reference': l2})
    a, b = T.tensors(rid / 'checkpoints/8'), T.tensors(ref / 'checkpoints/8')
    record('%s: step-8 LoRA adapter and action head identical (%d tensors)' % (tag, len(a)), a == b and len(a) > 0, None)
    (o1, r1, s1), (o2, r2, s2) = final_state(rid), final_state(ref)
    d_opt = diffs(o1['optimizer'], o2['optimizer'], 'optimizer')
    st = next(iter(o1['optimizer']['state'].values()))
    record('%s: step-8 AdamW state identical (%d parameter tensors: exp_avg, exp_avg_sq, step = %s; param_groups)'
           % (tag, len(o1['optimizer']['state']), float(st['step'])), not d_opt
           and all(float(x['step']) == 8 for x in o1['optimizer']['state'].values()), d_opt[:5])
    d_sch = diffs(o1['scheduler'], o2['scheduler'], 'scheduler')
    record('%s: scheduler identical (last_epoch %s, lr %s, milestones %s)' % (
        tag, o1['scheduler'].get('last_epoch'), o1['scheduler'].get('_last_lr'), dict(o1['scheduler'].get('milestones'))),
        not d_sch and o1['scheduler']['last_epoch'] == 8 and o1['scheduler']['_last_lr'] == [5e-4], d_sch[:5])
    # torch drives every random draw of the step (LoRA / head init, dropout-free forward, the loader's base seed comes
    # from its own generator; image augmentation is keyed per sample in the workers): identical to the reference. The
    # main process's global numpy / python generators are never seeded by train_oft_ctx.py (os.urandom at interpreter
    # start, so two separate continuous runs already differ) and never drawn by the loop: the resumed run must carry
    # exactly the state it resumed from, unchanged to step 8
    d_torch = diffs({r: x['torch'] for r, x in r1.items()}, {r: x['torch'] for r, x in r2.items()}, 'rng')
    d_np = diffs({r: (x['numpy'], x['random']) for r, x in r1.items()},
                 {r: (x['numpy'], x['random']) for r, x in src_rng.items()}, 'rng')
    record('%s: RNG after step 8: torch stream of both ranks identical to the reference; numpy / python generators '
           '(unseeded, never drawn by the loop) equal to the resumed state\'s, i.e. restored exactly' % tag,
           not d_torch and not d_np and set(r1[0]) >= {'torch', 'numpy', 'random'}, {'torch': d_torch[:3], 'np': d_np[:3]})
    record('%s: step counters 8 (optim.pt step, checkpoint sidecar step, metrics last step)' % tag,
           o1['step'] == o2['step'] == 8 and s1['step'] == s2['step'] == 8 and max(l1) == 8,
           {'optim': o1['step'], 'sidecar': s1['step']})
    # data position: the resumed attempt's first batch (rank 0, micro-step 0) = stream samples [k*B, k*B + m) of step k
    sys.path[:0] = [p for p in T.PATHS if p not in sys.path]
    import cvla_oft_data as cd
    launch = json.loads((out / 'context_vla_launch.json').read_text())
    B, m = int(run['recipe']['global_batch_size']), int(run['recipe']['per_device_batch_size'])
    src = cd.make_source('libero', run, None, sample_count=(S['steps'] + 1) * B)
    want = [(k * B + i, int(src.row(k * B + i))) for i in range(m)]
    got = [(s['index'], s['row']) for s in launch['samples']]
    record('%s: data position: first batch of the resumed attempt = stream samples of step %d %s' % (tag, k, want),
           launch['resume_step'] == k and got == want, {'got': got, 'resume_step': launch['resume_step']})
    lrs = sorted({x['lr'] for x in m1})
    record('%s: lr 5e-4 at every logged step (no decay; the scaled family recipe would drop at 3)' % tag, lrs == [5e-4], lrs)


def cmd_publisher():
    """Fabricated checkpoints (small files, no training) through v1 and the keep-aware publisher."""
    for name, pub, want in (('v1', V1_PUB, [S['steps']]), ('keep', DYN_PUB, S['keep_state_steps'])):
        base = TEST / ('pub-' + name)
        shutil.rmtree(base, ignore_errors=True)
        rid = base / 'runs' / 'oftdyncpu-pub-libero-L5-d010-s0'
        run = dyn_run(rid)
        out = base / 'local' / 'output' / rid.name
        for s in sorted(set(S['eval_checkpoints']) | set(S['publish_state_steps'])):
            ck = out / ('checkpoint-%d' % s)
            (ck / 'model' / 'lora_adapter').mkdir(parents=True)
            (ck / 'model' / 'action_head.safetensors').write_text('head %d\n' % s)
            (ck / 'model' / 'lora_adapter' / 'adapter_model.safetensors').write_text('lora %d\n' % s)
            if s in S['publish_state_steps']:
                (ck / 'state').mkdir()
                (ck / 'state' / 'optim.pt').write_text('optim %d\n' % s)
            (ck / 'cvla-save-complete.json').write_text(json.dumps({'step': s}) + '\n')
        code, tail = publish(rid, base / 'local', out, pub)
        record('publisher %s: train states left after publishing %s = %s, eval checkpoints %s'
               % (name, S['publish_state_steps'], want, S['eval_checkpoints']),
               code == 0 and published(rid, 'train-state') == want and published(rid, 'checkpoints') == S['eval_checkpoints'],
               {'exit': code, 'train-state': published(rid, 'train-state'), 'checkpoints': published(rid, 'checkpoints'),
                'tail': tail[-160:]})
        if name == 'keep':
            bad = progress_ok(rid, int(run['recipe']['global_batch_size']))
            record('publisher keep: every transfer manifest records progress {optimizer_updates, global_batch_size, '
                   'samples_seen, subset_train_frames, passes}', not bad, bad[:3])


def cmd_loop():
    runs = TEST / 'runs'
    for d in ('runs', 'local'):
        shutil.rmtree(TEST / d, ignore_errors=True)
    rid, ref, kept = (runs / ('oftdyncpu-%s-libero-L5-d010-s0' % t) for t in ('crash', 'ref', 'kept'))
    run = dyn_run(rid)
    dyn_run(ref)
    keep, crash, B = S['keep_state_steps'], 6, int(run['recipe']['global_batch_size'])
    record('schedule: eval %s, train states %s, kept %s' % (S['eval_checkpoints'], S['publish_state_steps'], keep),
           S['eval_checkpoints'] == [1, 2, 3, 5, 8] and S['publish_state_steps'] == [2, 3, 4, 5, 6, 8]
           and keep == [3, 5, 8], S)
    lref = TEST / 'local/ref'
    t = time.time()
    code = T.run_torchrun(ref, lref, lref / 'output' / ref.name, log=TEST / 'dyn-loop-ref.log')
    code2, _ = publish(ref, lref, lref / 'output' / ref.name)
    record('reference: continuous run 0 -> 8, published (train states = the kept %s)' % keep,
           code == 0 and code2 == 0 and published(ref, 'train-state') == keep and published(ref, 'checkpoints')
           == S['eval_checkpoints'], {'exit': code, 'seconds': round(time.time() - t, 1),
                                      'train-state': published(ref, 'train-state')})
    # resume A: crash after a resume state, continue
    local, out = TEST / 'local/a01', TEST / 'local/a01/output' / rid.name
    code = T.run_torchrun(rid, local, out, crash=crash, log=TEST / 'dyn-loop-a01.log')
    record('A attempt 1: simulated crash after the step-%d save (non-zero exit, no step %d)' % (crash, crash + 1),
           code != 0 and (out / ('checkpoint-%d/cvla-save-complete.json' % crash)).is_file()
           and not (out / ('checkpoint-%d' % (crash + 1))).exists(), {'exit': code})
    code, tail = publish(rid, local, out)
    record('A publish 1: eval checkpoints 1 2 3 5; train states 3 5 (kept) 6 (rolling 2 removed when 3 landed, 4 when 5)',
           code == 0 and published(rid, 'checkpoints') == [1, 2, 3, 5] and published(rid, 'train-state') == [3, 5, 6],
           {'checkpoints': published(rid, 'checkpoints'), 'train-state': published(rid, 'train-state'), 'tail': tail[-160:]})
    local2 = TEST / 'local/a02'
    p = plan(rid, local2)
    record('A plan: resume 6 (the newest published train state, restored with sha256 checks)', p == ['resume', '6'], p)
    newest = runs / 'oftdyncpu-newest-libero-L5-d010-s0'  # the same states without 6: the newest available is 5
    dyn_run(newest)
    for s in (3, 5):
        shutil.copytree(rid / 'train-state' / str(s), newest / 'train-state' / str(s))
    p = plan(newest, TEST / 'local/newest')
    record('A plan without state 6: resume 5 (the newest available of 3 and 5)', p == ['resume', '5'], p)
    out2 = local2 / 'output' / rid.name
    src6 = load_rng(rid / 'train-state/6')  # rolling: removed once 8 lands
    code = T.run_torchrun(rid, local2, out2, resume=6, log=TEST / 'dyn-loop-a02.log')
    record('A attempt 2: resumed at 6, trained to 8', code == 0, {'exit': code})
    code, tail = publish(rid, local2, out2)
    record('A publish 2: every eval checkpoint; train states = the kept %s (3 and 5 survived the later publishes)' % keep,
           code == 0 and published(rid, 'checkpoints') == S['eval_checkpoints'] and published(rid, 'train-state') == keep,
           {'checkpoints': published(rid, 'checkpoints'), 'train-state': published(rid, 'train-state'), 'tail': tail[-160:]})
    p = plan(rid, TEST / 'local/a03')
    record('A plan after the last publish: complete 8', p == ['complete', '8'], p)
    compare_to_reference('A (resumed at 6)', rid, ref, crash, out2, run, src6)
    # resume B: the published kept state 3 (the 30k analogue) read back and resumed in a run dir that holds only it
    dyn_run(kept)
    shutil.copytree(rid / 'train-state/3', kept / 'train-state/3')
    lk = TEST / 'local/kept'
    p = plan(kept, lk)
    record('B plan: a run dir holding only the kept state 3 resumes at 3 (read back, every file sha256-checked)',
           p == ['resume', '3'], p)
    outk = lk / 'output' / kept.name
    code = T.run_torchrun(kept, lk, outk, resume=3, log=TEST / 'dyn-loop-kept.log')
    code2, tail = publish(kept, lk, outk)
    record('B: resumed from the kept state 3, trained to 8, published', code == 0 and code2 == 0
           and published(kept, 'train-state') == keep, {'exit': code, 'train-state': published(kept, 'train-state')})
    compare_to_reference('B (resumed from the kept state 3)', kept, ref, 3, outk, run, load_rng(kept / 'train-state/3'))
    import numpy as np
    rs = [load_rng(ref / 'train-state' / str(s)) for s in keep]
    record('reference: the global numpy / python generators are never drawn by the training loop (identical in the '
           'states it kept at %s)' % keep, all(np.array_equal(x[r]['numpy'][1], rs[0][r]['numpy'][1])
                                                and x[r]['random'] == rs[0][r]['random'] for x in rs for r in (0, 1)), None)
    for r in (rid, ref, kept):
        bad = progress_ok(r, B)
        record('%s: every published manifest records progress = (updates, updates x %d, updates x %d / %d frames)'
               % (r.name, B, B, FRAMES), not bad, bad[:3])


def cmd_schedule():
    import torch
    runs = sorted(ROOT.glob('runs/oftdyn-libero-*-s0/run.json'))
    record('prepared oftdyn runs found', len(runs) == 8, [p.parent.name for p in runs])
    table = {}
    for p in runs:
        run = json.loads(p.read_text())
        rec = run['recipe']
        lrs = {}
        for name, decay in (('dyn', int(rec['decay_step'])), ('family', 20000)):  # the family default for contrast
            opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=float(rec['learning_rate']))
            sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[decay], gamma=0.1)  # = train_oft_ctx.py
            seq = []
            for _ in range(int(run['steps'])):
                seq.append(opt.param_groups[0]['lr'])  # the lr the optimizer applies at this update
                opt.step()
                sched.step()
            lrs[name] = seq
        bad = [s for s, x in enumerate(lrs['dyn']) if x != 5e-4]
        record('%s: lr of the LoRA + action-head group = 5e-4 at every one of its %d updates (family recipe: 5e-5 from '
               '20000)' % (p.parent.name, run['steps']), not bad and lrs['family'][20000] == 5e-4 * 0.1, bad[:5])
        if p.parent.name == 'oftdyn-libero-L5-d100-s0':
            steps = TABLE_STEPS + (90000, int(run['steps']) - 1)
            table = {s: {'intended': 5e-4, 'dyn': lrs['dyn'][s], 'family_default': lrs['family'][s]} for s in steps}
    print('OFT lr table (update index: intended / +dyn scheduler / family default)')
    for s, row in table.items():
        print('  %6d  %.1e  %.1e  %.1e' % (s, row['intended'], row['dyn'], row['family_default']))
    record('table at %s' % (list(table),), bool(table) and all(r['dyn'] == r['intended'] for r in table.values()), table)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'all'
    TEST.mkdir(parents=True, exist_ok=True)
    started = time.time()
    if cmd == 'all':
        codes = [subprocess.run([str(PY), __file__, sub], env=dict(os.environ)).returncode
                 for sub in ('publisher', 'loop', 'schedule')]
        print('OFT_DYN_CPU_TESTS %s %s' % ('PASS' if not any(codes) else 'FAIL', codes), flush=True)
        return 0 if not any(codes) else 1
    {'publisher': cmd_publisher, 'loop': cmd_loop, 'schedule': cmd_schedule}[cmd]()
    (TEST / ('report-dyn-%s.json' % cmd)).write_text(json.dumps({'checks': T.CHECKS, 'schedule': S,
                                                                 'seconds': round(time.time() - started, 1)},
                                                                indent=1, default=str) + '\n')
    ok = all(c['ok'] for c in T.CHECKS)
    print('OFT_DYN_CPU %s %s %d/%d' % (cmd, 'PASS' if ok else 'FAIL', sum(c['ok'] for c in T.CHECKS), len(T.CHECKS)),
          flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
