#!/usr/bin/env python3
"""RoboMME simulator check of the probe adapter (dev host, CPU physics + lavapipe; no policy, no GPU).

Replays recorded own-condition episodes (I+PM final, actions from the episode .npz) in a fresh env and, at every
recorded chunk start:
  * compares the live true fields with the recorded context.chunk_fields (the replay reproduces the rollout and the
    probe runner's context generator reproduces the own-condition text);
  * calls the adapter's premature / wrong_referent / counterfactual and checks the corrupted fields: memory parses
    with robomme_context.split_items (the generator's own grammar), the I+PM prompt fits 120 tokens, the
    counterfactual is constant in kind within the episode;
then compares the behaviour proxy with the recorded outcome (a successful referent episode must make 'target' its
first choice; counting tasks: the count at the button press equals the target on success).
Run inside the RoboMME runtime with Vulkan set up for CPU (see scripts/w1/probes/README in the ops note):
  source /tmp/context-vla-runtime-20260929/robomme/env.sh
  source scripts/phase0/robomme_vulkan_env.sh cpu /tmp/w4p-dev/vk
  $ROBOMME_PY scripts/w1/probes/sim_check_robomme.py --tasks all --episodes 0,1 --out /tmp/w4p-dev/simcheck
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path[:0] = [str(HERE), str(ROOT / 'scripts/w1'), str(ROOT / 'envs/w1-pylib-20260929')]
import text_probes as tp  # noqa: E402
import robomme_probes as rp  # noqa: E402
import robomme_eval_w1 as R  # noqa: E402  (the probe runner copy: install_render_backend, pack_state)
import robomme_context as C  # noqa: E402


def own_episode(run_id, task, ep):
    unit = json.loads((ROOT / 'runs/w1-eval/units' / ('%s_k29999_robomme_own.json' % run_id)).read_text())
    for s in unit['shards']:
        if task in s['tasks'] and ep in s['episodes']:
            base = ROOT / 'runs/w1-eval' / s['name'] / 'out/episodes' / task
            rec = json.loads((base / ('ep%03d.json' % ep)).read_text())
            npz = np.load(base / ('ep%03d.npz' % ep))
            return rec, {k: npz[k] for k in npz.files}
    raise LookupError('%s %s ep%d' % (run_id, task, ep))


def check_episode(task, ep, run_id, count):
    rec, tr = own_episode(run_id, task, ep)
    cond = rec['condition']
    out = {'task': task, 'episode': ep, 'run_id': run_id, 'recorded_outcome': rec['outcome'], 'problems': []}
    b = BenchmarkEnvBuilder(env_id=task, dataset='test', action_space='joint_angle', gui_render=False, max_steps=1300)
    t0 = time.time()
    env = b.make_env_for_episode(ep)
    obs, info = env.reset()
    out['reset_s'] = round(time.time() - t0, 1)
    ctx = C.EpisodeContext(task, env)
    ctx.update()
    spec = tp.make_spec('cf', cond)
    ad = rp.RobommeProbeAdapter(C, ctx, env, task, ep, spec, tp.SHOWN[cond], tp.uniform)
    ad.observe_step(0)
    actions, starts = tr['actions'], [int(x) for x in tr['chunk_start']]
    fields_rec = [tuple(x) for x in rec['context']['chunk_fields']]
    instr = rec['task_goal']
    stats = collections.Counter()
    cf_kinds, mismatch, max_tok = set(), [], 0
    chunk = 0
    status = None
    for i in range(len(actions) + 1):
        if chunk < len(starts) and i == starts[chunk]:
            p, m = ctx.fields()
            if (p, m) != fields_rec[chunk]:
                mismatch.append({'chunk': chunk, 'step': i, 'live': [p, m], 'recorded': list(fields_rec[chunk])})
            w = tp.uniform('simcheck', task, ep, chunk)
            p_prem, d_prem = ad.premature(p, m)
            p_w, m_w, d_w = ad.wrong_referent(p, m, w)
            p_cf, m_cf, d_cf = ad.counterfactual(p, m)
            stats['chunks'] += 1
            stats['prem_changed'] += int(p_prem != p)
            stats['prem_mismatch'] += int(bool(d_prem.get('mismatch')))
            stats['wref_changed'] += int(m_w != m)
            stats['cf_changed'] += int((p_cf, m_cf) != (p, m))
            if d_cf.get('kind'):
                cf_kinds.add(d_cf['kind'])
            for label, pp, mm in (('prem', p_prem, m), ('wref', p_w, m_w), ('cf', p_cf, m_cf)):
                if task not in tp.ROBOMME_COUNTING and mm != 'none':
                    try:
                        C.join_items(C.split_items(mm, task, 'memory'), task, 'memory') == mm or \
                            out['problems'].append(('memory grammar', label, chunk, mm[:200]))
                    except ValueError as exc:
                        out['problems'].append(('memory grammar', label, chunk, str(exc)[:200]))
                if count is not None:
                    n = count(C.pm_prompt(instr, pp, mm))
                    max_tok = max(max_tok, n)
                    if n > 120:
                        out['problems'].append(('tokens', label, chunk, n))
            if (m_w != m or (p_cf, m_cf) != (p, m) or p_prem != p) and len(out.get('examples', [])) < 4:
                out.setdefault('examples', []).append({'chunk': chunk, 'true': [p, m], 'premature': p_prem,
                                                       'wref': m_w, 'cf': [p_cf, m_cf]})
            chunk += 1
        if i == len(actions):
            break
        obs, _, terminated, truncated, info = env.step(actions[i])
        ctx.update()
        ad.observe_step(i + 1)
        status = (info or {}).get('status')
        if bool(np.asarray(terminated).any()) or bool(np.asarray(truncated).any()):
            break
    out.update(replay_status=status, replay_steps=i + 1, recorded_steps=rec['steps'], field_mismatches=len(mismatch),
               first_mismatch=mismatch[0] if mismatch else None, stats=dict(stats), cf_kinds=sorted(cf_kinds),
               max_tokens=max_tok, adapter=ad.summary(cf_active=True))
    proxy = out['adapter']['proxy']
    role = (proxy.get('first') or {}).get('role')
    if rec['outcome'] == 'success' and task in rp.UNMASK + ('PickHighlight', 'VideoRepick', 'VideoPlaceButton',
                                                            'VideoPlaceOrder', 'InsertPeg', 'MoveCube'):
        if role != 'target':
            out['problems'].append(('success without a target first choice', role, proxy.get('first')))
    if rec['outcome'] == 'success' and task in rp.COUNTING and task != 'BinFill':
        press = proxy.get('press') or {}
        if press.get('done') != press.get('target'):
            out['problems'].append(('success with count != target', press))
    if len(cf_kinds) > 1:
        out['problems'].append(('cf kind changed within the episode', sorted(cf_kinds)))
    env.close()
    return out


def main():
    global BenchmarkEnvBuilder
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', default='all')
    ap.add_argument('--episodes', default='0,1')
    ap.add_argument('--run', default='w1-robomme-IPM-s0')
    ap.add_argument('--out', default='/tmp/w4p-dev/simcheck')
    a = ap.parse_args()
    R.install_render_backend('cpu')
    from robomme.env_record_wrapper import BenchmarkEnvBuilder as B
    BenchmarkEnvBuilder = B
    tasks = tp.ROBOMME_TASKS if a.tasks == 'all' else a.tasks.split(',')
    try:
        count = C.PaligemmaCounter(str(ROOT / 'cache/big_vision/paligemma_tokenizer.model'))
    except Exception:  # noqa: BLE001
        count = None
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for task in tasks:
        for ep in [int(x) for x in a.episodes.split(',')]:
            t0 = time.time()
            try:
                r = check_episode(task, ep, a.run, count)
            except Exception as exc:  # noqa: BLE001
                r = {'task': task, 'episode': ep, 'problems': [('exception', repr(exc)[:300])],
                     'traceback': traceback.format_exc()[-3000:]}
            r['wall_s'] = round(time.time() - t0, 1)
            results.append(r)
            (out_dir / ('%s-ep%03d.json' % (task, ep))).write_text(json.dumps(r, indent=1, default=str))
            print(json.dumps({k: r.get(k) for k in ('task', 'episode', 'recorded_outcome', 'replay_status',
                                                    'field_mismatches', 'stats', 'cf_kinds', 'max_tokens', 'problems',
                                                    'wall_s')}, default=str)[:1500], flush=True)
            first = ((r.get('adapter') or {}).get('proxy') or {})
            print('   proxy:', json.dumps({'first': first.get('first'), 'press': first.get('press'),
                                           'followed_cf': (r.get('adapter') or {}).get('followed_cf')},
                                          default=str)[:600], flush=True)
    bad = [(r['task'], r['episode']) for r in results if r.get('problems')]
    print(json.dumps({'episodes': len(results), 'with_problems': bad,
                      'replay_field_mismatch_episodes': [(r['task'], r['episode']) for r in results
                                                         if r.get('field_mismatches')]}))


if __name__ == '__main__':
    main()
