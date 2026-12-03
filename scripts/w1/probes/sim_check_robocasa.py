#!/usr/bin/env python3
"""RoboCasa simulator check of the probe adapter (dev host, OSMesa; no policy, no GPU).

For each task: builds the evaluation scene of episode e exactly as the runner does (gym.make + reset with the per-episode
seed), an EpisodeContext and the adapter on the REAL SceneSpec, then feeds the own-condition (I+PM final) recorded
fields of the same episode through wrong_referent and premature:
  * the scene matches the recorded one (scene fingerprint), so the object language is the one the text was made with;
  * wrong referent changes exactly one mention to another word of this scene and nothing else; how many non-'none'
    items contain a recognized mention (coverage);
  * premature claims the online subtask estimate ("picked X" / "put X in Y") with the generator's wording;
  * every corrupted prompt fits the length guard (fit_prompt, budget 152).
Usage (dev host, from $ROOT):
  source /tmp/context-vla-runtime-20260929/robocasa/env.sh; MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \\
  /tmp/context-vla-runtime-20260929/robocasa/venv/bin/python scripts/w1/probes/sim_check_robocasa.py
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import json
import re
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path[:0] = [str(HERE), str(ROOT / 'scripts/w1'), str(ROOT / 'scripts/phase0'),
                str(ROOT / 'envs/w1-sim-pylib-20260929/pylib')]
import text_probes as tp  # noqa: E402
import robocasa_probes as rp  # noqa: E402


def own_episode(run_id, task, ep):
    unit = json.loads((ROOT / 'runs/w1-eval/units' / ('%s_k29999_robocasa_own.json' % run_id)).read_text())
    osm = set(unit.get('osmesa_tasks', []))
    for s in unit['shards']:
        if task in s['tasks'] and ep in s['episodes'] and (task in osm) == (s.get('render') == 'osmesa'):
            return json.loads((ROOT / 'runs/w1-eval' / s['name'] / 'out/episodes' / task / ('ep%04d.json' % ep)).read_text())
    raise LookupError(task)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', default='PackIdenticalLunches,StoreLeftoversInBowl,LoadDishwasher,SeparateFreezerRack')
    ap.add_argument('--episode', type=int, default=0)
    ap.add_argument('--run', default='w1-robocasa-IPM-s0')
    a = ap.parse_args()
    import gymnasium as gym
    import robocasa  # noqa: F401
    import robocasa_obs as ro
    import robocasa_context as C
    tok = C.PromptTokenizer(str(ROOT / 'cache/big_vision/paligemma_tokenizer.model'))
    sys.path.insert(0, str(HERE))
    import robocasa_eval as RE  # the probe runner copy: scene_fingerprint
    allp = []
    for task in a.tasks.split(','):
        t0 = time.time()
        out = {'task': task, 'episode': a.episode, 'problems': []}
        try:
            rec = own_episode(a.run, task, a.episode)
            seed = ro.episode_seed(7, task, 'target', a.episode)
            env = gym.make('robocasa/%s' % task, split='target', seed=seed)
            obs, _ = env.reset(seed=seed)
            instr = str(obs[ro.PROMPT_KEY])
            fp = RE.scene_fingerprint(env, obs)
            out['scene_match'] = fp.get('ep_meta') == (rec.get('scene') or {}).get('ep_meta')
            out['instruction_match'] = instr.strip() == rec.get('instruction', '').strip()
            genv = env.unwrapped
            ctx = C.EpisodeContext(genv.env, instr)
            row = ctx.observe(genv.env)
            spec = tp.make_spec('wref-r100', 'I+PM')
            ad = rp.RobocasaProbeAdapter(C, ctx, task, a.episode, spec, ('progress', 'memory'))
            out['scene_words'] = {'objects': sorted(ad.obj_words.values()), 'fixtures': ad.fx_words[:12]}
            words = set(ad.obj_words.values()) | set(ad.fx_words)
            stats = collections.Counter()
            examples = []
            max_tok = 0
            for c, f in enumerate(rec['fields_per_chunk']):
                items = C.split_items(f['progress']) + C.split_items(f['memory'])
                stats['items'] += len(items)
                stats['items_with_mention'] += sum(1 for it in items if ad._find_mentions(it))
                p2, m2, d = ad.wrong_referent(f['progress'], f['memory'], tp.uniform('simcheck', task, c))
                if d.get('noop'):
                    stats['noop'] += 1
                    if (p2, m2) != (f['progress'], f['memory']):
                        out['problems'].append(('noop changed', c))
                    continue
                stats['changed'] += 1
                if d['to'] not in words or d['to'] == d['from']:
                    out['problems'].append(('replacement not a scene word', c, d))
                before = C.split_items(f[d['field']])
                after = C.split_items(p2 if d['field'] == 'progress' else m2)
                if len(before) != len(after) or [i for i, (x, y) in enumerate(zip(before, after)) if x != y] != [d['item']]:
                    out['problems'].append(('edit not exactly one item', c, d))
                text, info = C.fit_prompt('I+PM', instr, C.split_items(p2), C.split_items(m2), 152, tok)
                max_tok = max(max_tok, info['tokens'])
                if len(examples) < 3:
                    examples.append({'chunk': c, 'true': [f['progress'], f['memory']], 'wref': [p2, m2]})
            out.update(stats=dict(stats), examples=examples, max_tokens=max_tok)
            # premature with the real online subtask estimate at the reset state
            pspec = tp.make_spec('prem-r100', 'I+PM')
            ad2 = rp.RobocasaProbeAdapter(C, ctx, task, a.episode, pspec, ('progress', 'memory'))
            ad2.observe_step(row, False)
            p3, d3 = ad2.premature('none', 'none')
            out['premature_at_reset'] = {'stage': ad2.tracker.stage, 'tracker_text': ad2.tracker.text, 'claim': p3,
                                         'detail': d3}
            if ad2.tracker.stage == 'pick' and not re.match(r'^picked .+', p3):
                out['problems'].append(('premature pick claim', p3))
            env.close()
        except Exception as exc:  # noqa: BLE001
            out['problems'].append(('exception', repr(exc)[:300]))
            out['traceback'] = traceback.format_exc()[-2000:]
        out['wall_s'] = round(time.time() - t0, 1)
        allp += out['problems']
        print(json.dumps(out, default=str)[:2500], flush=True)
    print(json.dumps({'tasks': len(a.tasks.split(',')), 'problems': allp[:10]}))


if __name__ == '__main__':
    main()
