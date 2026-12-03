#!/usr/bin/env python3
"""No-weights check of the NEO-VLA W1 serving pipeline on one staged checkpoint (2026-11-09, Context-for-VLA;
the probe's section 2, in place of w1_policy_check.py / oft_policy_check.py). Writes --out (JSON) and exits 0 only if
every check passes. Nothing is loaded onto the GPU; the model is the stub.

  neo_w1_policy_check.py check --openpi-root <pin> --vlakit <code>/VLAKit --checkpoint <ckpt>/<step> \
      --run-json <ckpt>/run.json --step <step> --env robomme|robocasa --condition <served> --exec-steps 16 \
      --geometry <code>/neo_geometry --out <run>/policy-check.json

Checks: the run is a NEO-VLA run of this environment and of the served condition (own condition only, no probes); the
step holds state.pt (> 1 GB), meta.json (step = --step) and embodiments.json with the run's training directory and key;
(head, tail) = render_prompt(key, frame_ref, 20 Hz) split around the task is one of the step's trained prompt heads
(the Predictor refuses any other); the adapter (stub model) answers two episodes of two requests on the served
condition's field lines with [exec_steps, 8 | 12] finite actions (protocol, template audit of the bundle's w1_policy,
history, decoding shapes).
"""
import argparse
import json
import pathlib
import sys
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['check'])
    p.add_argument('--openpi-root', type=pathlib.Path, required=True)
    p.add_argument('--vlakit', type=pathlib.Path, default=HERE / 'VLAKit')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--run-json', required=True)
    p.add_argument('--step', type=int, required=True)
    p.add_argument('--env', choices=['robomme', 'robocasa'], required=True)
    p.add_argument('--condition', required=True)
    p.add_argument('--exec-steps', type=int, default=16)
    p.add_argument('--geometry', type=pathlib.Path, default=HERE / 'neo_geometry')
    p.add_argument('--donor-release', default=None)
    p.add_argument('--out', type=pathlib.Path, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(HERE))
    import serve_neo_w1_policy as S
    rec = {'at_unix': time.time(), 'checkpoint': a.checkpoint, 'env': a.env, 'condition': a.condition, 'checks': {},
           'problems': []}

    def check(name, ok, detail=None):
        rec['checks'][name] = {'ok': bool(ok), 'detail': detail}
        if not ok:
            rec['problems'].append('%s: %s' % (name, detail))

    try:
        step = pathlib.Path(a.checkpoint)
        state = step / 'state.pt'
        check('state.pt', state.is_file() and state.stat().st_size > (1 << 30),
              state.stat().st_size if state.is_file() else 'missing')
        meta = json.loads((step / 'meta.json').read_text())
        check('meta.json step', int(meta.get('step', -1)) == a.step, meta.get('step'))
        emb = json.loads((step / 'embodiments.json').read_text())
        args = S.parser().parse_args([
            '--openpi-root', str(a.openpi_root), '--vlakit', str(a.vlakit), '--checkpoint', a.checkpoint,
            '--run-json', a.run_json, '--step', str(a.step), '--env', a.env, '--condition', a.condition,
            '--exec-steps', str(a.exec_steps), '--geometry', str(a.geometry), '--port-file', '/dev/null',
            '--instance-id', 'policy-check', '--stub-model'] + (['--donor-release', a.donor_release]
                                                               if a.donor_release else []))
        S.setup_paths(args)
        import neo_w1_policy as W
        key, directory = W.KEY[a.env], W.DIRECTORY[a.env]
        check('embodiments.json directory', directory in (emb.get('datasets') or {}), sorted(emb.get('datasets') or {}))
        check('embodiments.json key', key in (emb.get('embodiments') or {}), sorted(emb.get('embodiments') or {}))
        adapter, identity, model, batcher, wp = S.build(args)
        heads = [tuple(map(str, h)) for h in ((emb.get('trained') or {}).get('keys', {}).get(key, {})
                                              .get('prompt_heads') or [])]
        check('prompt head trained', (adapter.head, adapter.tail) in heads,
              {'served_head_end': adapter.head[-80:], 'trained': [h[0][-80:] for h in heads]})
        run = json.loads(pathlib.Path(a.run_json).read_text())
        check('run id', (emb.get('trained') or {}).get('run') in (None, run.get('run_id'), (run.get('alias_of') or None)),
              {'trained_run': (emb.get('trained') or {}).get('run'), 'run_json': run.get('run_id'),
               'alias_of': run.get('alias_of')})
        record = S.warmup(adapter, model, batcher, wp, [])
        shapes = {tuple(c['actions']) for c in record['calls']}
        check('stub requests', len(record['calls']) == 4 and shapes == {(a.exec_steps, W.OUTPUT_DIM[a.env])},
              record['calls'])
        rec['identity'] = {k: identity.get(k) for k in ('protocol', 'eval_condition', 'action_horizon', 'exec_steps',
                                                       'output_action_dim', 'max_token_len', 'directory', 'embodiment',
                                                       'frame_ref', 'prompt_head_sha256', 'prompt_tail_sha256')}
    except BaseException as e:  # noqa: BLE001 -- recorded, the probe fails on the exit code
        rec['problems'].append('exception: %r' % (e,))
        rec['traceback'] = traceback.format_exc()[-3000:]
    rec['ok'] = not rec['problems']
    a.out.write_text(json.dumps(rec, indent=1, default=str) + '\n')
    print(json.dumps({'ok': rec['ok'], 'problems': rec['problems']}, default=str))
    sys.exit(0 if rec['ok'] else 1)


if __name__ == '__main__':
    main()
