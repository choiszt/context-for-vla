#!/usr/bin/env python3
"""No-weights check of the W1 served pipeline against the training pipeline (CPU; also run inside eval jobs).

build-fixture (dev host, from the releases and the training bundle's norm stats):
    per environment, a few training rows as a runner would send them -- RoboMME: the 256x256 front/wrist frames
    (release JPEG decodes), 8-d state; RoboCasa: the three decoded video frames resized to 224 with openpi_client
    resize_with_pad (the runner's client-side step), 16-d state -- with the prompt of every condition (the base 5,
    wd.CONDITIONS, plus this env's --extra-conditions if given: W2-text, wave w2t, the project notes
    sec 20), plus what the TRAINING transforms make of the same row: SHA256 of every model input array (images,
    masks, normalized state, tokens + mask per condition), the normalized 10x32 action target and the raw 10-step
    action window. Also token counts of the longest and some random prompts of every condition, and a JPEG
    round-trip test vector. The fixture records which conditions it covers (envs.<env>.conditions); `check` reads
    that list back, so a v1/v2 fixture (no --extra-conditions, built before this key existed) still checks only
    the base 5, byte-identical to before.
check (dev host or eval job, on the staged checkpoint; the network is replaced by a stub):
    1. checkpoint norm stats = the ones the fixture was built with (per-env sha256), W1 normalization types;
    2. served model inputs of every fixture row are bit-identical to the training inputs (JPEG round trip off:
       fixture frames already carry the release's JPEG artifacts); tokens equal for every condition the fixture
       covers;
    3. outputs: a stub that returns the training target yields the raw action window (<= 1e-4), shape 10x8 | 10x12,
       through the full adapter (control block, audits, un-normalization, RoboMME joints added back);
    4. token counts of the fixture prompts through the served path (all <= 256; a 300-token prompt is refused);
    5. protocol: RoboMME reset/consecutive chunks/per-episode noise stream, RoboCasa noise = default_rng(seed)
       .standard_normal((10, 32)) (identical to phase-0 robocasa_obs.noise_array), template refusal, the
       wrong-context substitution when --donor-release is given;
    6. JPEG round trip on this host equals the fixture's (same cv2 encoder + PIL decoder as the release);
    7. parameter tree of the checkpoint (metadata only) = the W1 model's.
Writes a JSON report; exit 0 only if every check passes.
"""
import argparse
import copy
import hashlib
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import w1_data as wd  # noqa: E402


def sha(a):
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def input_hashes(inputs):
    out = {'state': sha(inputs['state']), 'tokens': sha(inputs['tokenized_prompt']),
           'token_mask': sha(inputs['tokenized_prompt_mask'])}
    for k, v in inputs['image'].items():
        out['image/' + k] = sha(v)
    for k, v in inputs['image_mask'].items():
        out['mask/' + k] = bool(v)
    return out


def client_resize(image):
    from openpi_client import image_tools
    return image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(image), 224, 224))


def request_images(env, images):
    if env == 'robomme':
        return {'observation/image': images['front'], 'observation/wrist_image': images['wrist']}
    return {'observation/image': client_resize(images['agentview_left']),
            'observation/wrist_image': client_resize(images['eye_in_hand']),
            'observation/right_image': client_resize(images['agentview_right'])}


def parse_extra_conditions(spec, envs):
    """'env=C1,C2,...;env2=C3,...' -> {env: [cond, ...]}; '' -> {} (default: byte-identical to before this option
    existed). W2-text (wave w2t, the project notes sec 20): lets the fixture -- and, through it,
    `check` -- also cover a release's stated extra per-env conditions, beyond the 5 W1/W2 ones. Stated explicitly by
    the caller (w1_eval_groups.py build_bundle), never guessed from the release manifest: RoboCasa's text-extension
    manifest lists all 7 new conditions even though only 5 were prepared as training runs (C/C+PM's RoboCasa offline
    text is not yet corrected to the same-generator rule, robocasa-setup.md sec 14)."""
    out = {}
    for part in (spec or '').split(';'):
        part = part.strip()
        if not part:
            continue
        env, sep, conds = part.partition('=')
        if not sep or env not in envs:
            raise SystemExit('--extra-conditions env %r not in --envs %s (got %r)' % (env, envs, part))
        out[env] = [c for c in conds.split(',') if c]
    return out


def build_fixture(a):
    import openpi.training.config as C
    import openpi.transforms as T
    import w1_policy as wp
    rows, arrays, out = [], {}, {'version': 'w1-policy-fixture-v1', 'at_unix': time.time(), 'envs': {}}
    lengths = sorted({int(x) for x in str(a.max_token_lens).split(',') if x}) or [wd.MAX_TOKEN_LEN]
    cfgs = {n: wp.model_config(n) for n in lengths}
    cfg = cfgs[lengths[-1]]
    extra_by_env = parse_extra_conditions(getattr(a, 'extra_conditions', ''), a.envs)
    for env in a.envs:
        conditions = list(wd.CONDITIONS) + extra_by_env.get(env, [])  # W2-text: base 5 + this env's extra, if any
        release = wd.EnvRelease(getattr(a, env + '_release'), env, getattr(a, env + '_data'))
        norm = wd.load_env_norm_stats(a.norm_root, env, a.subset)
        norm_file = pathlib.Path(a.norm_root) / wd.norm_dir_name(env, a.subset) / 'norm_stats.json'
        trainings = {n: T.compose([wd.W1Inputs({env: norm}, {env: wd.NORM_TYPES[env]}),
                                   *C.ModelTransformFactory()(c).inputs]) for n, c in cfgs.items()}
        training = trainings[lengths[-1]]
        ds = wd.W1Dataset({env: release}, env, 'I', a.subset, 0, 1000 * 256)
        picks = []
        for i in range(0, 1000 * 256, max(1, (1000 * 256) // a.rows)):
            picks.append(ds.identity(i)[1])
            if len(picks) == a.rows:
                break
        for k, row in enumerate(picks):
            state, actions = release.sample_arrays(row)
            images = release.images(row)
            req = request_images(env, images)
            prompts = {c: release.prompt(c, row) for c in conditions}
            expected, expected_by_len = {}, {}
            for c in conditions:
                # the training transform sees the 256x256 decoded frames (RoboCasa: resized inside ResizeImages)
                x = training({'env': env, 'images': dict(images), 'state': state, 'actions': actions, 'prompt': prompts[c]})
                expected[c] = input_hashes(x)
                if c == 'I':
                    target = np.asarray(x['actions'], np.float32)
                for n, t in trainings.items():  # one set of expectations per max_token_len a mode of this env uses
                    expected_by_len.setdefault(str(n), {})[c] = input_hashes(
                        t({'env': env, 'images': dict(images), 'state': state, 'actions': actions, 'prompt': prompts[c]}))
            name = '%s/%d' % (env, k)
            for key, value in req.items():
                arrays['%s/%s' % (name, key)] = value
            arrays[name + '/state'] = state
            arrays[name + '/target'] = target
            arrays[name + '/actions'] = actions
            episode = release.episodes[release.episode_index_of_row(row)]
            rows.append({'env': env, 'name': name, 'row': int(row), 'task': episode['task'], 'episode_id': episode['episode_id'],
                         'frame': int(row - episode['start']), 'prompts': prompts, 'expected': expected,
                'expected_by_len': expected_by_len,
                         'tokens': {c: wd.token_count(sp_tokenizer(), prompts[c]) for c in conditions}})
        samples = {}
        rng = np.random.default_rng(0)
        for c in conditions:
            strings, _ = release.prompts(c)
            counts = [wd.token_count(sp_tokenizer(), s) for s in strings]
            order = np.argsort(counts)[::-1]
            chosen = list(order[:16]) + list(rng.choice(len(strings), size=min(16, len(strings)), replace=False))
            samples[c] = [{'text': strings[i], 'tokens': counts[i]} for i in dict.fromkeys(int(j) for j in chosen)]
        out['envs'][env] = {'release': release.manifest.get('release'), 'norm_stats_sha256': wd.sha_file(norm_file),
                            'norm_stats': json.loads(norm_file.read_text())['norm_stats'],
                            'normalization': wd.NORM_TYPES[env], 'token_samples': samples,
                            'donor_task': rows[-1]['task'], 'conditions': conditions}
    test = np.asarray(arrays['%s/0/observation/image' % a.envs[0]])  # any frame: cv2/PIL portability vector
    arrays['jpeg/input'] = test
    out['jpeg'] = {'input_sha256': sha(test), 'output_sha256': sha(wp.jpeg_roundtrip(test)), 'quality': wp.JPEG_QUALITY}
    out['rows'] = rows
    np.savez_compressed(a.out.with_suffix('.npz'), **arrays)
    a.out.with_suffix('.json').write_text(json.dumps(out, indent=1, default=str) + '\n')
    return {'rows': len(rows), 'npz_bytes': a.out.with_suffix('.npz').stat().st_size}


_SP = {}


def sp_tokenizer():
    if 'sp' not in _SP:
        from openpi.models.tokenizer import PaligemmaTokenizer
        _SP['sp'] = PaligemmaTokenizer(wd.MAX_TOKEN_LEN)._tokenizer
    return _SP['sp']


def check(a):
    import w1_policy as wp
    import serve_w1_policy as serve
    report = {'checks': {}, 'env': a.env, 'checkpoint': str(a.checkpoint), 'at_unix': time.time()}
    ok = True

    def record(name, cond, detail=None):
        nonlocal ok
        report['checks'][name] = {'ok': bool(cond), 'detail': detail}
        ok &= bool(cond)
        print(('PASS ' if cond else 'FAIL ') + name + ('' if detail is None else ' ' + json.dumps(detail, default=str)[:300]),
              flush=True)

    fixture = json.loads(a.fixture.with_suffix('.json').read_text())
    arrays = np.load(a.fixture.with_suffix('.npz'))
    run = json.loads(a.run_json.read_text())
    envinfo = fixture['envs'][a.env]
    # the conditions this fixture actually covers (W2-text: base 5 + build-fixture's --extra-conditions, recorded
    # into the fixture itself); a fixture built before this key existed (every W1/W2 bundle, v1/v2) falls back to
    # the base 5, byte-identical to before
    conditions = envinfo.get('conditions', list(wd.CONDITIONS))
    # 1. norm stats of the checkpoint = the stats the fixture's training expectations were computed with
    norm, norm_info = wp.load_checkpoint_norm(a.checkpoint, run, a.env)
    record('norm_stats_match_fixture', _same_stats(norm, envinfo['norm_stats']),
           {'checkpoint_norm_sha256': norm_info['sha256'], 'fixture_norm_sha256': envinfo['norm_stats_sha256'],
            'normalization': wd.NORM_TYPES[a.env]})
    # served objects with a stub network; JPEG off for the bit-exactness rows (fixture frames are release decodes)
    args = argparse.Namespace(run_json=a.run_json, checkpoint=a.checkpoint, env=a.env, condition=run['condition'],
                              probe=None, donor_release=None, jpeg_quality=0, stub_model='fixture', step=a.step,
                              allow_truncation=False, instance_id='policy-check')
    adapter, identity = serve.build(args)
    pipeline = adapter.pipeline
    rows = [r for r in fixture['rows'] if r['env'] == a.env]
    exact, outputs = {}, []
    for r in rows:
        name = r['name']
        req = {k.split('/', 2)[2]: arrays[k] for k in arrays.files if k.startswith(name + '/observation')}
        state = arrays[name + '/state']
        for c in conditions:
            prompt = r['prompts'][c]
            got = input_hashes(pipeline.inputs(pipeline.raw_sample({**req, 'observation/state': state}, prompt, state)))
            want = r.get('expected_by_len', {}).get(str(adapter.max_token_len)) or (
                r['expected'] if adapter.max_token_len == wd.MAX_TOKEN_LEN else None)
            if want is None:
                raise SystemExit('fixture has no expectations for max_token_len %d (build it with --max-token-lens)'
                                 % adapter.max_token_len)
            exact[(name, c)] = got == want[c]
        # 3. outputs through the whole adapter: reset + infer with the run's condition
        target = arrays[name + '/target']
        adapter.model.fixture = lambda target=target: target
        adapter.condition = run['condition']
        control = ({'protocol': adapter.protocol, 'command': 'infer', 'episode_key': 'check-' + name, 'chunk_index': 0,
                    'task': r['task'], 'episode': 0, 'step': 0} if a.env == 'robomme' else
                   {'protocol': adapter.protocol, 'command': 'infer', 'episode_key': '%s|target|%d' % (r['task'], r['row']),
                    'chunk_index': 0, 'replan_steps': 5, 'noise_seed': r['row']})
        if a.env == 'robomme':
            adapter.infer({'_context_vla': {'protocol': adapter.protocol, 'command': 'reset', 'episode_key': 'check-' + name, 'seed': 1}})
        reply = adapter.infer({**req, 'observation/state': state, 'prompt': r['prompts'][run['condition']], '_context_vla': control})
        err = float(np.abs(np.asarray(reply['actions']) - arrays[name + '/actions']).max()) if 'actions' in reply else None
        outputs.append({'row': name, 'shape': list(np.asarray(reply.get('actions', np.zeros(0))).shape), 'max_abs_error': err,
                        'tokens': reply.get('context_audit', {}).get('tokens'), 'error': reply.get('error')})
    record('served_inputs_bit_identical_to_training', all(exact.values()),
           {'rows': len(rows), 'conditions': len(conditions), 'mismatches': [k for k, v in exact.items() if not v][:5]})
    record('outputs_unnormalize_to_raw_actions', all(o['error'] is None and o['max_abs_error'] is not None
                                                     and o['max_abs_error'] < 1e-4 and o['shape'] == [wd.HORIZON, wp.OUTPUT_DIM[a.env]]
                                                     for o in outputs), outputs[:3])
    # 4. token counts
    counts = []
    for c, samples in envinfo['token_samples'].items():
        adapter.condition = c
        for s in samples:
            audit = adapter.audit_prompt(s['text'])
            counts.append((audit['tokens'] == s['tokens'], audit['tokens']))
    adapter.condition = run['condition']
    long_prompt = r['prompts'][run['condition']].split('\n')
    long_prompt[0] = long_prompt[0] + ' pick' * 300
    refused = adapter.infer({**req, 'observation/state': state, 'prompt': '\n'.join(long_prompt), '_context_vla': dict(
        control, chunk_index=1 if a.env == 'robomme' else 0)})
    record('token_counts_equal_and_within_max_token_len', all(x for x, _ in counts) and max(n for _, n in counts) <= adapter.max_token_len,
           {'prompts': len(counts), 'max_tokens': max(n for _, n in counts)})
    record('overlong_prompt_refused', refused.get('error') == 'prompt_truncated', refused.get('error'))
    # 5. protocol and noise
    record('protocol', protocol_checks(adapter, req, state, r, run['condition']), identity.get('protocol'))
    if a.donor_release:
        donor = wp.Donor(a.donor_release, run['condition'])
        text, info = donor.apply(r['prompts'][run['condition']], r['task'], 7, 25)
        parsed, mine = wd.split_prompt(text), wd.split_prompt(r['prompts'][run['condition']])
        text2, info2 = donor.apply(r['prompts'][run['condition']], r['task'], 7, 25)
        record('wrong_context_substitution', parsed['instruction'] == mine['instruction'] and text == text2
               and parsed['order'] == wp.expected_fields(run['condition']) and info == info2
               and wd.token_count(sp_tokenizer(), text) <= adapter.max_token_len, info)
    # 6. JPEG round trip portability
    got = sha(wp.jpeg_roundtrip(arrays['jpeg/input']))
    record('jpeg_roundtrip_matches_fixture', got == fixture['jpeg']['output_sha256'], {'got': got[:16]})
    # 7. parameter tree (metadata only)
    if (pathlib.Path(a.checkpoint) / 'params' / '_METADATA').is_file():
        tree = param_tree_report(pathlib.Path(a.checkpoint) / 'params')
        record('param_tree', not tree['missing'] and not tree['extra'] and not tree['shape_mismatches'], tree)
    report['identity'] = identity
    report['status'] = 'passed' if ok else 'failed'
    a.out.write_text(json.dumps(report, indent=1, default=str) + '\n')
    return ok


def _same_stats(norm, ref):
    """Checkpoint NormStats (state/actions) equal the fixture's recorded values, including absent quantiles."""
    if set(norm) != set(ref):
        return False
    for key, stats in norm.items():
        for field in ('mean', 'std', 'q01', 'q99'):
            mine, theirs = getattr(stats, field), ref[key].get(field)
            if (mine is None) != (theirs is None):
                return False
            if mine is not None and not np.allclose(np.asarray(mine), np.asarray(theirs), rtol=0, atol=1e-6):
                return False
    return True


def protocol_checks(adapter, req, state, r, condition):
    import w1_policy as wp
    ctrl = {'protocol': adapter.protocol}
    prompt = r['prompts'][condition]
    adapter.model.stub = 'noise'
    element = {**req, 'observation/state': state, 'prompt': prompt}
    if adapter.env == 'robomme':
        def episode(key, seed, n):
            adapter.infer({'_context_vla': dict(ctrl, command='reset', episode_key=key, seed=seed)})
            return [np.asarray(adapter.infer({**element, '_context_vla': dict(ctrl, command='infer', episode_key=key,
                                                                               chunk_index=i, task=r['task'], episode=0,
                                                                               step=5 * i)})['actions']) for i in range(n)]
        a1, b1 = episode('A', 11, 2), episode('B', 11, 2)
        c1 = episode('C', 12, 1)
        same = all(np.array_equal(x, y) for x, y in zip(a1, b1)) and not np.array_equal(a1[0], c1[0])
        adapter.infer({'_context_vla': dict(ctrl, command='reset', episode_key='D', seed=1)})
        try:
            adapter.infer({**element, '_context_vla': dict(ctrl, command='infer', episode_key='D', chunk_index=1, task='x',
                                                           episode=0, step=0)})
            order = False
        except ValueError:
            order = True
        ok = same and order
    else:
        reply = adapter.infer({'_context_vla': dict(ctrl, command='reset', episode_key='T|target|1')})
        ack = bool(reply.get('context_audit', {}).get('reset'))
        out = adapter.infer({**element, '_context_vla': dict(ctrl, command='infer', episode_key='T|target|1', chunk_index=0,
                                                             replan_steps=5, noise_seed=123)})
        expect = adapter.pipeline.outputs(wp.robocasa_noise(123), state)
        same = np.allclose(out['actions'], expect, atol=1e-5)
        here = pathlib.Path(__file__).resolve().parent  # staged copy next to this file (workers) or scripts/phase0
        phase0 = next((p for p in (here / 'robocasa_obs.py', here.parent / 'phase0' / 'robocasa_obs.py') if p.is_file()),
                      here / 'robocasa_obs.py')
        equal_phase0 = True
        if phase0.is_file():
            sys.path.insert(0, str(phase0.parent))
            import robocasa_obs as ro
            equal_phase0 = np.array_equal(ro.noise_array(123, horizon=wd.HORIZON), wp.robocasa_noise(123))
        try:
            adapter.infer({**element, '_context_vla': dict(ctrl, command='infer', episode_key='T|target|1', chunk_index=1,
                                                           replan_steps=5)})
            seeded = False
        except ValueError:
            seeded = True
        ok = ack and same and equal_phase0 and seeded
    plain = False
    try:
        adapter.infer(dict(element))
    except ValueError:
        plain = True
    wrong_template = adapter.infer({**element, 'prompt': prompt.split('\n')[0] + '\nextra: line', '_context_vla': dict(
        ctrl, command='infer', episode_key='T|target|1' if adapter.env == 'robocasa' else 'A', chunk_index=2,
        replan_steps=5, noise_seed=1, task='x', episode=0, step=0)})
    adapter.model.stub = 'fixture'
    return ok and plain and wrong_template.get('error') == 'prompt_template'


def param_tree_report(params_dir):
    import flax.nnx as nnx
    import jax
    import orbax.checkpoint as ocp
    import w1_policy as wp

    def flat(tree):
        return {tuple(str(getattr(k, 'key', getattr(k, 'idx', k))) for k in path): leaf
                for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]}

    model = nnx.eval_shape(wp.model_config().create, jax.random.key(0))
    expected = flat(nnx.split(model)[1].to_pure_dict())
    with ocp.PyTreeCheckpointer() as ckptr:
        found = flat(ckptr.metadata(str(params_dir.resolve()))['params'])
    if found and all(k[-1] == 'value' for k in found):
        found = {k[:-1]: v for k, v in found.items()}
    return {'arrays': len(expected), 'missing': ['/'.join(k) for k in expected if k not in found][:5],
            'extra': ['/'.join(k) for k in found if k not in expected][:5],
            'shape_mismatches': ['/'.join(k) for k in expected if k in found and tuple(expected[k].shape) != tuple(found[k].shape)][:5]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build-fixture')
    b.add_argument('--envs', default='robomme,robocasa', help='environments to build rows for')
    b.add_argument('--max-token-lens', default='', help='comma list: expectations per max_token_len (per mode)')
    b.add_argument('--robomme-release', type=pathlib.Path)
    b.add_argument('--robomme-data', type=pathlib.Path)
    b.add_argument('--robocasa-release', type=pathlib.Path)
    b.add_argument('--robocasa-data', type=pathlib.Path)
    b.add_argument('--norm-root', type=pathlib.Path, required=True, help='training bundle norm root (norm/norm)')
    b.add_argument('--subset', default='d100')
    b.add_argument('--rows', type=int, default=6)
    b.add_argument('--extra-conditions', default='', help="'env=C1,C2,...[;env2=C3,...]': extra per-env conditions "
                   "the fixture also covers, beyond CONDITIONS (W2-text, wave w2t); default '' is byte-identical "
                   "to before this option existed")
    b.add_argument('--out', type=pathlib.Path, required=True, help='fixture path stem (.json + .npz)')
    c = sub.add_parser('check')
    c.add_argument('--checkpoint', type=pathlib.Path, required=True)
    c.add_argument('--run-json', type=pathlib.Path, required=True)
    c.add_argument('--step', type=int)
    c.add_argument('--env', choices=list(wd.ENVS), required=True)
    c.add_argument('--fixture', type=pathlib.Path, required=True)
    c.add_argument('--donor-release', type=pathlib.Path)
    c.add_argument('--out', type=pathlib.Path, required=True)
    for q in (b, c):
        q.add_argument('--openpi-root', type=pathlib.Path, required=True)
    a = p.parse_args()
    root = a.openpi_root.resolve()
    for extra in (root / 'packages/openpi-client/src', root / 'src', HERE):
        sys.path.insert(0, str(extra))
    if a.cmd == 'build-fixture':
        a.envs = [e for e in wd.ENVS if e in a.envs.split(',')]
        missing = [e for e in a.envs if getattr(a, e + '_release') is None]
        if not a.envs or missing:
            p.error('build-fixture needs --<env>-release for every env in --envs (missing: %s)' % missing)
        for env in a.envs:
            if getattr(a, env + '_data') is None:
                manifest = json.loads((getattr(a, env + '_release') / 'manifest.json').read_text())
                setattr(a, env + '_data', pathlib.Path(manifest.get('data_root') or getattr(a, env + '_release')))
        print(json.dumps(build_fixture(a)))
        return 0
    ok = check(a)
    print('W1_POLICY_CHECK_%s' % ('PASS' if ok else 'FAIL'), flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
