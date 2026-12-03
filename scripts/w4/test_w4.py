#!/usr/bin/env python3
"""CPU tests of the W4 training additions (dev host; Context-for-VLA 2026-10-03). Writes only below --work.

A  unit tests: drop_values == w1_data.stable_int; masks nested across p; rate; resumed decisions == full-run ones;
   W4Dataset items == W1Dataset items except the prompt of dropped samples (= the release 'I' entry); nocoord
   transform on every W1 RoboMME I+PM / I+M string; eval overlay consistent with w4_nocoord (slugs, fields,
   rendering, runner condition list).
B  train_w4.py --cpu-audit through a scratch local root (symlinks to the NAS releases, the W1 bundle's norm stats,
   the project code): field dropout RoboMME fresh, RoboMME resumed at 4999 (stream record from w1_data.stream_position),
   RoboCasa fresh; nocoord I+PM-nc fresh once the nocoord release exists. --skip-file-checks (file presence and frame
   counts are covered by the staging checks of the prepared runs).
Usage: test_w4.py --work /tmp/w4tv/test [--parts AB]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE.parent / 'w1', HERE):
    sys.path.insert(0, str(_p))
import w1_data as wd  # noqa: E402
import w4_data  # noqa: E402
import w4_nocoord  # noqa: E402

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
POLICY_PY = '/tmp/context-vla-runtime-20260918/policy/bin/python'
RELEASES = {'robomme': ROOT / 'datasets/w1-robomme-20260929', 'robocasa': ROOT / 'datasets/w1-robocasa-20260929'}
NC_RELEASE = ROOT / 'datasets/w4-robomme-nocoord-20261003'
W1_BUNDLE = ROOT / 'runs/w1-train-bundle'
RESULTS = []
AUDIT_WORKERS = 2


def check(name, ok, detail=None):
    RESULTS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    print(('PASS ' if ok else 'FAIL ') + name + ('' if detail is None else ' ' + json.dumps(detail, default=str)[:400]),
          flush=True)


def part_a():
    rng = random.Random(0)
    idx = [rng.randrange(0, 8_000_000) for _ in range(500)]
    for seed in (0, 1, 2):
        vals = [int(w4_data.drop_values(seed, i, 1)[0]) for i in idx]
        check('drop_values == stable_int (seed %d)' % seed,
              vals == [wd.stable_int(w4_data.DROPOUT_VERSION, seed, i) for i in idx])
    t3, t5 = w4_data.threshold_63(0.3), w4_data.threshold_63(0.5)
    v = w4_data.drop_values(0, 0, 200_000)
    m3, m5 = v < np.uint64(t3), v < np.uint64(t5)
    check('masks nested across p (p=0.3 subset of p=0.5)', bool(np.all(m5[m3])), {'n3': int(m3.sum()), 'n5': int(m5.sum())})
    for p, m in ((0.3, m3), (0.5, m5)):
        tol = 5 * (p * (1 - p) / len(m)) ** 0.5
        check('rate p=%.1f on 200k samples' % p, abs(m.mean() - p) <= tol, round(float(m.mean()), 5))
    rel = wd.EnvRelease(RELEASES['robomme'], 'robomme', RELEASES['robomme'])
    fd = w4_data.dropout_record(0.3, 1, 2000 * 256)
    full = w4_data.W4Dataset({'robomme': rel}, 'robomme', 'I+PM', 'd100', 1, 2000 * 256, 256, field_dropout=fd)
    resumed = w4_data.W4Dataset({'robomme': rel}, 'robomme', 'I+PM', 'd100', 1, 1000 * 256, 256, start_sample=1000 * 256,
                                field_dropout=fd)
    same = all(resumed.dropped(i) == full.dropped(1000 * 256 + i) and resumed.identity(i) == full.identity(1000 * 256 + i)
               for i in range(0, 1000 * 256, 997))
    check('resumed decisions and identities == full run', same)
    base = wd.W1Dataset({'robomme': rel}, 'robomme', 'I+PM', 'd100', 1, 2000 * 256, 256)
    picks = [i for i in range(400) if full.dropped(i)][:5] + [i for i in range(400) if not full.dropped(i)][:5]
    ok = True
    for i in picks:
        a, b = full[i], base[i]
        env, row = full.identity(i)
        ok &= a['env'] == b['env'] and np.array_equal(a['state'], b['state']) and np.array_equal(a['actions'], b['actions'])
        ok &= all(np.array_equal(a['images'][k], b['images'][k]) for k in b['images'])
        ok &= a['prompt'] == (rel.prompt('I', row) if full.dropped(i) else b['prompt'])
    check('W4Dataset == W1Dataset except dropped prompts (= I entry)', ok, {'items': len(picks)})
    check('fingerprint unchanged by dropout', wd.stream_fingerprint(full) == wd.stream_fingerprint(base))
    pm = json.loads((RELEASES['robomme'] / 'prompts-I+PM.json').read_text())
    bad = 0
    for s in pm:
        i, p_, m = w4_nocoord.split_pm(s)
        x = w4_nocoord.nocoord_prompt('I+PM-nc', i, p_, m)
        f = w4_nocoord.fields_of('I+PM-nc', x)
        bad += not (f['instruction'] == i and f['progress'] == p_ and not w4_nocoord.ANY_COORD.search(x)
                    and w4_nocoord.COORD_PHRASE.sub('', m) == f['memory'])
    check('nocoord transform on every W1 I+PM string', bad == 0, {'strings': len(pm)})
    # eval overlay vs w4_nocoord (each overlay file imported in a fresh process)
    ov = HERE / 'eval_overlay'
    code = ('import sys,json; sys.path[:0]=[%r,%r]; import w1_data as wd, w1_policy as wp, robomme_context as rc; '
            'print(json.dumps({"slugs":{c:wd.SLUGS.get(c) for c in %r}, "fields":{c:wp.FIELDS.get(c) for c in %r}, '
            '"all":[c for c in rc.ALL_CONDITIONS if c in %r], '
            '"render":rc.render_prompt("I+PM-nc","go","none","the red cube was hidden under the container now at <1, 2>"), '
            '"base":rc.render_prompt("I+PM","go","none","x"), "i":rc.render_prompt("I","go","none","x")}))'
            % (str(ov), str(HERE), list(w4_nocoord.NOCOORD), list(w4_nocoord.NOCOORD), list(w4_nocoord.NOCOORD)))
    r = subprocess.run([POLICY_PY, '-c', code], capture_output=True, text=True, timeout=300)
    got = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {'error': r.stderr[-500:]}
    check('overlay w1_data/w1_policy/robomme_context agree with w4_nocoord',
          got.get('slugs') == w4_nocoord.SLUGS and got.get('fields') == w4_nocoord.FIELDS
          and got.get('all') == list(w4_nocoord.NOCOORD)
          and got.get('render') == 'go\nprogress: none\nmemory: the red cube was hidden under the container'
          and got.get('base') == 'go\nprogress: none\nmemory: x' and got.get('i') == 'go', got)
    runner = (ov / 'robomme_eval_w1.py').read_text()
    check('overlay runner accepts the nocoord conditions', '"I+PM-nc", "I+M-nc",' in runner)
    r = subprocess.run([sys.executable, str(HERE / 'make_eval_overlay.py'), '--check'], capture_output=True, text=True)
    check('overlay == patch(live sources)', r.returncode == 0, r.stdout[-300:])


def scratch_root(work, env):
    root = work / ('local-%s' % env)
    if root.exists():
        shutil.rmtree(root)
    (root / 'norm').mkdir(parents=True)
    (root / 'norm' / 'norm').symlink_to(W1_BUNDLE / 'norm' / 'norm')
    (root / 'weights' / 'pi05_base' / 'params').mkdir(parents=True)
    (root / 'code').symlink_to(ROOT)
    return root


def cpu_audit(work, name, run, env, release_dir, data_dir, resume_step=None):
    root = scratch_root(work, name)
    (root / ('release-%s' % env)).symlink_to(release_dir)
    (root / ('data-%s' % env)).symlink_to(data_dir)
    run_dir = work / 'runs' / name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    (run_dir / 'run.json').write_text(json.dumps(run, indent=1))
    args = []
    if resume_step is not None:  # the stream record the save hook would have written at resume_step
        rels = {env: wd.EnvRelease(release_dir, env, data_dir)}
        full = wd.W1Dataset(rels, env, run['condition'], run['subset'], run['seed'], (run['steps'] + 1) * 256, 256)
        rec = wd.stream_position(full, resume_step)
        sdir = root / 'checkpoints' / ('pi05_w1_' + env) / name / 'stream'
        sdir.mkdir(parents=True)
        (sdir / ('%d.json' % resume_step)).write_text(json.dumps(rec))
        args = ['--resume-step', str(resume_step)]
    att = run_dir / 'attempts' / 'a1'
    env_vars = dict(os.environ, JAX_PLATFORMS='cpu', PYTHONDONTWRITEBYTECODE='1', OPENPI_DATA_HOME=str(ROOT / 'cache'),
                    WANDB_MODE='offline', WANDB_DIR=str(att),
                    PYTHONPATH=':'.join([str(ROOT / 'third_party/openpi/src'), str(ROOT / 'third_party/openpi/packages/openpi-client/src'),
                                         str(HERE), str(ROOT / 'scripts/w1'), str(ROOT / 'scripts')]))
    cmd = [POLICY_PY, '-u', str(HERE / 'train_w4.py'), '--run-json', str(run_dir / 'run.json'), '--local-root', str(root),
           '--attempt-dir', str(att), '--cpu-audit', '--audit-batch', '16', '--audit-workers', str(AUDIT_WORKERS),
           '--skip-file-checks'] + args
    t = time.time()
    r = subprocess.run(cmd, env=env_vars, capture_output=True, text=True, timeout=7200)
    (work / ('%s.log' % name)).write_text(r.stdout + r.stderr)
    w4 = json.loads((att / 'w4-precheck.json').read_text()) if (att / 'w4-precheck.json').exists() else None
    audit = json.loads((att / 'cpu-loader-audit.json').read_text()) if (att / 'cpu-loader-audit.json').exists() else None
    check('cpu audit %s' % name, r.returncode == 0 and w4 is not None and audit is not None,
          {'exit': r.returncode, 'seconds': round(time.time() - t), 'tail': (r.stdout + r.stderr)[-600:] if r.returncode else '',
           'w4': w4 and {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items()
                                                                  if kk in ('run_fraction', 'first_batches', 'prompts_checked',
                                                                            'tokens_first_4_batches', 'probes', 'max_tokens',
                                                                            'rows')})
                         for k, v in w4.items()},
           'first_prompts': audit and audit.get('first_prompts'), 'resume': audit and audit.get('resume')})
    return w4, audit


def base_run(env, condition, seed, p=None):
    w1 = json.loads((ROOT / 'runs' / ('w1-%s-%s-s%d' % (env, wd.SLUGS['I+PM' if p else w4_nocoord.NOCOORD.get(condition, {}).get('base', condition)], seed)) / 'run.json').read_text())
    run = {k: w1[k] for k in ('mode', 'subset', 'seed', 'steps', 'save_interval', 'batch_size', 'fsdp_devices', 'workers',
                              'init', 'loss_drop_factor', 'max_token_len', 'expected_stream_fingerprint')}
    run.update(run_id='w4test-%s-%s-s%d' % (env, condition, seed), condition=condition, config_name='pi05_w1_' + env,
               paths={'norm_root': 'norm/norm', 'weights': 'weights/pi05_base', '%s_release' % env: 'release-%s' % env,
                      '%s_data' % env: 'data-%s' % env}, w4={})
    if p is not None:
        run['field_dropout'] = w4_data.dropout_record(p, seed, (run['steps'] + 1) * run['batch_size'])
    return run


def part_b(work, cases):
    mme = RELEASES['robomme']
    if 'mme' in cases:
        cpu_audit(work, 'mme-drop30-s0', base_run('robomme', 'I+PM', 0, 0.3), 'robomme', mme, mme)
    if 'mme-resume' in cases:
        cpu_audit(work, 'mme-drop30-s0-resume4999', base_run('robomme', 'I+PM', 0, 0.3), 'robomme', mme, mme,
                  resume_step=4999)
    if 'rc' in cases:
        rc_rel = RELEASES['robocasa']
        rc_data = Path(json.loads((rc_rel / 'manifest.json').read_text())['data_root'])
        cpu_audit(work, 'rc-drop50-s1', base_run('robocasa', 'I+PM', 1, 0.5), 'robocasa', rc_rel, rc_data)
    if 'nc' in cases and NC_RELEASE.exists():
        run = base_run('robomme', 'I+PM-nc', 2)
        run['text_release_manifest_sha256'] = {'robomme': wd.sha_file(NC_RELEASE / 'manifest.json')}
        run['w4'] = {'base_release_manifest_sha256': wd.sha_file(mme / 'manifest.json')}
        cpu_audit(work, 'mme-ipmnc-s2', run, 'robomme', NC_RELEASE, mme)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--parts', default='AB')
    p.add_argument('--cases', default='mme,mme-resume,rc,nc', help='part B cases')
    p.add_argument('--audit-workers', type=int, default=2)
    a = p.parse_args()
    global AUDIT_WORKERS
    AUDIT_WORKERS = a.audit_workers
    a.work.mkdir(parents=True, exist_ok=True)
    t = time.time()
    if 'A' in a.parts:
        part_a()
    if 'B' in a.parts:
        part_b(a.work, a.cases.split(','))
    ok = all(r['ok'] for r in RESULTS)
    (a.work / 'test-report.json').write_text(json.dumps({'ok': ok, 'seconds': round(time.time() - t), 'checks': RESULTS},
                                                        indent=1, default=str) + '\n')
    print('W4_TEST_%s %d/%d (%ds)' % ('PASS' if ok else 'FAIL', sum(r['ok'] for r in RESULTS), len(RESULTS),
                                      time.time() - t), flush=True)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
