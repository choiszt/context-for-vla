#!/usr/bin/env python3
"""CPU check of the P1 bundles' runner (Context-for-VLA, 2026-10-11): run with the LIBERO sim python (3.8), no sim/model.

For each runs/<base>-p1 bundle: extracts scripts/ from code.tar.gz into a temp dir, imports the bundle's
run_ladder_eval (and the family runner module, which reuses it), and checks on real current-state annotations
(runs/p1-probes/annotations-sample.json, dumped from the training corpus):
  * CONDITIONS = the old tuple (same order) + ladder_text_p1.CONDITIONS; the family runner's choices see them;
  * condition_text() of every OLD condition equals the base bundle's own condition_text() (same text, same code path);
  * condition_text() of every P1 condition equals ladder_text_p1.render() and passes its self-check;
  * the current-state producer is called for L5XS/L5XP/L5XH (source of run_episode).
  /tmp/context-vla-runtime-20260918/sim/bin/python scripts/p1/test_p1_runner_patch.py
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import importlib
import importlib.util
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
BUNDLES = {'lad0926-eval-bundle-v7': None, 'g16lad-eval-bundle-v1': 'groot/run_ladder_eval_groot.py',
           'hylad-eval-bundle-v1': 'hyvla/run_ladder_eval_hyvla.py', 'oftlad-eval-bundle-v1': 'oft/run_ladder_eval_oft.py'}
OLD = ('L0', 'L1', 'L2', 'L3', 'L4', 'L5', 'SWAP', 'L5S', 'L5N', 'L5X', 'PS', 'PL', 'PR', 'PI')
MEMBERS = ['scripts/run_ladder_eval.py', 'scripts/ladder_text.py', 'scripts/libero_conditions.py',
           'scripts/run_libero_condition_pilot.py']


def extract(archive, dest, members):
    subprocess.run(['tar', '-xzf', str(archive), '-C', str(dest)] + members, check=True)


def fresh_import(scripts_dir, names):
    for n in list(sys.modules):
        if n in ('run_ladder_eval', 'ladder_text', 'ladder_text_p1', 'libero_conditions', 'run_libero_condition_pilot',
                 'run_ladder_eval_groot', 'run_ladder_eval_hyvla', 'run_ladder_eval_oft'):
            del sys.modules[n]
    sys.path.insert(0, str(scripts_dir))
    try:
        return [importlib.import_module(n) for n in names]
    finally:
        sys.path.remove(str(scripts_dir))


def main():
    sample = json.loads((ROOT / 'runs/p1-probes/annotations-sample.json').read_text())
    report = {}
    for base, family_runner in BUNDLES.items():
        problems, checked = [], 0
        tmp = Path(tempfile.mkdtemp(prefix='p1-runner-test-'))
        try:
            old_dir, new_dir = tmp / 'old', tmp / 'new'
            old_dir.mkdir()
            new_dir.mkdir()
            extract(ROOT / 'runs' / base / 'code.tar.gz', old_dir, MEMBERS)
            members = MEMBERS + ['scripts/ladder_text_p1.py'] + (['scripts/' + family_runner] if family_runner else [])
            extract(ROOT / 'runs' / (base + '-p1') / 'code.tar.gz', new_dir, members)
            (old_rle,) = fresh_import(old_dir / 'scripts', ['run_ladder_eval'])
            old_text = {}
            for row in sample:
                for c in OLD:
                    old_text[(row['i'], c)] = old_rle.condition_text(c, row['instruction'], row['swap'], row['annotation'])
            names = ['run_ladder_eval', 'ladder_text_p1']
            mods = fresh_import(new_dir / 'scripts', names)
            rle, P = mods
            if family_runner:
                sys.path.insert(0, str(new_dir / 'scripts'))
                spec = importlib.util.spec_from_file_location('family_runner', str(new_dir / 'scripts' / family_runner))
                fam = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(fam)
                sys.path.remove(str(new_dir / 'scripts'))
                if fam.rle is not rle:
                    problems.append('family runner imported a different run_ladder_eval')
                if 'choices=rle.CONDITIONS' not in inspect.getsource(fam.main):
                    problems.append('family runner does not take its choices from rle.CONDITIONS')
            if tuple(rle.CONDITIONS[:len(OLD)]) != OLD or tuple(rle.CONDITIONS[len(OLD):]) != P.CONDITIONS:
                problems.append('CONDITIONS %s' % (rle.CONDITIONS,))
            src = inspect.getsource(rle.run_episode)
            if "('L4', 'L5', 'L5X') + ladder_text_p1.NEEDS_ANNOTATION" not in src:
                problems.append('producer branch not patched')
            for row in sample:
                for c in OLD:
                    if rle.condition_text(c, row['instruction'], row['swap'], row['annotation']) != old_text[(row['i'], c)]:
                        problems.append('old condition %s changed for %s' % (c, row['instruction']))
                    checked += 1
                for c in P.CONDITIONS:
                    t = rle.condition_text(c, row['instruction'], row['swap'], row['annotation'])
                    if t != P.render(c, row['instruction'], row['annotation']):
                        problems.append('p1 condition %s mismatch' % c)
                    checked += 1
        except Exception as error:  # noqa: BLE001
            problems.append(repr(error)[:400])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        report[base + '-p1'] = {'renders_checked': checked, 'problems': problems[:20], 'n_problems': len(problems)}
        print(json.dumps({base + '-p1': report[base + '-p1']}), flush=True)
    out = ROOT / 'runs/p1-probes/runner-patch-test-20261011.json'
    out.write_text(json.dumps({'python': sys.version, 'annotations': len(sample), 'bundles': report}, indent=1) + '\n')
    print('wrote', out)


if __name__ == '__main__':
    main()
