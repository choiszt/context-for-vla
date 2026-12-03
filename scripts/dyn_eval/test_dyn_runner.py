#!/usr/bin/env python3
"""CPU checks of the dyn1 LIBERO runner, text module and probes (Context-for-VLA, 2026-10-26); no simulator, no model.
Run with the LIBERO sim python (3.8), as scripts/p1/test_p1_runner_patch.py:
  /tmp/context-vla-runtime-20260918/sim/bin/python scripts/dyn_eval/test_dyn_runner.py [--built] [--report R]

For each family's v5 eval bundle runs/<base> (the bundles every v5 LIBERO evaluation ran) the old scripts come from its
code.tar.gz; the new ones from scripts/dyn_eval/ (default) or, with --built, from the built runs/<base>-dyn1. Checks:
  runner      CONDITIONS = the v5 tuple + the eight dyn1 conditions in order; the family runner (run_ladder_eval_<f>.py
              of that bundle) imports the new module and takes its choices from rle.CONDITIONS; condition_text() of every
              old condition equals the v5 runner's on 200 corpus annotations (runs/p1-probes/annotations-sample.json);
              GSWAP returns its swap instruction;
  text        every render of every level and render_false_state equal to the release's ladder_text on the samples;
              name() equal on every NAMES / OVERRIDES entity, never raising elsewhere (unmapped recorded), every scene
              object of the 40 tasks mapped without the label fallback; check_goal_identity accepts the table and
              rejects a swapped argument, a changed predicate, a dropped goal and a reordering; check_annotation with
              goal_state accepts the samples and rejects foreign entities;
  probes      split_l5 / join_l5 round trip and L5Z structure on every L5 string of datasets/ladder-20260926-v5;
              EpisodeProbe: stale source steps (frame 0 before step 50) and equality flags, one-field replacement and its
              equality flag, L5XV = render_false_state, donor lookups on the shipped library (differing fields,
              nearest normalized time, fallback when the nearest equals the current frame, deterministic);
  swap table  every libero_goal (task, init 0-19) target is another libero_goal task, valid, with a reachable goal.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import importlib
import importlib.util
import inspect
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
HERE = Path(__file__).resolve().parent
BASES = {'lad0926-eval-bundle-v7-u1-v5': None, 'g16lad-eval-bundle-v1-u1-v5': 'groot/run_ladder_eval_groot.py',
         'hylad-eval-bundle-v1-u1-v5': 'hyvla/run_ladder_eval_hyvla.py',
         'oftlad-eval-bundle-v1-u1-v5': 'oft/run_ladder_eval_oft.py',
         'xvlad-eval-bundle-v1-u1-v5': 'xvla/run_ladder_eval_xvla.py'}
OLD_MEMBERS = ['scripts/run_ladder_eval.py', 'scripts/ladder_text.py', 'scripts/libero_conditions.py',
               'scripts/run_libero_condition_pilot.py', 'scripts/posttrain_context.py', 'scripts/w8_libero_obs.py',
               'scripts/w8_libero_state.py', 'scripts/w8_libero_text.py']
FORMATS_MODULE = ROOT / 'scripts/w8/libero/ladder_text_formats.py'
FORMATS_OVERLAY = ROOT / 'scripts/w8/libero/eval_overlay_formats/run_ladder_eval.py'
FORMATS_RELEASE = ROOT / 'datasets/ladder-20260926-v6-formats'
NEW_FILES = {'scripts/run_ladder_eval.py': 'run_ladder_eval_dyn1.py', 'scripts/ladder_text.py': 'ladder_text_dyn1.py',
             'scripts/libero_dyn_probes.py': 'libero_dyn_probes.py',
             'scripts/libero_sim_annotations.py': 'libero_sim_annotations.py',
             'scripts/dyn_assets/donor-library-v1.json.gz': 'assets/donor-library-v1.json.gz',
             'scripts/dyn_assets/goal-swap-pairs-v1.json': 'assets/goal-swap-pairs-v1.json',
             'scripts/ladder_text_formats.py': str(FORMATS_MODULE)}
NEW_CONDITIONS = (('L5J', 'L5B', 'L3J', 'L3B') + tuple('L5' + f + k for f in ('', 'J', 'B')
                                                      for k in ('W', 'T', 'FS', 'FP', 'FH', 'XV', 'Z'))
                  + ('GSWAP', 'GSWAPJ', 'GSWAPB'))
MODULES = ('run_ladder_eval', 'ladder_text', 'libero_conditions', 'run_libero_condition_pilot', 'posttrain_context',
           'w8_libero_obs', 'w8_libero_state', 'w8_libero_text', 'libero_dyn_probes', 'libero_sim_annotations',
           'ladder_text_formats', 'family_runner')
SCENE_OBJECTS = ['akita_black_bowl_1', 'akita_black_bowl_2', 'alphabet_soup_1', 'basket_1', 'bbq_sauce_1',
                 'black_book_1', 'butter_1', 'chefmate_8_frypan_1', 'chocolate_pudding_1', 'cookies_1', 'cream_cheese_1',
                 'desk_caddy_1', 'flat_stove_1', 'floor', 'glazed_rim_porcelain_ramekin_1', 'ketchup_1', 'kitchen_table',
                 'living_room_table', 'main_table', 'microwave_1', 'milk_1', 'moka_pot_1', 'moka_pot_2',
                 'orange_juice_1', 'plate_1', 'plate_2', 'porcelain_mug_1', 'red_coffee_mug_1', 'salad_dressing_1',
                 'study_table', 'tomato_sauce_1', 'white_cabinet_1', 'white_yellow_mug_1', 'wine_bottle_1',
                 'wine_rack_1', 'wooden_cabinet_1']  # BDDL :objects / :fixtures of the 40 tasks (dyn1 scene survey)
RESULTS = []


def record(name, ok, detail=None):
    RESULTS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    print(('PASS ' if ok else 'FAIL ') + name + ('' if detail is None else ' :: %s' % str(detail)[:400]), flush=True)


def fresh_import(scripts_dir, names):
    for n in list(sys.modules):
        if n in MODULES:
            del sys.modules[n]
    sys.path.insert(0, str(scripts_dir))
    try:
        return [importlib.import_module(n) for n in names]
    finally:
        sys.path.remove(str(scripts_dir))


def family_runner(scripts_dir, rel):
    sys.path.insert(0, str(scripts_dir))
    try:
        spec = importlib.util.spec_from_file_location('family_runner', str(scripts_dir / rel))
        fam = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fam)
        return fam
    finally:
        sys.path.remove(str(scripts_dir))


def check_bundle(base, rel, built, sample, l5_strings):
    tmp = Path(tempfile.mkdtemp(prefix='dyn1-runner-test-'))
    try:
        old_dir, new_dir = tmp / 'old', tmp / 'new'
        old_dir.mkdir()
        new_dir.mkdir()
        members = OLD_MEMBERS + (['scripts/' + rel] if rel else [])
        subprocess.run(['tar', '-xzf', str(ROOT / 'runs' / base / 'code.tar.gz'), '-C', str(old_dir)] + members, check=True)
        if built:
            subprocess.run(['tar', '-xzf', str(ROOT / 'runs' / (base + '-dyn1') / 'code.tar.gz'), '-C', str(new_dir)]
                           + members + [m for m in NEW_FILES if m not in members], check=True)
        else:
            shutil.copytree(old_dir / 'scripts', new_dir / 'scripts')
            (new_dir / 'scripts/dyn_assets').mkdir()
            for dest, src in NEW_FILES.items():
                shutil.copyfile(HERE / src, new_dir / dest)  # an absolute src stays absolute
        old_rle, old_lt = fresh_import(old_dir / 'scripts', ['run_ladder_eval', 'ladder_text'])
        old_text = {}
        for row in sample:
            for c in old_rle.CONDITIONS:
                ann = dict(row['annotation'], eef_pos=row['annotation'].get('eef_pos', [0.0, 0.0, 1.0]))
                try:
                    old_text[(row['i'], c)] = old_rle.condition_text(c, row['instruction'], row['swap'], ann)
                except Exception as error:
                    old_text[(row['i'], c)] = 'error:%s' % type(error).__name__
        old_renders = {}
        for row in sample:
            for lv in old_lt.LEVELS:
                try:
                    old_renders[(row['i'], lv)] = old_lt.render(lv, row['instruction'], dict(
                        row['annotation'], eef_pos=[0.0, 0.0, 1.0]))
                except Exception as error:
                    old_renders[(row['i'], lv)] = 'error:%s' % type(error).__name__
        old_names = {(ins, e): old_lt.name(ins, e) for ins in old_lt.TASKS for e in
                     list(old_lt.NAMES) + list(old_lt.OVERRIDES.get(ins, {}))}
        rle, lt, probes = fresh_import(new_dir / 'scripts', ['run_ladder_eval', 'ladder_text', 'libero_dyn_probes'])
        tag = base
        record('%s: CONDITIONS = v5 tuple + dyn1 conditions' % tag,
               tuple(rle.CONDITIONS) == tuple(old_rle.CONDITIONS) + NEW_CONDITIONS, rle.CONDITIONS)
        if rel:
            fam = family_runner(new_dir / 'scripts', rel)
            record('%s: family runner imports the dyn1 run_ladder_eval' % tag, fam.rle is rle)
            record('%s: family runner choices come from rle.CONDITIONS' % tag,
                   'choices=rle.CONDITIONS' in inspect.getsource(fam.main))
        bad = []
        for row in sample:
            ann = dict(row['annotation'], eef_pos=row['annotation'].get('eef_pos', [0.0, 0.0, 1.0]))
            for c in old_rle.CONDITIONS:
                try:
                    got = rle.condition_text(c, row['instruction'], row['swap'], ann)
                except Exception as error:
                    got = 'error:%s' % type(error).__name__
                if got != old_text[(row['i'], c)]:
                    bad.append((row['i'], c))
            if rle.condition_text('GSWAP', row['instruction'], 'other text', ann) != 'other text':
                bad.append((row['i'], 'GSWAP'))
        record('%s: condition_text of every v5 condition unchanged (%d samples x %d)' % (tag, len(sample),
               len(old_rle.CONDITIONS)), not bad, bad[:10])
        if base != 'lad0926-eval-bundle-v7-u1-v5':
            return
        check_formats_overlay(rle, old_dir, sample)
        # ---- text module (once)
        bad = []
        for (i, lv), want in old_renders.items():
            row = sample_by_i(sample)[i]
            try:
                got = lt.render(lv, row['instruction'], dict(row['annotation'], eef_pos=[0.0, 0.0, 1.0]))
            except Exception as error:
                got = 'error:%s' % type(error).__name__
            if got != want:
                bad.append((i, lv))
        record('ladder_text dyn1: every level renders as the release\'s (%d)' % len(old_renders), not bad, bad[:5])
        bad = [row['i'] for row in sample if lt.render_false_state(row['instruction'], row['annotation'])
               != old_lt.render_false_state(row['instruction'], row['annotation'])]
        record('ladder_text dyn1: render_false_state unchanged', not bad, bad[:5])
        bad = [k for k, v in old_names.items() if lt.name(*k) != v]
        record('ladder_text dyn1: name() unchanged on NAMES / OVERRIDES (%d)' % len(old_names), not bad, bad[:5])
        fm = fresh_import(new_dir / 'scripts', ['ladder_text_formats'])[0]
        lt = sys.modules['ladder_text']
        lt.UNMAPPED.clear()
        bad = [(ins, e) for ins in lt.TASKS for e in SCENE_OBJECTS if lt.name(ins, e) != fm.name(ins, e)]
        record('ladder_text dyn1: name() = ladder_text_formats.name() on every scene object / fixture of the 40 tasks',
               not bad, bad[:5])
        record('ladder_text dyn1: objects named by the fallback are recorded', set(lt.UNMAPPED) == {
            e for e in SCENE_OBJECTS if e not in lt.NAMES and e not in lt.SCENE_NAMES}, sorted(lt.UNMAPPED))
        fallback = lt.name('put the bowl on the plate', 'glazed_purple_vase_3')
        record('ladder_text dyn1: unknown object -> fallback name, recorded',
               fallback == 'the glazed purple vase 3' and 'glazed_purple_vase_3' in lt.UNMAPPED, fallback)
        rle, lt, probes = fresh_import(new_dir / 'scripts', ['run_ladder_eval', 'ladder_text', 'libero_dyn_probes'])
        try:
            old_lt.name('put the bowl on the plate', 'cookies_1')
            raised = False
        except KeyError:
            raised = True
        record('release ladder_text raises KeyError on a distractor (the crash dyn1 removes)', raised)
        ok, rejected = 0, 0
        for ins, (_, _, _, goals) in lt.TASKS.items():
            lt.check_goal_identity(ins, [[g[0].capitalize()] + list(g[1:]) for g in goals])
            ok += 1
            variants = [[list(g) for g in goals[:-1]] if len(goals) > 1 else [],
                        [[('close' if g[0] != 'close' else 'open')] + list(g[1:]) for g in goals]]
            if any(len(g) == 3 for g in goals):
                variants.append([[g[0], g[2], g[1]] if len(g) == 3 else list(g) for g in goals])
            if len(goals) > 1:
                variants.append([list(g) for g in reversed(goals)])
            for v in variants:
                try:
                    lt.check_goal_identity(ins, v)
                except ValueError:
                    rejected += 1
                    continue
                record('goal identity accepted a wrong goal for %r: %r' % (ins, v), False)
        record('check_goal_identity: 40 tables accepted, every altered goal rejected (%d)' % rejected, ok == 40)
        bad = []
        for row in sample:
            goal_state = [list(g) for g in lt.TASKS[row['instruction']][3]]
            try:
                lt.check_annotation(row['instruction'], row['annotation'], goal_state)
            except ValueError as error:
                bad.append((row['i'], str(error)[:80]))
            foreign = dict(row['annotation'], world_xyz=dict(row['annotation']['world_xyz'], cookies_1=[0, 0, 0]))
            try:
                lt.check_annotation(row['instruction'], foreign, goal_state)
                bad.append((row['i'], 'foreign entity accepted'))
            except ValueError:
                pass
        record('check_annotation(goal_state): samples accepted, foreign entities rejected', not bad, bad[:5])
        check_probes(probes, lt, sample, l5_strings)
        check_format_probes(probes, sys.modules['ladder_text_formats'], lt, sample)
        check_swap_table(rle, lt)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


_BY_I = {}


def sample_by_i(sample):
    if not _BY_I:
        _BY_I.update({row['i']: row for row in sample})
    return _BY_I


def check_probes(P, lt, sample, l5_strings):
    bad = []
    for ins, s in l5_strings:
        f = P.split_l5(s, ins)
        if P.join_l5(ins, *f) != s:
            bad.append(s)
        z = P.none_text(s, ins)
        zf = P.split_l5(z, ins)
        if len(zf[0].split('; ')) != len(f[0].split('; ')) or set(zf[0].split('; ')) != {'none'}:
            bad.append(('scene', s))
        if set(zf[2].split(', ')) != {'none'} or (f[2] != 'nothing' and len(zf[2].split(', ')) != len(f[2].split(', '))):
            bad.append(('holding', s))
    record('split / join round trip and L5Z structure on every v5 L5 string (%d)' % len(l5_strings), not bad, bad[:3])
    lib = P.library()
    ins = 'put the black bowl in the bottom drawer of the cabinet and close it'
    texts = [P.join_l5(ins, *lib.fields(ids)) for ids in lib.tasks[ins]['demos'][0]['fields']]
    # stale: frame 0 before step 50, then step - 50; equality flags
    pr = P.EpisodeProbe('L5T', ins)
    calls = []
    for t in range(0, min(len(texts), 120)):
        pr.history[t], pr.plain = texts[t], texts[t]  # = record(t, annotation) for a frame with this correct text
        if t % 5 == 0:
            text, info = pr.serve(t, None)
            calls.append((t, info['source_step'], text == texts[max(0, t - 50)], info['equal'] == (text == texts[t])))
        pr.compare(t)
    record('L5T: source step max(0, t - 50), text of that frame, equality flag',
           all(src == max(0, t - 50) and same and flag for t, src, same, flag in calls), calls[:4])
    s = pr.summary()
    record('L5T summary counts', s['calls'] == len(calls) and s['frames'] == min(len(texts), 120)
           and s['stale_equal_steps'] == [c['step'] for c in pr.calls if c['equal']], {k: s[k] for k in (
               'calls', 'calls_differ', 'frames', 'frames_differ')})
    # donor probes
    rng = random.Random(0)
    bad, fallbacks = [], 0
    for ins in sorted(lib.tasks):
        demo = lib.tasks[ins]['demos'][0]
        for k in sorted(rng.sample(range(demo['frames']), min(8, demo['frames']))):
            cur = lib.fields(demo['fields'][k])
            correct = P.join_l5(ins, *cur)
            for c in ('L5W', 'L5FS', 'L5FP', 'L5FH'):
                pr = P.EpisodeProbe(c, ins)
                pr.history[k], pr.plain = correct, correct
                text, info = pr.serve(k, None)
                d = info['donor']
                if d is None:
                    bad.append((ins, k, c, 'no donor'))
                    continue
                df = lib.fields(lib.tasks[ins]['demos'][[x['episode_index'] for x in lib.tasks[ins]['demos']]
                                                       .index(d['episode_index'])]['fields'][d['frame']])
                if c == 'L5W' and text != P.join_l5(ins, *df):
                    bad.append((ins, k, c, 'text is not the donor frame'))
                if c in P.ONE_FIELD:
                    i = P.ONE_FIELD[c]
                    want = list(cur)
                    want[i] = df[i]
                    if text != P.join_l5(ins, *want) or info['replacement_equal'] != (df[i] == cur[i]) \
                            or info['equal'] != (text == correct):
                        bad.append((ins, k, c, 'one-field replacement'))
                if not set(d['differs']) or any((df[j] != cur[j]) != (P.FIELDS[j] in d['differs']) for j in range(3)):
                    bad.append((ins, k, c, 'differs'))
                fallbacks += d['skipped'] > 0
                again = P.EpisodeProbe(c, ins)
                again.history[k], again.plain = correct, correct
                if again.serve(k, None)[0] != text:
                    bad.append((ins, k, c, 'not deterministic'))
            # the nearest candidate: no other candidate is strictly nearer and differing
            tau = k / float(lib.t_ref(ins))
            d = lib.lookup(ins, tau, cur)
            taus, groups = lib.index(ins)
            nearer = [t for t in taus if abs(t - tau) < d['delta_tau'] - 1e-12]
            for t in nearer:
                for _, _, ids in groups[taus.index(t)]:
                    if lib.fields(ids) != tuple(cur):
                        bad.append((ins, k, 'a nearer differing frame exists'))
    record('donor probes on the shipped library (40 tasks x 8 frames x 4 probes): donor text, one-field '
           'replacement, differing fields, determinism, nearest normalized time', not bad, bad[:5])
    record('donor lookups that needed the fallback (nearest frame equal to the current one)', True, fallbacks)
    bad = []
    for row in sample:
        pr = P.EpisodeProbe('L5XV', row['instruction'])
        correct = pr.record(0, row['annotation'])
        if correct != lt.render('L5', row['instruction'], row['annotation']) or \
                pr.serve(0, row['annotation'])[0] != lt.render_false_state(row['instruction'], row['annotation']):
            bad.append(row['i'])
        pz = P.EpisodeProbe('L5Z', row['instruction'])
        pz.record(0, row['annotation'])
        if pz.serve(0, row['annotation'])[0] != P.none_text(correct, row['instruction']):
            bad.append(row['i'])
    record('L5XV = render_false_state, L5Z = none_text of the frame\'s own L5 (record renders the v5 L5)', not bad,
           bad[:5])


def check_formats_overlay(rle, old_dir, sample):
    """condition_text of L5J / L5B / L3J / L3B = the formats overlay runner's (scripts/w8/libero/eval_overlay_formats)."""
    tmp = Path(tempfile.mkdtemp(prefix='dyn1-fmt-overlay-'))
    try:
        shutil.copytree(old_dir / 'scripts', tmp / 'scripts')
        shutil.copyfile(FORMATS_OVERLAY, tmp / 'scripts/run_ladder_eval.py')
        shutil.copyfile(FORMATS_MODULE, tmp / 'scripts/ladder_text_formats.py')
        saved = {n: sys.modules.get(n) for n in MODULES}
        (ov,) = fresh_import(tmp / 'scripts', ['run_ladder_eval'])
        bad = []
        for row in sample:
            for c in ('L5J', 'L5B', 'L3J', 'L3B'):
                if ov.condition_text(c, row['instruction'], row['swap'], row['annotation']) != \
                        rle.condition_text(c, row['instruction'], row['swap'], row['annotation']):
                    bad.append((row['i'], c))
        record('formats levels: dyn1 condition_text = the formats overlay runner\'s (%d samples x 4)' % len(sample),
               not bad, bad[:5])
        record('formats levels: V5 memory levels equal the formats overlay\'s', tuple(ov.V5_LEVELS) == tuple(rle.V5_LEVELS),
               (ov.V5_LEVELS, rle.V5_LEVELS))
        for n, m in saved.items():
            if m is not None:
                sys.modules[n] = m
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_format_probes(P, fm, lt, sample):
    """JSON / code (S1c) probes: donor and inverted texts are the release's own renders of those facts, one-field texts decode
    to the current facts with exactly that field replaced, L5Z keeps the structure, GSWAPJ / GSWAPB = the target's
    L3J / L3B."""
    import numpy as np
    rel = FORMATS_RELEASE
    tables = {lv: json.loads((rel / ('prompts-%s.json' % lv)).read_text()) for lv in ('L5', 'L5J', 'L5B')}
    idx = {lv: np.load(rel / ('prompts-%s.npy' % lv), mmap_mode='r') for lv in tables}
    triples = sorted(set(zip(*(np.asarray(idx[lv]).tolist() for lv in ('L5', 'L5J', 'L5B')))))
    bad = []
    for a, j, b in triples:
        f = fm.decode('L5', tables['L5'][a])
        if fm.render_facts('L5J', f) != tables['L5J'][j] or fm.render_facts('L5B', f) != tables['L5B'][b]:
            bad.append((a, j, b))
    record('formats release: every (L5, L5J, L5B) row triple re-renders from the decoded L5 text (%d triples)'
           % len(triples), not bad, bad[:3])
    episodes = {e['episode_index']: e for e in json.loads((rel / 'episodes.json').read_text())}
    lib = P.library()
    rng = random.Random(1)
    bad = []
    checked = 0
    for ins in sorted(lib.tasks):
        demo = lib.tasks[ins]['demos'][rng.randrange(len(lib.tasks[ins]['demos']))]
        start = episodes[demo['episode_index']]['start']
        for k in sorted(rng.sample(range(demo['frames']), min(5, demo['frames']))):
            row = start + k
            plain = tables['L5'][int(idx['L5'][row])]
            facts = fm.decode('L5', plain)
            for level, tag in (('L5J', 'J'), ('L5B', 'B')):
                correct = tables[level][int(idx[level][row])]
                for kind in ('W', 'FS', 'FP', 'FH'):
                    pr = P.EpisodeProbe('L5' + tag + kind, ins)
                    pr.history[k], pr.plain = correct, plain
                    text, info = pr.serve(k, None)
                    d = info['donor']
                    drow = episodes[d['episode_index']]['start'] + d['frame']
                    dfacts = fm.decode('L5', tables['L5'][int(idx['L5'][drow])])
                    got = fm.decode(level, text)
                    checked += 1
                    if kind == 'W':
                        if text != tables[level][int(idx[level][drow])]:
                            bad.append((ins, k, level, kind, 'not the donor frame\'s release row'))
                    else:
                        want = dict(facts)
                        if kind == 'FS':
                            want['scene'] = dfacts['scene']
                        elif kind == 'FP':
                            want['done'], want['remaining'] = dfacts['done'], dfacts['remaining']
                        else:
                            want['holding'] = dfacts['holding']
                        if got != want or info['replacement_equal'] != (want == facts):
                            bad.append((ins, k, level, kind, 'one-field facts'))
                    if info['equal'] != (text == correct):
                        bad.append((ins, k, level, kind, 'equal flag'))
    record('format donor probes (40 tasks x 5 frames x 2 formats x 4): W = the donor frame\'s release row, one-field '
           'texts decode to the current facts with that field replaced (%d)' % checked, not bad, bad[:5])
    bad = []
    for row in sample:
        ins, ann = row['instruction'], row['annotation']
        facts = fm.facts(ins, ann)
        inv = fm.decode('L5', lt.render_false_state(ins, ann))
        for level, tag in (('L5J', 'J'), ('L5B', 'B')):
            pr = P.EpisodeProbe('L5' + tag + 'XV', ins)
            correct = pr.record(0, ann)
            if correct != fm.render(level, ins, ann):
                bad.append((row['i'], level, 'correct'))
            text, _ = pr.serve(0, ann)
            if fm.decode(level, text) != inv:
                bad.append((row['i'], level, 'XV'))
            pz = P.EpisodeProbe('L5' + tag + 'Z', ins)
            pz.record(0, ann)
            z, _ = pz.serve(0, ann)
            if level == 'L5J':
                obj = json.loads(z)
                leaves = [w for x in obj['scene'] + obj['progress']['done'] + obj['progress']['remaining']
                          for k2, v in x.items() for w in [k2] + v]
                ok = (len(obj['scene']) == len(facts['scene']) and len(obj['progress']['done']) == len(facts['done'])
                      and set(leaves) <= {'none'} and obj['instruction'] == fm.json_instruction(ins)
                      and (obj['holding'] is None) == (not facts['holding']))
            else:
                ok = (z.startswith('(:instruction %s) (:scene' % fm.bddl_instruction(ins))
                      and z.count('(none') == len(facts['scene']) + len(facts['done']) + len(facts['remaining']))
            if not ok:
                bad.append((row['i'], level, 'Z', z[:120]))
    record('format XV decodes to the inverted facts; L5JZ / L5BZ keep the structure with every value none', not bad,
           bad[:3])
    target = 'turn on the stove'
    record('GSWAPJ / GSWAPB serve the target\'s L3J / L3B', P.swap_text('GSWAPJ', target) == fm.render('L3J', target)
           and P.swap_text('GSWAPB', target) == fm.render('L3B', target) and P.swap_text('GSWAP', target) == target)


def check_swap_table(rle, lt):
    table = rle.goal_swaps()
    bad = []
    goal_tasks = [ins for ins in lt.TASKS if lt.TASKS[ins][0] == 'libero_goal']
    if sorted(table['tasks']) != sorted(goal_tasks):
        bad.append('task set')
    for s in range(10):
        for i in range(20):
            t = rle.gswap_target(table, 'libero_goal', s, i)
            if t is None or t['task'] == s or t['task'] not in table['valid'][str(s)][str(i)]:
                bad.append((s, i, t))
            elif lt.TASKS[t['instruction']][3] == lt.TASKS[table['tasks'][s]][3]:
                bad.append((s, i, 'same goal'))
    others = [rle.gswap_target(table, suite, 0, 0) for suite in ('libero_spatial', 'libero_object', 'libero_10')]
    record('GSWAP table: every libero_goal (task, init 0-19) has another valid task; other suites none',
           not bad and others == [None] * 3, bad[:5])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--built', action='store_true', help='test runs/<base>-dyn1 instead of scripts/dyn_eval sources')
    p.add_argument('--report', type=Path)
    a = p.parse_args()
    sample = json.loads((ROOT / 'runs/p1-probes/annotations-sample.json').read_text())
    release = ROOT / 'datasets/ladder-20260926-v5'
    strings = json.loads((release / 'prompts-L5.json').read_text())
    from_ins = []
    spec = importlib.util.spec_from_file_location('lt_for_strings', str(HERE / 'ladder_text_dyn1.py'))
    lts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lts)
    for s in strings:
        ins = max((i for i in lts.TASKS if s.startswith(i + '. Scene: ')), key=len, default=None)
        if ins is None:
            record('v5 L5 string without a known instruction', False, s[:80])
            continue
        from_ins.append((ins, s))
    for base, rel in BASES.items():
        check_bundle(base, rel, a.built, sample, from_ins)
    ok = all(r['ok'] for r in RESULTS)
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps({'pass': ok, 'built': a.built, 'results': RESULTS}, indent=1) + '\n')
    print('DYN1_RUNNER_TEST_%s (%d checks)' % ('PASS' if ok else 'FAIL', len(RESULTS)))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
