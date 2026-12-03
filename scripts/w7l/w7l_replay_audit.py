#!/usr/bin/env python3
"""Online-vs-offline audit of the E1 (W7L) texts on replayed training demos (Context-for-VLA, 2026-10-16), dev host, CPU
rendering. Same method as the W1/W2/W4 RoboMME consistency audits (scripts/w4/w4_nocoord_audit.py): the real closed-loop
runner -- the W7L eval overlay's robomme_eval_w1.py with the overlay robomme_context.py, w7l_text.py, the vendored
caption_slots.py / s2_padding.py and w7l-tables/ of one model family, i.e. exactly the code an E1 eval bundle stages --
replays a release demo (--dataset train, the demo's own seed) against scripts/w1/robomme_audit_server.py (the demo's
recorded actions, offset 1). With --context-every-step the runner records the generator's (progress, memory) of every
frame.

Compared, per frame k of the replayed episode (row = episode start + k of the release):
  * the online fields == the offline I+PM fields of the row (the base the E1 texts are built from);
  * for every E1 condition c of the family: w7l_text.transform(c, online base) == the release table text of row
    (Dense from the online I+PM prompt; padded conditions from the online I+PM prompt or the online N prompt =
    robomme_context.null_prompt(online instruction, null_template[task]) as the runner renders N);
  * the prompts the runner actually sent at its chunk starts (its --condition) == the table text of those rows, and the
    runner's recorded w7l source of each chunk == the source of the release text (Dense);
  * the release's alignment-sample rows of the demo get the online texts (written to the result for
    build_w7l_release.py alignment).
Frames after the online episode ended (the online success can come before the recorded demo ends) are not compared.

Usage (dev host, policy runtime python; wrap in flock /tmp/context-vla-heavy.lock):
  w7l_replay_audit.py --release <release dir> --family paligemma|eagle --work <dir> [--jobs 3] [--plan main|extra|eagle]
Writes <work>/audit-result.json; exit 0 only if every compared frame and chunk agrees.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
SIMRT = Path('/tmp/context-vla-runtime-20260929/robomme')
OPENPI_CLIENT = ROOT / 'third_party/openpi/packages/openpi-client/src'
TOKENIZER = ROOT / 'cache/big_vision/paligemma_tokenizer.model'
SP_PYLIB = ROOT / 'envs/w1-pylib-20260929'
TOKENIZERS_PKG = Path('/tmp/context-vla-groot-n16-20261003/venv/lib/python3.10/site-packages/tokenizers')  # 0.21.4, abi3
# the first demo of each task in the W1 alignment sample (the episodes the W2 / W4 audits replayed)
DEFAULT = ['BinFill-ep073', 'StopCube-ep038', 'PickXtimes-ep005', 'SwingXtimes-ep007', 'ButtonUnmask-ep021',
           'VideoUnmask-ep044', 'VideoUnmaskSwap-ep008', 'ButtonUnmaskSwap-ep015', 'PickHighlight-ep073',
           'VideoRepick-ep058', 'VideoPlaceButton-ep035', 'VideoPlaceOrder-ep012', 'MoveCube-ep072',
           'InsertPeg-ep037', 'PatternLock-ep039', 'RouteStick-ep000']
SHORT = ['StopCube-ep038', 'VideoUnmask-ep044', 'PickHighlight-ep073', 'MoveCube-ep072', 'RouteStick-ep000']
PLANS = {
    'main': [(e, 'I+PM-x2') for e in DEFAULT],
    'extra': ([(e, 'I+PM-x4') for e in SHORT[:3]] + [(e, 'N-none1k') for e in SHORT[:2]] +
              [(e, 'I+PM-none1k') for e in SHORT[2:4]] + [(e, 'N-fact1k') for e in SHORT[3:5]] +
              [(e, 'I+PM-fact1k') for e in SHORT[:2]]),
    'eagle': [(e, 'I+PM-x2') for e in SHORT[:3]] + [(e, 'I+PM-x4') for e in SHORT[3:5]],
}


def pylib(work, family):
    """sentencepiece for the runner's PaliGemma counter; + tokenizers (the GR00T runtime's, abi3) for the Eagle family."""
    if family == 'paligemma':
        return SP_PYLIB
    d = work / 'pylib-eagle'
    if not d.exists():
        shutil.copytree(SP_PYLIB, d)
        shutil.copytree(TOKENIZERS_PKG, d / 'tokenizers')
    return d


def code_dir(work, release, family):
    """The eval bundle's code files the runner needs: overlay runner + overlay generator + w7l_text + vendored modules +
    w7l-tables of the family (as build_w7l_eval_bundle.py stages them)."""
    import w7l_text as wt
    d = work / ('code-%s' % family)
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for name in ('robomme_eval_w1.py', 'robomme_context.py'):
        shutil.copyfile(HERE / 'eval_overlay' / name, d / name)
    shutil.copyfile(HERE / 'w7l_text.py', d / 'w7l_text.py')
    for name in ('caption_slots.py', 's2_padding.py'):
        shutil.copyfile(HERE / 'vendor' / name, d / name)
    t = d / wt.TABLES_DIR
    t.mkdir()
    src = release / wt.TABLES_DIR
    names = list(wt.table_files(family).values()) + [wt.LEXICON_FILE, wt.PAD_FILE, 'TABLES.json']
    if family == 'eagle':
        names.append(wt.EAGLE_TOKENIZER_FILE)
    for n in names:
        shutil.copyfile(src / n, t / n)
    (t / wt.FAMILY_FILE).write_text(json.dumps({'family': family}) + '\n')
    return d


class Tables:
    def __init__(self, release, family):
        import w7l_text as wt
        self.wt = wt
        self.family = family
        self.episodes = {e['episode_id']: e for e in json.loads((release / 'episodes.json').read_text())}
        self.manifest = json.loads((release / 'manifest.json').read_text()) if (release / 'manifest.json').exists() \
            else json.loads((ROOT / 'datasets/w1-robomme-20260929/manifest.json').read_text())
        self.null_template = self.manifest['null_template']
        load = lambda d, c: (json.loads((d / ('prompts-%s.json' % c)).read_text()), np.load(d / ('prompts-%s.npy' % c)))  # noqa
        self.base = {c: load(release, c) for c in ('I+PM', 'N')}
        sub = release / 'eagle' if family == 'eagle' else release
        self.conds = [c for c in wt.W7L_CONDITIONS if family == 'paligemma' or wt.CONDITIONS[c]['kind'] == 'dense']
        self.tables = {c: load(sub if wt.CONDITIONS[c]['kind'] == 'dense' else release, c) for c in self.conds}
        self.sources = {c: np.load(sub / ('sources-%s.npy' % c)) for c in self.conds if wt.CONDITIONS[c]['kind'] == 'dense'}
        import build_w7l_release as b
        self.legend = self.manifest.get('source_codes') or b.SOURCE_CODES
        align = release / 'alignment-sample.base.json'
        self.alignment = json.loads((align if align.exists() else release / 'alignment-sample.json').read_text())['rows']
        import sentencepiece
        sp = sentencepiece.SentencePieceProcessor(model_file=str(TOKENIZER))
        self.pali = wt.PaliFragments(sp)
        tdir = release / wt.TABLES_DIR
        if family == 'paligemma':
            self.count = self.pali
        else:
            self.count = wt.EagleFragments.from_tokenizer_json(tdir / wt.EAGLE_TOKENIZER_FILE)
        self.dense = wt.DenseTables(tdir, family)
        self.pads = wt.load_pads(tdir / wt.PAD_FILE)
        sys.path.insert(0, str(ROOT / 'scripts/w1'))
        import robomme_context as rc
        self.rc = rc

    def offline(self, cond, row):
        s, i = self.tables[cond]
        return s[int(i[row])]

    def fields(self, row):
        s, i = self.base['I+PM']
        lines = s[int(i[row])].split('\n')
        return lines[0], lines[1][len('progress: '):], lines[2][len('memory: '):]

    def online(self, cond, task, instr, progress, memory):
        spec = self.wt.CONDITIONS[cond]
        if spec['base'] == 'N':
            base = self.rc.null_prompt(instr, self.null_template[task], self.pali.whole)
        else:
            base = self.rc.pm_prompt(instr, progress, memory)
        return self.wt.transform(cond, base, task=task, tables=self.dense, count=self.count, pads=self.pads)


def run_one(work, code, lib, episode_id, condition, ep, timeout_s, release):
    task, num = episode_id.rsplit('-ep', 1)
    tag = '%s-%s-%s' % (code.name, episode_id, condition.replace('+', 'p'))
    d = work / tag
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    out = d / 'out'
    env_sh = ('source %s/env.sh && source %s/scripts/phase0/robomme_vulkan_env.sh cpu %s >/dev/null && '
              'export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 '
              'LP_NUM_THREADS=2 && ' % (SIMRT, ROOT, d / 'vulkan'))
    server = subprocess.Popen(
        ['bash', '-c', env_sh + 'exec "$ROBOMME_PY" %s --episodes-dir %s --port-file %s --heartbeat %s '
         '--instance-id %s --openpi-client-src %s'
         % (ROOT / 'scripts/w1/robomme_audit_server.py', ROOT / 'datasets/w1-robomme-20260929/episodes', d / 'port.json',
            d / 'hb.json', 'w7l-' + tag, OPENPI_CLIENT)],
        stdout=open(d / 'server.log', 'w'), stderr=subprocess.STDOUT)
    try:
        for _ in range(240):
            if (d / 'port.json').is_file() and (d / 'port.json').stat().st_size:
                break
            if server.poll() is not None:
                raise RuntimeError('audit server exited: ' + (d / 'server.log').read_text()[-500:])
            time.sleep(0.5)
        frames = int(ep['frames'])
        null_spec = release / 'manifest.json' if (release / 'manifest.json').exists() else \
            ROOT / 'datasets/w1-robomme-20260929/manifest.json'
        cmd = ('exec "$ROBOMME_PY" %s --out %s --tasks %s --episodes %s --dataset train --max-steps %d --exec-horizon 5 '
               '--condition %s --context-dir %s --context-every-step --render cpu --video none --port-file %s '
               '--server-pid %d --expect-instance %s --no-rerun-errors --openpi-client-src %s --tokenizer %s --pylib %s '
               '--null-spec %s'
               % (code / 'robomme_eval_w1.py', out, task, int(num), frames + 50, condition, code, d / 'port.json',
                  server.pid, 'w7l-' + tag, OPENPI_CLIENT, TOKENIZER, lib, null_spec))
        t0 = time.time()
        r = subprocess.run(['bash', '-c', env_sh + cmd], stdout=open(d / 'runner.log', 'w'), stderr=subprocess.STDOUT,
                           timeout=timeout_s)
        wall = time.time() - t0
    finally:
        server.terminate()
        try:
            server.wait(20)
        except subprocess.TimeoutExpired:
            server.kill()
    rec_path = out / 'episodes' / task / ('ep%03d.json' % int(num))
    rec = json.loads(rec_path.read_text()) if rec_path.is_file() else None
    return {'tag': tag, 'dir': str(d), 'exit_code': r.returncode, 'wall_s': round(wall, 1), 'record': rec}


def compare(tables, episode_id, condition, res):
    wt = tables.wt
    ep = tables.episodes[episode_id]
    task = ep['task']
    rec = res['record']
    out = {'episode_id': episode_id, 'condition': condition, 'family': tables.family, 'exit_code': res['exit_code'],
           'wall_s': res['wall_s']}
    if not rec or rec.get('outcome') == 'error':
        out.update(ok=False, error=(rec or {}).get('error', 'no episode record'))
        return out
    ctx = rec['context']
    instr = rec['task_goal']
    step_fields = ctx['step_fields']
    n = min(len(step_fields), ep['frames'])
    mism = {'fields': [], 'instruction': [], **{c: [] for c in tables.conds}}
    examples = {}
    for k in range(n):
        row = ep['start'] + k
        off_instr, off_p, off_m = tables.fields(row)
        on_p, on_m = step_fields[k]
        if (on_p, on_m) != (off_p, off_m):
            mism['fields'].append(k)
        if instr != off_instr:
            mism['instruction'].append(k)
        for c in tables.conds:
            text, _ = tables.online(c, task, instr, on_p, on_m)
            if text != tables.offline(c, row):
                mism[c].append(k)
                examples.setdefault(c, [k, text[:300], tables.offline(c, row)[:300]])
    sent = [ctx['prompts_unique'][j] for j in ctx['chunk_prompt_index']]
    sources = ((ctx.get('w7l') or {}).get('chunk_source')) or []
    chunk_bad, source_bad = [], []
    for j, (step, text) in enumerate(zip(ctx['chunk_step'], sent)):
        if step < ep['frames']:
            row = ep['start'] + step
            if text != tables.offline(condition, row):
                chunk_bad.append(step)
            if wt.CONDITIONS[condition]['kind'] == 'dense':
                want = tables.legend[int(tables.sources[condition][row])]
                if j >= len(sources) or sources[j] != want:
                    source_bad.append(step)
    align = []
    for r in tables.alignment:
        if r['episode_id'] == episode_id and int(r['frame']) < len(step_fields):
            on_p, on_m = step_fields[int(r['frame'])]
            online = {c: tables.online(c, task, instr, on_p, on_m)[0] for c in tables.conds}
            align.append({'row': int(r['row']), 'frame': int(r['frame']), 'online': online,
                          'equal_offline': all(online[c] == tables.offline(c, int(r['row'])) for c in online)})
    out['alignment_rows'] = align
    out.update(outcome=rec['outcome'], online_frames=len(step_fields), release_frames=ep['frames'], frames_compared=n,
               frames_not_compared=max(0, ep['frames'] - n), chunks_compared=len(sent),
               mismatch_counts={k: len(v) for k, v in mism.items()}, mismatches={k: v[:10] for k, v in mism.items()},
               examples=examples, chunk_mismatch_count=len(chunk_bad), chunk_mismatches=chunk_bad[:10],
               source_mismatch_count=len(source_bad), runtime=(ctx.get('w7l') or {}).get('runtime'),
               example_sent=sent[len(sent) // 2] if sent else None,
               ok=not any(mism.values()) and not chunk_bad and not source_bad and res['exit_code'] == 0
               and all(a['equal_offline'] for a in align))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--release', type=Path, required=True, help='the W7L release (staging or published)')
    p.add_argument('--family', choices=('paligemma', 'eagle'), default='paligemma')
    p.add_argument('--plan', default='main', help='comma list of %s' % sorted(PLANS))
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--jobs', type=int, default=3)
    p.add_argument('--timeout', type=int, default=1800)
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    code = code_dir(a.work, a.release, a.family)
    lib = pylib(a.work, a.family)
    tables = Tables(a.release, a.family)
    jobs = [j for name in a.plan.split(',') for j in PLANS[name]]
    started = time.time()
    results = []
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        futures = [(e, c, pool.submit(run_one, a.work, code, lib, e, c, tables.episodes[e], a.timeout, a.release))
                   for e, c in jobs]
        for e, c, f in futures:
            try:
                cmp = compare(tables, e, c, f.result())
            except Exception as exc:  # noqa: BLE001
                cmp = {'episode_id': e, 'condition': c, 'ok': False, 'error': repr(exc)[:500]}
            results.append(cmp)
            print(json.dumps({k: cmp.get(k) for k in ('episode_id', 'condition', 'ok', 'outcome', 'frames_compared',
                                                      'chunks_compared', 'mismatch_counts', 'chunk_mismatch_count',
                                                      'source_mismatch_count', 'wall_s', 'error')}), flush=True)
    import w7l_text as wt
    summary = {'version': wt.VERSION, 'family': a.family, 'release': str(a.release), 'plan': a.plan,
               'code_sha256': wt.code_sha256(), 'overlay': json.loads((HERE / 'eval_overlay' / 'OVERLAY.json').read_text())['files'],
               'runs': len(results), 'ok_runs': sum(bool(r.get('ok')) for r in results),
               'frames_compared': sum(r.get('frames_compared', 0) for r in results),
               'frames_compared_main_condition': {c: sum(r.get('frames_compared', 0) for r in results if r['condition'] == c)
                                                  for c in sorted({r['condition'] for r in results})},
               'tasks': sorted({r['episode_id'].rsplit('-ep', 1)[0] for r in results if r.get('ok')}),
               'chunks_compared': sum(r.get('chunks_compared', 0) for r in results),
               'seconds': round(time.time() - started), 'results': results}
    summary['all_ok'] = summary['ok_runs'] == summary['runs']
    (a.work / 'audit-result.json').write_text(json.dumps(summary, indent=1) + '\n')
    print('W7L_REPLAY_AUDIT_%s %s' % ('PASS' if summary['all_ok'] else 'FAIL', json.dumps(
        {k: summary[k] for k in ('family', 'runs', 'ok_runs', 'frames_compared', 'chunks_compared', 'seconds')})), flush=True)
    sys.exit(0 if summary['all_ok'] else 1)


if __name__ == '__main__':
    main()
