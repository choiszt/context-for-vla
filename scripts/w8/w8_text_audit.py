#!/usr/bin/env python3
"""Online-vs-offline audit of the RoboMME texts (Context-for-VLA), CPU rendering.

The method: the real closed-loop runner -- robomme_eval_w1.py with the
evaluation-side robomme_context.py, w8_text.py, w8_state.py, w8_motion.py and pad-1k.json, i.e. exactly the code used at
evaluation -- runs a release demo (--dataset train, the demo's own seed) against a server
which serves the demo's recorded actions. With --context-every-step the runner records, at every step, the generator's
(progress, memory) and every text of the LIVE frame (context.step_w8: w8_all_for -- segmentation of the images the
runner itself rendered with the evaluation obs mode rgb+depth+segmentation).

Compared per frame k (row = episode start + k of the release):
  * online (progress, memory) == the release's I+PM fields of the row;
  * every text the runner recorded == the offline text of the row (w8_text rendered from the replay's frame record,
    --replay; or read from a built release, --release);
  * the prompts the runner actually sent at its chunk starts (its --condition) == the offline text of those rows.
Frames after the online episode ended are not compared and are counted.

  w8_text_audit.py --work /tmp/w8-audit --replay <replay-dir> [--conditions I-fact1k,I+St,I+St-xy]
                   [--episodes default|Task-epNNN,...] [--jobs 2]
Writes <work>/audit-result.json; exit 0 only if every compared frame and chunk agrees
(CPU rendering, about 2 GB per worker).
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import w8_text  # noqa: E402
import w8_motion  # noqa: E402

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
W1_RELEASE = ROOT / 'datasets/w1-robomme-20260929'
PADS = ROOT / 'datasets/w7l-robomme-text-20261016/w7l-tables/pad-1k.json'
SIMRT = Path('/tmp/context-vla-runtime-20260929/robomme')
OPENPI_CLIENT = ROOT / 'third_party/openpi/packages/openpi-client/src'
TOKENIZER = ROOT / 'cache/big_vision/paligemma_tokenizer.model'
PYLIB = ROOT / 'envs/w1-pylib-20260929'
DEFAULT = ['BinFill-ep073', 'StopCube-ep038', 'PickXtimes-ep005', 'SwingXtimes-ep007', 'ButtonUnmask-ep021',
           'VideoUnmask-ep044', 'VideoUnmaskSwap-ep008', 'ButtonUnmaskSwap-ep015', 'PickHighlight-ep073',
           'VideoRepick-ep058', 'VideoPlaceButton-ep035', 'VideoPlaceOrder-ep012', 'MoveCube-ep072',
           'InsertPeg-ep037', 'PatternLock-ep039', 'RouteStick-ep000']
MAIN = 'I+St'
EXTRA = [('VideoUnmask-ep044', 'I+St-xy'), ('BinFill-ep073', 'I+St-xy'), ('PickHighlight-ep073', 'I-fact1k'),
         ('StopCube-ep038', 'I+Plan'), ('ButtonUnmaskSwap-ep015', 'I+Disp'), ('VideoPlaceOrder-ep012', 'I+Disp-st'),
         ('SwingXtimes-ep007', 'I+Mot'), ('VideoRepick-ep058', 'G-ord'), ('InsertPeg-ep037', 'I+Disp-p1'),
         ('RouteStick-ep000', 'I+Mot'),
         # combined contents: the full combination, ladder level 4 and the no-memory ablation
         ('PickXtimes-ep005', 'C01234567'), ('ButtonUnmaskSwap-ep015', 'C012567'), ('VideoUnmask-ep044', 'C012345'),
         ('MoveCube-ep072', 'C0234567')]


def code_dir(work):
    d = work / 'code'
    if d.exists():
        shutil.rmtree(d)
    (d / 'w8-tables').mkdir(parents=True)
    for name in ('robomme_eval_w1.py', 'robomme_context.py'):
        shutil.copyfile(HERE / 'eval_overlay' / name, d / name)
    for name in ('w8_text.py', 'w8_state.py', 'w8_motion.py'):
        shutil.copyfile(HERE / name, d / name)
    shutil.copyfile(PADS, d / 'w8-tables' / 'pad-1k.json')
    return d


class Tables:
    def __init__(self, release, replay=None, w8_release=None, conds=()):
        self.episodes = {e['episode_id']: e for e in json.loads((release / 'episodes.json').read_text())}
        self.pm = json.loads((release / 'prompts-I+PM.json').read_text())
        self.pm_index = np.load(release / 'prompts-I+PM.npy', mmap_mode='r')
        self.alignment = json.loads((release / 'alignment-sample.json').read_text())['rows']
        self.replay = Path(replay) if replay else None
        self.pads = json.loads(PADS.read_text())['blocks']
        self.recs = {}
        self.mot = {}
        self.w8 = {}
        if w8_release is not None:
            for c in conds:
                p = Path(w8_release) / ('prompts-%s.json' % c)
                if p.is_file():
                    self.w8[c] = (json.loads(p.read_text()), np.load(Path(w8_release) / ('prompts-%s.npy' % c), mmap_mode='r'))

    def record(self, episode_id):
        if episode_id not in self.recs:
            e = self.episodes[episode_id]
            self.recs[episode_id] = json.loads(gzip.decompress(
                (self.replay / e['task'] / ('ep%03d.w8.json.gz' % e['episode_index'])).read_bytes()))
        return self.recs[episode_id]

    def offline(self, row, condition, episode_id):
        if condition in self.w8:
            strings, index = self.w8[condition]
            return strings[int(index[row])]
        e = self.episodes[episode_id]
        rec = self.record(episode_id)
        motion = None
        if condition in w8_text.MOTION_CONDITIONS:   # the release builder's path: one Tracker over the episode, in order
            if episode_id not in self.mot:
                self.mot[episode_id] = [t for t, _ in w8_motion.episode_texts(rec['scene'], rec['records'])]
            motion = self.mot[episode_id][row - e['start']]
            if condition == 'I+Mot':
                return w8_text.w8_prompt(condition, e['instruction'], motion=motion)
        return w8_text.w8_prompt(condition, e['instruction'], rec['scene'], rec['records'][row - e['start']],
                                 pads=self.pads, task=e['task'], motion=motion)

    def fields(self, row):
        lines = self.pm[int(self.pm_index[row])].split('\n')
        return lines[0], lines[1][len('progress: '):], lines[2][len('memory: '):]


def run_one(work, code, episode_id, condition, ep, timeout_s):
    task, num = episode_id.rsplit('-ep', 1)
    tag = '%s-%s' % (episode_id, condition.replace('+', 'p'))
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
         % (ROOT / 'scripts/w1/robomme_audit_server.py', W1_RELEASE / 'episodes', d / 'port.json', d / 'hb.json',
            'w8ax-' + tag, OPENPI_CLIENT)],
        stdout=open(d / 'server.log', 'w'), stderr=subprocess.STDOUT)
    try:
        for _ in range(240):
            if (d / 'port.json').is_file() and (d / 'port.json').stat().st_size:
                break
            if server.poll() is not None:
                raise RuntimeError('audit server exited: ' + (d / 'server.log').read_text()[-500:])
            time.sleep(0.5)
        frames = int(ep['frames'])
        cmd = ('exec "$ROBOMME_PY" %s --out %s --tasks %s --episodes %s --dataset train --max-steps %d --exec-horizon 5 '
               '--condition %s --context-dir %s --context-every-step --render cpu --video none --port-file %s '
               '--server-pid %d --expect-instance %s --no-rerun-errors --openpi-client-src %s --tokenizer %s --pylib %s'
               % (code / 'robomme_eval_w1.py', out, task, int(num), frames + 50, condition, code, d / 'port.json',
                  server.pid, 'w8ax-' + tag, OPENPI_CLIENT, TOKENIZER, PYLIB))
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


def compare(tables, episode_id, condition, res, conds):
    ep = tables.episodes[episode_id]
    rec = res['record']
    out = {'episode_id': episode_id, 'condition': condition, 'exit_code': res['exit_code'], 'wall_s': res['wall_s']}
    if not rec or rec.get('outcome') == 'error':
        out.update(ok=False, error=(rec or {}).get('error', 'no episode record'))
        return out
    ctx = rec['context']
    instr = rec['task_goal']
    step_fields, step_w8 = ctx['step_fields'], ctx.get('step_w8') or []
    n = min(len(step_fields), len(step_w8), ep['frames'])
    mism = dict({'fields': [], 'instruction': [], 'step_w8_missing': []}, **{c: [] for c in conds})
    for k in range(n):
        row = ep['start'] + k
        off_instr, off_p, off_m = tables.fields(row)
        if tuple(step_fields[k]) != (off_p, off_m):
            mism['fields'].append(k)
        if instr != off_instr:
            mism['instruction'].append(k)
        if not isinstance(step_w8[k], dict):
            mism['step_w8_missing'].append(k)
            continue
        for c in conds:
            if step_w8[k].get(c) != tables.offline(row, c, episode_id):
                mism[c].append(k)
    sent = [ctx['prompts_unique'][j] for j in ctx['chunk_prompt_index']]
    chunk_bad = []
    for step, text in zip(ctx['chunk_step'], sent):
        if step < ep['frames'] and text != tables.offline(ep['start'] + step, condition, episode_id):
            chunk_bad.append(step)
    beyond = len(step_fields) - n
    align = []
    for r in tables.alignment:
        if r['episode_id'] == episode_id and int(r['frame']) < n and isinstance(step_w8[int(r['frame'])], dict):
            online = {c: step_w8[int(r['frame'])][c] for c in conds}
            align.append({'row': int(r['row']), 'frame': int(r['frame']), 'online': online,
                          'equal_offline': all(online[c] == tables.offline(int(r['row']), c, episode_id) for c in online)})
    out['alignment_rows'] = align
    first_bad = {c: v[:5] for c, v in mism.items() if v and c in conds}
    examples = {}
    for c, ks in first_bad.items():
        k = ks[0]
        examples[c] = {'frame': k, 'online': step_w8[k].get(c), 'offline': tables.offline(ep['start'] + k, c, episode_id)}
    out.update(outcome=rec['outcome'], online_frames=len(step_fields), release_frames=ep['frames'], frames_compared=n,
               frames_not_compared=max(0, ep['frames'] - n) + max(0, beyond), chunks_compared=len(sent),
               mismatches={k: v[:10] for k, v in mism.items()}, mismatch_counts={k: len(v) for k, v in mism.items()},
               mismatch_examples=examples, chunk_mismatches=chunk_bad[:10], chunk_mismatch_count=len(chunk_bad),
               example_sent=sent[len(sent) // 2] if sent else None,
               ok=not any(mism.values()) and not chunk_bad and res['exit_code'] == 0 and n > 0)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--episodes', default='default', help="'default' (16 demos, one per task) or Task-epNNN,...")
    p.add_argument('--conditions', default=','.join(w8_text.W8_CONDITIONS), help='w8 texts compared on every frame')
    p.add_argument('--no-extra', action='store_true', help='skip the extra runner-condition runs')
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('--timeout', type=int, default=1800)
    p.add_argument('--replay', type=Path, default=ROOT / 'logs/w8-20261017/replay')
    p.add_argument('--release', type=Path, help='built w8 release: compare with its tables where it has them')
    a = p.parse_args()
    conds = [c for c in a.conditions.split(',') if c]
    a.work.mkdir(parents=True, exist_ok=True)
    code = code_dir(a.work)
    tables = Tables(W1_RELEASE, a.replay, a.release, conds)
    episodes = DEFAULT if a.episodes == 'default' else [x for x in a.episodes.split(',') if x]
    jobs = [(e, MAIN) for e in episodes] + ([] if a.no_extra else [x for x in EXTRA if x[0] in episodes and x[1] in conds])
    started = time.time()
    results = []
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        futures = [(e, c, pool.submit(run_one, a.work, code, e, c, tables.episodes[e], a.timeout)) for e, c in jobs]
        for e, c, f in futures:
            try:
                res = f.result()
                cmp = compare(tables, e, c, res, conds)
            except Exception as exc:  # noqa: BLE001
                cmp = {'episode_id': e, 'condition': c, 'ok': False, 'error': repr(exc)[:500]}
            results.append(cmp)
            print(json.dumps({k: cmp.get(k) for k in ('episode_id', 'condition', 'ok', 'outcome', 'frames_compared',
                                                      'chunks_compared', 'mismatch_counts', 'chunk_mismatch_count',
                                                      'wall_s', 'error')}), flush=True)
    main_runs = [r for r in results if r['condition'] == MAIN]
    summary = {'version': w8_text.VERSION, 'w8_text_sha256': w8_text.module_sha256(),
               'w8_state_sha256': __import__('hashlib').sha256((HERE / 'w8_state.py').read_bytes()).hexdigest(),
               'overlay': json.loads((HERE / 'eval_overlay' / 'OVERLAY.json').read_text())['files'],
               'replay_compared': str(a.release) if a.release else str(a.replay), 'conditions': conds,
               'episodes': len(episodes), 'tasks': sorted({r['episode_id'].rsplit('-ep', 1)[0] for r in main_runs}),
               'runs': len(results), 'ok_runs': sum(bool(r.get('ok')) for r in results),
               'frames_compared': sum(r.get('frames_compared', 0) for r in main_runs),
               'chunks_compared': sum(r.get('chunks_compared', 0) for r in results),
               'chunks_by_condition': {c: sum(r.get('chunks_compared', 0) for r in results if r['condition'] == c)
                                       for c in sorted({r['condition'] for r in results})},
               'seconds': round(time.time() - started), 'results': results}
    summary['all_ok'] = summary['ok_runs'] == summary['runs']
    (a.work / 'audit-result.json').write_text(json.dumps(summary, indent=1) + '\n')
    print('W8_TEXT_AUDIT_%s %s' % ('PASS' if summary['all_ok'] else 'FAIL', json.dumps(
        {k: summary[k] for k in ('runs', 'ok_runs', 'frames_compared', 'chunks_compared', 'seconds')})), flush=True)
    sys.exit(0 if summary['all_ok'] else 1)


if __name__ == '__main__':
    main()
