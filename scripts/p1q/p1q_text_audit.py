#!/usr/bin/env python3
"""Online-vs-offline byte identity of the p1q RoboMME text (Context-for-VLA, 2026-10-26; the experiment record),
dev host, CPU rendering. The method of scripts/w7/w7_text_audit.py with the p1q eval overlay.

The real closed-loop runner -- the p1q eval overlay's robomme_eval_w1.py with the overlay robomme_context.py, w7_text.py,
w7_spatial.py and p1q_text.py, i.e. exactly the code/ files the p1q eval bundles stage -- runs a release demo
(--dataset train, the demo's own seed) against scripts/w1/robomme_audit_server.py, which serves the demo's recorded
actions from the release HDF5. With --context-every-step the runner records, at every frame, the generator's (progress,
memory) and every w7 / p1q text rendered from the LIVE simulator frame (context.step_w7, the overlay's w7_all_for).

Compared, per frame k of the replayed episode (row = episode start + k of the W1 release):
  * the online fields == the offline fields of the W1 I+PM row;
  * the online I+PM-g2 == the offline text of the row (rendered by p1q_text from the w7_replay.py frame record, --replay;
    or read from the built p1q release, --release); decoded, its progress line == the W1 I+PM progress line and its
    memory line == the w7 I+M-g2 memory line;
  * every online w7 text (I+PM-unk, I+M-ord, I+M-met, I+M-g2, G2) == the w7 release's table (the overlay leaves them as
    they were);
  * the prompts the runner actually sent at its chunk starts (its --condition) == the offline text of those rows.
Frames after the online episode ended (the online success can come a few frames before the recorded demo ends) are not
compared and are counted.
Episodes: the 32 demos of the W1 alignment sample (two per task; the W1 / W2 / W4 / w7 audits replayed the first of each),
runner condition I+PM-g2; plus two runs with runner condition I+M-g2 (the w7 chunk path through the rebound
w7_prompt_for).

Usage (dev host; the policy runtime python; wrap in flock /tmp/context-vla-heavy.lock):
  p1q_text_audit.py --work /tmp/p1q-audit [--replay logs/w7-20261016/replay] [--episodes alignment|Task-epNNN,...]
                    [--jobs 2] [--release DIR]
Writes <work>/audit-result.json; prints P1Q_TEXT_AUDIT_PASS / _FAIL; exit 0 only if every compared frame and chunk agrees.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'w7'))
sys.path.insert(0, str(HERE))
import w7_text  # noqa: E402
import p1q_text  # noqa: E402

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
W1_RELEASE = ROOT / 'datasets/w1-robomme-20260929'
W7_RELEASE = ROOT / 'datasets/w7-robomme-spatial-20261016'
SIMRT = Path('/tmp/context-vla-runtime-20260929/robomme')
OPENPI_CLIENT = ROOT / 'third_party/openpi/packages/openpi-client/src'
TOKENIZER = ROOT / 'cache/big_vision/paligemma_tokenizer.model'
PYLIB = ROOT / 'envs/w1-pylib-20260929'
P1Q = list(p1q_text.P1Q_CONDITIONS)
W7 = list(w7_text.W7_CONDITIONS)
CONDS = P1Q + W7
MAIN = 'I+PM-g2'
EXTRA = [('VideoUnmask-ep044', 'I+M-g2'), ('PickHighlight-ep073', 'I+M-g2')]


def code_dir(work):
    """The p1q eval bundle's code files the runner needs: overlay runner + overlay generator + w7 / p1q text modules."""
    d = work / 'code'
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for name in ('robomme_eval_w1.py', 'robomme_context.py'):
        shutil.copyfile(HERE / 'eval_overlay' / name, d / name)
    for name in ('w7_text.py', 'w7_spatial.py'):
        shutil.copyfile(HERE.parent / 'w7' / name, d / name)
    shutil.copyfile(HERE / 'p1q_text.py', d / 'p1q_text.py')
    return d


class Tables:
    def __init__(self, replay=None, p1q_release=None):
        self.episodes = {e['episode_id']: e for e in json.loads((W1_RELEASE / 'episodes.json').read_text())}
        self.pm = json.loads((W1_RELEASE / 'prompts-I+PM.json').read_text())
        self.pm_index = np.load(W1_RELEASE / 'prompts-I+PM.npy', mmap_mode='r')
        self.alignment = json.loads((W1_RELEASE / 'alignment-sample.json').read_text())['rows']
        self.replay = Path(replay) if replay else None
        self.frames = {}
        self.tab = {c: (json.loads((W7_RELEASE / ('prompts-%s.json' % c)).read_text()),
                        np.load(W7_RELEASE / ('prompts-%s.npy' % c), mmap_mode='r')) for c in W7}
        if p1q_release is not None:
            for c in P1Q:
                self.tab[c] = (json.loads((p1q_release / ('prompts-%s.json' % c)).read_text()),
                               np.load(p1q_release / ('prompts-%s.npy' % c), mmap_mode='r'))

    def replay_frames(self, episode_id):
        if episode_id not in self.frames:
            e = self.episodes[episode_id]
            rec = json.loads(gzip.decompress((self.replay / e['task'] / ('ep%03d.w7.json.gz' % e['episode_index'])).read_bytes()))
            frames, runs = [None] * rec['frames'], rec['runs'] + [[rec['frames'], None]]
            for (k0, r), (k1, _) in zip(runs, runs[1:]):
                for k in range(k0, k1):
                    frames[k] = r
            self.frames[episode_id] = frames
        return self.frames[episode_id]

    def offline(self, row, condition, episode_id=None):
        if condition in self.tab:
            strings, index = self.tab[condition]
            return strings[int(index[row])]
        e = self.episodes[episode_id]
        frame = dict(self.replay_frames(episode_id)[row - e['start']], task=e['task'])
        return p1q_text.p1q_prompt(condition, e['instruction'], frame)

    def pm_row(self, row):
        return self.pm[int(self.pm_index[row])]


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
            'p1qax-' + tag, OPENPI_CLIENT)],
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
                  server.pid, 'p1qax-' + tag, OPENPI_CLIENT, TOKENIZER, PYLIB))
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
    ep = tables.episodes[episode_id]
    rec = res['record']
    out = {'episode_id': episode_id, 'condition': condition, 'exit_code': res['exit_code'], 'wall_s': res['wall_s']}
    if not rec or rec.get('outcome') == 'error':
        out.update(ok=False, error=(rec or {}).get('error', 'no episode record'))
        return out
    ctx = rec['context']
    instr = rec['task_goal']
    step_fields, step_w7 = ctx['step_fields'], ctx.get('step_w7') or []
    n = min(len(step_fields), len(step_w7), ep['frames'])
    mism = dict({'fields': [], 'instruction': [], 'step_w7_missing': [], 'decode_progress': [], 'decode_memory': []},
                **{c: [] for c in CONDS})
    for k in range(n):
        row = ep['start'] + k
        pm = tables.pm_row(row)
        off_instr, off_p, off_m = w7_text.split_pm(pm)
        if tuple(step_fields[k]) != (off_p, off_m):
            mism['fields'].append(k)
        if instr != off_instr:
            mism['instruction'].append(k)
        if not isinstance(step_w7[k], dict):
            mism['step_w7_missing'].append(k)
            continue
        for c in CONDS:
            if step_w7[k].get(c) != tables.offline(row, c, episode_id):
                mism[c].append(k)
        for c in P1Q:
            got = step_w7[k].get(c)
            try:
                _, prog, mem = p1q_text.split(c, got)
            except (p1q_text.P1QTextError, AttributeError):
                mism['decode_progress'].append(k)
                continue
            if 'progress: ' + prog != pm.split('\n')[1]:
                mism['decode_progress'].append(k)
            if 'memory: ' + mem != tables.offline(row, 'I+M-g2').split('\n')[1]:
                mism['decode_memory'].append(k)
    sent = [ctx['prompts_unique'][j] for j in ctx['chunk_prompt_index']]
    chunk_bad = []
    for step, text in zip(ctx['chunk_step'], sent):
        if step < ep['frames'] and text != tables.offline(ep['start'] + step, condition, episode_id):
            chunk_bad.append(step)
    beyond = len(step_fields) - n
    align = []
    for r in tables.alignment:
        if r['episode_id'] == episode_id and int(r['frame']) < n and isinstance(step_w7[int(r['frame'])], dict):
            online = {c: step_w7[int(r['frame'])][c] for c in P1Q}
            align.append({'row': int(r['row']), 'frame': int(r['frame']), 'online': online,
                          'equal_offline': all(online[c] == tables.offline(int(r['row']), c, episode_id) for c in online)})
    out['alignment_rows'] = align
    out.update(outcome=rec['outcome'], online_frames=len(step_fields), release_frames=ep['frames'], frames_compared=n,
               frames_not_compared=max(0, ep['frames'] - n) + max(0, beyond), chunks_compared=len(sent),
               frames_with_memory=sum(1 for k in range(n) if step_fields[k][1] != 'none'),
               frames_with_memory_refs=sum(1 for k in range(n) if w7_text.SPAN.search(step_fields[k][1])),
               mismatches={k: v[:10] for k, v in mism.items()}, mismatch_counts={k: len(v) for k, v in mism.items()},
               chunk_mismatches=chunk_bad[:10], chunk_mismatch_count=len(chunk_bad),
               coordinate_free=all(not w7_text.SPAN.search(t.split('\n')[-1]) for t in sent),
               example_sent=sent[len(sent) // 2] if sent else None,
               ok=not any(mism.values()) and not chunk_bad and res['exit_code'] == 0 and n > 0)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--episodes', default='alignment', help="'alignment' (the 32 demos of the W1 alignment sample, two per "
                                                           "task) or Task-epNNN,...")
    p.add_argument('--no-extra', action='store_true', help='skip the two I+M-g2 runner-condition runs')
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('--timeout', type=int, default=1800)
    p.add_argument('--replay', type=Path, default=ROOT / 'logs/w7-20261016/replay',
                   help='w7_replay.py output: offline p1q texts rendered from its frame records')
    p.add_argument('--release', type=Path, help='built p1q release: compare with its I+PM-g2 table instead')
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    code = code_dir(a.work)
    tables = Tables(a.replay, a.release)
    if a.episodes == 'alignment':
        episodes = list(dict.fromkeys(r['episode_id'] for r in tables.alignment))
    else:
        episodes = [x for x in a.episodes.split(',') if x]
    jobs = [(e, MAIN) for e in episodes] + ([] if a.no_extra else [x for x in EXTRA if x[0] in episodes])
    started = time.time()
    results = []
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        futures = [(e, c, pool.submit(run_one, a.work, code, e, c, tables.episodes[e], a.timeout)) for e, c in jobs]
        for e, c, f in futures:
            try:
                res = f.result()
                cmp = compare(tables, e, c, res)
            except Exception as exc:  # noqa: BLE001
                cmp = {'episode_id': e, 'condition': c, 'ok': False, 'error': repr(exc)[:500]}
            results.append(cmp)
            print(json.dumps({k: cmp.get(k) for k in ('episode_id', 'condition', 'ok', 'outcome', 'frames_compared',
                                                      'frames_with_memory_refs', 'chunks_compared', 'mismatch_counts',
                                                      'chunk_mismatch_count', 'wall_s', 'error')}), flush=True)
    main_runs = [r for r in results if r['condition'] == MAIN]
    summary = {'version': p1q_text.VERSION, 'p1q_text_sha256': p1q_text.module_sha256(),
               'w7_text_sha256': w7_text.module_sha256(),
               'w7_spatial_sha256': hashlib.sha256((HERE.parent / 'w7' / 'w7_spatial.py').read_bytes()).hexdigest(),
               'overlay': json.loads((HERE / 'eval_overlay' / 'OVERLAY.json').read_text())['files'],
               'release_compared': (str(a.release) if a.release else
                                    'p1q renders of the w7 replay records in %s; w7 texts: %s tables' % (a.replay, W7_RELEASE)),
               'episodes': len(episodes), 'tasks': sorted({r['episode_id'].rsplit('-ep', 1)[0] for r in main_runs}),
               'runs': len(results), 'ok_runs': sum(bool(r.get('ok')) for r in results),
               'frames_compared': sum(r.get('frames_compared', 0) for r in main_runs),
               'frames_with_memory': sum(r.get('frames_with_memory', 0) for r in main_runs),
               'frames_with_memory_refs': sum(r.get('frames_with_memory_refs', 0) for r in main_runs),
               'frames_not_compared': sum(r.get('frames_not_compared', 0) for r in main_runs),
               'texts_compared_per_frame': CONDS,
               'chunks_compared': sum(r.get('chunks_compared', 0) for r in results),
               'chunks_by_condition': {c: sum(r.get('chunks_compared', 0) for r in results if r['condition'] == c)
                                       for c in (MAIN, 'I+M-g2')},
               'seconds': round(time.time() - started), 'results': results}
    summary['all_ok'] = summary['ok_runs'] == summary['runs'] and summary['runs'] > 0
    (a.work / 'audit-result.json').write_text(json.dumps(summary, indent=1) + '\n')
    print('P1Q_TEXT_AUDIT_%s %s' % ('PASS' if summary['all_ok'] else 'FAIL', json.dumps(
        {k: summary[k] for k in ('runs', 'ok_runs', 'frames_compared', 'frames_with_memory_refs', 'chunks_compared',
                                 'frames_not_compared', 'seconds')})), flush=True)
    sys.exit(0 if summary['all_ok'] else 1)


if __name__ == '__main__':
    main()
