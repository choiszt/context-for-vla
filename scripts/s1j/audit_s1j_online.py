#!/usr/bin/env python3
"""Online-vs-offline byte identity of the S1j text C[0,5,6,7]_F[P2,S1j] (condition I+PM-J; Context-for-VLA, 2026-10-26;
the experiment record), dev host, CPU rendering. The method of scripts/w8/w8_text_audit.py.

The real closed-loop runner -- the S1j eval overlay's robomme_eval_w1.py with the overlay robomme_context.py and
robomme_s1j.py (scripts/s1j/eval_overlay, i.e. exactly the code an S1j eval bundle stages) -- runs release demos
(--dataset train, the demo's own seed) with --condition I+PM-J --context-every-step against
scripts/w1/robomme_audit_server.py, which serves the demo's recorded actions. Compared per frame k (row = episode start
+ k of the release):
  * fields     the online generator's (progress, memory) == the W1 I+PM fields of the row;
  * text       robomme_s1j.render(online instruction, online fields) == the release's prompts-I+PM-J row (every frame);
  * sent       the prompts the runner actually sent at its chunk starts == the release rows of those frames;
  * instruction  the online task goal == the release instruction.
Frames after the online episode ended are not compared and are counted.

  audit_s1j_online.py --work /tmp/s1j-online [--episodes alignment|Task-epNNN,...] [--jobs 2] [--exec-horizon 5]
Default episodes: the W1 alignment / consistency-audit demos, two per task (32). Writes <work>/audit-result.json and
--out (default logs/s1j-20261026/online-audit.json); exit 0 only if every compared frame and chunk agrees. Wrap in Prints S1J_ONLINE_PASS / _FAIL.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import robomme_s1j as S  # noqa: E402

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RELEASE = ROOT / 'datasets/s1j-robomme-text-20261026'
W1_RELEASE = ROOT / 'datasets/w1-robomme-20260929'
OVERLAY = HERE / 'eval_overlay'
SIMRT = Path('/tmp/context-vla-runtime-20260929/robomme')
OPENPI_CLIENT = ROOT / 'third_party/openpi/packages/openpi-client/src'
TOKENIZER = ROOT / 'cache/big_vision/paligemma_tokenizer.model'
PYLIB = ROOT / 'envs/w1-pylib-20260929'
PM_RE = re.compile(r'^(.*)\nprogress: (.*)\nmemory: (.*)$', re.S)
CODE = ('robomme_eval_w1.py', 'robomme_context.py', 'robomme_s1j.py')


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_dir(work):
    d = work / 'code'
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    rec = json.loads((OVERLAY / 'OVERLAY.json').read_text())
    for name in CODE:
        shutil.copyfile(OVERLAY / name, d / name)
        want = rec['staged'][name] if name in rec['staged'] else rec['files'][name]['overlay_sha256']
        if sha_file(d / name) != want:
            raise SystemExit('%s differs from the overlay record' % name)
    if sha_file(d / 'robomme_s1j.py') != S.module_sha256():
        raise SystemExit('overlay robomme_s1j.py differs from scripts/s1j')
    return d


class Tables:
    def __init__(self, release):
        self.episodes = {e['episode_id']: e for e in json.loads((release / 'episodes.json').read_text())}
        self.pm = json.loads((release / 'prompts-I+PM.json').read_text())
        self.pm_index = np.load(release / 'prompts-I+PM.npy', mmap_mode='r')
        self.sj = json.loads((release / ('prompts-%s.json' % S.CONDITION)).read_text())
        self.sj_index = np.load(release / ('prompts-%s.npy' % S.CONDITION), mmap_mode='r')
        self.alignment = json.loads((release / 'alignment-sample.json').read_text())['rows']

    def fields(self, row):
        return PM_RE.match(self.pm[int(self.pm_index[row])]).groups()

    def s1j(self, row):
        return self.sj[int(self.sj_index[row])]


def run_one(work, code, episode_id, ep, timeout_s, exec_horizon):
    task, num = episode_id.rsplit('-ep', 1)
    tag = '%s-IPMJ' % episode_id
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
            's1jax-' + tag, OPENPI_CLIENT)],
        stdout=open(d / 'server.log', 'w'), stderr=subprocess.STDOUT)
    try:
        for _ in range(240):
            if (d / 'port.json').is_file() and (d / 'port.json').stat().st_size:
                break
            if server.poll() is not None:
                raise RuntimeError('audit server exited: ' + (d / 'server.log').read_text()[-500:])
            time.sleep(0.5)
        frames = int(ep['frames'])
        cmd = ('exec "$ROBOMME_PY" %s --out %s --tasks %s --episodes %s --dataset train --max-steps %d '
               '--exec-horizon %d --condition %s --context-dir %s --context-every-step --render cpu --video none '
               '--port-file %s --server-pid %d --expect-instance %s --no-rerun-errors --openpi-client-src %s '
               '--tokenizer %s --pylib %s'
               % (code / 'robomme_eval_w1.py', out, task, int(num), frames + 50, exec_horizon, S.CONDITION, code,
                  d / 'port.json', server.pid, 's1jax-' + tag, OPENPI_CLIENT, TOKENIZER, PYLIB))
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


def compare(tables, episode_id, res):
    ep = tables.episodes[episode_id]
    rec = res['record']
    out = {'episode_id': episode_id, 'exit_code': res['exit_code'], 'wall_s': res['wall_s']}
    if not rec or rec.get('outcome') == 'error':
        out.update(ok=False, error=(rec or {}).get('error', 'no episode record'))
        return out
    ctx = rec['context']
    instr = rec['task_goal']
    step_fields = ctx['step_fields'] or []
    n = min(len(step_fields), ep['frames'])
    mism = {'fields': [], 'text': [], 'instruction': []}
    for k in range(n):
        row = ep['start'] + k
        off = tables.fields(row)
        if instr != off[0]:
            mism['instruction'].append(k)
        if tuple(step_fields[k]) != off[1:]:
            mism['fields'].append(k)
        if S.render(instr, *step_fields[k]) != tables.s1j(row):
            mism['text'].append(k)
    sent = [ctx['prompts_unique'][j] for j in ctx['chunk_prompt_index']]
    chunk_bad, chunks = [], 0
    for step, text in zip(ctx['chunk_step'], sent):
        if step < ep['frames']:
            chunks += 1
            if text != tables.s1j(ep['start'] + step):
                chunk_bad.append(step)
    beyond = len(step_fields) - n
    align = []
    for r in tables.alignment:
        if r['episode_id'] == episode_id and int(r['frame']) < n:
            k = int(r['frame'])
            online = S.render(instr, *step_fields[k])
            align.append({'row': int(r['row']), 'frame': k, 'equal_sample': online == r['texts'][S.CONDITION]})
    examples = {}
    for key, ks in mism.items():
        if ks:
            k = ks[0]
            examples[key] = {'frame': k, 'online_fields': step_fields[k], 'offline': tables.s1j(ep['start'] + k)}
    out.update(outcome=rec['outcome'], condition=ctx.get('condition'), online_frames=len(step_fields),
               release_frames=ep['frames'], frames_compared=n,
               frames_not_compared=max(0, ep['frames'] - n) + max(0, beyond), chunks_compared=chunks,
               mismatch_counts={k: len(v) for k, v in mism.items()}, mismatches={k: v[:10] for k, v in mism.items()},
               mismatch_examples=examples, chunk_mismatches=chunk_bad[:10], chunk_mismatch_count=len(chunk_bad),
               alignment_rows=align, example_sent=sent[len(sent) // 2] if sent else None,
               ok=(not any(mism.values()) and not chunk_bad and res['exit_code'] == 0 and n > 0
                   and ctx.get('condition') == S.CONDITION and all(x['equal_sample'] for x in align)))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--release', type=Path, default=RELEASE)
    p.add_argument('--episodes', default='alignment', help="'alignment' (2 demos per task) or Task-epNNN,...")
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('--timeout', type=int, default=1800)
    p.add_argument('--exec-horizon', type=int, default=5)
    p.add_argument('--out', type=Path, default=ROOT / 'logs/s1j-20261026/online-audit.json')
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    code = code_dir(a.work)
    tables = Tables(a.release)
    if a.episodes == 'alignment':
        episodes = sorted({r['episode_id'] for r in tables.alignment})
    else:
        episodes = [x for x in a.episodes.split(',') if x]
    started = time.time()
    results = []
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        futures = [(e, pool.submit(run_one, a.work, code, e, tables.episodes[e], a.timeout, a.exec_horizon))
                   for e in episodes]
        for e, f in futures:
            try:
                cmp = compare(tables, e, f.result())
            except Exception as exc:  # noqa: BLE001
                cmp = {'episode_id': e, 'ok': False, 'error': repr(exc)[:500]}
            results.append(cmp)
            print(json.dumps({k: cmp.get(k) for k in ('episode_id', 'ok', 'outcome', 'frames_compared', 'chunks_compared',
                                                      'mismatch_counts', 'chunk_mismatch_count', 'wall_s', 'error')}),
                  flush=True)
    overlay = json.loads((OVERLAY / 'OVERLAY.json').read_text())
    summary = {'tool': 'scripts/s1j/audit_s1j_online.py', 'tool_sha256': sha_file(Path(__file__)),
               'at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'release': a.release.name,
               'release_manifest_sha256': sha_file(a.release / 'manifest.json'), 'condition': S.CONDITION,
               'robomme_s1j_sha256': S.module_sha256(), 'overlay': {n: (overlay['files'].get(n) or {}).get(
                   'overlay_sha256') or overlay['staged'].get(n) for n in CODE},
               'overlay_sources_sha256': {n: v['source_sha256'] for n, v in overlay['files'].items()},
               'exec_horizon': a.exec_horizon, 'episodes': len(episodes),
               'tasks': sorted({e.rsplit('-ep', 1)[0] for e in episodes}), 'runs': len(results),
               'ok_runs': sum(bool(r.get('ok')) for r in results),
               'frames_compared': sum(r.get('frames_compared', 0) for r in results),
               'frames_not_compared': sum(r.get('frames_not_compared', 0) for r in results),
               'chunks_compared': sum(r.get('chunks_compared', 0) for r in results),
               'seconds': round(time.time() - started), 'results': results}
    summary['all_ok'] = summary['ok_runs'] == summary['runs'] and summary['runs'] > 0
    (a.work / 'audit-result.json').write_text(json.dumps(summary, indent=1) + '\n')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=1) + '\n')
    print('S1J_ONLINE_%s %s' % ('PASS' if summary['all_ok'] else 'FAIL', json.dumps(
        {k: summary[k] for k in ('runs', 'ok_runs', 'frames_compared', 'chunks_compared', 'seconds')})), flush=True)
    sys.exit(0 if summary['all_ok'] else 1)


if __name__ == '__main__':
    main()
