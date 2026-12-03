#!/usr/bin/env python3
"""Part 2 closed-loop LIBERO-Mem evaluation: the bundle's LIBERO-Mem runner with the prompt written by the harness
(Context-for-VLA, 2026-11-04; a project note sections 4-5, a project note section 6). Python 3.8, the LIBERO sim runtime with the LIBERO-Mem package. Same command line, policy
protocol and output layout as scripts/liberomem/lmem_eval_runner.py (that of run_ladder_eval.py), so the serving
supervisor runs it as a unit's runner_script.

Every condition of the bundle's runner keeps its own code path (I = C[0], I+PM = C[0,5,6]_F[P2] truth text, ...).
Added conditions, whose prompt comes from the harness (harness_server.py, its own process spawned once per runner and
fed only observation messages; rules harness_lmem.py):
  P2E          writer echo (plumbing: on an I-served model it equals I episode for episode)
  P2T          writer perc-truth: the simulator's perception of the chunk-start frame, from the runner's own frame
               record of that step (lmem_state.observe, the corpus's code) through harness_lmem.frame_entries
  P2V-<name>   writer perc-vlm with the VLM endpoint <name> of p2-eval.json
A P2 condition keeps lmem_text.Memory running as I+PM does, so every policy request in the trace has the B1 truth text
of its frame beside the served prompt (the per-field agreement). Hooks on the runner's modules (lmem_eval_runner
imports them as S, T and pilot):
  S.scene, S.observe                  remember the episode's scene and the latest frame record
  pilot.prepare_policy_observation    remember the latest observation (the frame the next prompt is for)
  T.prompt                            the harness text for the P2 conditions (one observe per chunk start)
  run_episode                         opens the harness episode before the loop, closes it after
                                      (harness-episodes.jsonl gets the audit; void: the episode does not count)
  CONDITIONS                          accepts the P2 names
The harness gets the policy's own frames: the 256 x 256 renders in the policy's orientation ([::-1, ::-1], as the
corpus and the VLM frames store them) and the policy state. Before a P2V episode the runner waits for a live discovery
file of its VLM (P2_VLM_WAIT_S, default 2400 s; once seen live, an unreadable file counts as live); without one it stops
(exit 5) and records no episode. A VLM the harness cannot reach mid-episode also stops it with exit 5.
Configuration: p2-eval.json next to this file, frozen with the bundle:
  {"tables": [paths relative to the code root or absolute], "vlms": {name: "url:..." | "discovery:<glob>"}}
"""
import glob
import hashlib
import json
import logging
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'liberomem'))
import lmem_eval_runner as ler  # noqa: E402  (sets up the LIBERO-Mem package on import, as when run itself)
import harness_client as hc  # noqa: E402
import harness_lmem  # noqa: E402

pilot, S, T = ler.pilot, ler.S, ler.T
VERSION = 'p2-lmem-runner-v1'
CONFIG = HERE / 'p2-eval.json'
CFG = json.loads(CONFIG.read_text()) if CONFIG.is_file() else {'tables': [], 'vlms': {}}
WRITERS = {'P2E': ('echo', None), 'P2T': ('perc-truth', None)}
WRITERS.update(('P2V-' + name, ('perc-vlm', name)) for name in sorted(CFG.get('vlms', {})))
CODE = ('run_p2_lmem.py', 'harness_client.py', 'harness_server.py', 'harness_lmem.py', 'harness_robomme.py',
        'obs_protocol.py', 'vlm_schema.py', 'vlm_frames.py', 'p2-eval.json')
VLM_WAIT_S = float(os.environ.get('P2_VLM_WAIT_S', '2400'))
VLM_FRESH_S = float(os.environ.get('P2_VLM_FRESH_S', '150'))
TEST_FAIL = float(os.environ.get('P2_TEST_DISCOVERY_FAIL', '0') or 0)   # tests: fail this share of discovery reads
VLM_POLL_S = float(os.environ.get('P2_VLM_POLL_S', '10'))   # reread the discovery this often while waiting


class Seen:
    """What the hooks saw last (one episode at a time per runner process)."""
    obs = None
    observation = None      # (img, wrist_img, policy_state) of the latest prepare_policy_observation
    rec = None              # the latest lmem_state frame record
    scene = None
    steps = 0               # S.observe calls in the open episode (the step of the next prompt = steps - 1)
    episode = None
    harness = None
    args = None
    vlm_live = set()        # VLM names this runner has seen live


def tables():
    root = HERE.parent.parent
    return [t if os.path.isabs(t) else str(root / t) for t in CFG.get('tables', [])]


def harness():
    h = Seen.harness
    if h is not None and h.process is not None and h.process.poll() is None:
        return h
    vlms = ['%s=%s' % (n, s) for n, s in sorted(CFG.get('vlms', {}).items())]
    Seen.harness = hc.spawn_harness(Seen.args.output_dir / 'harness', tables=tables(), vlms=vlms)
    pilot.atomic_json(Seen.args.output_dir / 'p2-manifest.json', {
        'version': VERSION, 'config': CFG, 'conditions': {c: list(w) for c, w in WRITERS.items()},
        'code_sha256': {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in CODE if (HERE / n).is_file()},
        'tables_sha256': {t: hashlib.sha256(pathlib.Path(t).read_bytes()).hexdigest() for t in tables()},
        'harness': Seen.harness.health(), 'at': pilot.utc_now()})
    return Seen.harness


def vlm_ready(name):
    """Wait for a discovery file of the VLM with a heartbeat within VLM_FRESH_S and no 'ended' (url endpoints: no
    wait); once seen live in this runner, an unreadable file counts as live (on the project NAS a file another host
    keeps replacing often fails to read: its writer is alive; 10-31, 11-04). Seconds waited, or PilotError exit 5 (as
    a lost policy server)."""
    import random
    kind, _, target = CFG['vlms'][name].partition(':')
    t0 = time.time()
    while kind == 'discovery':
        files = sorted(glob.glob(target)) if any(c in target for c in '*?[') else [target]
        unreadable = 0
        for f in files:
            try:
                if TEST_FAIL and random.random() < TEST_FAIL:
                    raise OSError('injected discovery read failure (P2_TEST_DISCOVERY_FAIL)')
                info = json.loads(pathlib.Path(f).read_text())
            except FileNotFoundError:
                continue
            except (OSError, ValueError):
                unreadable += 1
                continue
            if not info.get('ended') and time.time() - float(info.get('heartbeat_unix') or 0) <= VLM_FRESH_S:
                Seen.vlm_live.add(name)
                return round(time.time() - t0, 1)
        if unreadable and name in Seen.vlm_live:
            return round(time.time() - t0, 1)
        if time.time() - t0 > VLM_WAIT_S:
            raise pilot.PilotError('VLM %s not ready after %.0f s (%s)' % (name, VLM_WAIT_S, target), 5)
        time.sleep(VLM_POLL_S)
    return 0.0


# ------------------------------------------------------------------------------------------------ hooks
_scene, _observe = S.scene, S.observe
_prepare_policy_observation = pilot.prepare_policy_observation
_prompt = T.prompt
_run_episode = ler.run_episode


def scene(env, emap):
    out = _scene(env, emap)
    Seen.scene = out
    return out


def observe(env, obs, emap):
    out = _observe(env, obs, emap)
    Seen.rec = out
    Seen.steps += 1
    return out


def prepare_policy_observation(official, obs):
    out = _prepare_policy_observation(official, obs)
    Seen.obs, Seen.observation = obs, out
    return out


def prompt(level, instruction, texts):
    if level not in WRITERS:
        return _prompt(level, instruction, texts)
    ep = Seen.episode
    if ep is None or ep['condition'] != level or Seen.observation is None or Seen.rec is None:
        raise pilot.PilotError('P2 prompt outside its harness episode', 6)
    img = Seen.obs['agentview_image'][::-1, ::-1]
    wrist = Seen.obs['robot0_eye_in_hand_image'][::-1, ::-1]
    t0 = time.perf_counter()
    truth = harness_lmem.frame_entries(Seen.scene, Seen.rec) if WRITERS[level][0] == 'perc-truth' else None
    ep['truth_ms'] += (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    try:
        reply = harness().observe({'agentview': img, 'wrist': wrist}, step=Seen.steps - 1, chunk=ep['chunks'],
                                  state=Seen.observation[2], truth=truth)
    except hc.HarnessError as e:
        # a VLM the harness could not reach for minutes stops the runner as a lost policy server (exit 5): the unit is
        # rerun whole, so no cut episode filters long ones out of the P2V arm (11-04)
        raise pilot.PilotError('harness refused chunk %d (%s): %s' % (ep['chunks'], e.code, e),
                               6 if e.code == 'protocol' else 5 if e.code == 'vlm' else 2)
    ep['harness_ms'] += (time.perf_counter() - t0) * 1000
    ep['chunks'] += 1
    if reply.get('vlm'):
        ep['vlm_s'].append(reply['vlm'].get('latency_s') or 0.0)
    if reply.get('entries') is None and WRITERS[level][0] == 'perc-vlm':
        ep['parse_failures'] += 1
    text = reply['text']
    want = _prompt('I+PM', instruction, texts)          # the B1 truth text of this frame
    ep['equal']['text'] += int(text == want)
    got, ref = text.split('\n'), want.split('\n')
    if len(got) == len(ref) == 3:
        ep['equal']['progress'] += int(got[1] == ref[1])
        ep['equal']['memory'] += int(got[2] == ref[2])
    return text


def run_episode(official, client, task_no, init, condition, spec, args, attempt):
    if condition not in WRITERS:
        return _run_episode(official, client, task_no, init, condition, spec, args, attempt)
    Seen.args = args
    writer, vlm = WRITERS[condition]
    key = ler.episode_key(task_no - 1, init['init'], condition)
    hkey = '%s-attempt%03d' % (key, attempt)
    waited = vlm_ready(vlm) if vlm else None
    h = harness()
    if h.episode is not None:
        try:
            h.end()
        except hc.HarnessError:
            pass
    h.start(hkey, 'LIB', 'libero_mem/%d' % task_no, spec['instruction'], writer, vlm=vlm, chunk_steps=ler.REPLAN,
            seed=args.seed, meta={'suite': ler.SUITE, 'task_id': task_no - 1, 'init': init['init'],
                                  'condition': condition, 'attempt': attempt, 'runner': VERSION})
    Seen.episode = {'key': hkey, 'condition': condition, 'chunks': 0, 'harness_ms': 0.0, 'truth_ms': 0.0, 'vlm_s': [],
                    'parse_failures': 0, 'equal': {'text': 0, 'progress': 0, 'memory': 0}}
    Seen.steps, Seen.observation, Seen.rec, Seen.scene = 0, None, None, None
    row = None
    try:
        row, code = _run_episode(official, client, task_no, init, condition, spec, args, attempt)
    finally:
        ep, Seen.episode = Seen.episode, None
        try:
            audit = harness().end(steps=row['control_steps'] if row else None)['audit']
        except hc.HarnessError as e:
            audit = {'error': '%s: %s' % (e.code, e), 'void': True}
        lat = sorted(ep['vlm_s'])
        rec = {'episode_key': key, 'attempt': attempt, 'harness_episode': hkey, 'writer': writer, 'vlm': vlm,
               'status': row['status'] if row else 'error', 'success': bool(row and row['success']),
               'chunks': ep['chunks'], 'policy_calls': row['policy_calls'] if row else None,
               'harness_ms': round(ep['harness_ms'], 1), 'truth_ms': round(ep['truth_ms'], 1),
               'vlm_latency_s': {'n': len(lat), 'median': lat[len(lat) // 2] if lat else None,
                                 'p90': lat[min(len(lat) - 1, int(0.9 * len(lat)))] if lat else None},
               'parse_failures': ep['parse_failures'], 'equal_to_truth_text': ep['equal'], 'vlm_wait_s': waited,
               'void': bool(audit.get('void')), 'audit': audit, 'at': pilot.utc_now()}
        with (args.output_dir / 'harness-episodes.jsonl').open('a') as f:
            f.write(json.dumps(rec, sort_keys=True) + '\n')
    return row, code


def main():
    ler.CONDITIONS = tuple(ler.CONDITIONS) + tuple(c for c in WRITERS if c not in ler.CONDITIONS)
    S.scene, S.observe = scene, observe
    pilot.prepare_policy_observation = prepare_policy_observation
    T.prompt = prompt
    ler.run_episode = run_episode
    try:
        return ler.main()
    finally:
        if Seen.harness is not None:
            Seen.harness.close()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
