#!/usr/bin/env python3
"""Part 2 closed-loop RoboMME evaluation: the W1 runner with the prompt written by the harness.

In the evaluation package this file takes the place of the RoboMME runner (robomme_eval_w1.py); the original runner is
kept beside it as robomme_eval_w1_base.py, unchanged, and is started with the shard's runner condition. Without
P2_WRITER in the environment nothing changes: main() is the base runner's, every condition keeps its own code path (I = C[0], I+PM =
C[0,5,6,7]_F[P2] truth text).

P2_WRITER (an environment variable of the shard; the runner condition stays I+PM, the served condition):
  P2E          writer echo: the harness returns the instruction (plumbing; with runner and served condition I, since
               the W1 server refuses a prompt without the served condition's fields)
  P2T          writer perc-truth: the simulator's perception of the chunk-start frame, computed online by the code of
               the VLM's training labels (w8_state.frame_record -> vlm_frames.mme_frame_labels ->
               vlm_schema.target_entries; w8_state's hooks keep the segmentation masks the observation already carries)
  P2V-<name>   writer perc-vlm with the VLM endpoint <name> of p2-eval.json (zero-shot, SFT, DAgger)
The harness (harness_server.py, its own process, spawned once per runner) gets the policy's own inputs of the
chunk-start frame: front_rgb_list[-1], wrist_rgb_list[-1] (256 x 256 uint8) and the packed state. The base loop is not
copied; two hooks on the base module:
  load_context   a P2 writer gets the base robomme_context behind a thin front: EpisodeContext, update() and fields()
                 run as always (the record keeps the W1 truth fields of every chunk next to the served text, which gives
                 the per-field accuracy), render_prompt asks the harness
  run_episode    the episode's env keeps its latest observation and info (reset, step); the harness episode starts at
                 the first chunk prompt and ends after the loop; the record gets a 'p2' block (void: does not count).
                 A refused message raises inside the loop, so that episode is an error like any other
Perception writers take only the 7 tasks without a demonstration video (harness_robomme.TASKS); a shard with another
task stops at start. Before a P2V episode the runner waits for a fresh discovery file of the VLM (heartbeat within
P2_VLM_FRESH_S, not ended; once seen live, an unreadable file counts as live), up to P2_VLM_WAIT_S; then it stops like a
lost policy server (exit 5, no record written). So does a VLM the harness cannot reach mid-episode: no cut episode is
ever recorded as an error, so long episodes are not filtered out of the P2V arm.
Configuration: p2-eval.json next to this file:
  {"tables": [paths, relative to this directory or absolute], "vlms": {name: "url:http://[addr]:port,model=M" |
   "discovery:/path/server.json" (a glob: any live one of several VLM servers)}}
"""
import glob
import hashlib
import json
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import robomme_eval_w1_base as rew  # noqa: E402  (the original W1 runner)
import harness_client as hc  # noqa: E402

VERSION = 'p2-robomme-runner-v2'      # v2: hooks pass the runner's context arguments through
CONFIG = HERE / 'p2-eval.json'
CFG = json.loads(CONFIG.read_text()) if CONFIG.is_file() else {'tables': [], 'vlms': {}}
WRITERS = {'P2E': ('echo', None), 'P2T': ('perc-truth', None)}
WRITERS.update(('P2V-' + name, ('perc-vlm', name)) for name in sorted(CFG.get('vlms', {})))
WRITER = os.environ.get('P2_WRITER', '').strip()
PERC_TASKS = ('BinFill', 'StopCube', 'PickXtimes', 'SwingXtimes', 'ButtonUnmask', 'ButtonUnmaskSwap', 'PickHighlight')
VLM_WAIT_S = float(os.environ.get('P2_VLM_WAIT_S', '2400'))
VLM_FRESH_S = float(os.environ.get('P2_VLM_FRESH_S', '150'))
TEST_FAIL = float(os.environ.get('P2_TEST_DISCOVERY_FAIL', '0') or 0)   # tests: fail this share of discovery reads
VLM_POLL_S = float(os.environ.get('P2_VLM_POLL_S', '10'))   # reread the discovery this often while waiting
CODE = ('robomme_eval_w1.py', 'robomme_eval_w1_base.py', 'robomme_context.py', 'harness_client.py',
        'harness_server.py', 'harness_robomme.py', 'obs_protocol.py', 'vlm_schema.py', 'vlm_frames.py', 'w8_state.py',
        'p2-eval.json')


class Seen:
    """What the hooks saw last (one episode at a time per runner process)."""
    args = None
    harness = None
    manifest = None
    ep = None           # the open episode's bookkeeping (run_episode)
    obs = None          # the observation the latest env.reset / env.step of the open episode returned
    info = None
    steps = 0           # env.step calls in the open episode
    serial = 0
    vlm_live = set()    # VLM names this runner has seen live


def writer_of(name):
    if name not in WRITERS:
        raise SystemExit('P2_WRITER %r: not one of %s (p2-eval.json vlms)' % (name, sorted(WRITERS)))
    return WRITERS[name]


def runner_tag():
    return 'runner-%s' % str(Seen.args.shard).replace('/', 'of')


def p2_dir():
    d = Seen.args.out / 'p2'
    d.mkdir(parents=True, exist_ok=True)
    return d


def sha_file(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def tables():
    return [t if os.path.isabs(t) else str(HERE / t) for t in CFG.get('tables', [])]


def harness():
    """The runner's harness process, (re)spawned when missing or gone."""
    h = Seen.harness
    if h is not None and h.process is not None and h.process.poll() is None:
        return h
    vlms = ['%s=%s' % (n, s) for n, s in sorted(CFG.get('vlms', {}).items())]
    log_dir = Seen.args.out / 'harness' / runner_tag()
    Seen.harness = hc.spawn_harness(log_dir, tables=tables(), vlms=vlms)
    if Seen.manifest is None:
        Seen.manifest = {'version': VERSION, 'writer': WRITER, 'config': CFG, 'writers': {c: list(w) for c, w in
                                                                                         WRITERS.items()},
                         'code_sha256': {n: sha_file(HERE / n) for n in CODE if (HERE / n).is_file()},
                         'tables_sha256': {t: sha_file(t) for t in tables()}, 'harness': Seen.harness.health(),
                         'at_unix': time.time()}
        rew.atomic_json(p2_dir() / ('manifest-%s.json' % runner_tag()), Seen.manifest)
    return Seen.harness


# ---------------------------------------------------------------------------------------------- VLM readiness
def discovery_files(spec):
    kind, _, target = spec.partition(':')
    if kind != 'discovery':
        return None
    return sorted(glob.glob(target)) if any(c in target for c in '*?[') else [target]


def read_discovery(f):
    """A discovery file's content; OSError / ValueError when it cannot be read (P2_TEST_DISCOVERY_FAIL: tests)."""
    import random
    if TEST_FAIL and random.random() < TEST_FAIL:
        raise OSError('injected discovery read failure (P2_TEST_DISCOVERY_FAIL)')
    return json.loads(pathlib.Path(f).read_text())


def vlm_fresh(name, spec):
    """(ok, detail): a discovery endpoint is ready when a file that was read has a heartbeat within VLM_FRESH_S and
    no 'ended', or when this runner saw it live before and nothing read since says otherwise: a file that another process
    keeps replacing can fail to read, and that means its writer is alive. url endpoints
    are taken as ready (the harness retries them)."""
    files = discovery_files(spec)
    if files is None:
        return True, 'url endpoint'
    seen, unreadable = [], 0
    for f in files:
        try:
            info = read_discovery(f)
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as e:
            unreadable += 1
            seen.append('%s: %s' % (f, type(e).__name__))
            continue
        age = time.time() - float(info.get('heartbeat_unix') or 0)
        if not info.get('ended') and age <= VLM_FRESH_S:
            Seen.vlm_live.add(name)
            return True, '%s (heartbeat %.0f s ago)' % (f, age)
        seen.append('%s: %s' % (f, 'ended %s' % info['ended'] if info.get('ended') else 'heartbeat %.0f s ago' % age))
    if unreadable and name in Seen.vlm_live:
        return True, 'unreadable now, live before (%s)' % '; '.join(seen)
    return False, '; '.join(seen) or 'no discovery file yet'


def wait_vlm(name):
    spec = CFG['vlms'][name]
    t0 = time.time()
    while True:
        ok, detail = vlm_fresh(name, spec)
        if ok:
            return round(time.time() - t0, 1)
        if time.time() - t0 > VLM_WAIT_S:
            raise rew.ServerGone('VLM %s not ready after %.0f s: %s' % (name, VLM_WAIT_S, detail))
        time.sleep(VLM_POLL_S)


# ---------------------------------------------------------------------------------------------- env / builder
class EnvProxy:
    """The episode's env, recording what reset and step return (everything else is the env's own)."""

    def __init__(self, env):
        self._env = env

    def __getattr__(self, name):
        return getattr(self._env, name)

    def reset(self, *a, **k):
        obs, info = self._env.reset(*a, **k)
        Seen.obs, Seen.info, Seen.steps = obs, info, 0
        return obs, info

    def step(self, action):
        out = self._env.step(action)
        Seen.obs, Seen.info = out[0], out[4]
        Seen.steps += 1
        return out


class BuilderProxy:
    def __init__(self, builder):
        self._b = builder

    def __getattr__(self, name):
        return getattr(self._b, name)

    def make_env_for_episode(self, ep):
        return EnvProxy(self._b.make_env_for_episode(ep))


# ---------------------------------------------------------------------------------------------- context front
class P2Context:
    """The context module run_episode sees for a P2 writer: the base robomme_context, with render_prompt = the
    harness text of the chunk-start frame."""

    def __init__(self, base):
        self.base = base
        self.CONDITIONS = base.CONDITIONS
        self.VERSION = '%s+%s' % (base.VERSION, VERSION)
        self.__file__ = getattr(base, '__file__', None)     # the runner record's context_module

    def module_sha256(self):
        return self.base.module_sha256()

    def EpisodeContext(self, task, env):
        ctx = self.base.EpisodeContext(task, env)
        Seen.ep['ctx'] = ctx
        return ctx

    def render_prompt(self, condition, instruction, progress, memory, counter=None, null_spec=None, **kw):
        # kw: the v12 runner's task / episode_id / subgoal / dose_spec (GR00T, Hy, X-VLA, OFT runners); unused here
        return chunk_text(instruction, progress, memory)

    def __getattr__(self, name):          # anything else the runner asks of its context module: the base's
        return getattr(self.base, name)


def frame_arrays():
    import numpy as np
    obs = Seen.obs
    imgs = {}
    for cam, key in (('front', 'front_rgb_list'), ('wrist', 'wrist_rgb_list')):
        a = np.ascontiguousarray(np.asarray(obs[key][-1]))
        if a.shape != (256, 256, 3) or a.dtype != np.uint8:
            raise RuntimeError('p2: %s frame %s %s, expected uint8 (256, 256, 3)' % (cam, a.shape, a.dtype))
        imgs[cam] = a
    state = rew.pack_state(obs['joint_state_list'][-1], obs['gripper_state_list'][-1])
    return imgs, [float(v) for v in np.asarray(state).reshape(-1)]


def truth_entries():
    """The chunk-start frame's perception as the VLM training target (the label code of
    vlm_frames.py, RoboMME: w8 record -> frame labels -> target entries)."""
    import vlm_frames as vf
    import vlm_schema as vs
    import w8_state
    ep = Seen.ep
    if ep.get('scene') is None:
        ep['scene'] = w8_state.scene_info(ep['ctx'])
    rec = w8_state.frame_record(ep['ctx'], Seen.info)
    objs, state, _ = vf.mme_frame_labels(ep['scene'], rec)
    return vs.target_entries({'objects': objs, 'state': state, 'layout': vf.LAYOUT_MME})


def start_episode(instruction):
    ep, args = Seen.ep, Seen.args
    h = harness()
    if h.episode is not None:            # a previous episode that raised before its end: close it first
        try:
            h.end()
        except hc.HarnessError:
            pass
    Seen.serial += 1
    ep['key'] = '%s/%s/ep%03d/%s/n%d' % (args.run_tag, ep['task'], ep['episode'], runner_tag(), Seen.serial)
    h.start(episode=ep['key'], env='MME', task=ep['task'], instruction=instruction, writer=ep['writer'],
            vlm=ep['vlm'], chunk_steps=args.exec_horizon, seed=ep['noise_seed'],
            meta={'condition': args.condition, 'init': ep['episode'], 'runner': args.shard})
    ep['open'] = True
    ep['instruction'] = instruction


def chunk_text(instruction, progress, memory):
    ep = Seen.ep
    if not ep['open']:
        start_episode(instruction)
    imgs, state = frame_arrays()
    truth = truth_entries() if ep['writer'] == 'perc-truth' else None
    t0 = time.perf_counter()
    try:
        reply = harness().observe(imgs, step=Seen.steps, chunk=ep['chunks'], state=state, truth=truth)
    except hc.HarnessError as e:
        if e.code == 'vlm':     # the VLM is gone (the harness retried for minutes): stop like a lost policy server,
            raise rew.ServerGone('VLM lost at chunk %d: %s' % (ep['chunks'], e))   # no record of a cut episode
        raise
    ep['observe_ms'].append(round((time.perf_counter() - t0) * 1000, 1))
    ep['chunks'] += 1
    vlm = reply.get('vlm') or {}
    if vlm.get('latency_s') is not None:
        ep['vlm_s'].append(vlm['latency_s'])
    if reply.get('entries') is None and ep['writer'] == 'perc-vlm':
        ep['parse_failures'] += 1
    text = reply['text']
    # per-field agreement with the W1 truth text of the same chunk (the record keeps both texts)
    want = '%s\nprogress: %s\nmemory: %s' % (instruction, progress, memory)
    got = text.split('\n')
    ep['equal']['text'] += int(text == want)
    ep['equal']['progress'] += int(len(got) == 3 and got[1] == 'progress: %s' % progress)
    ep['equal']['memory'] += int(len(got) == 3 and got[2] == 'memory: %s' % memory)
    return text


def stats(xs):
    xs = sorted(xs)
    if not xs:
        return {'n': 0}
    return {'n': len(xs), 'median': xs[len(xs) // 2], 'p90': xs[min(len(xs) - 1, int(0.9 * len(xs)))],
            'max': xs[-1], 'mean': round(sum(xs) / len(xs), 4)}


def finish_episode(rec):
    ep = Seen.ep
    audit, error = None, None
    if ep['open']:
        try:
            audit = harness().end(steps=rec.get('steps'))['audit']
        except hc.HarnessError as e:
            error = '%s: %s' % (e.code, e)
    block = {'version': VERSION, 'writer_name': WRITER, 'writer': ep['writer'], 'vlm': ep['vlm'],
             'harness_episode': ep.get('key'), 'chunks': ep['chunks'], 'equal_to_truth_text': dict(ep['equal']),
             'observe_ms': stats(ep['observe_ms']), 'vlm_latency_s': stats(ep['vlm_s']),
             'parse_failures': ep['parse_failures'], 'vlm_wait_s': ep.get('vlm_wait_s'),
             'audit': audit, 'end_error': error,
             'void': bool(error) or (bool(audit.get('void')) if audit else ep['open'])}
    line = dict(block, task=ep['task'], episode=ep['episode'], outcome=rec.get('outcome'), steps=rec.get('steps'),
                policy_chunks=rec.get('chunks'))
    with open(p2_dir() / ('harness-episodes-%s.jsonl' % runner_tag()), 'a') as f:
        f.write(json.dumps(line, sort_keys=True) + '\n')
    return block


# ---------------------------------------------------------------------------------------------- hooks
_base_load_context = rew.load_context
_base_run_episode = rew.run_episode


def load_context(args):
    got = _base_load_context(args)      # (ctxmod, counter, null_specs); the v12 runner of the other families adds dose_specs
    if not WRITER:
        return got
    ctxmod = got[0]
    writer, vlm = writer_of(WRITER)
    if ctxmod is None:
        raise SystemExit('P2_WRITER needs --condition (the served condition)')
    if writer != 'echo' and args.condition != 'I+PM':
        raise SystemExit('P2_WRITER %s writes C[0,5,6,7]_F[P2] texts: --condition must be I+PM, not %s'
                         % (WRITER, args.condition))
    tasks = rew.TASKS if args.tasks == 'all' else [t.strip() for t in args.tasks.split(',') if t.strip()]
    if writer != 'echo' and set(tasks) - set(PERC_TASKS):
        raise SystemExit('P2_WRITER %s: no harness rules for %s' % (WRITER, sorted(set(tasks) - set(PERC_TASKS))))
    Seen.args = args
    if writer == 'perc-truth':
        import w8_state
        w8_state.install_hooks()          # before any env exists: masks of every observation on u._w8_seg
    return (P2Context(ctxmod),) + tuple(got[1:])


def run_episode(builder, task, ep, args, client, out_dir, record_video, *ctx_args, **ctx_kw):
    # ctx_args: ctxmod, counter, null_specs (v1 runner) [, dose_specs (v12)], passed through as the runner gave them
    if not WRITER:
        return _base_run_episode(builder, task, ep, args, client, out_dir, record_video, *ctx_args, **ctx_kw)
    writer, vlm = writer_of(WRITER)
    Seen.ep = {'task': task, 'episode': ep, 'writer': writer, 'vlm': vlm, 'open': False, 'chunks': 0,
               'noise_seed': rew.episode_seed(args, task, ep), 'observe_ms': [], 'vlm_s': [], 'parse_failures': 0,
               'equal': {'text': 0, 'progress': 0, 'memory': 0}, 'ctx': None, 'scene': None}
    Seen.obs = Seen.info = None
    if vlm is not None:
        Seen.ep['vlm_wait_s'] = wait_vlm(vlm)       # ServerGone: the runner stops, no record
    harness()
    try:
        rec = _base_run_episode(BuilderProxy(builder), task, ep, args, client, out_dir, record_video, *ctx_args,
                                **ctx_kw)
    except rew.ServerGone:
        finish_episode({'outcome': 'server_gone'})     # the harness log gets its audit; the runner then stops
        raise
    rec['p2'] = finish_episode(rec)
    return rec


rew.load_context = load_context
rew.run_episode = run_episode


def main():
    try:
        return rew.main()
    finally:
        if Seen.harness is not None:
            Seen.harness.close()


if __name__ == '__main__':
    sys.exit(main())
