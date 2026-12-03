#!/usr/bin/env python3
"""Part 2 closed-loop RoboCasa365 evaluation: the bundle's RoboCasa runner with the prompt written by the harness
(Context-for-VLA, 2026-11-03; a project note 2.1 and 5, a project note). Python 3.11, the RoboCasa sim runtime. Same command line, policy protocol and output layout as the
bundle's robocasa_eval.py (next to this file), so a W1 shard runs it in its place with its runner condition.

Every condition of the bundle's runner keeps its own code path (I = C[0], I+PM = C[0,5,6]_F[P0] truth text on the v2.4
bundles, ...). Added conditions, whose prompt comes from the harness (harness_server.py: its own process, spawned once
per runner, fed only observation messages):
  P2E          writer echo, the harness returns the instruction: plumbing, must equal I episode for episode
  P2T          writer perc-truth: the simulator's perception of the chunk-start frame, computed online by the code that
               made the released perception labels (datasets/robocasa-perception-20261030-v1, replay-v231 records):
               robocasa_context_v23's EpisodeContext observes after the reset and after every env.step (its stable
               locations, 3 frames, and fixture states, 2 frames), then w8rc_scene_frame ->
               robocasa_perception_labels.robocasa_frame_labels_full -> vlm_frames_casa.target (the VLM training target)
  P2V-<name>   writer perc-vlm with the VLM endpoint <name> of p2-eval.json (zero-shot, SFT, DAgger)
The harness gets the policy's own inputs of the chunk-start frame: the observation the latest env.reset / env.step
returned (256 x 256 video.robot0_agentview_left / _right / eye_in_hand, the frames of the clean re-render the VLM frames
come from, unflipped) and robocasa_obs.policy_state.
The frozen episode loop is not copied; four hooks:
  rce.setup_context   a P2 condition gets this module as CONTEXT (EpisodeContext / VERSION / GUARD_VERSION); the
                      tokenizer and the length budget stay the runner's, so a harness text over budget is an error.
                      The harness is spawned with the same tokenizer and pylib, and every start carries max_tokens =
                      the runner's budget: the harness rules fit their text to it (v24 order: oldest memory, then
                      oldest progress) and refuse a chunk they cannot fit
  rce.run_episode     keeps the episode's latest observation (env.reset / env.step wrapped for the episode) and closes the
                      harness episode after the loop (EpisodeContext opens it after the reset); harness-episodes-runner-
                      <id>.jsonl gets its audit, the row its p2 block (void: the episode does not count). A refused
                      message raises inside the loop, so that episode is an error like any other
  rce.Connection.connect  the runner requires the W1 server's eval_condition to be --condition; a P2 condition's text
                      has the format of the served condition SERVE[writer] (echo: I, the bare instruction; the harness
                      rules: C[0,5,6]_F[P0] = I+PM), so that one is checked, and the server audits every prompt against it
  argparse            --condition accepts the P2 names
Reset scenes: robocasa_scene_order (next to this file) is applied before the runner starts, so an episode seed gives one
scene and every tier of an episode (B0, B1, the P2 writers) starts from it; robocasa alone picks one of several counter
regions by memory address (about 1 cell in 6 of the Part 1 evaluations). P2_SCENE_ORDER=0 turns it off; the version is
in the runner record (context.scene_order) and the manifest.
Configuration: p2-eval.json next to this file, frozen with the bundle:
  {"tables": [paths relative to the bundle root or absolute], "vlms": {name: "url:http://[addr]:port,model=M" |
   "discovery:/shared/..."}, "serve_condition": {writer: condition} (optional, overrides SERVE)}
Smoke tests only: P2_TRUTH_LOG=1 also computes the P2T truth under P2E and writes it to p2/truth-runner-<id>.jsonl (the
segmentation pass draws into its own framebuffer: the policy images and the physics do not change).
"""
import argparse
import hashlib
import json
import os
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import robocasa_eval as rce  # noqa: E402
import robocasa_obs as ro  # noqa: E402
import robocasa_scene_order  # noqa: E402
import harness_client as hc  # noqa: E402
_PATH = list(sys.path)
import robocasa_perception_labels as rcl  # noqa: E402  (the perception release's label module, bundled)
import vlm_frames_casa as vfc  # noqa: E402  (target(): the VLM training target of a frame's labels)
sys.path[:] = _PATH   # vlm_frames_casa puts the NAS source tree first; this bundle's modules must stay first
if vfc.rcl is not rcl:
    raise ImportError('vlm_frames_casa bound another robocasa_perception_labels')

VERSION = 'p2-robocasa-runner-v1'
GUARD_VERSION = 'p2-harness-text-v1'   # the harness writes the text; the runner checks its token count only
CONFIG = HERE / 'p2-eval.json'
CFG = json.loads(CONFIG.read_text()) if CONFIG.is_file() else {'tables': [], 'vlms': {}}
WRITERS = {'P2E': ('echo', None), 'P2T': ('perc-truth', None)}
WRITERS.update(('P2V-' + name, ('perc-vlm', name)) for name in sorted(CFG.get('vlms', {})))
SERVE = {'echo': 'I', 'perc-truth': 'I+PM', 'perc-vlm': 'I+PM'}
SERVE.update(CFG.get('serve_condition', {}))
IMAGES =(('left', 'video.robot0_agentview_left'), ('right', 'video.robot0_agentview_right'),
          ('wrist', 'video.robot0_eye_in_hand'))
CODE = ('run_p2_robocasa.py', 'robocasa_eval.py', 'robocasa_obs.py', 'robocasa_scene_order.py', 'harness_client.py',
        'harness_server.py', 'obs_protocol.py', 'vlm_schema.py', 'vlm_frames_casa.py', 'robocasa_perception_labels.py',
        'robocasa_context_v23.py', 'w8rc_state.py', 'p2-eval.json')
TRUTH_LOG = os.environ.get('P2_TRUTH_LOG') == '1'
SCENE_ORDER = None   # robocasa_scene_order.VERSION once main() applied it


class P2Error(RuntimeError):
    pass


class Seen:
    """What the hooks saw last."""
    args = None
    item = None
    obs = None          # the observation the latest env.reset / env.step of the open episode returned
    steps = 0           # env.step calls in the open episode (the frame index of the next prompt)
    episode = None      # the episode's harness bookkeeping (run_episode); 'open' once its start was accepted
    harness = None


def p2_dir():
    d = Seen.args.out / 'p2'
    d.mkdir(parents=True, exist_ok=True)
    return d


def harness():
    if Seen.harness is None:
        root = HERE.parent
        tables = [t if os.path.isabs(t) else str(root / t) for t in CFG.get('tables', [])]
        vlms = ['%s=%s' % (n, s) for n, s in sorted(CFG.get('vlms', {}).items())]
        runner = 'runner-%s' % Seen.args.runner_id
        # the harness counts with the runner's tokenizer; sentencepiece sits in pylib, which a child process only sees
        # when told (rce.setup_context filled both in)
        Seen.harness = hc.spawn_harness(Seen.args.out / 'harness' / runner, tables=tables, vlms=vlms,
                                        tokenizer=Seen.args.tokenizer, pylib=Seen.args.pylib)
        rce.atomic_json(p2_dir() / ('manifest-%s.json' % runner), {
            'version': VERSION, 'config': CFG, 'conditions': {c: list(w) for c, w in WRITERS.items()},
            'serve_condition': SERVE, 'scene_order': SCENE_ORDER, 'max_tokens': rce.PROMPT_BUDGET,
            'code_sha256': {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in CODE if (HERE / n).is_file()},
            'tables_sha256': {t: hashlib.sha256(pathlib.Path(t).read_bytes()).hexdigest() for t in tables},
            'harness': Seen.harness.health(), 'at': rce.utc_now()})
    return Seen.harness


def truth_perception(inner, env):
    """The released labels' code path on this frame: the v2.3 tracker's (scene, record) after its observe of this frame
    -> the label function -> the VLM training target {objects: [label, point, held, in, size], fixtures: [label, state]}.
    The label function's fourth output (sim) is privileged and never leaves this function."""
    scene, rec = inner.w8rc_scene_frame(env)
    objects, fixtures, _state, _sim = rcl.robocasa_frame_labels_full(scene, rec)
    return vfc.target({'objects': objects, 'fixtures': fixtures})


# ------------------------------------------------------------------------------------------------ the P2 context
class EpisodeContext:
    """The runner's context object for a P2 condition: made after the reset, observe(env) after the reset and after
    every env.step, prompt_guarded(...) at every chunk start, fields() / events for the episode row."""

    def __init__(self, env, instruction):
        ep, it, a = Seen.episode, Seen.item, Seen.args
        if ep is None or ep['open']:
            raise P2Error('P2 context outside its harness episode')
        self.env, self.instruction, self.events, self._fields = env, instruction, [], {}
        self.inner = None
        if ep['writer'] == 'perc-truth' or TRUTH_LOG:
            import robocasa_context_v23 as rc23     # the tracker that made the perception records
            self.inner = rc23.EpisodeContext(env, instruction)
        try:
            harness().start(ep['key'], 'CASA', it['task'], instruction, ep['writer'], vlm=ep['vlm'],
                            chunk_steps=a.replan_steps, seed=it['episode_seed'], max_tokens=rce.PROMPT_BUDGET,
                            meta={'task_id': it['task'], 'init': it['name'], 'condition': ep['condition'],
                                  'attempt': ep['attempt'], 'runner': VERSION})
        except hc.HarnessError as e:
            raise P2Error('harness refused the episode (%s): %s' % (e.code, e))
        ep['open'] = True

    def observe(self, env):
        if self.inner is not None:
            self.inner.observe(env)

    def prompt_guarded(self, condition, max_tokens, tokenizer, n_tokens=None):
        ep, obs = Seen.episode, Seen.obs
        if obs is None or condition != ep['condition']:
            raise P2Error('P2 prompt without the chunk-start observation')
        images = {cam: np.ascontiguousarray(obs[key]) for cam, key in IMAGES}
        t0 = time.perf_counter()
        truth = truth_perception(self.inner, self.env) if self.inner is not None else None
        ep['truth_ms'] += (time.perf_counter() - t0) * 1000
        if TRUTH_LOG and truth is not None:
            with (p2_dir() / ('truth-runner-%s.jsonl' % Seen.args.runner_id)).open('a') as f:
                f.write(json.dumps({'episode': ep['key'], 'chunk': ep['chunks'], 'step': Seen.steps, 'truth': truth},
                                   sort_keys=True) + '\n')
        t0 = time.perf_counter()
        try:
            reply = harness().observe(images, step=Seen.steps, chunk=ep['chunks'], state=ro.policy_state(obs),
                                      truth=truth if ep['writer'] == 'perc-truth' else None)
        except hc.HarnessError as e:
            raise P2Error('harness refused chunk %d (%s): %s' % (ep['chunks'], e.code, e))
        ep['harness_ms'] += (time.perf_counter() - t0) * 1000
        ep['chunks'] += 1
        if reply.get('vlm'):
            ep['vlm_s'] += reply['vlm'].get('latency_s') or 0.0
        text = reply['text']
        n = tokenizer.count(text) if tokenizer is not None else None
        self._fields = {'harness_ms': reply.get('harness_ms'), 'harness_tokens': reply.get('tokens')}
        return text, {'fired': False, 'dropped_memory': 0, 'dropped_progress': 0, 'tokens_before': n, 'tokens': n}

    def fields(self):
        return dict(self._fields)


# ------------------------------------------------------------------------------------------------ hooks
_setup_context = rce.setup_context
_run_episode = rce.run_episode
_connect = rce.Connection.connect


def setup_context(args):
    out = _setup_context(args)
    if args.condition in WRITERS:
        rce.CONTEXT = sys.modules[__name__]
        writer, vlm = WRITERS[args.condition]
        out = dict(out, context_version=VERSION, guard_version=GUARD_VERSION, p2_writer=writer, p2_vlm=vlm,
                   p2_config=CFG)
    if isinstance(out, dict):
        out = dict(out, scene_order=SCENE_ORDER)
    return out


def connect(self):
    a = self.args
    if a.condition not in WRITERS:
        return _connect(self)
    condition, a.condition = a.condition, SERVE[WRITERS[a.condition][0]]
    try:
        return _connect(self)
    finally:
        a.condition = condition


def watch(env):
    """env.reset / env.step keep their observation in Seen for this episode; returns the undo."""
    added = [name for name in ('reset', 'step') if name not in vars(env)]
    reset, step = env.reset, env.step

    def watched_reset(*a, **kw):
        out = reset(*a, **kw)
        Seen.obs, Seen.steps = out[0], 0
        return out

    def watched_step(*a, **kw):
        out = step(*a, **kw)
        Seen.obs = out[0]
        Seen.steps += 1
        return out
    env.reset, env.step = watched_reset, watched_step

    def undo():
        for name in added:
            vars(env).pop(name, None)
    return undo


def run_episode(conn, env, item, args, horizon, record_video):
    if args.condition not in WRITERS:
        return _run_episode(conn, env, item, args, horizon, record_video)
    if item.get('dataset_episode') is not None:
        raise P2Error('P2 conditions run seeded episodes only')
    writer, vlm = WRITERS[args.condition]
    prev = rce.read_json(args.out / 'episodes' / item['task'] / (item['name'] + '.json'))
    attempt = int(prev.get('attempt', 0)) + 1 if prev else 1      # = Runner.run_and_record's
    key = '%s|%s|%s|%s|a%d' % (item['task'], args.split, item['name'], args.condition, attempt)
    Seen.args, Seen.item, Seen.obs, Seen.steps = args, item, None, 0
    Seen.episode = {'key': key, 'condition': args.condition, 'writer': writer, 'vlm': vlm, 'attempt': attempt,
                    'open': False, 'chunks': 0, 'harness_ms': 0.0, 'truth_ms': 0.0, 'vlm_s': 0.0}
    undo = watch(env)
    row = None
    try:
        row, timing, frames = _run_episode(conn, env, item, args, horizon, record_video)
        return row, timing, frames
    finally:
        undo()
        ep, Seen.episode, Seen.obs = Seen.episode, None, None
        if ep['open']:
            try:
                audit = harness().end(steps=row['steps'] if row else None)['audit']
            except hc.HarnessError as e:
                audit = {'error': '%s: %s' % (e.code, e), 'void': True}
        else:
            audit = {'error': 'the harness episode was never opened', 'void': True}
        p2 = {'writer': writer, 'vlm': vlm, 'harness_episode': key, 'void': bool(audit.get('void')),
              'chunks': ep['chunks'], 'harness_ms': round(ep['harness_ms'], 1), 'truth_ms': round(ep['truth_ms'], 1),
              'vlm_s': round(ep['vlm_s'], 2)}
        with (p2_dir() / ('harness-episodes-runner-%s.jsonl' % args.runner_id)).open('a') as f:
            f.write(json.dumps(dict(p2, task=item['task'], episode=item['name'], attempt=attempt,
                                    status=row['status'] if row else 'error',
                                    success=bool(row and row['success']), audit=audit, at=rce.utc_now()),
                               sort_keys=True) + '\n')
        if row is not None:
            row['p2'] = p2


def main():
    global SCENE_ORDER
    if os.environ.get('P2_SCENE_ORDER', '1') != '0':
        SCENE_ORDER = robocasa_scene_order.apply()
    print('SCENE_ORDER %s' % SCENE_ORDER, flush=True)
    real = argparse.ArgumentParser.add_argument

    def add_argument(self, *names, **kw):
        if '--condition' in names and kw.get('choices'):
            kw['choices'] = list(kw['choices']) + [c for c in WRITERS if c not in kw['choices']]
        return real(self, *names, **kw)
    argparse.ArgumentParser.add_argument = add_argument
    rce.setup_context, rce.run_episode, rce.Connection.connect = setup_context, run_episode, connect
    try:
        return rce.main()
    finally:
        argparse.ArgumentParser.add_argument = real
        if Seen.harness is not None:
            Seen.harness.close()


if __name__ == '__main__':
    sys.exit(main())
