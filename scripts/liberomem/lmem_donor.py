"""Wrong-demonstration text for the LIBERO-Mem closed loop (Context-for-VLA, 2026-11-10;
project notes B: "another demonstration's text at the same
step"). install(L) changes lmem_eval_runner (L) in memory only, everything else running as lmem_eval_runner.py itself:
  * every policy call's prompt keeps the episode's instruction and carries, for the level's fields (progress / memory),
    the lines of another training demonstration of the same task at the same control step: the release's per-frame text
    (prompts-<level>.json / .npy, the strings the policies were trained on) of a training episode of that task chosen
    per (task, initial state) by a stable hash, at frame min(step, frames - 1);
  * the episode's own text is still computed (Memory ticks as before) and dropped;
  * <output-dir>/donor-runner.json records this module, the release and its tables; <output-dir>/donor-log.jsonl one
    line per policy call (episode, step, donor episode and frame).
Level I is served unchanged (no fields). The release is LADDER_RELEASE_DIR (the plan's runner_env), else the default.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import hashlib
import json
import os
import pathlib

import numpy as np

DEFAULT_RELEASE = ('$CVLA_ROOT/datasets/libero-mem-release-20261101-v1').replace("$CVLA_ROOT", CVLA_ROOT)
FIELDS = {'I+P': ('progress',), 'I+M': ('memory',), 'I+PM': ('progress', 'memory')}
STATE = {}


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


class Donor:
    def __init__(self, release, level):
        self.release_dir, self.level = pathlib.Path(release), level
        episodes = json.loads((self.release_dir / 'episodes.json').read_text())
        self.by_task = {}
        for e in sorted(episodes, key=lambda e: e['start']):
            if e['role'] == 'train':
                self.by_task.setdefault(int(e['task_no']), []).append(e)
        self.strings = json.loads((self.release_dir / ('prompts-%s.json' % level)).read_text())
        self.index = np.load(self.release_dir / ('prompts-%s.npy' % level), mmap_mode='r')
        self.release = json.loads((self.release_dir / 'manifest.json').read_text()).get('release')

    def pick(self, task_no, init):
        episodes = self.by_task.get(int(task_no))
        if not episodes:
            raise ValueError('no training demonstration of LIBERO-Mem task %s in %s' % (task_no, self.release_dir))
        h = int(hashlib.sha256(('lmem-wrong-context|%d|%d' % (int(task_no), int(init))).encode()).hexdigest()[:16], 16)
        return episodes[h % len(episodes)]

    def lines(self, task_no, init, step):
        donor = self.pick(task_no, init)
        frame = min(max(int(step), 0), int(donor['frames']) - 1)
        text = self.strings[int(self.index[int(donor['start']) + frame])]
        lines = [l for l in text.split('\n')[1:] if l.split(': ', 1)[0] in FIELDS[self.level]]
        names = [l.split(': ', 1)[0] for l in lines]
        if names != list(FIELDS[self.level]):
            raise ValueError('donor text of %s frame %d has fields %s, level %s needs %s'
                             % (donor.get('episode_index'), frame, names, self.level, FIELDS[self.level]))
        return lines, {'donor_episode_index': donor.get('episode_index'), 'donor_demo': donor.get('demo'),
                       'donor_frame': frame, 'donor_release': self.release}


def install(L, output_dir=None):
    """Patch lmem_eval_runner module L (and its pilot / text modules) in memory; idempotent."""
    if STATE.get('installed'):
        return
    release = pathlib.Path(os.environ.get('LADDER_RELEASE_DIR') or DEFAULT_RELEASE)
    donors = {}
    base_diag = L.pilot.EpisodeDiagnostics

    class TrackedDiagnostics(base_diag):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            STATE['diag'] = self   # run_episode sets .step every control step, before it builds the prompt

    L.pilot.EpisodeDiagnostics = TrackedDiagnostics
    base_run = L.run_episode

    def run_episode(official, client, task_no, init, condition, spec, args, attempt):
        STATE.update(task_no=int(task_no), init=int(init['init']), args=args,
                     key=L.episode_key(int(task_no) - 1, init['init'], condition))
        return base_run(official, client, task_no, init, condition, spec, args, attempt)

    L.run_episode = run_episode
    base_prompt = L.T.prompt

    def prompt(level, instruction, texts):
        if level not in FIELDS:
            return base_prompt(level, instruction, texts)
        base_prompt(level, instruction, texts)   # the template's own checks on the episode's text, then dropped
        if level not in donors:
            donors[level] = Donor(release, level)
        step = int(getattr(STATE['diag'], 'step', 0))
        lines, info = donors[level].lines(STATE['task_no'], STATE['init'], step)
        args = STATE.get('args')
        if args is not None and getattr(args, 'output_dir', None):
            with open(pathlib.Path(args.output_dir) / 'donor-log.jsonl', 'a') as fh:
                fh.write(json.dumps(dict(info, episode_key=STATE['key'], step=step, level=level)) + '\n')
        return '\n'.join([instruction] + lines)

    L.T.prompt = prompt
    STATE['installed'] = True
    if output_dir is not None:
        out = pathlib.Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        here = pathlib.Path(__file__).resolve()
        rec = {'probe': 'wrong', 'module': str(here), 'module_sha256': sha_file(here), 'release': str(release),
               'tables': {n: sha_file(release / n) for n in ('episodes.json', 'manifest.json')},
               'rule': 'per (task, initial state) a training episode of the task by sha256("lmem-wrong-context|task_no|init"); '
                       'its prompts-<level> text at frame min(step, frames - 1); the episode instruction kept'}
        tmp = out / 'donor-runner.json.tmp'
        tmp.write_text(json.dumps(rec, indent=1) + '\n')
        os.replace(tmp, out / 'donor-runner.json')
