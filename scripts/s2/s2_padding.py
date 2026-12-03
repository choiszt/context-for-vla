#!/usr/bin/env python3
"""S2 padding probes: add tokens, not information, at test time (Context-for-VLA).

Probe design: five paddings x +32/256/1024 tokens on existing checkpoints trained without and with progress / memory text
(robustness only).

Where it runs. The policy servers of the padding evaluations import this module; the base serve script is given two hook lines: install() right after build(),
after_warmup() right before the identity is published. Without S2P_PAD in the environment install() returns None and
the server is the base server. The runner is the base runner, unchanged: it renders the run's own
condition text exactly as in the own-condition evaluation (same seeds, initial states, noise). The server appends the
padding to the END of the received prompt and serves the padded text; the padding never contains a newline, so the
prompt keeps the training layout (instruction line, progress line, memory line; the padding continues the last line)
and the server's own template audit passes unchanged.

Settings ('<type>-a<amount>', the unit kind is 's2p-<setting>'):
  zero-a0    no padding; only the raised text budget of the a1024 settings (pi0.5: masked positions, no new tokens)
  none-aN    'none none ...': the N condition's filler word, i.e. the N suffix made longer
  neu-aN     neutral words (NEUTRAL: nouns unrelated to RoboMME objects, colours, directions, counts and actions),
             drawn with replacement from (salt, task, episode); constant within an episode
  fact-aN    true, decision-irrelevant facts about the setup (FACTS: robot, cameras, table, simulator), the same for
             every task and episode (so they carry no information about any episode's decision), in a
             (salt, task, episode) order, '; '-separated like memory items (lead ' ; '); once the pool is used up a new order
             starts (a1024 repeats part of the pool); constant within an episode
  rep-aN     the current fields again and again: 'progress: <p> memory: <m> progress: <p> ...'; the last copy may be
             cut at a word ('<row, col>' positions are never split); changes when the fields change
  N = 32 | 256 | 1024 tokens, counted in the family's own tokenizer as the model sees the prompt:
    pi0.5  w1_data.token_count (PaliGemma: BOS + cleaned text + '\\n' token); amount = count(padded) - count(own)
    GR00T  GrootModel.text_tokens (Eagle tokenizer of the GR00T processor, no special tokens)
  none/neu are fitted exactly, fact to the amount or 1 below (whole facts in order, later facts that still fit, then a
  word prefix of the next fact; the "; " separator costs a token), rep is cut at a word and never inside a '<row, col>'
  position (up to ~9 tokens below the amount);
  every request logs its actual amount (pad_tokens).
Leads: rep/none/neu continue the last line after one space; fact after ' ; ' (a word boundary in both tokenizers, so
the padding adds the same tokens whatever the memory text ends with), facts joined by '; ' like memory items.
Text budget: pi0.5 serves with max_token_len = 120 + amount + 8 (zero-a0: 1152) instead of the training 120; the
PaliGemma tokenizer pads to max_token_len with mask False, the model gives masked tokens neither attention nor
positions (openpi pi0.make_attn_mask, positions = cumsum(mask) - 1), so the own text is served identically.
GR00T never truncates (batch of 1, padding=True, no max_length); its PaliGemma protocol budget (only an audit, and
not enforced in the GR00T runtime, which has no sentencepiece) is raised to GROOT_BUDGET.
Self-check after warm-up (real model): pi0.5 -- the own text gives the same actions at 120 and at the raised budget,
the padding changes them, scrambling the masked token ids does not, the valid token ids are exactly
BOS + text + '\\n' (no truncation); GR00T -- the backbone input_ids grow by exactly pad_tokens, the attention mask is all
ones, the decoded text ends with the padding, the image tokens are unchanged, the padding changes the actions.
Written to $RUN_DIR/s2-pad-selfcheck.json and the identity; a failed hard check stops the server (exit code 3).
Served text log: $RUN_DIR/s2-pad-served.jsonl, one line per change of (own text, padding) within an episode, the
padding text itself once per distinct padding.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import time

VERSION = 's2-padding-v1'
SALT = 's2-padding-20261011'
ENV_SPEC = 'S2P_PAD'
CONTROL_KEY = '_context_vla'
TYPES = ('none', 'neu', 'fact', 'rep')
AMOUNTS = (32, 256, 1024)
CONTROL_SETTINGS = ('zero-a0',)
TRAIN_MAX_TOKEN_LEN = 120          # W1 RoboMME (run.json max_token_len of every pi0.5 RoboMME run)
GROOT_BUDGET = 8192                # GR00T: PaliGemma protocol budget (audit only), far above any padded prompt
LEADS = {'none': ' ', 'neu': ' ', 'rep': ' ', 'fact': ' ; ', 'zero': ''}   # ' ; ': a word boundary in both tokenizers
JOINERS = {'none': ' ', 'neu': ' ', 'rep': ' ', 'fact': '; '}
EXACT = {'none': True, 'neu': True, 'fact': True, 'rep': False}
STATIC = ('none', 'neu', 'fact')   # padding text independent of the prompt (constant within an episode)
SCAN = 64                          # exact fill: later units tried after the longest fitting prefix
FAMILIES = ('pi05', 'groot')

# 64 neutral nouns: no RoboMME object, colour, direction, count, action or task word (checked against the words of the released RoboMME prompts)
NEUTRAL = ('harbor', 'meadow', 'canyon', 'breeze', 'comet', 'glacier', 'lantern', 'thunder', 'willow', 'bamboo',
           'cactus', 'dolphin', 'falcon', 'gondola', 'kayak', 'lagoon', 'raven', 'sequoia', 'tundra', 'planet',
           'forest', 'island', 'season', 'story', 'poem', 'piano', 'violin', 'tiger', 'zebra', 'galaxy', 'tulip',
           'saddle', 'journey', 'melody', 'horizon', 'village', 'garden', 'castle', 'bridge', 'mountain', 'river',
           'desert', 'valley', 'ocean', 'candle', 'biscuit', 'feather', 'harvest', 'library', 'market', 'orchestra',
           'parade', 'puzzle', 'theater', 'umbrella', 'whistle', 'yogurt', 'kettle', 'blanket', 'pillow', 'novel',
           'guitar', 'pencil', 'notebook')

# True for every RoboMME task and episode of both families' evaluations (sources: robomme_env/*.py robot_uids
# panda_wristcam, base_camera 256x256 fov pi/2 at eye (0.3, 0, 0.4) looking down, ManiSkill TableSceneBuilder
# table.glb + ground plane, BaseEnv lighting and sim/control frequencies, W1/GR00T servers' JPEG q95 round trip,
# runner max_steps 1300, test split). No numbers, colours, directions, counts or task words: apart from function words
# and the scene nouns robot / gripper / table, no word of a fact occurs in the released RoboMME prompts (checked by
# a token check).
FACTS = (
    'the robot is a franka panda arm',
    'the robot model is the panda with a wrist camera from the maniskill library',
    'the arm is a chain of rigid links connected by revolute joints',
    'the arm base is fixed at the edge of the table',
    'the robot base stays fixed during the episode',
    'the gripper has parallel fingers',
    'the gripper fingers travel together when the gripper opens or closes',
    'a camera is mounted on the robot hand',
    'the hand camera travels together with the gripper',
    'a fixed scene camera looks at the table from above',
    'the scene camera stays fixed for the whole episode',
    'the scene camera image is square',
    'the scene camera has a wide field of view',
    'the camera images are rendered in full color',
    'the images are rendered by the simulator rather than captured by a real camera',
    'the images are compressed as jpeg on their way to the policy',
    'the camera images are sharp and free of blur',
    'the table surface is flat and level',
    'the table is a static object',
    'the table is loaded from a mesh model',
    'the table stands on a large flat ground plane',
    'the ground plane extends well beyond the table',
    'the scene is lit by simulated ambient and directional lights',
    'the lighting does not change during the episode',
    'the scene contains no people',
    'the scene contains no mirrors',
    'the scene contains no liquids',
    'there is no wind in the simulation',
    'the scene is simulated with the maniskill framework',
    'the physics engine of the simulator is sapien',
    'gravity pulls loose objects toward the ground',
    'the objects in the scene are simulated as rigid bodies',
    'the objects do not deform when touched',
    'contacts between objects are resolved by the physics engine',
    'friction lets resting objects stay still on the table',
    'the robot arm cannot pass through the table',
    'the simulator advances in small fixed steps',
    'the simulator updates the physics more often than the controller updates its commands',
    'the arm is driven by joint position commands',
    'the gripper is driven by an open or close command',
    'the arm joints have position limits set by the robot model',
    'the robot starts the episode from its reset pose',
    'the episode finishes when the task succeeds or the step limit runs out',
    'the episode is part of the robomme benchmark',
    'the episode comes from the test split of the benchmark',
    'the task instruction is written in english',
    'the policy receives a fresh camera observation for every chunk of commands',
    'the policy predicts a chunk of future commands',
    'the policy runs in a separate server process',
    'the robot is controlled by a learned policy during evaluation',
    'the hand camera sees the fingers and the area beneath them',
    'the gripper fingers are rigid links',
    'the simulation renders images on a graphics processor',
    'the robot arm is mounted at a fixed height',
)


# ------------------------------------------------------------------------------------------------ settings (pure)
def parse_setting(setting):
    """'none-a256' -> {'setting', 'type': 'none', 'amount': 256}; 'zero-a0' -> type 'zero', amount 0."""
    if setting in CONTROL_SETTINGS:
        return {'setting': setting, 'type': 'zero', 'amount': 0}
    typ, _, amount = setting.partition('-a')
    if typ not in TYPES or not amount.isdigit() or int(amount) not in AMOUNTS:
        raise ValueError('unknown padding setting %r' % setting)
    return {'setting': setting, 'type': typ, 'amount': int(amount)}


def setting_names(types=TYPES, amounts=AMOUNTS, controls=CONTROL_SETTINGS):
    return list(controls) + ['%s-a%d' % (t, n) for t in types for n in amounts]


def served_max_token_len(setting):
    """pi0.5 text budget of a setting: training 120 + amount + 8 (zero-a0: the a1024 budget, 1152)."""
    s = parse_setting(setting)
    amount = max(AMOUNTS) if s['type'] == 'zero' else s['amount']
    return TRAIN_MAX_TOKEN_LEN + amount + 8


def make_spec(setting, condition, family, salt=SALT):
    if family not in FAMILIES:
        raise ValueError('unknown family %r' % family)
    s = parse_setting(setting)
    return {'version': VERSION, 'setting': setting, 'type': s['type'], 'amount': s['amount'], 'family': family,
            'condition': condition, 'salt': salt, 'train_max_token_len': TRAIN_MAX_TOKEN_LEN,
            'max_token_len': served_max_token_len(setting) if family == 'pi05' else None,
            'groot_budget': GROOT_BUDGET if family == 'groot' else None}


def load_spec(env=None):
    raw = (env if env is not None else os.environ).get(ENV_SPEC, '').strip()
    if not raw:
        return None
    spec = json.loads(raw)
    if spec.get('version') != VERSION:
        raise SystemExit('%s version %r != %r' % (ENV_SPEC, spec.get('version'), VERSION))
    parse_setting(spec['setting'])
    return spec


def uniform(*parts):
    """Deterministic U[0, 1) from the parts (sha256; independent of Python's hash seed and numpy)."""
    digest = hashlib.sha256('|'.join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], 'big') / 2.0 ** 64


def sha16(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def split_fields(prompt):
    """'<instruction>\\nprogress: p\\nmemory: m' -> (instruction, progress, memory) (None when a line is absent)."""
    lines = prompt.split('\n')
    out = {'progress': None, 'memory': None}
    for line in lines[1:]:
        for f in out:
            if line.startswith(f + ': ') and out[f] is None:
                out[f] = line[len(f) + 2:]
    return lines[0], out['progress'], out['memory']


def split_words(text):
    """Words of a field text; a '<row, col>' position stays one word (never cut in the middle)."""
    words, cur, depth = [], [], 0
    for ch in text:
        if ch == '<':
            depth += 1
        elif ch == '>':
            depth = max(0, depth - 1)
        if ch == ' ' and depth == 0:
            if cur:
                words.append(''.join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        words.append(''.join(cur))
    return words


# ------------------------------------------------------------------------------------------------ padding (pure)
class Padder:
    """Builds the padded text of one setting for one model family. count(text) -> tokens of the whole prompt as the
    family's model sees it; apply() appends the padding fitted to the amount."""

    def __init__(self, spec, count, cache_size=512):
        self.spec = spec
        self.type, self.amount = spec['type'], int(spec['amount'])
        self.salt = spec.get('salt', SALT)
        self.count = count
        self.cache = {}
        self.static = {}          # (task, episode, amount, type) -> (padding, pad_tokens) of none/neu/fact
        self.refits = 0
        self.cache_size = cache_size

    def units(self, prompt, task, episode, amount, typ):
        """(units, joiner): a unit sequence whose full join is longer than the amount (every unit >= 1 token)."""
        n = amount + 16
        if typ == 'none':
            return ['none'] * n, ' '
        if typ == 'neu':
            return [NEUTRAL[int(uniform(self.salt, 'neu', task, episode, i) * len(NEUTRAL))] for i in range(n)], ' '
        if typ == 'fact':
            out, words, p = [], 0, 0
            while words < n:
                order = sorted(range(len(FACTS)), key=lambda j: uniform(self.salt, 'fact', task, episode, p, j))
                for j in order:
                    out.append(FACTS[j])
                    words += len(FACTS[j].split())
                p += 1
            return out, '; '
        if typ == 'rep':
            _, progress, memory = split_fields(prompt)
            parts = []
            if progress is not None:
                parts.append('progress: ' + progress)
            if memory is not None:
                parts.append('memory: ' + memory)
            block = split_words(' '.join(parts)) or ['none']
            return (block * (n // len(block) + 2))[:max(n, len(block))], ' '
        raise ValueError('unknown padding type %r' % typ)

    def fit(self, prompt, units, joiner, lead, amount, exact):
        """(padding text, its tokens): the longest unit prefix within the amount, then (exact) later units that fit."""
        base = self.count(prompt)

        def inc(chosen):
            return self.count(prompt + lead + joiner.join(chosen)) - base if chosen else 0
        if inc(units) <= amount:
            raise ValueError('padding units too short for %d tokens' % amount)
        lo, hi = 0, len(units)
        while lo < hi:   # tokens grow with the prefix length (word-boundary tokenization; checked by the checks)
            mid = (lo + hi + 1) // 2
            if inc(units[:mid]) <= amount:
                lo = mid
            else:
                hi = mid - 1
        chosen = list(units[:lo])
        got = inc(chosen)
        used = set(range(lo))
        if exact and got < amount:
            for i in range(lo + 1, min(len(units), lo + 1 + SCAN)):
                if got == amount:
                    break
                t = inc(chosen + [units[i]])
                if t <= amount:
                    chosen, got = chosen + [units[i]], t
                    used.add(i)
        if exact and got < amount and joiner != ' ':   # multi-word units (facts): finish with a word prefix of the
            nxt = next((units[i] for i in range(lo, len(units)) if i not in used), None)   # next unused unit
            if nxt is not None:
                words = nxt.split(' ')
                for k in range(len(words) - 1, 0, -1):
                    t = inc(chosen + [' '.join(words[:k])])
                    if t <= amount:
                        chosen, got = chosen + [' '.join(words[:k])], t
                        break
        return joiner.join(chosen), got, base

    def pad(self, prompt, task, episode, amount=None, typ=None):
        """(padding, pad_tokens, own_tokens) for a prompt (cached per prompt/task/episode). none/neu/fact do not depend
        on the prompt: the padding fitted on the episode's first prompt is reused unchanged for its later prompts (its
        actual token count there is measured and returned; the leads are word boundaries, so it is the same), so it is
        constant within an episode."""
        amount = self.amount if amount is None else amount
        typ = typ or self.type
        key = (prompt, str(task), str(episode), amount, typ)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        skey = (str(task), str(episode), amount, typ)
        if typ == 'zero' or amount == 0:
            out = ('', 0, self.count(prompt))
        elif typ in STATIC and skey in self.static:   # the episode's padding, unchanged; its actual tokens here
            padding, got = self.static[skey]
            base = self.count(prompt)
            actual = self.count(prompt + LEADS[typ] + padding) - base
            if actual != got:          # the leads are word boundaries, so this should not happen (counted, logged)
                self.refits += 1
            out = (padding, actual, base)
        else:
            units, joiner = self.units(prompt, task, episode, amount, typ)
            out = self.fit(prompt, units, joiner, LEADS[typ], amount, EXACT[typ])
            if typ in STATIC:
                if len(self.static) >= self.cache_size:
                    self.static.pop(next(iter(self.static)))
                self.static[skey] = out[:2]
        if len(self.cache) >= self.cache_size:
            self.cache.pop(next(iter(self.cache)))
        self.cache[key] = out
        return out

    def apply(self, prompt, control):
        """(served prompt, info) for one infer request (control: the runner's _context_vla block)."""
        task, episode = control.get('task'), control.get('episode')
        if self.type == 'zero':
            return prompt, {'setting': self.spec['setting'], 'pad_tokens': 0, 'own_tokens': self.count(prompt),
                            'pad_sha16': None}
        padding, got, base = self.pad(prompt, task, episode)
        served = prompt + LEADS[self.type] + padding if padding else prompt
        return served, {'setting': self.spec['setting'], 'pad_tokens': got, 'own_tokens': base,
                        'pad_sha16': sha16(padding), 'units': len(padding.split(JOINERS[self.type])) if padding else 0}


def example(setting, prompt, count, task='VideoUnmask', episode=0, family='pi05', condition='I+PM'):
    """Served text of one setting for a prompt (doc examples, tests)."""
    p = Padder(make_spec(setting, condition, family), count)
    return p.apply(prompt, {'task': task, 'episode': episode})


# ------------------------------------------------------------------------------------------------ server side
def module_sha256():
    return hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()


class Installed:
    """The padding in front of one adapter: wraps adapter.infer (infer requests only), logs, self-checks."""

    def __init__(self, adapter, spec, padder, family, train_pipeline=None, tokenizer=None):
        self.adapter, self.spec, self.padder, self.family = adapter, spec, padder, family
        self.train_pipeline, self.tokenizer = train_pipeline, tokenizer
        self.orig_infer = adapter.infer
        adapter.infer = self.infer
        run_dir = os.environ.get('RUN_DIR')
        self.dir = pathlib.Path(run_dir) if run_dir else None
        self.log = open(self.dir / 's2-pad-served.jsonl', 'a', buffering=1) if self.dir else None
        self.last = {}            # episode_key -> (own sha, pad sha)
        self.pads_logged = set()
        self.requests = 0
        self.max_pad = self.min_pad = None

    def infer(self, incoming):
        control = incoming.get(CONTROL_KEY) if isinstance(incoming, dict) else None
        if not isinstance(control, dict) or control.get('command') != 'infer' or 'prompt' not in incoming:
            return self.orig_infer(incoming)
        prompt = incoming['prompt']
        if not isinstance(prompt, str):
            import numpy as np
            prompt = np.asarray(prompt).item()
        served, info = self.padder.apply(prompt, control)
        # own + pad is exactly the family count of the served text (the fit measured it on this prompt)
        info = dict(info, served_tokens=info['own_tokens'] + info['pad_tokens'])
        out = self.orig_infer(dict(incoming, prompt=served))
        if isinstance(out, dict) and isinstance(out.get('context_audit'), dict):
            audit = out['context_audit']
            info.update(audit_tokens=audit.get('tokens'), audit_token_source=audit.get('token_source', 'paligemma'))
            audit['s2_padding'] = info
        self.requests += 1
        pt = info.get('pad_tokens', 0)
        self.max_pad = pt if self.max_pad is None else max(self.max_pad, pt)
        self.min_pad = pt if self.min_pad is None else min(self.min_pad, pt)
        if self.log is not None:
            key = str(control.get('episode_key'))
            sig = (sha16(prompt), info.get('pad_sha16'))
            if self.last.get(key) != sig:
                self.last[key] = sig
                while len(self.last) > 4096:
                    self.last.pop(next(iter(self.last)))
                row = {'t': round(time.time(), 3), 'episode_key': key, 'task': control.get('task'),
                       'episode': control.get('episode'), 'step': control.get('step'),
                       'chunk_index': control.get('chunk_index'), 'own_sha16': sig[0], **info,
                       'error': out.get('error') if isinstance(out, dict) else None}
                if info.get('pad_sha16') and info['pad_sha16'] not in self.pads_logged:
                    self.pads_logged.add(info['pad_sha16'])
                    row['padding'] = served[len(prompt) + len(LEADS[self.padder.type]):]
                self.log.write(json.dumps(row) + '\n')
        return out

    # -- self-checks after the warm-up (the padded shapes are compiled by then)
    def after_warmup(self):
        started = time.time()
        if getattr(self.adapter.model, 'kind', 'model') == 'stub':
            result = {'model_checks': 'skipped (stub model)', 'token_checks': self.token_checks()}
        elif self.family == 'pi05':
            result = self.selfcheck_pi05()
        else:
            result = self.selfcheck_groot()
        result.update(seconds=round(time.time() - started, 1), version=VERSION, setting=self.spec['setting'])
        hard = [k for k, v in result.get('hard', {}).items() if not v]
        result['ok'] = not hard
        if self.dir is not None:
            (self.dir / 's2-pad-selfcheck.json').write_text(json.dumps(result, indent=1, default=str) + '\n')
        if hard:
            raise SystemExit('s2 padding self-check failed: %s' % hard)
        self.requests = 0
        return result

    def check_prompt(self):
        """A real own-style prompt of the served condition and its padding for the checks (zero-a0: a 1024 'none'
        padding, so the attention checks still run)."""
        if self.adapter.condition == 'N':
            prompt = ('watch the video carefully, then pick up the container hiding the green cube\nprogress: '
                      + ' '.join(['none'] * 10) + '\nmemory: ' + ' '.join(['none'] * 70))
        else:
            prompt = ('watch the video carefully, then pick up the container hiding the green cube\nprogress: none\n'
                      'memory: the blue cube was hidden under the container now at <63, 146>; the green cube was '
                      'hidden under the container now at <113, 158>; the red cube was hidden under the container now '
                      'at <83, 114>')
        if self.padder.type == 'zero':
            padding, got, _ = self.padder.pad(prompt, 'selfcheck', 0, amount=max(AMOUNTS), typ='none')
            return prompt, prompt + LEADS['none'] + padding, got
        served, info = self.padder.apply(prompt, {'task': 'selfcheck', 'episode': 0})
        return prompt, served, info['pad_tokens']

    def token_checks(self):
        prompt, served, got = self.check_prompt()
        out = {'own_tokens': self.padder.count(prompt), 'served_tokens': self.padder.count(served), 'pad_tokens': got}
        out['additive'] = out['served_tokens'] - out['own_tokens'] == got
        if self.family == 'pi05':
            import numpy as np
            raw = self.adapter.pipeline.raw_sample(self.check_element(), served, np.zeros(8, np.float32))
            inputs = self.adapter.pipeline.inputs(raw)
            out.update(self.pi05_token_ids(inputs, served))
        return out

    def check_element(self):
        import numpy as np
        rng = np.random.default_rng(20261011)
        return {'observation/image': rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
                'observation/wrist_image': rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
                'observation/state': np.linspace(-0.5, 0.5, 8).astype(np.float32)}

    def pi05_token_ids(self, inputs, text):
        import numpy as np
        sp = self.adapter.sp
        cleaned = text.strip().replace('_', ' ').replace('\n', ' ')
        want = list(sp.encode(cleaned, add_bos=True)) + list(sp.encode('\n'))
        ids = np.asarray(inputs['tokenized_prompt']).reshape(-1)
        mask = np.asarray(inputs['tokenized_prompt_mask']).reshape(-1).astype(bool)
        valid = int(mask.sum())
        return {'max_token_len': int(ids.shape[0]), 'valid_tokens': valid, 'expected_tokens': len(want),
                'ids_match': valid == len(want) and [int(x) for x in ids[:valid]] == [int(x) for x in want],
                'mask_prefix': bool(mask[:valid].all()) and not bool(mask[valid:].any())}

    def selfcheck_pi05(self):
        import numpy as np
        a = self.adapter
        prompt, served, got = self.check_prompt()
        element = self.check_element()
        state = element['observation/state']
        noise = np.random.default_rng(7).standard_normal((10, 32)).astype(np.float32)

        def act(pipeline, text, scramble=False):
            inputs = pipeline.inputs(pipeline.raw_sample(element, text, state))
            if scramble:
                inputs = dict(inputs)
                ids = np.array(inputs['tokenized_prompt'])
                mask = np.asarray(inputs['tokenized_prompt_mask']).astype(bool)
                ids[~mask] = np.random.default_rng(3).integers(1000, 200000, size=int((~mask).sum()))
                inputs['tokenized_prompt'] = ids
            actions, _ = a.model.sample(inputs, noise)
            return np.asarray(actions, np.float64), inputs
        own_train, in_train = act(self.train_pipeline, prompt)
        own_new, in_new = act(a.pipeline, prompt)
        pad_new, in_pad = act(a.pipeline, served)
        pad_scr, _ = act(a.pipeline, served, scramble=True)
        d_budget = float(np.abs(own_new - own_train).max())
        d_pad = float(np.abs(pad_new - own_new).max())
        d_scr = float(np.abs(pad_scr - pad_new).max())
        tok_train = self.pi05_token_ids(in_train, prompt)
        tok_pad = self.pi05_token_ids(in_pad, served)
        out = {'family': 'pi05', 'check_pad_tokens': got, 'train_max_token_len': int(self.train_pipeline.model_cfg.max_token_len),
               'served_max_token_len': int(a.pipeline.model_cfg.max_token_len),
               'own_tokens': tok_train['valid_tokens'], 'padded_tokens': tok_pad['valid_tokens'],
               'tokens_own_train_budget': tok_train, 'tokens_padded': tok_pad,
               'max_abs_diff_own_train_vs_raised_budget': d_budget, 'max_abs_diff_padded_vs_own': d_pad,
               'max_abs_diff_masked_ids_scrambled': d_scr,
               'note': 'normalized actions (10 x 32), same explicit noise; the budget difference is numerical (bf16, '
                       'different shapes), the padding difference is the model reading the padding'}
        out['hard'] = {'no_truncation_ids_match': tok_pad['ids_match'] and tok_train['ids_match'],
                       'mask_is_prefix': tok_pad['mask_prefix'],
                       'padding_counted_exactly': tok_pad['valid_tokens'] - tok_train['valid_tokens'] == got,
                       'masked_ids_ignored': d_scr <= 1e-4,
                       'padding_read': d_pad > 0.0}
        out['soft'] = {'raised_budget_same_actions': d_budget <= 0.05,
                       'padding_effect_above_budget_noise': d_pad > max(1e-3, 5 * d_budget)}
        return out

    def selfcheck_groot(self):
        import numpy as np
        import torch
        a = self.adapter
        model = a.model
        prompt, served, got = self.check_prompt()
        element = self.check_element()
        state = element['observation/state']
        captured = []

        def hook(module, args):
            vl = args[0]
            captured.append({'input_ids': vl['input_ids'].detach().cpu().numpy().reshape(-1).tolist(),
                             'attention_mask': vl['attention_mask'].detach().cpu().numpy().reshape(-1).tolist()})
        handle = model.policy.model.backbone.register_forward_pre_hook(hook)
        noise = np.random.default_rng(7).standard_normal(model.noise_shape).astype(np.float32)
        language = a.io.language_key or model.language_key
        try:
            def act(text):
                obs = a.io.groot_observation(element, state, text, language, jpeg=a.jpeg)
                actions, _ = model.sample(obs, noise)
                return np.asarray(a.io.runner_actions(actions), np.float64)
            own = act(prompt)
            own2 = act(prompt)
            pad = act(served)
        finally:
            handle.remove()
        if len(captured) != 3:
            raise SystemExit('s2 self-check: backbone hook saw %d calls, expected 3' % len(captured))
        c_own, c_pad = captured[0], captured[2]
        image_token = getattr(model.policy.model.backbone.model.config, 'image_token_index', None)
        n_img = lambda ids: sum(1 for x in ids if x == image_token)  # noqa: E731
        dec = (lambda ids: model.tokenizer.decode(ids, skip_special_tokens=False)) if model.tokenizer else (lambda ids: '')
        decoded_own, decoded = dec(c_own['input_ids']), dec(c_pad['input_ids'])
        growth = len(c_pad['input_ids']) - len(c_own['input_ids'])
        d_pad = float(np.abs(pad - own).max())
        d_rep = float(np.abs(own2 - own).max())
        out = {'family': 'groot', 'check_pad_tokens': got, 'own_text_tokens': model.text_tokens(prompt),
               'padded_text_tokens': model.text_tokens(served), 'backbone_tokens_own': len(c_own['input_ids']),
               'backbone_tokens_padded': len(c_pad['input_ids']), 'backbone_growth': growth,
               'image_tokens_own': n_img(c_own['input_ids']), 'image_tokens_padded': n_img(c_pad['input_ids']),
               'attention_mask_ones_padded': sum(c_pad['attention_mask']), 'max_abs_diff_padded_vs_own': d_pad,
               'max_abs_diff_own_repeat': d_rep, 'decoded_padded_tail': decoded[-400:],
               'note': 'runner actions (16 x 8), same explicit noise; own_repeat = run-to-run difference of the same input. '
                       'In the chat template the text is followed by the image placeholder: a text ending in ">" merges '
                       'with its "<" (one token "><"), so the backbone sequence can grow by pad_tokens +- 1'}
        out['hard'] = {'text_tokens_additive': model.text_tokens(served) - model.text_tokens(prompt) == got,
                       'own_text_whole_in_backbone': prompt in decoded_own,
                       'padded_text_whole_in_backbone': served in decoded,
                       'backbone_grows_by_pad_tokens_pm1': abs(growth - got) <= 1,
                       'no_padding_in_batch': sum(c_pad['attention_mask']) == len(c_pad['attention_mask']),
                       'padding_read': d_pad > 0.0}
        out['soft'] = {'backbone_grows_exactly': growth == got,
                       'image_tokens_unchanged': image_token is not None and
                       n_img(c_own['input_ids']) == n_img(c_pad['input_ids']) > 0,
                       'padding_effect_above_repeat_noise': d_pad > max(1e-3, 5 * d_rep)}
        del torch
        return out


def install(adapter, identity, args=None, family='pi05'):
    """Hook of the padding evaluations' serve scripts (after build(), before the warm-up); None without S2P_PAD."""
    spec = load_spec()
    if spec is None:
        return None
    if spec['family'] != family:
        raise SystemExit('%s family %s != server family %s' % (ENV_SPEC, spec['family'], family))
    if adapter.env != 'robomme':
        raise SystemExit('s2 padding probes are defined for RoboMME only (server env %s)' % adapter.env)
    if spec['condition'] != adapter.condition:
        raise SystemExit('%s condition %s != served condition %s' % (ENV_SPEC, spec['condition'], adapter.condition))
    if family == 'pi05':
        import dataclasses
        import w1_data as wd
        import w1_policy as wp
        train = adapter.pipeline
        if int(train.model_cfg.max_token_len) != int(spec['train_max_token_len']):
            raise SystemExit('run max_token_len %s != %s' % (train.model_cfg.max_token_len, spec['train_max_token_len']))
        cfg = dataclasses.replace(train.model_cfg, max_token_len=int(spec['max_token_len']))
        adapter.pipeline = wp.W1Pipeline(adapter.env, train.norm[adapter.env], cfg, jpeg_quality=train.jpeg_quality or 0)
        adapter.max_token_len = int(spec['max_token_len'])
        count = lambda text: wd.token_count(adapter.sp, text)  # noqa: E731
        installed = Installed(adapter, spec, Padder(spec, count), family, train_pipeline=train)
        identity.update(max_token_len=adapter.max_token_len)
        files = ['w1_policy.py', 'w1_data.py', 'serve_w1_policy.py', 's2_padding.py']
    else:
        tokenizer = adapter.model.tokenizer if getattr(adapter.model, 'tokenizer', None) is not None else None
        if tokenizer is None:   # stub model (CPU checks): the GR00T processor's tokenizer, loaded from the runtime
            from transformers import AutoTokenizer
            eagle = pathlib.Path(os.environ.get('S2P_EAGLE_DIR', '/tmp/context-vla-groot-n16-20261003/Isaac-GR00T/gr00t/'
                                                                  'model/modules/nvidia/Eagle-Block2A-2B-v2'))
            tokenizer = AutoTokenizer.from_pretrained(str(eagle))
        count = lambda text: len(tokenizer(text, add_special_tokens=False)['input_ids'])  # noqa: E731
        adapter.budget = int(spec['groot_budget'])
        installed = Installed(adapter, spec, Padder(spec, count), family, tokenizer=tokenizer)
        identity.update(max_token_len=adapter.budget)
        files = ['groot_policy.py', 'serve_groot_policy.py', 'w1_policy.py', 'w1_data.py', 's2_padding.py']
    here = pathlib.Path(__file__).resolve().parent
    h = hashlib.sha256()
    for f in files:
        h.update((here / f).read_bytes())
    identity.update(variant=str(identity.get('variant')) + '+s2pad', adapter_sha256=h.hexdigest(),
                    s2_padding={'spec': spec, 'module_sha256': module_sha256(), 'version': VERSION})
    return installed


def after_warmup(installed, identity):
    """Hook of the padding evaluations' serve scripts (after the warm-up, before the identity is published)."""
    if installed is None:
        return
    result = installed.after_warmup()
    identity['s2_padding'] = dict(identity.get('s2_padding') or {}, selfcheck=result)
