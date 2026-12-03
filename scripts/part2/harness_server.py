#!/usr/bin/env python3
"""Part 2 harness: its own process, reads only observation messages (obs_protocol.py) and answers each chunk start
with the policy prompt (Context-for-VLA, 2026-11-03; a project note).

Writers (obs_protocol.WRITERS):
  echo        the instruction itself (plumbing tests)
  perc-truth  harness rules on the simulator perception the runner sends ("truth perception + harness")
  perc-vlm    harness rules on the VLM's perception of the chunk-start mosaic (setting B; LIBERO: one frame)
  text-vlm    setting A (11-13): a writer model fine-tuned on the published texts writes the whole text, from the
  text-vlm-code  mosaic of this chunk, the mosaic WRITER_EVERY chunks back and the text it wrote there, in the
              natural (text-vlm) or the code form (text-vlm-code). Its prompt is the training one (WRITER_PROMPT_*),
              so the writer release and these strings belong together; the writer is asked every WRITER_EVERY-th
              chunk and the chunks between are served that same text.
Harness rules per env: LIB harness_libero.LiberoRules (tasks libero_mem/<T>: harness_lmem.LmemRules, 11-04); MME
harness_robomme.RobommeRules (the 7 tasks without a
demonstration video); the video tasks and CASA follow (start refuses perc-* for them with code 'writer' until then).
VLM endpoints (--vlm, repeatable):  NAME=url:http://[addr]:port[,model=SERVED][,key_env=VAR]
                                     NAME=discovery:/path/server.json  ({url | host + port, served_name, api_key?};
                                     a glob takes a fresh one of several, 11-04)
The request is the one of vlm_generate.py: mosaic JPEG q95 as a data URL, then the prompt; greedy, thinking off,
the perception JSON schema (downgraded to json_object once if the server refuses the schema); rules may name their own
schema (vlm_schema, None: json_object, as the CASA SFT evaluation) and parser (parse).
Truth and VLM perception reach the rules in the env's training-target form, normalized: LIB / MME a list of entries,
CASA {objects, fixtures} (11-03). Length budget (11-03): a start with max_tokens (the policy server's max_token_len) gets
only texts within it, counted as the runner's guard counts (--tokenizer: the PaliGemma SentencePiece model; BOS + text
+ newline); rules that can shorten their text (CASA: the v2.3 guard) get the budget as rules.budget(max_tokens, count).
A text still over budget is refused (code 'harness'), never cut.
Logs (--log-dir): episodes/<episode>.jsonl (every message as received, images as sha256, and every reply),
episodes/<episode>.audit.json at /v1/end; harness.json (startup: code sha256, tables sha256, endpoints).
Listens on the IPv6 loopback only (--host ::1, falling back to 127.0.0.1 without IPv6), so no other machine can send it
messages. Exits when --parent-pid is gone, after --idle-exit-minutes without a request, or when <log-dir>/STOP exists.
  harness_server.py serve --port-file F --log-dir D --tables T.json [--vlm ...] [--tokenizer M [--pylib DIR]]
      [--parent-pid PID]
  harness_server.py tables --lib-frames DIR [--mme-frames DIR] --out T.json   (task-level tables: vocabularies,
      LIBERO's prompt fields)
Standard library + Pillow (+ sentencepiece with --tokenizer); Python 3.8 and later.
"""
import argparse
import base64
import collections
import glob
import hashlib
import http.server
import io
import json
import os
from pathlib import Path
import random
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import obs_protocol as op  # noqa: E402
import vlm_schema as vs  # noqa: E402

VERSION = 'p2-harness-v1'
CODE_FILES = ('harness_server.py', 'obs_protocol.py', 'harness_libero.py', 'harness_robomme.py', 'harness_lmem.py',
              'vlm_schema.py',
              'vlm_frames.py', '../ladder_text.py')
JPEG_Q = 95


def code_sha256():
    h = hashlib.sha256()
    for name in CODE_FILES:
        p = HERE / name
        h.update(name.encode() + b'\0' + (p.read_bytes() if p.is_file() else b'missing') + b'\0')
    return h.hexdigest()


def now_unix():
    return round(time.time(), 3)


def mosaic_jpeg(panels):
    """Camera images top to bottom (PIL, 256 x 256 each) -> one JPEG q95, as vlm_frames / vlm_frames_casa build them."""
    from PIL import Image
    canvas = Image.new('RGB', (op.PANEL, len(panels) * op.PANEL))
    for i, im in enumerate(panels):
        canvas.paste(im, (0, i * op.PANEL))
    buf = io.BytesIO()
    canvas.save(buf, format='JPEG', quality=JPEG_Q)
    return buf.getvalue()


# ------------------------------------------------------------------------------------------- the trained writer
# Setting A (writers text-vlm / text-vlm-code): a writer model fine-tuned on the published texts writes the whole
# policy text. Its prompt has to be the one it was trained on, so these strings are copied from the training builder
# (scripts/p2w1113/build_writer_data.py; the 11-13 writers' data, datasets/p2w-sft-data-20261113-3env, train.jsonl
# sha256 c75c4964c2223783e5d0e4b8599b93d9c3da6889c40e229613d566af3fb80939, whose CASA field list was corrected in place
# on 11-13). A writer release built with another form changes them with it.
WRITER_PANELS = {
    'LIB': 'the top half is the agentview camera and the bottom half is the wrist camera on the gripper',
    'MME': 'the top half is the front camera and the bottom half is the wrist camera on the gripper',
    'CASA': ('the top third is the left camera, the middle third is the right camera and the bottom third is the wrist '
             'camera on the gripper'),
}
WRITER_FORM = {
    ('LIB', 'nat'): 'start with the task sentence, then Scene, Progress (done and remaining) and Holding.',
    ('LIB', 'code'): ('give the instruction block (init and goal), then scene, progress (done and remaining) and '
                      'holding.'),
    ('MME', 'nat'): ('start with the task sentence, then the lines subgoal, next, motion, displacement, progress, '
                     'memory, status, layout and robot, leaving out a line that does not apply.'),
    ('MME', 'code'): ('start with the task sentence, then the fields subgoal, next, motion, displacement, progress, '
                      'memory, status, layout and robot, leaving out a field that does not apply.'),
    ('CASA', 'nat'): ('start with the task sentence and, when there are any, the object properties, then the lines '
                      'status, layout, robot, progress, memory, subtask, remaining plan and displacement, leaving out '
                      'a line that does not apply.'),
    ('CASA', 'code'): ('start with the task sentence, then the fields status, layout, robot, object_properties, '
                       'progress, memory, subtask, remaining_plan and displacement_cm, leaving out a field that does '
                       'not apply.'),
}
# the training prompts without their <image> tags: the images travel as their own content parts, in this order (the
# earlier mosaic first), exactly as the writers' generation check asked them
WRITER_PROMPT_PREV = ('\nTwo camera mosaics of a robot workspace: the first was taken {steps} control steps ago, the '
                      'second is the current moment. In each mosaic {panels}.\nTask: {instruction}\nThe context you '
                      'wrote {steps} control steps ago:\n{prev}\n\nWrite the context for the current moment: {form}')
WRITER_PROMPT_FIRST = ('\nOne camera mosaic of a robot workspace at the first moment of the task. In the mosaic '
                       '{panels}.\nTask: {instruction}\nThis is the first call, so there is no earlier context.\n\n'
                       'Write the context for the current moment: {form}')
WRITER_CODE_LINE = 'Please output code format.'
WRITER_MAX_TOKENS = 700                   # the generation check's cap; the longest published text is far below it
# The writer was trained on calls 10 control steps apart on LIBERO and RoboMME (mosaics 5 control steps apart, the
# earlier call a gap of two mosaics back) and about 30 on RoboCasa365. The runner asks for a text every chunk, so the
# writer is asked every WRITER_EVERY-th chunk -- keeping its input the shape it was trained on -- and the chunks in
# between are served that same text.
WRITER_EVERY = {'LIB': 2, 'MME': 2, 'CASA': 6}


class TokenCounter:
    """The runner's prompt length: openpi PaligemmaTokenizer without discrete state, BOS + text + "\\n", the count of
    the Part 1 length guard (robocasa_context_v23.PromptTokenizer)."""

    def __init__(self, path):
        import sentencepiece
        data = Path(path).read_bytes()
        self.path, self.sha256 = str(path), hashlib.sha256(data).hexdigest()
        self.sp = sentencepiece.SentencePieceProcessor(model_proto=data)
        self.newline = len(self.sp.encode('\n'))

    def count(self, text):
        return len(self.sp.encode(text.strip().replace('_', ' ').replace('\n', ' '), add_bos=True)) + self.newline


# ------------------------------------------------------------------------------------------------ VLM endpoint
class VlmEndpoint:
    """One VLM the harness asks: a fixed URL, or a discovery file that the VLM server rewrites with its address and a
    heartbeat. The endpoint keeps the server it resolved and changes it only on evidence: content that says 'ended'
    or carries a heartbeat older than FRESH_S, or a failed request. A file that exists but cannot be read is treated
    as a live writer. Without a server it rereads for up to WAIT_S; a glob takes a live server of several at random.
    P2_TEST_DISCOVERY_FAIL (0-1, tests only) fails that share of the discovery reads."""
    FRESH_S = 150           # a heartbeat (every 30 s) this recent: the server is live
    REREAD_S = float(os.environ.get('P2_DISCOVERY_REREAD_S', '60'))   # recheck the held server's file this often
    WAIT_S = 600            # without a server: keep rereading this long; also the time budget of one request's retries
    BAD_S = 120             # a server whose request failed is passed over this long while another one is live

    def __init__(self, spec, timeout=180.0):
        name, sep, rest = spec.partition('=')
        if not sep or not re.match(r'^[A-Za-z0-9_.-]+$', name):
            raise ValueError('bad --vlm %r (NAME=url:... or NAME=discovery:...)' % spec)
        kind, _, target = rest.partition(':')
        if kind not in ('url', 'discovery'):
            raise ValueError('bad --vlm %r' % spec)
        self.name, self.kind, self.timeout = name, kind, timeout
        self.opts = {}
        if kind == 'url':
            parts = target.split(',')
            self.url = parts[0].rstrip('/')
            for p in parts[1:]:
                k, _, v = p.partition('=')
                self.opts[k] = v
        else:
            self.path = Path(target)
        self.schema_mode = 'json_schema'
        self.stats = collections.Counter()
        self.lock = threading.Lock()
        self.current = None             # (url, served model, api key) of the server in use
        self.checked_at = 0.0           # when its discovery file was last checked
        self.bad = {}                   # url -> time of its last failed request
        self.fail_p = float(os.environ.get('P2_TEST_DISCOVERY_FAIL', '0') or 0)

    # ------------------------------------------------------------------ discovery
    def _read(self, path):
        if self.fail_p and random.random() < self.fail_p:
            raise OSError('injected discovery read failure (P2_TEST_DISCOVERY_FAIL)')
        return json.loads(Path(path).read_text())

    def _scan(self):
        """{file: info, or None when it exists but cannot be read / parsed}; a file that does not exist is left out."""
        text = str(self.path)
        files = sorted(glob.glob(text)) if any(c in text for c in '*?[') else [text]
        out = {}
        for f in files:
            try:
                out[f] = self._read(f)
            except FileNotFoundError:
                continue
            except (OSError, ValueError):
                out[f] = None
                self.stats['discovery_unreadable'] += 1
        return out

    @staticmethod
    def _server(info):
        url = info.get('url') or 'http://[%s]:%d' % (info['host'], int(info['port']))
        return url.rstrip('/'), info['served_name'], info.get('api_key', '')

    def _live(self, info):
        return not info.get('ended') and time.time() - float(info.get('heartbeat_unix') or 0) <= self.FRESH_S

    def resolve(self, fresh=False):
        """(url, model, key) of the server in use (see the class docstring)."""
        if self.kind == 'url':
            with self.lock:
                if self.current is None:
                    key = os.environ.get(self.opts['key_env'], '') if self.opts.get('key_env') else ''
                    self.current = (self.url, self.opts.get('model') or self._served_name(self.url, key), key)
                return self.current
        with self.lock:
            if self.current is not None and not fresh and time.time() - self.checked_at < self.REREAD_S:
                return self.current
        deadline = time.time() + self.WAIT_S
        while True:
            infos = self._scan()
            readable = [i for i in infos.values() if i is not None]
            with self.lock:
                if self.current is not None:
                    mine = [i for i in readable if self._server(i)[0] == self.current[0]]
                    if mine and not self._live(mine[0]):
                        self.stats['server_dropped_dead'] += 1        # read content says it is over
                        self.current = None
                    elif mine:
                        self.current = self._server(mine[0])
                    if self.current is not None:                    # live, or its file unreadable / not listed
                        self.checked_at = time.time()
                        return self.current
                live = [i for i in readable if self._live(i)]
                good = [i for i in live if time.time() - self.bad.get(self._server(i)[0], 0) > self.BAD_S] or live
                if good:
                    self.current = self._server(random.choice(good))
                    self.checked_at = time.time()
                    self.stats['server_resolved'] += 1
                    return self.current
            if time.time() > deadline:
                raise RuntimeError('no live server in %s after %.0f s (%d files, %d readable)'
                                   % (self.path, self.WAIT_S, len(infos), len(readable)))
            self.stats['discovery_waits'] += 1
            time.sleep(3)

    def failed(self, url):
        """A request to url failed: drop it as the server in use (another live one is preferred for BAD_S)."""
        with self.lock:
            self.bad[url] = time.time()
            self.stats['server_failed'] += 1
            if self.current is not None and self.current[0] == url and self.kind == 'discovery':
                self.current = None

    def _served_name(self, url, key):
        req = urllib.request.Request(url + '/v1/models', headers={'Authorization': 'Bearer ' + key} if key else {})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())['data'][0]['id']

    def describe(self):
        try:
            url, model, _ = self.resolve()
            return {'name': self.name, 'url': url, 'model': model}
        except Exception as e:  # noqa: BLE001
            return {'name': self.name, 'error': '%s: %s' % (type(e).__name__, e)}

    def write(self, jpegs, prompt, max_tokens=WRITER_MAX_TOKENS):
        """One or more mosaics and a prompt -> the text the model writes, with no JSON mode (setting A's writers)."""
        return self.perceive(jpegs, prompt, max_tokens, schema=None, plain=True)

    def perceive(self, jpeg, prompt, max_tokens=vs.MAX_TOKENS, schema=vs.SCHEMA, plain=False):
        jpegs = [jpeg] if isinstance(jpeg, (bytes, bytearray)) else list(jpeg)
        messages = [{'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(j).decode()}}
            for j in jpegs] + [{'type': 'text', 'text': prompt}]}]
        last, attempt, deadline = None, 0, time.time() + self.WAIT_S
        while True:
            try:
                url, model, key = self.resolve()
            except RuntimeError as e:
                raise RuntimeError('VLM %s failed: %s%s' % (self.name, e, '; last request: %s' % last if last else ''))
            payload = {'model': model, 'messages': messages, 'temperature': 0.0, 'max_tokens': int(max_tokens),
                       'chat_template_kwargs': {'enable_thinking': False}}
            if plain:
                pass                      # a writer answers with the policy text itself, so no response format is set
            elif self.schema_mode == 'json_schema' and schema is not None:
                payload['response_format'] = {'type': 'json_schema',
                                              'json_schema': {'name': 'perception', 'schema': schema}}
            else:
                payload['response_format'] = {'type': 'json_object'}
            headers = {'Content-Type': 'application/json'}
            if key:
                headers['Authorization'] = 'Bearer ' + key
            req = urllib.request.Request(url + '/v1/chat/completions', data=json.dumps(payload).encode(),
                                         headers=headers)
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    body = json.loads(r.read())
            except urllib.error.HTTPError as e:
                text = e.read().decode(errors='replace')[:300]
                if e.code == 400 and self.schema_mode == 'json_schema' and schema is not None and (
                        'schema' in text.lower() or 'grammar' in text.lower()):
                    with self.lock:
                        self.schema_mode = 'json_object'
                        self.stats['schema_downgrades'] += 1
                    continue
                last = 'HTTP %d from %s: %s' % (e.code, url, text)
                self.failed(url)
            except Exception as e:  # noqa: BLE001  (refused, reset, timed out: the server, not the discovery file)
                last = '%s from %s: %s' % (type(e).__name__, url, e)
                self.failed(url)
            else:
                dt = time.perf_counter() - t0
                usage = body.get('usage') or {}
                with self.lock:
                    self.stats['calls'] += 1
                return {'endpoint': self.name, 'model': model, 'text': body['choices'][0]['message'].get('content') or '',
                        'latency_s': round(dt, 3), 'prompt_tokens': usage.get('prompt_tokens'),
                        'completion_tokens': usage.get('completion_tokens'),
                        'finish_reason': body['choices'][0].get('finish_reason'), 'schema_mode': self.schema_mode,
                        'attempts': attempt + 1}
            with self.lock:
                self.stats['errors'] += 1
            attempt += 1
            if attempt >= 8 or time.time() > deadline:
                raise RuntimeError('VLM %s failed after %d attempts: %s' % (self.name, attempt, last))
            time.sleep(min(1 + 2 * attempt, 15))


# ------------------------------------------------------------------------------------------------ episodes
def make_rules(env, task, instruction, tables):
    try:
        if env == 'LIB' and str(task).startswith('libero_mem/'):
            import harness_lmem         # LIBERO-Mem (11-04): the LIBERO cameras and perception, its own texts
            return harness_lmem.LmemRules(task, instruction, tables['LIB'])
        if env == 'LIB':
            import harness_libero
            return harness_libero.LiberoRules(task, instruction, tables['LIB'])
        if env == 'MME':
            import harness_robomme      # the 7 tasks without a demonstration video (11-03)
            return harness_robomme.RobommeRules(task, instruction, tables.get('MME'))
    except (KeyError, ValueError) as e:
        raise op.ProtocolError('no harness rules for %s %s: %s' % (env, task, e), 'writer')
    raise op.ProtocolError('no harness rules for env %s yet (writers echo only)' % env, 'writer')


def _word(v):
    return v.strip().lower() if isinstance(v, str) and v.strip() else None


def normalized(entries, env='LIB'):
    """Perception (truth in the env's training-target form, or the rules' parse of the VLM answer) -> one form per env:
    LIB / MME a list of {label, point, held, pressed, highlighted, in, state}; CASA {objects: [{label, point, held,
    in, size}], fixtures: [{label, state}]} (a fixture's state as given: the label function's dict)."""
    if env == 'CASA':
        return {'objects': [{'label': _word(e['label']), 'point': e.get('point'), 'held': bool(e.get('held')),
                             'in': _word(e.get('in')), 'size': _word(e.get('size'))} for e in entries['objects']],
                'fixtures': [{'label': _word(e['label']), 'state': e.get('state') or None}
                             for e in entries.get('fixtures') or []]}
    return [{'label': str(e['label']).strip().lower(), 'point': e.get('point'), 'held': bool(e.get('held')),
             'pressed': bool(e.get('pressed')), 'highlighted': bool(e.get('highlighted')),
             'in': (e.get('in') or None), 'state': (e.get('state') or None)} for e in entries]


class Episode:
    def __init__(self, msg, harness):
        self.msg = msg
        self.key, self.env, self.writer = msg['episode'], msg['env'], msg['writer']
        self.max_tokens, self.counter = msg.get('max_tokens'), harness.counter
        if self.max_tokens and self.counter is None:
            raise op.ProtocolError('max_tokens needs the harness started with --tokenizer', 'writer')
        self.rules = None
        if self.writer in ('perc-truth', 'perc-vlm'):
            self.rules = make_rules(self.env, msg['task'], msg['instruction'], harness.tables)
            if self.max_tokens and hasattr(self.rules, 'budget'):
                self.rules.budget(self.max_tokens, self.counter.count)
        elif self.writer in op.TEXT_WRITERS:
            self.style = 'code' if self.writer.endswith('-code') else 'nat'
            if (self.env, self.style) not in WRITER_FORM:
                raise op.ProtocolError('no writer prompt for %s %s' % (self.env, self.style), 'writer')
            self.chunk_steps = int(msg.get('chunk_steps') or 5)
            self.every = WRITER_EVERY[self.env]
            self.written = None            # (the mosaic asked about, the text) of the last ACCEPTED call: a refused
            self.act_chunks = 0            # text is never carried forward as the next call's earlier context
            self._gate = None
        self.vlm = None
        if self.writer in op.VLM_WRITERS:
            if msg['vlm'] not in harness.vlms:
                raise op.ProtocolError('unknown vlm %r (harness has %s)' % (msg['vlm'], sorted(harness.vlms)), 'writer')
            self.vlm = harness.vlms[msg['vlm']]
        safe = re.sub(r'[^A-Za-z0-9_.-]+', '_', self.key)[:180]
        self.log_path = harness.log_dir / 'episodes' / (safe + '.jsonl')
        self.audit_path = harness.log_dir / 'episodes' / (safe + '.audit.json')
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = self.log_path.open('a')
        self.lock = threading.Lock()
        self.replies = {}
        self.violations = []
        self.counts = collections.Counter()
        self.latency = []
        self.ended = None
        self.started_unix = now_unix()
        self.start_reply = {'ok': True, 'episode': self.key, 'writer': self.writer, 'vlm': msg.get('vlm'),
                            'harness': harness.identity()}
        self.log('start', msg, self.start_reply)

    def log(self, kind, msg, reply):
        self.fh.write(op.dumps({'t': now_unix(), 'kind': kind, 'msg': op.sanitized(msg), 'reply': reply}) + '\n')
        self.fh.flush()

    def violation(self, msg, error):
        self.violations.append({'t': now_unix(), 'error': str(error), 'keys': sorted(msg) if isinstance(msg, dict)
                                else None})
        self.log('refused', msg if isinstance(msg, dict) else {}, {'error': str(error)})

    def observe(self, msg):
        if self.ended is not None:
            raise op.ProtocolError('episode already ended')
        seq = msg['seq']
        if seq in self.replies:
            self.counts['resent'] += 1
            return self.replies[seq]
        if seq != len(self.replies):
            raise op.ProtocolError('seq %d out of order (expected %d)' % (seq, len(self.replies)))
        t0 = time.perf_counter()
        self.counts['observe_' + msg['phase']] += 1
        if msg['phase'] == 'demo':
            reply = {'ok': True, 'seq': seq}            # no env with a demonstration video has harness rules yet
        else:
            reply = self.act(msg)
        reply['harness_ms'] = round((time.perf_counter() - t0) * 1000, 2)
        self.replies[seq] = reply
        self.log('observe', msg, reply)
        return reply

    def gate(self):
        """This episode's format gate: writer_gate.Gate, the one the evaluation side counts refusals with."""
        if self._gate is None:
            import writer_gate as wg
            self._gate = wg.Gate(self.style, self.msg['instruction'],
                                 wg.canonical_of(self.msg['task'], self.msg['instruction']))
        return self._gate

    def refusal(self, text, finish_reason):
        """'' when the policy may be given this text, else why it is refused.

        A policy reads the form it was trained on or nothing: on LIBERO that is writer_gate's decoder check (which
        swaps a LIBERO-Plus language rewrite for the cell's canonical sentence inside the check only, the decoder
        knowing just the 40 canonical sentences -- the text handed back is always the writer's own words, since on a
        language-rewrite cell the policy is meant to read the rewrite and nothing here may normalize it),
        and everywhere the checks that need no decoder -- RoboMME and RoboCasa365 texts have none yet. Over budget
        counts as a refusal rather than failing the episode: the writer is greedy, so re-running the unit would only
        produce the same answer again.
        """
        if not isinstance(text, str) or not text.strip():
            return 'empty'
        if finish_reason == 'length':
            return 'truncated'
        if self.max_tokens and self.counter and self.counter.count(text) > self.max_tokens:
            return 'over budget'
        return self.gate().why(text, finish_reason) if self.env == 'LIB' else ''

    def written_text(self, msg):
        """(the text a trained writer writes for this chunk, the VLM reply or None when the last text is served again).

        The writer was trained on two mosaics WRITER_EVERY chunks apart plus the context written at the first of them,
        so it is asked on every WRITER_EVERY-th chunk and the chunks in between are served that same text. One thing
        differs from its training input and cannot be helped: there the earlier context was the published one (teacher
        forcing), here it is the writer's own earlier answer, so a mistake can carry forward -- which is why only an
        accepted text (refusal() below) is kept as that earlier context. The answer itself goes back as it came, with
        the verdict in the reply: the runner decides what the policy reads and counts the refusals.
        """
        chunk = self.act_chunks
        self.act_chunks += 1
        if self.written is not None and chunk % self.every:
            self.counts['writer_repeats'] += 1
            return self.written[1], None
        mosaic = mosaic_jpeg([op.to_pil(msg['images'][cam]) for cam in op.ENVS[self.env]])
        shared = {'panels': WRITER_PANELS[self.env], 'instruction': self.msg['instruction'],
                  'form': WRITER_FORM[(self.env, self.style)]}
        if self.written is None:
            prompt, jpegs = WRITER_PROMPT_FIRST.format(**shared), [mosaic]
        else:
            prompt = WRITER_PROMPT_PREV.format(steps=self.chunk_steps * self.every, prev=self.written[1], **shared)
            jpegs = [self.written[0], mosaic]
        if self.style == 'code':
            prompt += '\n' + WRITER_CODE_LINE
        try:
            reply = self.vlm.write(jpegs, prompt)
        except Exception as e:  # noqa: BLE001
            self.counts['vlm_errors'] += 1
            raise op.ProtocolError(str(e), 'vlm')
        self.latency.append(reply['latency_s'])
        self.counts['writer_calls'] += 1
        text = (reply['text'] or '').strip()
        why = self.refusal(text, reply.get('finish_reason'))
        if why:
            # The runner owns what the policy reads and the counting (run_pp_eval.py: its own gate, accepted_text,
            # the 'stale' outcome), so the answer goes back as it came, with the verdict beside it. What the harness
            # does own is its own chain: a refused text never becomes the next call's earlier context.
            self.counts['writer_refused'] += 1
            self.counts['refused: ' + why.split(':')[0]] += 1
            return text, dict(reply, refused=why, carried_forward=False)
        self.written = (mosaic, text)
        return text, reply

    def act(self, msg):
        vlm, entries = None, None
        if self.writer == 'echo':
            text = self.msg['instruction']
        elif self.writer in op.TEXT_WRITERS:
            text, vlm = self.written_text(msg)
        else:
            if self.writer == 'perc-truth':
                entries = msg['truth']
                self.counts['truth_frames'] += 1
            else:
                panels = [op.to_pil(msg['images'][cam]) for cam in op.ENVS[self.env]]
                try:
                    vlm = self.vlm.perceive(mosaic_jpeg(panels), self.rules.prompt(),
                                            schema=getattr(self.rules, 'vlm_schema', vs.SCHEMA))
                except Exception as e:  # noqa: BLE001
                    self.counts['vlm_errors'] += 1
                    raise op.ProtocolError(str(e), 'vlm')
                self.latency.append(vlm['latency_s'])
                entries = getattr(self.rules, 'parse', vs.parse_output)(vlm['text'])
                if entries is None:
                    self.counts['parse_failures'] += 1
            self.rules.update(None if entries is None else normalized(entries, self.env))
            text = self.rules.text()
        tokens = self.counter.count(text) if self.max_tokens else None
        # a writer's text over budget is a counted refusal, not a failed episode (the writer is greedy, so re-running
        # the unit would get the same answer): written_text has already said so in the reply
        if tokens is not None and tokens > self.max_tokens and self.writer not in op.TEXT_WRITERS:
            self.counts['over_budget'] += 1
            raise op.ProtocolError('text of %d tokens > max_tokens %d' % (tokens, self.max_tokens), 'harness')
        self.counts['texts'] += 1
        return {'ok': True, 'seq': msg['seq'], 'text': text, 'entries': entries, 'vlm': vlm,
                'memory': getattr(self.rules, 'state_summary', getattr(self.rules, 'memory', None))()
                if self.rules else None, 'tokens': tokens}

    def end(self, msg):
        if self.ended is None:
            lat = sorted(self.latency)
            audit = {'episode': self.key, 'env': self.env, 'task': self.msg['task'], 'writer': self.writer,
                     'vlm': self.msg.get('vlm'), 'started_unix': self.started_unix, 'ended_unix': now_unix(),
                     'steps': msg.get('steps'), 'counts': dict(self.counts), 'violations': self.violations,
                     'void': bool(self.violations), 'events': dict(self.rules.events) if self.rules else {},
                     'vlm_latency_s': {'n': len(lat), 'median': lat[len(lat) // 2] if lat else None,
                                       'max': lat[-1] if lat else None},
                     # the endpoint's counters so far in this harness process (unreadable discovery reads tolerated,
                     # servers resolved / dropped / failed, request errors)
                     'vlm_endpoint': dict(self.vlm.stats) if self.vlm is not None else None,
                     'read': 'observation messages only (obs_protocol %s); truth frames %d'
                             % (op.PROTOCOL, self.counts['truth_frames'])}
            self.audit_path.write_text(json.dumps(audit, indent=1) + '\n')
            self.ended = {'ok': True, 'episode': self.key, 'audit': audit}
            self.log('end', msg, self.ended)
            self.fh.close()
        return self.ended


class Harness:
    def __init__(self, log_dir, tables_paths, vlm_specs, tokenizer=None):
        self.log_dir = Path(log_dir)
        self.counter = TokenCounter(tokenizer) if tokenizer else None
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.tables, self.tables_sha = {}, {}
        for p in tables_paths:
            data = Path(p).read_bytes()
            t = json.loads(data)
            for env, tab in t['envs'].items():
                if env in self.tables:
                    raise ValueError('tables for %s given twice' % env)
                self.tables[env] = tab
            self.tables_sha[str(p)] = hashlib.sha256(data).hexdigest()
        self.vlms = {}
        for s in vlm_specs:
            v = VlmEndpoint(s)
            self.vlms[v.name] = v
        self.episodes = {}
        self.lock = threading.Lock()
        self.last_request = time.time()
        self.code = code_sha256()
        (self.log_dir / 'harness.json').write_text(json.dumps({
            'version': VERSION, 'protocol': op.PROTOCOL, 'code_sha256': self.code, 'tables_sha256': self.tables_sha,
            'vlms': {n: v.kind for n, v in self.vlms.items()}, 'pid': os.getpid(), 'host': socket.gethostname(),
            'tokenizer': {'path': self.counter.path, 'sha256': self.counter.sha256} if self.counter else None,
            'started_unix': now_unix()}, indent=1) + '\n')

    def identity(self):
        return {'version': VERSION, 'protocol': op.PROTOCOL, 'code_sha256': self.code[:16]}

    def health(self):
        return {'ok': True, 'protocol': op.PROTOCOL, 'version': VERSION, 'code_sha256': self.code[:16],
                'writers': list(op.WRITERS), 'envs': sorted(self.tables), 'vlms': sorted(self.vlms),
                'tokenizer_sha256': self.counter.sha256[:16] if self.counter else None,
                'episodes': len(self.episodes), 'pid': os.getpid()}

    def handle(self, path, msg):
        self.last_request = time.time()
        kind = {'/v1/start': 'start', '/v1/observe': 'observe', '/v1/end': 'end'}.get(path)
        if kind is None:
            raise op.ProtocolError('unknown path %s' % path)
        ep = self.episodes.get(msg.get('episode')) if isinstance(msg, dict) else None
        if kind == 'start':
            op.check_start(msg)
            with self.lock:
                ep = self.episodes.get(msg['episode'])
                if ep is not None:
                    if ep.msg != msg:
                        raise op.ProtocolError('episode %s already started with other parameters' % msg['episode'])
                    return ep.start_reply
                ep = Episode(msg, self)
                self.episodes[ep.key] = ep
                return ep.start_reply
        if ep is None:
            raise op.ProtocolError('unknown episode %r' % (msg.get('episode') if isinstance(msg, dict) else None))
        with ep.lock:
            try:
                if kind == 'observe':
                    op.check_observe(msg, ep.env, ep.writer)
                else:
                    op.check_end(msg)
            except op.ProtocolError as e:
                ep.violation(msg, e)
                raise
            return ep.observe(msg) if kind == 'observe' else ep.end(msg)


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    harness = None

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/healthz':
            self._send(200, self.harness.health())
        else:
            self._send(404, {'ok': False, 'code': 'protocol', 'error': 'unknown path'})

    def do_POST(self):
        try:
            n = int(self.headers.get('Content-Length', 0))
            msg = json.loads(self.rfile.read(n))
            self._send(200, self.harness.handle(self.path, msg))
        except op.ProtocolError as e:
            self._send(502 if e.code == 'vlm' else 400, {'ok': False, 'code': e.code, 'error': str(e)})
        except ValueError as e:
            self._send(400, {'ok': False, 'code': 'protocol', 'error': '%s: %s' % (type(e).__name__, e)})
        except Exception as e:  # noqa: BLE001
            self._send(500, {'ok': False, 'code': 'harness', 'error': '%s: %s' % (type(e).__name__, e)})


class DualStackServer(http.server.ThreadingHTTPServer):
    address_family = socket.AF_INET6
    daemon_threads = True

    def server_bind(self):
        try:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        except (AttributeError, OSError):
            pass
        http.server.ThreadingHTTPServer.server_bind(self)


def watchdog(server, harness, parent_pid, idle_minutes, stop_file):
    while True:
        time.sleep(5)
        why = None
        if parent_pid:
            try:
                os.kill(parent_pid, 0)
            except OSError:
                why = 'parent %d gone' % parent_pid
        if idle_minutes and time.time() - harness.last_request > idle_minutes * 60:
            why = 'idle %.0f min' % idle_minutes
        if stop_file.exists():
            why = 'STOP file'
        if why:
            (harness.log_dir / 'harness-exit.json').write_text(json.dumps({'why': why, 'at_unix': now_unix(),
                                                                           'episodes': len(harness.episodes)}) + '\n')
            server.shutdown()
            return


def cmd_serve(a):
    for d in a.pylib:               # after the harness's own modules: only for what the runtime lacks (sentencepiece)
        if d not in sys.path:
            sys.path.append(d)
    harness = Harness(a.log_dir, a.tables, a.vlm, a.tokenizer)
    Handler.harness = harness
    try:
        server = DualStackServer((a.host, a.port), Handler)
        host = '::1' if a.host in ('::', '::1') else a.host     # '::' only on request (--host ::)
    except OSError:                 # no IPv6 on this machine: IPv4 loopback
        server = http.server.ThreadingHTTPServer(('127.0.0.1', a.port), Handler)
        server.daemon_threads = True
        host = '127.0.0.1'
    port = server.server_address[1]
    tmp = Path(str(a.port_file) + '.tmp')
    tmp.write_text(json.dumps({'host': host, 'port': port, 'pid': os.getpid(),
                               'protocol': op.PROTOCOL, 'version': VERSION, 'code_sha256': harness.code[:16],
                               'started_unix': now_unix()}) + '\n')
    os.replace(tmp, a.port_file)
    threading.Thread(target=watchdog, args=(server, harness, a.parent_pid, a.idle_exit_minutes,
                                            Path(a.log_dir) / 'STOP'), daemon=True).start()
    server.serve_forever()
    server.server_close()


def cmd_tables(a):
    envs = {}
    if a.lib_frames:
        import harness_libero
        envs['LIB'] = dict(harness_libero.tables_from_frames(a.lib_frames), source=str(a.lib_frames))
    if a.mme_frames:
        envs['MME'] = {'vocab': vs.load_vocab(Path(a.mme_frames) / 'vocab.json'), 'source': str(a.mme_frames)}
    Path(a.out).write_text(json.dumps({'version': VERSION, 'built_unix': now_unix(), 'envs': envs}, indent=1,
                                      sort_keys=True) + '\n')
    print(json.dumps({env: {'tasks': len(t['vocab'])} for env, t in envs.items()}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('serve')
    p.add_argument('--port-file', type=Path, required=True)
    p.add_argument('--log-dir', type=Path, required=True)
    p.add_argument('--tables', action='append', default=[])
    p.add_argument('--vlm', action='append', default=[])
    p.add_argument('--tokenizer', default='', help='PaliGemma SentencePiece model: counts texts for max_tokens')
    p.add_argument('--pylib', action='append', default=[], help='extra import directory (sentencepiece), appended')
    p.add_argument('--host', default='::1', help="loopback only: the runner is the only "
                   "client, and nothing else on the network may reach the harness")
    p.add_argument('--port', type=int, default=0)
    p.add_argument('--parent-pid', type=int, default=0)
    p.add_argument('--idle-exit-minutes', type=float, default=60)
    p = sub.add_parser('tables')
    p.add_argument('--lib-frames', default='')
    p.add_argument('--mme-frames', default='')
    p.add_argument('--out', required=True)
    a = ap.parse_args()
    {'serve': cmd_serve, 'tables': cmd_tables}[a.cmd](a)


if __name__ == '__main__':
    main()
