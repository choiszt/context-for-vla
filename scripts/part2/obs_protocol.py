#!/usr/bin/env python3
"""Part 2 observation messages between an environment runner and the harness (Context-for-VLA, 2026-11-03;
a project note, a project note section 5).

The harness is its own process and reads nothing but these messages, plus the task-level tables it is started with
(each task's object vocabulary and prompt fields, built from the training demos). Each message is one JSON object
POSTed over HTTP on loopback. Every key is checked against the whitelist below: a key outside it (simulator state,
the outcome, ...) makes the harness refuse the message and void the episode, so a runner bug fails loudly instead of
leaking state into the text.

  POST /v1/start    {protocol, type: "start", episode, env, task, instruction, writer, vlm, chunk_steps, seed,
                     max_tokens, meta}
  POST /v1/observe  {protocol, type: "observe", episode, seq, phase, step, chunk, images, state, truth}
  POST /v1/end      {protocol, type: "end", episode, steps}
  GET  /healthz     {ok, protocol, version, writers, envs, episodes}

  episode   the runner's episode key (one harness may serve several runners; keys must be unique)
  env       "LIB" | "MME" | "CASA"; task: the task key of the frames tables ("libero_goal/3", "PickXtimes", ...)
  writer    the text source: "echo" (plumbing tests: the instruction), "perc-truth" (harness rules on the simulator's
            perception, the "truth perception + harness" column), "perc-vlm" (harness rules on the VLM's perception,
            setting B), "text-vlm" (the VLM writes the whole text, setting A)
  vlm       the name of a VLM endpoint the harness was started with (perc-vlm / text-vlm), else null
  max_tokens  the policy server's prompt budget (its max_token_len, counted as the runner's length guard counts:
            PaliGemma BOS + text + newline); the harness then answers only texts within it (CASA rules fit theirs as
            the v2.3 guard does) and needs its --tokenizer; null: no budget (11-03)
  seq       0, 1, 2, ... per episode; resending a seq returns the stored reply (retries are idempotent)
  phase     "demo" (a frame of the demonstration video shown at reset; no text comes back) or "act" (a chunk start;
            the reply carries the policy prompt)
  images    {camera: {enc: "raw" | "jpeg" | "png", shape: [h, w, 3], b64}}, exactly the env's cameras, the policy's
            own 256 x 256 frames; raw = C-order uint8 RGB bytes
  state     the policy's proprio vector (floats) or null
  truth     only with writer "perc-truth": this frame's simulator perception in the VLM training target of the env;
            LIB / MME: vlm_schema.target_entries ({label, point, held, pressed, highlighted, in, state} per visible
            object), CASA: vlm_frames_casa.target ({objects: [{label, point, held, in, size}], fixtures: [{label,
            state}]}, 11-03); refused for any other writer
Replies: {ok: true, ...}; an act observe returns {text, entries, vlm, memory, tokens, harness_ms}. Errors come back as
{ok: false, code, error} with HTTP 400 (code "protocol" / "writer") or 502 ("vlm").
Standard library only; Python 3.8 (the LIBERO runtime) and later.
"""
import base64
import hashlib
import json

PROTOCOL = 'p2-obs-v1'
ENVS = {'LIB': ('agentview', 'wrist'), 'MME': ('front', 'wrist'), 'CASA': ('left', 'right', 'wrist')}
# text-vlm / text-vlm-code: setting A, a trained writer writes the whole policy text, in the natural or the code form
# (11-13; one writer model writes either, the form being asked for in its prompt, so the writer name carries the form
# and the runner needs no new flag)
WRITERS = ('echo', 'perc-truth', 'perc-vlm', 'text-vlm', 'text-vlm-code')
TRUTH_WRITERS = ('perc-truth',)
VLM_WRITERS = ('perc-vlm', 'text-vlm', 'text-vlm-code')
TEXT_WRITERS = ('text-vlm', 'text-vlm-code')
PHASES = ('demo', 'act')
ENCODINGS = ('raw', 'jpeg', 'png')
PANEL = 256
KEYS = {
    'start': {'required': {'protocol', 'type', 'episode', 'env', 'task', 'instruction', 'writer'},
              'optional': {'vlm', 'chunk_steps', 'seed', 'max_tokens', 'meta'}},
    'observe': {'required': {'protocol', 'type', 'episode', 'seq', 'phase', 'step', 'images'},
                'optional': {'chunk', 'state', 'truth'}},
    'end': {'required': {'protocol', 'type', 'episode'}, 'optional': {'steps'}},
}
TRUTH_KEYS = {'label', 'point', 'held', 'pressed', 'highlighted', 'in', 'state'}
CASA_TRUTH_KEYS = {'objects': {'label', 'point', 'held', 'in', 'size'}, 'fixtures': {'label', 'state'}}
META_KEYS = {'suite', 'task_id', 'init', 'condition', 'attempt', 'runner'}    # bookkeeping only, logged


class ProtocolError(ValueError):
    def __init__(self, message, code='protocol'):
        ValueError.__init__(self, message)
        self.code = code


def _check(cond, message, code='protocol'):
    if not cond:
        raise ProtocolError(message, code)


def check_keys(msg, kind):
    _check(isinstance(msg, dict), 'message is not a JSON object')
    spec = KEYS[kind]
    keys = set(msg)
    _check(not spec['required'] - keys, 'missing keys: %s' % sorted(spec['required'] - keys))
    _check(not keys - spec['required'] - spec['optional'], 'keys outside the protocol: %s'
           % sorted(keys - spec['required'] - spec['optional']))
    _check(msg['protocol'] == PROTOCOL, 'protocol %r, expected %r' % (msg['protocol'], PROTOCOL))
    _check(msg['type'] == kind, 'type %r posted to /v1/%s' % (msg['type'], kind))
    _check(isinstance(msg['episode'], str) and 0 < len(msg['episode']) <= 200, 'bad episode key')


def check_start(msg):
    check_keys(msg, 'start')
    _check(msg['env'] in ENVS, 'unknown env %r' % msg['env'])
    _check(msg['writer'] in WRITERS, 'unknown writer %r' % msg['writer'], 'writer')
    _check(isinstance(msg['task'], str) and isinstance(msg['instruction'], str), 'task / instruction must be strings')
    if msg['writer'] in VLM_WRITERS:
        _check(isinstance(msg.get('vlm'), str) and msg['vlm'], 'writer %s needs a vlm name' % msg['writer'], 'writer')
    else:
        _check(msg.get('vlm') is None, 'writer %s takes no vlm' % msg['writer'], 'writer')
    budget = msg.get('max_tokens')
    _check(budget is None or (isinstance(budget, int) and not isinstance(budget, bool) and budget > 0),
           'max_tokens must be a positive integer or null')
    meta = msg.get('meta') or {}
    _check(isinstance(meta, dict), 'meta must be an object')
    _check(not set(meta) - META_KEYS, 'meta keys outside the protocol: %s' % sorted(set(meta) - META_KEYS))


def check_image(camera, img):
    _check(isinstance(img, dict) and set(img) == {'enc', 'shape', 'b64'}, 'image %s: keys must be enc, shape, b64'
           % camera)
    _check(img['enc'] in ENCODINGS, 'image %s: encoding %r' % (camera, img['enc']))
    _check(list(img['shape']) == [PANEL, PANEL, 3], 'image %s: shape %s, expected [%d, %d, 3]'
           % (camera, img['shape'], PANEL, PANEL))


def _check_entries(entries, keys, what):
    _check(isinstance(entries, list), 'truth %s must be a list' % what)
    for e in entries:
        _check(isinstance(e, dict) and isinstance(e.get('label'), str), 'truth %s without a label' % what)
        _check(not set(e) - keys, 'truth %s keys outside the perception format: %s' % (what, sorted(set(e) - keys)))
        pt = e.get('point')
        _check(pt is None or (isinstance(pt, list) and len(pt) == 2 and all(isinstance(v, (int, float)) for v in pt)),
               'truth %s point must be [x, y] or null' % what)


def check_truth(truth, env):
    """The env's VLM training target (see the module docstring): a list of entries, or CASA's objects and fixtures."""
    if env == 'CASA':
        _check(isinstance(truth, dict) and set(truth) == set(CASA_TRUTH_KEYS), 'CASA truth must be {objects, fixtures}')
        for what, keys in CASA_TRUTH_KEYS.items():
            _check_entries(truth[what], keys, what)
    else:
        _check_entries(truth, TRUTH_KEYS, 'entry')


def check_observe(msg, env, writer):
    check_keys(msg, 'observe')
    _check(isinstance(msg['seq'], int) and msg['seq'] >= 0, 'bad seq')
    _check(msg['phase'] in PHASES, 'unknown phase %r' % msg['phase'])
    _check(isinstance(msg['step'], int), 'step must be an integer')
    images = msg['images']
    _check(isinstance(images, dict) and set(images) == set(ENVS[env]), 'cameras %s, expected %s'
           % (sorted(images) if isinstance(images, dict) else images, list(ENVS[env])))
    for cam, img in images.items():
        check_image(cam, img)
    state = msg.get('state')
    _check(state is None or (isinstance(state, list) and all(isinstance(v, (int, float)) for v in state)),
           'state must be a list of numbers or null')
    if 'truth' in msg and msg['truth'] is not None:
        _check(writer in TRUTH_WRITERS, 'truth sent to writer %s' % writer)
        check_truth(msg['truth'], env)
    elif writer in TRUTH_WRITERS and msg['phase'] == 'act':
        raise ProtocolError('writer %s needs truth on every act observe' % writer)


def check_end(msg):
    check_keys(msg, 'end')


# ------------------------------------------------------------------------------------------------ images
def encode_image(image, enc='raw'):
    """A 256 x 256 x 3 uint8 array (anything with .shape and .tobytes()) or encoded bytes -> the message form."""
    if isinstance(image, (bytes, bytearray)):
        _check(enc in ('jpeg', 'png'), 'encoded bytes need enc jpeg or png')
        return {'enc': enc, 'shape': [PANEL, PANEL, 3], 'b64': base64.b64encode(bytes(image)).decode('ascii')}
    shape = [int(v) for v in image.shape]
    _check(shape == [PANEL, PANEL, 3] and str(getattr(image, 'dtype', 'uint8')) == 'uint8',
           'image shape %s dtype %s, expected uint8 [%d, %d, 3]' % (shape, getattr(image, 'dtype', None), PANEL, PANEL))
    data = image.tobytes(order='C') if hasattr(image, 'flags') else image.tobytes()
    return {'enc': 'raw', 'shape': shape, 'b64': base64.b64encode(data).decode('ascii')}


def image_bytes(img):
    data = base64.b64decode(img['b64'])
    if img['enc'] == 'raw':
        _check(len(data) == PANEL * PANEL * 3, 'raw image of %d bytes' % len(data))
    return data


def to_pil(img):
    """Message image -> PIL RGB image (Pillow needed on the harness side only)."""
    import io
    from PIL import Image
    data = image_bytes(img)
    if img['enc'] == 'raw':
        return Image.frombytes('RGB', (PANEL, PANEL), data)
    im = Image.open(io.BytesIO(data)).convert('RGB')
    _check(im.size == (PANEL, PANEL), 'decoded image %s' % (im.size,))
    return im


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def sanitized(msg):
    """The message as logged: image payloads replaced by their encoding, size and sha256."""
    out = dict(msg)
    if isinstance(msg.get('images'), dict):
        out['images'] = {}
        for cam, img in msg['images'].items():
            try:
                data = base64.b64decode(img['b64'])
                out['images'][cam] = {'enc': img.get('enc'), 'bytes': len(data), 'sha256': sha256(data)[:16]}
            except Exception:  # noqa: BLE001 -- logged as is when it cannot be decoded
                out['images'][cam] = {'undecodable': True}
    return out


def dumps(obj):
    return json.dumps(obj, separators=(',', ':'), sort_keys=True)
