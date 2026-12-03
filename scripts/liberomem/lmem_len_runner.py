"""Length conditions in the LIBERO-Mem closed loop (Context-for-VLA, 2026-11-11). install(L) changes lmem_eval_runner (L) in memory only; everything else
runs as lmem_eval_runner.py itself -- command line, environment, initial states, horizons, success rule, Memory, request
format, noise pairing, outputs:
  * condition I+PM-L4 (C[0,5,6]_F[P2,L4]) joins L.CONDITIONS. Its prompt is the episode's own I+PM prompt (lmem_text.prompt
    with the template's own checks) with every line item rewritten by lmem_text_len.l4_prompt and the release's rewrite
    table, exactly as the training rows were built: the variant of an item is sha256('lmem-L4', episode, frame, line, item,
    template) modulo the template's variants, here with episode = EVAL_EPISODE_BASE + 100 * task_no + init (never a
    training episode index) and frame = the control step of the policy call. decode_l4 must give the I+PM prompt back
    (checked on every call, else the episode errors).
  * the handshake: run_ladder_eval.connect (pi0.5) / run_ladder_eval_groot.connect (GR00T) refuse every server whose
    max_token_len is not 200. Wrapped here, a unit's server must report the training cap of the unit's condition (CAPS:
    I+PM-L4 448; every other condition 200 as before); every other identity check is the original's, and the metadata
    the run records is the server's own.
  * <output-dir>/len-runner.json records this module, lmem_text_len.py and the table (sha256), the caps and the rule.
I+PM-Lpad (C[0,5,6]_F[P2,Lpad]) is not served here: it needs the PaliGemma token count at every call (sentencepiece is
not in the LIBERO simulation runtime) and is not run.
"""
import copy
import hashlib
import json
import os
import pathlib

import lmem_text_len as X

EVAL_EPISODE_BASE = 1000000
CAPS = {'I+PM-L4': 448}
DEFAULT_CAP = 200
SERVED = ('I+PM-L4',)
STATE = {}


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def cap_for(conditions):
    caps = sorted({CAPS.get(c, DEFAULT_CAP) for c in conditions})
    if len(caps) != 1:
        raise ValueError('conditions %s need different server caps %s: one unit serves one cap' % (conditions, caps))
    return caps[0]


def wrap_connect(base_connect, pilot):
    """base_connect with its max_token_len == 200 check read as == the cap of the unit's conditions."""
    def connect(official, args):
        want = cap_for(args.conditions)
        if want == DEFAULT_CAP:
            return base_connect(official, args)
        mod = official._websocket_client_policy
        cls = mod.WebsocketClientPolicy
        seen = {}

        class CapClient(cls):
            def get_server_metadata(self):
                metadata = super().get_server_metadata()
                seen['metadata'] = metadata
                shown = copy.deepcopy(metadata)
                audit = shown.setdefault('context_vla', {})
                # the original check passes on 200 only: show it 200 when the server has the condition's cap, else a
                # value it refuses (a server at 200 must not pass for a long-text unit)
                audit['max_token_len'] = DEFAULT_CAP if audit.get('max_token_len') == want else -1
                return shown

        mod.WebsocketClientPolicy = CapClient
        try:
            client, _ = base_connect(official, args)
        finally:
            mod.WebsocketClientPolicy = cls
        client.__class__ = cls   # later calls see the server's own metadata
        metadata = seen.get('metadata') or {}
        if (metadata.get('context_vla') or {}).get('max_token_len') != want:
            raise pilot.PilotError('Server max_token_len %s is not the cap %d of %s'
                                   % ((metadata.get('context_vla') or {}).get('max_token_len'), want, args.conditions), 6)
        return client, metadata
    return connect


def install(L, output_dir=None, connect_owner=None):
    """Patch lmem_eval_runner module L in memory; connect_owner is the module whose connect() L.run() will call
    (default L.rle; the GR00T entry passes run_ladder_eval_groot, whose connect its main() installs). Idempotent."""
    if STATE.get('installed'):
        return
    table_path = pathlib.Path(X.__file__).resolve().with_name(X.TABLE_FILE)
    table = X.load_table(table_path)
    L.CONDITIONS = tuple(L.CONDITIONS) + tuple(c for c in SERVED if c not in L.CONDITIONS)
    base_diag = L.pilot.EpisodeDiagnostics

    class TrackedDiagnostics(base_diag):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            STATE['diag'] = self   # run_episode sets .step every control step, before it builds the prompt

    L.pilot.EpisodeDiagnostics = TrackedDiagnostics
    base_run = L.run_episode

    def run_episode(official, client, task_no, init, condition, spec, args, attempt):
        STATE.update(task_no=int(task_no), init=int(init['init']))
        return base_run(official, client, task_no, init, condition, spec, args, attempt)

    L.run_episode = run_episode
    base_prompt = L.T.prompt

    def prompt(level, instruction, texts):
        if level != 'I+PM-L4':
            return base_prompt(level, instruction, texts)
        ipm = base_prompt('I+PM', instruction, texts)
        episode = EVAL_EPISODE_BASE + 100 * STATE['task_no'] + STATE['init']
        frame = int(getattr(STATE['diag'], 'step', 0))
        out = X.l4_prompt(ipm, episode, frame, table)
        if X.decode_l4(out, table) != ipm:
            raise X.LenError('L4 prompt does not decode to the I+PM prompt (task %d init %d step %d)'
                             % (STATE['task_no'], STATE['init'], frame))
        return out

    L.T.prompt = prompt
    owner = connect_owner or L.rle
    owner.connect = wrap_connect(owner.connect, L.pilot)
    STATE['installed'] = True
    if output_dir is not None:
        out = pathlib.Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        here = pathlib.Path(__file__).resolve()
        rec = {'module': str(here), 'module_sha256': sha_file(here), 'text_len': X.__file__,
               'text_len_sha256': X.module_sha256(), 'text_len_version': X.VERSION, 'table': str(table_path),
               'table_sha256': sha_file(table_path), 'served': list(SERVED), 'caps': CAPS, 'default_cap': DEFAULT_CAP,
               'names': {c: X.NAMES[c] for c in SERVED}, 'connect_owner': getattr(owner, '__name__', str(owner)),
               'rule': "I+PM-L4 = lmem_text_len.l4_prompt(the episode's I+PM prompt, %d + 100 * task_no + init, control step, "
                       "table); decode_l4 checked on every call; the server must report the condition's cap"
                       % EVAL_EPISODE_BASE}
        tmp = out / ('len-runner.json.tmp-%d' % os.getpid())
        tmp.write_text(json.dumps(rec, indent=1) + '\n')
        os.replace(tmp, out / 'len-runner.json')
