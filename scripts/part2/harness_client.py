#!/usr/bin/env python3
"""Runner side of the Part 2 harness (messages in obs_protocol.py).

    from harness_client import spawn_harness, HarnessError
    harness = spawn_harness(out_dir / 'harness', tables=[T], vlms=['zs9b=discovery:/path/server.json'],
                            tokenizer=PALIGEMMA_MODEL)                   # only for a max_tokens budget
    harness.start(episode=key, env='LIB', task='libero_goal/3', instruction=instruction, writer='perc-vlm', vlm='zs9b',
                  max_tokens=None)                                       # or the policy server's max_token_len
    harness.observe({'front': f, 'wrist': w}, step=-1, phase='demo')          # each demonstration frame (RoboMME)
    reply = harness.observe({'agentview': img, 'wrist': wrist}, step=step, chunk=k, state=state)   # each chunk start
    prompt = reply['text']                                                   # -> the policy server as 'prompt'
    audit = harness.end(steps=n)['audit']                                    # audit['void']: the episode does not count
    harness.close()
or HarnessClient.from_port_file(path) for a harness started elsewhere. One episode at a time per client. Requests are
retried on connection errors (the harness keeps the reply of every seq, so a resent observe is answered, not redone);
a refused message raises HarnessError with the harness's code ("protocol", "writer", "vlm", "harness").
Standard library only (Python 3.8, the LIBERO runtime).
"""
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import obs_protocol as op  # noqa: E402


class HarnessError(RuntimeError):
    def __init__(self, message, code='harness'):
        RuntimeError.__init__(self, message)
        self.code = code


def _plain(obj):
    """numpy scalars / arrays inside truth entries -> JSON types."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if hasattr(obj, 'tolist'):
        return obj.tolist()
    return obj


class HarnessClient:
    def __init__(self, host, port, timeout=300.0, retries=3, process=None):
        self.host, self.port = host, int(port)
        self.timeout, self.retries, self.process = timeout, retries, process
        self.episode, self.seq, self.info = None, 0, {}

    @classmethod
    def from_port_file(cls, path, wait_seconds=300, process=None, **kw):
        deadline = time.monotonic() + wait_seconds
        while True:
            if process is not None and process.poll() is not None:
                raise HarnessError('harness exited (code %s) before listening' % process.returncode, 'startup')
            try:
                info = json.loads(Path(path).read_text())
                break
            except (OSError, ValueError):
                pass
            if time.monotonic() > deadline:
                raise HarnessError('no harness port file after %d s: %s' % (wait_seconds, path), 'startup')
            time.sleep(0.5)
        if info.get('protocol') != op.PROTOCOL:
            raise HarnessError('harness speaks %s, runner %s' % (info.get('protocol'), op.PROTOCOL), 'protocol')
        client = cls(info['host'], info['port'], process=process, **kw)
        client.info = info
        client.health()
        return client

    def _request(self, method, path, body=None, timeout=None):
        payload = None if body is None else json.dumps(body).encode()
        last = None
        for attempt in range(self.retries + 1):
            conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout or self.timeout)
            try:
                headers = {'Content-Type': 'application/json'} if payload is not None else {}
                conn.request(method, path, body=payload, headers=headers)
                resp = conn.getresponse()
                status, data = resp.status, resp.read()
            except (OSError, http.client.HTTPException) as e:
                last = e
                if self.process is not None and self.process.poll() is not None:
                    raise HarnessError('harness exited (code %s)' % self.process.returncode, 'connection')
                time.sleep(1 + 2 * attempt)
                continue
            finally:
                conn.close()
            try:
                reply = json.loads(data)
            except ValueError:
                raise HarnessError('non-JSON reply (HTTP %d): %r' % (status, data[:200]))
            if status != 200 or not reply.get('ok'):
                raise HarnessError(reply.get('error') or 'HTTP %d' % status, reply.get('code', 'harness'))
            return reply
        raise HarnessError('harness unreachable at %s:%d: %s' % (self.host, self.port, last), 'connection')

    def health(self):
        return self._request('GET', '/healthz', timeout=30)

    def start(self, episode, env, task, instruction, writer, vlm=None, chunk_steps=None, seed=None, meta=None,
              max_tokens=None):
        if self.episode is not None:
            raise HarnessError('episode %s still open' % self.episode, 'protocol')
        msg = {'protocol': op.PROTOCOL, 'type': 'start', 'episode': episode, 'env': env, 'task': task,
               'instruction': instruction, 'writer': writer, 'vlm': vlm, 'chunk_steps': chunk_steps, 'seed': seed,
               'meta': meta or {}}
        if max_tokens is not None:
            msg['max_tokens'] = int(max_tokens)
        reply = self._request('POST', '/v1/start', msg)
        self.episode, self.seq = episode, 0
        return reply

    def observe(self, images, step, chunk=None, state=None, truth=None, phase='act', enc='raw'):
        if self.episode is None:
            raise HarnessError('observe before start', 'protocol')
        msg = {'protocol': op.PROTOCOL, 'type': 'observe', 'episode': self.episode, 'seq': self.seq, 'phase': phase,
               'step': int(step), 'chunk': None if chunk is None else int(chunk),
               'images': {cam: op.encode_image(img, enc) for cam, img in images.items()},
               'state': None if state is None else [float(v) for v in state]}
        if truth is not None:
            msg['truth'] = _plain(truth)
        reply = self._request('POST', '/v1/observe', msg)
        self.seq += 1
        return reply

    def end(self, steps=None):
        if self.episode is None:
            raise HarnessError('end before start', 'protocol')
        msg = {'protocol': op.PROTOCOL, 'type': 'end', 'episode': self.episode, 'steps': steps}
        try:
            return self._request('POST', '/v1/end', msg)
        finally:
            self.episode = None

    def close(self):
        p = self.process
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()


def spawn_harness(log_dir, tables=(), vlms=(), python=None, idle_exit_minutes=60, wait_seconds=300, tokenizer=None,
                  pylib=(), **kw):
    """Starts harness_server.py as a child process (its own process: it sees only the messages) and connects.
    tokenizer: the PaliGemma SentencePiece model the runner's length guard counts with (needed for max_tokens);
    pylib: directories the harness may import from (sentencepiece, when the runtime stages it apart, as RoboCasa's)."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    port_file = log_dir / 'harness-port.json'
    if port_file.exists():
        port_file.unlink()
    cmd = [python or sys.executable, str(HERE / 'harness_server.py'), 'serve', '--port-file', str(port_file),
           '--log-dir', str(log_dir), '--parent-pid', str(os.getpid()), '--idle-exit-minutes', str(idle_exit_minutes)]
    for t in tables:
        cmd += ['--tables', str(t)]
    for v in vlms:
        cmd += ['--vlm', v]
    if tokenizer:
        cmd += ['--tokenizer', str(tokenizer)]
    for d in pylib or ():
        cmd += ['--pylib', str(d)]
    log = open(str(log_dir / 'harness-server.log'), 'ab')
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, close_fds=True)
    log.close()
    return HarnessClient.from_port_file(port_file, wait_seconds=wait_seconds, process=proc, **kw)
