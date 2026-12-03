#!/usr/bin/env python3
"""Part 2 VLM perception requests against one vLLM server.

Runs next to its vLLM server, or anywhere with an OpenAI-compatible endpoint. A request (JSON) names a frames file of
scripts/part2/vlm_frames.py and how to query it:
  {"id": "zs-mme-val-vocab", "frames": ".../frames-validation.jsonl", "root": "<dir the image paths are relative to>",
   "vocab": true, "vocab_table": ".../vocab.json", "every": 1, "limit": 0, "tasks": [], "concurrency": 64,
   "max_tokens": 700,
   "schema_mode": "json_schema" | "json_object" | "none", "image_scale": 1.0}
Every frame becomes one chat request: the mosaic (JPEG data URL; resized by image_scale with bicubic resampling, then
JPEG q95) and vlm_schema.prompt_text(); greedy decoding, thinking off. Output <out>/outputs.jsonl, one line per frame:
{id, text, entries (vlm_schema.parse_output), latency_s, prompt_tokens, completion_tokens, error}, and summary.json.
Resumable: frames already in outputs.jsonl without an error are skipped.
"""
import argparse
import asyncio
import base64
import collections
import io
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vlm_schema as vs  # noqa: E402


def load_rows(req):
    rows = []
    with open(req['frames']) as f:
        for i, line in enumerate(f):
            if req.get('every', 1) > 1 and i % req['every']:
                continue
            r = json.loads(line)
            if req.get('tasks') and r['task'] not in req['tasks']:
                continue
            rows.append(r)
    if req.get('limit'):
        rows = rows[:req['limit']]
    return rows


def image_url(path, scale):
    data = Path(path).read_bytes()
    if scale and abs(scale - 1.0) > 1e-6:
        from PIL import Image
        im = Image.open(io.BytesIO(data)).convert('RGB')
        im = im.resize((int(round(im.width * scale)), int(round(im.height * scale))), Image.BICUBIC)
        buf = io.BytesIO()
        im.save(buf, format='JPEG', quality=95)
        data = buf.getvalue()
    return 'data:image/jpeg;base64,' + base64.b64encode(data).decode()


class Client:
    def __init__(self, server, model, key, cfg):
        import httpx
        self.url = server.rstrip('/') + '/v1/chat/completions'
        self.model, self.cfg = model, cfg
        self.headers = {'Authorization': 'Bearer ' + key} if key else {}
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(600.0))
        self.sem = asyncio.Semaphore(int(cfg.get('concurrency', 64)))
        self.schema_mode = cfg.get('schema_mode', 'json_schema')
        self.stats = collections.Counter()
        self.downgrades = []

    async def call(self, messages):
        payload = {'model': self.model, 'messages': messages, 'temperature': 0.0,
                   'max_tokens': int(self.cfg.get('max_tokens', vs.MAX_TOKENS)),
                   'chat_template_kwargs': {'enable_thinking': False}}
        last = None
        for attempt in range(3):
            if self.schema_mode == 'json_schema':
                payload['response_format'] = {'type': 'json_schema',
                                              'json_schema': {'name': 'perception', 'schema': vs.SCHEMA}}
            elif self.schema_mode == 'json_object':
                payload['response_format'] = {'type': 'json_object'}
            else:
                payload.pop('response_format', None)
            async with self.sem:
                t0 = time.perf_counter()
                try:
                    r = await self.http.post(self.url, json=payload, headers=self.headers)
                except Exception as e:  # noqa: BLE001
                    self.stats['http_errors'] += 1
                    last = {'error': '%s: %s' % (type(e).__name__, e)}
                    await asyncio.sleep(2 + 3 * attempt)
                    continue
                dt = time.perf_counter() - t0
            self.stats['calls'] += 1
            if r.status_code == 400 and self.schema_mode == 'json_schema' and attempt == 0 and \
                    ('schema' in r.text.lower() or 'grammar' in r.text.lower()):
                self.downgrades.append(r.text[:300])
                self.schema_mode = 'json_object'
                continue
            if r.status_code != 200:
                self.stats['http_errors'] += 1
                last = {'error': 'HTTP %d: %s' % (r.status_code, r.text[:300]), 'latency_s': dt}
                await asyncio.sleep(2 + 3 * attempt)
                continue
            body = r.json()
            text = body['choices'][0]['message'].get('content') or ''
            usage = body.get('usage') or {}
            return {'text': text, 'latency_s': round(dt, 3), 'prompt_tokens': usage.get('prompt_tokens'),
                    'completion_tokens': usage.get('completion_tokens'),
                    'finish_reason': body['choices'][0].get('finish_reason')}
        return last or {'error': 'no response'}


async def run(req, server, model, key, out):
    rows = load_rows(req)
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    opath = out / 'outputs.jsonl'
    if opath.exists():
        for line in opath.open():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not rec.get('error'):
                done.add(rec['id'])
    todo = [r for r in rows if r['id'] not in done]
    client = Client(server, model, key, req)
    table = vs.load_vocab(req['vocab_table']) if req.get('vocab_table') else None
    root = Path(req['root'])
    scale = float(req.get('image_scale', 1.0))
    t0 = time.time()
    lock = asyncio.Lock()
    fh = opath.open('a')
    n_ok = n_err = 0

    async def one(r):
        nonlocal n_ok, n_err
        url = await asyncio.get_running_loop().run_in_executor(None, image_url, root / r['image'], scale)
        text = r.get('prompt') or vs.prompt_text(r, req.get('vocab', True), table)   # RoboCasa365 rows carry theirs
        messages = [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': url}},
                                                 {'type': 'text', 'text': text}]}]
        res = await client.call(messages)
        rec = {'id': r['id'], 'env': r['env'], 'task': r['task'], **res}
        if 'text' in res:
            rec['entries'] = vs.parse_output(res['text'])
            n_ok += 1
        else:
            n_err += 1
        async with lock:
            fh.write(json.dumps(rec) + '\n')
            fh.flush()

    batch = 512
    for i in range(0, len(todo), batch):
        await asyncio.gather(*(one(r) for r in todo[i:i + batch]))
        print(json.dumps({'done': min(i + batch, len(todo)), 'of': len(todo), 'ok': n_ok, 'errors': n_err,
                          'elapsed_s': round(time.time() - t0, 1)}), flush=True)
    fh.close()
    await client.http.aclose()
    summary = {'id': req.get('id'), 'frames': len(rows), 'skipped_done': len(done), 'ok': n_ok, 'errors': n_err,
               'seconds': round(time.time() - t0, 1), 'stats': dict(client.stats), 'schema_mode': client.schema_mode,
               'downgrades': client.downgrades[:3], 'schema_version': vs.VERSION, 'request': req}
    (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'request'}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--request', required=True)
    ap.add_argument('--server', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    req = json.loads(Path(a.request).read_text())
    asyncio.run(run(req, a.server, a.model, os.environ.get('P2_API_KEY', ''), Path(a.out)))


if __name__ == '__main__':
    main()
