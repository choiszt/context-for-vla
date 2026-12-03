#!/usr/bin/env python3
"""Slim NEO-VLA init copies of stage2 (2026-11-07, Context-for-VLA; integration spec section 3.5).

  make_neo_init.py --src STEP_DIR --dst DIR [--max-text-tokens N] [--state-from DIR]

VLAKit's trainer.init_from reads only payload["model"] and, with init_use_ema, payload["ema"] from <step>/state.pt,
plus the step's meta.json and embodiments.json (VLAKit/neo_vla/engine/runner.py initialise_from), and every rank loads
the whole file (41.1 GB for stage2: weights, Adam moments, EMA). This writes a step directory holding only the two
weight dicts, so a rank reads about 17 GB:
  * the source pickle is listed with torch.serialization.get_unsafe_globals_in_checkpoint first (nothing executed);
    it is then read with weights_only=True (mmap), allowing only the globals in SAFE_GLOBALS; anything else stops here;
  * state.pt = {"model": ..., "ema": ...}, the same tensors (checked: keys, shapes, dtypes and a value hash per tensor);
  * meta.json copied; with --max-text-tokens N != 256, prefix.max_text_tokens = N and prefix.prefix_len = 652 + N (R22
    compares both; neither changes a weight, spec 3.5); embodiments.json copied byte for byte;
  * --state-from DIR: a further cap shares DIR's state.pt (symlink) and only writes its own meta.json;
  * RECEIPT.json: source sha256s of meta/embodiments, what changed, tensor counts, bytes, the new state.pt sha256."""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

SAFE_GLOBALS = ('collections.OrderedDict', 'torch._utils._rebuild_tensor_v2', 'torch.FloatStorage',
                'torch.BFloat16Storage', 'torch.HalfStorage', 'torch.LongStorage', 'torch.IntStorage',
                'torch.BoolStorage', 'torch._utils._rebuild_parameter', 'builtins.set',
                # stage2's pickle (listed 11-07): numpy arrays in the saved trainer state (no code runs to rebuild them)
                'numpy.ndarray', 'numpy._core.multiarray._reconstruct', 'numpy.dtype')


def sha256(path, block=64 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def tensor_digest(t):
    """A digest of a state entry's bytes. 0-dim tensors are flattened first (view() refuses them across element sizes;
    11-08: stage2's model entry holds integer scalars), non-tensors (VLAKit's format guard) by their repr."""
    import torch
    if not torch.is_tensor(t):
        return 'py:' + repr(t)
    x = t.detach().reshape(-1).contiguous()
    x = x.to(torch.uint8) if x.dtype == torch.bool else x.view(torch.uint8)
    return hashlib.sha1(x.numpy().tobytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    ap.add_argument('--max-text-tokens', type=int, default=256)
    ap.add_argument('--state-from')
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    if dst.exists():
        sys.exit('exists: %s' % dst)
    tmp = dst.with_name(dst.name + '.partial')
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    receipt = {'made_by': 'scripts/neo/make_neo_init.py', 'at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'src': str(src), 'max_text_tokens': a.max_text_tokens}
    meta = json.loads((src / 'meta.json').read_text())
    changed = {}
    if a.max_text_tokens != 256:
        old = dict(meta['prefix'])
        if old.get('max_text_tokens') != 256 or old.get('prefix_len') != 908:
            sys.exit('unexpected source prefix stamp %s' % old)
        meta['prefix']['max_text_tokens'] = a.max_text_tokens
        meta['prefix']['prefix_len'] = 652 + a.max_text_tokens
        changed = {'prefix.max_text_tokens': [256, a.max_text_tokens], 'prefix.prefix_len': [908, 652 + a.max_text_tokens]}
    (tmp / 'meta.json').write_text(json.dumps(meta, indent=1) + '\n')
    shutil.copyfile(src / 'embodiments.json', tmp / 'embodiments.json')
    receipt.update({'meta_changed': changed, 'src_meta_sha256': sha256(src / 'meta.json'),
                    'src_embodiments_sha256': sha256(src / 'embodiments.json')})
    if a.state_from:
        shared = Path(a.state_from) / 'state.pt'
        if not shared.is_file():
            sys.exit('no state.pt in %s' % a.state_from)
        os.symlink(os.path.relpath(shared.resolve(), tmp.resolve()), tmp / 'state.pt')
        receipt['state'] = {'shared_with': str(Path(a.state_from).resolve())}
    else:
        import torch
        t0 = time.time()
        unsafe = torch.serialization.get_unsafe_globals_in_checkpoint(str(src / 'state.pt'))
        receipt['unsafe_globals_listed'] = unsafe
        unknown = sorted(set(unsafe) - set(SAFE_GLOBALS))
        if unknown:
            sys.exit('the source pickle references globals outside SAFE_GLOBALS: %s -- review before loading' % unknown)
        allow = []
        for name in unsafe:
            mod, attr = name.rsplit('.', 1)
            allow.append(getattr(__import__(mod, fromlist=[attr]), attr))
        # np.dtype(...) reconstruction also names the concrete dtype class (numpy.dtypes.UInt32DType, ...), which the
        # listing above does not show; they are plain dtype descriptors (11-07: stage2's pickle needs UInt32DType)
        import numpy.dtypes as npd
        allow += [getattr(npd, n) for n in dir(npd) if n.endswith('DType') and isinstance(getattr(npd, n), type)]
        with torch.serialization.safe_globals(allow):
            payload = torch.load(src / 'state.pt', map_location='cpu', weights_only=True, mmap=True)
        receipt['src_payload_keys'] = sorted(payload)
        if 'model' not in payload or 'ema' not in payload or not payload['ema']:
            sys.exit('source payload lacks model or ema: %s' % sorted(payload))
        slim = {'model': payload['model'], 'ema': payload['ema']}
        torch.save(slim, tmp / 'state.pt')
        del slim
        check = torch.load(tmp / 'state.pt', map_location='cpu', weights_only=True, mmap=True)
        counts = {}
        for part in ('model', 'ema'):
            a_, b_ = payload[part], check[part]
            if list(a_) != list(b_):
                sys.exit('%s keys differ after the copy' % part)
            nbytes = 0
            for k in a_:
                x, y = a_[k], b_[k]
                if torch.is_tensor(x) != torch.is_tensor(y):
                    sys.exit('%s[%s] changed type after the copy' % (part, k))
                if torch.is_tensor(x) and (x.shape != y.shape or x.dtype != y.dtype):
                    sys.exit('%s[%s] shape / dtype differs after the copy' % (part, k))
                if tensor_digest(x) != tensor_digest(y):
                    sys.exit('%s[%s] differs after the copy' % (part, k))
                nbytes += x.numel() * x.element_size() if torch.is_tensor(x) else 0
            counts[part] = {'tensors': len(a_), 'bytes': nbytes,
                            'chat_head_tensors': sum(k.startswith('cotrain_head.') for k in a_)}
        receipt['state'] = {'tensors': counts, 'bytes': (tmp / 'state.pt').stat().st_size,
                            'sha256': sha256(tmp / 'state.pt'), 'seconds': round(time.time() - t0, 1)}
    (tmp / 'RECEIPT.json').write_text(json.dumps(receipt, indent=1) + '\n')
    os.replace(tmp, dst)
    print(json.dumps(receipt, indent=1))


if __name__ == '__main__':
    main()
