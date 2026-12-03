#!/usr/bin/env python3
"""CPU checks of xvla_model.py against the pinned upstream X-VLA code with the real X-VLA-Pt weights (Context-for-VLA
2026-10-06). Run with the X-VLA runtime: XVLA_REPO=<repo> python test_xvla_model.py [--weights DIR] [--out JSON].

  M1 weights load strictly (only the tied encoder-embedding alias absent from the file), no layer re-initialized
  M2 a prompt of <= 50 tokens: our encode + transformer == upstream XVLA.forward_vlm + SoftPromptedTransformer
     (XVLAProcessor tokenization, 50-slot window), bit for bit
  M3 sampling: with the action dim at 20 our Euler loop == upstream generate_actions given the same initial draw
     (torch.randn patched to return our noise), bit for bit; the paired noise really drives the sample (same noise ->
     identical, other noise -> different)
  M4 overflow padding is invisible: a 60-token prompt batched with a 120-token prompt gives the same chunk as alone;
     changing a masked pad id changes nothing (bit for bit); changing the last real token changes the chunk
  M5 text verbatim: <s> ... </s>, decode round trip, > max raises
  M6 save_checkpoint -> load_published: identical chunk; file key set == X-VLA-Pt's
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RESULTS = []


def record(name, ok, detail=None):
    RESULTS.append({'check': name, 'ok': bool(ok), 'detail': detail})
    print('%s %s %s' % ('PASS' if ok else 'FAIL', name, '' if detail is None else json.dumps(detail, default=str)[:300]),
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', type=Path, default=Path(('$CVLA_ROOT/weights/X-VLA-Pt').replace("$CVLA_ROOT", CVLA_ROOT)))
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    import numpy as np
    import torch
    import xvla_model as xm
    xm.ensure_xvla_importable()
    from models.processing_xvla import XVLAProcessor  # noqa: F401
    torch.manual_seed(0)
    t0 = time.time()
    policy, report = xm.build_policy(a.weights, 'robomme', 8)
    policy.eval()
    record('M1 X-VLA-Pt loads strictly (only the tied alias absent), domain %d' % report['domain_id'],
           report.get('missing') == [] and report.get('unexpected') == [], dict(report, build_s=round(time.time() - t0, 1)))
    tok = policy.tokenizer
    xv = policy.xvla
    rng = np.random.default_rng(0)
    views = [[rng.integers(0, 255, (224, 224, 3), dtype=np.uint8) for _ in range(2)] for _ in range(2)]
    image_input, image_mask = xm.views_to_input(views)
    short = ['pick up the red cube and put it in the bin', 'stack the cubes']
    # M2: upstream path with the processor's 50-token encoding
    up_ids = tok(short, return_tensors='pt', padding='max_length', max_length=50, truncation=True)['input_ids']
    ids, lengths = xm.tokenize(tok, short)
    ids_t, lengths_t = xm.batch_text(torch.tensor(ids), lengths)
    record('M2a our ids for <= 50-token prompts == XVLAProcessor ids (padded to 50)', torch.equal(ids_t, up_ids),
           {'shape': list(ids_t.shape)})
    B, H = 2, 30
    noise = torch.randn(B, H, 20)
    t = torch.tensor([0.7, 0.3])
    dom = torch.full((B,), policy.domain_id, dtype=torch.long)
    proprio = torch.zeros(B, 20)
    with torch.no_grad():
        enc_up = xv.forward_vlm(up_ids, image_input, image_mask)
        out_up = xv.transformer(domain_id=dom, action_with_noise=noise, proprio=proprio, t=t, **enc_up)
        enc, aux, omask = policy.encode(ids_t, lengths_t, image_input, image_mask)
        out = policy.transformer_forward(dom, enc, aux, noise, proprio, t, omask)
    record('M2b <= 50 tokens: encode + transformer == upstream forward_vlm + transformer (bitwise)',
           omask is None and torch.equal(enc, enc_up['vlm_features']) and torch.equal(out, out_up),
           {'max_abs': float((out - out_up).abs().max())})
    # M3: sampling == upstream generate_actions given the same draw (action dim 20 -> no padding)
    W = xm._wrapper_class()
    full = W(xv, 'robomme', 20, 256, policy.domain_id)
    x1 = torch.randn(1, H, 20)
    one_ids, one_len = xm.batch_text(torch.tensor(xm.tokenize(tok, short[:1])[0]), xm.tokenize(tok, short[:1])[1])
    img1, msk1 = xm.views_to_input(views[:1])
    from models.action_hub import build_action_space
    saved_space, saved_randn = xv.action_space, torch.randn
    try:
        xv.action_space = build_action_space('auto', real_dim=20, max_dim=20)
        torch.randn = lambda *s, **k: x1.clone()
        up = xv.generate_actions(one_ids[:, :50], img1, msk1, torch.full((1,), policy.domain_id), torch.zeros(1, 20), steps=10)
    finally:
        xv.action_space, torch.randn = saved_space, saved_randn
    ours = full.sample(one_ids, one_len, img1, msk1, x1, steps=10)
    record('M3a our Euler loop == upstream generate_actions with the same initial draw (bitwise)', torch.equal(ours, up),
           {'max_abs': float((ours - up).abs().max())})
    n1 = rng.standard_normal((H, 8)).astype(np.float32)
    n2 = rng.standard_normal((H, 8)).astype(np.float32)
    c1 = xm.sample_chunk(policy, views[0], short[0], n1)
    c1b = xm.sample_chunk(policy, views[0], short[0], n1)
    c2 = xm.sample_chunk(policy, views[0], short[0], n2)
    record('M3b paired noise drives the sample: same noise identical, other noise differs',
           np.array_equal(c1, c1b) and not np.allclose(c1, c2), {'diff_other_noise': float(np.abs(c1 - c2).mean())})
    # M4: overflow padding invisible; tail tokens read
    p60 = ' '.join(['move the cube'] * 18)
    p120 = ' '.join(['place the bowl in the sink'] * 18)
    n60, n120 = xm.text_tokens(tok, p60), xm.text_tokens(tok, p120)
    nz = torch.as_tensor(rng.standard_normal((2, H, 8)).astype(np.float32))
    ids2, len2 = xm.tokenize(tok, [p60, p120])
    ids2, len2 = xm.batch_text(torch.tensor(ids2), len2)
    with torch.no_grad():
        both = policy.sample(ids2, len2, image_input, image_mask, nz)
        alone_ids, alone_len = xm.batch_text(torch.tensor(xm.tokenize(tok, [p60])[0]), [n60])
        alone = policy.sample(alone_ids, alone_len, image_input[:1], image_mask[:1], nz[:1])
        mod = ids2.clone()
        mod[0, n60 + 3] = 4000  # a masked overflow pad slot of the short prompt
        masked = policy.sample(mod, len2, image_input, image_mask, nz)
        tail = ids2.clone()
        tail[1, n120 - 2] = 4000  # the last real token of the long prompt (before </s>)
        tailed = policy.sample(tail, len2, image_input, image_mask, nz)
    record('M4a %d-token prompt batched with a %d-token one == alone (overflow padding masked)' % (n60, n120),
           torch.allclose(both[0], alone[0], atol=2e-5), {'max_abs': float((both[0] - alone[0]).abs().max())})
    record('M4b a masked pad slot does not change the chunk (bitwise)', torch.equal(masked, both),
           {'max_abs': float((masked - both).abs().max())})
    record('M4c the last real token (position %d > 50) changes the chunk' % (n120 - 2),
           float((tailed[1] - both[1]).abs().max()) > 1e-4 and torch.equal(tailed[0], both[0]),
           {'max_abs': float((tailed[1] - both[1]).abs().max())})
    # M5: text verbatim, cap
    s = 'pick up the cube\nprogress: step 2 of 3; the cube was moved once <76, 83>\nmemory: none_yet'
    i5, l5 = xm.tokenize(tok, [s])
    body = i5[0][1:l5[0] - 1]
    record('M5a <s> ... </s>, verbatim round trip (newlines, underscores, case kept)',
           i5[0][0] == tok.bos_token_id and i5[0][l5[0] - 1] == tok.eos_token_id and tok.decode(body) == s, l5)
    try:
        xm.tokenize(tok, ['word ' * 400])
        ok = False
    except ValueError:
        ok = True
    record('M5b prompt over the cap raises (never truncated)', ok)
    # M6: save/load round trip
    with tempfile.TemporaryDirectory() as d:
        step_dir = Path(d) / '100'
        side = xm.sidecar_record({'run_id': 'test', 'condition': 'I', 'seed': 0, 'model_family': 'x-vla'}, 'robomme', 8,
                                 256, policy.domain_id, 'none', step=100)
        xm.save_checkpoint(policy, step_dir, a.weights, side, {'mean': [[0.0] * 8] * 30, 'std': [[1.0] * 8] * 30,
                                                                'horizon': 30, 'action_dim': 8})
        from safetensors import safe_open
        with safe_open(str(step_dir / xm.WEIGHTS_FILE), 'pt') as f1, safe_open(str(a.weights / xm.WEIGHTS_FILE), 'pt') as f2:
            same_keys = set(f1.keys()) == set(f2.keys())
        back, side2, _ = xm.load_published(step_dir, device='cpu')
        c3 = xm.sample_chunk(back, views[0], short[0], n1)
    record('M6 save -> load_published: identical chunk, key set == X-VLA-Pt', same_keys and np.array_equal(c1, c3),
           {'same_keys': same_keys})
    rep = {'at_unix': time.time(), 'checks': RESULTS, 'ok': all(r['ok'] for r in RESULTS)}
    if a.out:
        a.out.write_text(json.dumps(rep, indent=1, default=str) + '\n')
    print('XVLA_MODEL_TEST %s %d/%d' % ('PASS' if rep['ok'] else 'FAIL', sum(r['ok'] for r in RESULTS), len(RESULTS)))
    return 0 if rep['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
