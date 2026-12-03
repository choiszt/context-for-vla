#!/usr/bin/env python3
"""Serving-side check of an S1j family eval bundle (GR00T / Hy / X-VLA / OpenVLA-OFT; Context-for-VLA, 2026-10-26;
the experiment record): the method of scripts/core1/b2/mme/build_b2_mme_eval_bundles.py (GROOT_AUDIT / HY_AUDIT) and
scripts/core1/b2/mme/b2_xvoft_verify.py for the S1j condition. CPU, no weights. With ONLY the bundle's code/ on sys.path
(the code the eval probe stages):
  T  every unique prompt of the S1j release table (prompts-I+PM-J.json) through the family adapter's audit_template /
     budget_audit for I+PM-J at the run's budget (run.json max_token_len 120): 0 template problems, 0 over budget;
     the same facts written as S0 (prompts-I+PM) or S1k (prompts-I+PM-KV) are refused under I+PM-J (the S1j check bites);
  N  the patched audit_template keeps the other conditions' strict checks: S1k strings are still accepted under I+PM-KV,
     S0 strings under I+PM, and old-condition prompts with a missing / reordered field are refused;
  P  X-VLA / OFT: the family's own policy-check protocol suite (xvla_policy_check / oft_policy_check .protocol_checks on
     a fixture stub model) for I+PM-J with that budget and the bundle's executed steps.
Usage: <family runtime python> s1j_family_verify.py --bundle DIR --family gr00t|hy|x-vla|openvla-oft --run RUN_ID --out JSON
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RELEASE = ROOT / 'datasets/s1j-robomme-text-20261026'
TOKENIZER = ROOT / 'cache/big_vision/paligemma_tokenizer.model'
COND = 'I+PM-J'
NEGATIVE = [('I+PM', 'pick up the red cube\nprogress: none'), ('I+P', 'pick up the red cube'),
            ('I+M', 'pick up the red cube\nmemory: none\nprogress: none'), ('I+PM', 'pick up the red cube\nmemory: none')]


def adapter_factory(family, code):
    import w1_policy as wp
    if family == 'gr00t':
        import groot_policy as sp
        counter = sp.PaligemmaCounter(str(TOKENIZER))
        io = sp.IOSpec.load('robomme', str(code / 'groot_io_robomme.json'))
        return wp, (lambda c, budget, E: sp.GrootAdapter('robomme', io, sp.StubGroot(io, 'zeros'), c, budget,
                                                          counter=counter, w1_policy=wp)), None, None
    if family == 'hy':
        import hyvla_policy as sp
        counter, why = sp.try_paligemma(str(TOKENIZER))
        assert counter is not None, why

        def make(c, budget, E):
            stub = sp.StubHy('robomme', 'zeros')
            stub.max_text_tokens = 128
            return sp.HyAdapter('robomme', stub, c, budget, E, counter=counter, w1_policy=wp)
        return wp, make, None, None
    if family == 'x-vla':
        import xvla_policy as sp
        import xvla_policy_check as pc
        stats = json.loads((ROOT / 'datasets/xvla-stats-20261006/robomme-d100-h30.json').read_text())
        info = {'sidecar': {'horizon': 30}, 'stats': stats}
        stub = sp.StubXVLA('robomme', 'fixture', horizon=30, statistics=stats)
        counter, why = sp.try_paligemma(str(TOKENIZER))
        return wp, (lambda c, budget, E: sp.XVLAAdapter('robomme', stub, c, budget, E, counter=counter, w1_policy=wp)), \
            (pc, info, counter), why
    import oft_policy as sp
    import oft_policy_check as pc
    stats = json.loads((ROOT / 'datasets/oft-stats-20261006/robomme-d100-h10.json').read_text())
    info = {'sidecar': {'normalization': 'bounds_q99'}, 'stats': stats}
    stub = sp.StubOft('robomme', 'fixture', statistics=stats, norm='bounds_q99')
    counter, why = sp.try_paligemma(str(TOKENIZER))
    return wp, (lambda c, budget, E: sp.OftAdapter('robomme', stub, c, budget, E, counter=counter, w1_policy=wp)), \
        (pc, info, counter), why


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bundle', type=Path, required=True)
    ap.add_argument('--family', choices=['gr00t', 'hy', 'x-vla', 'openvla-oft'], required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    code = a.bundle / 'code'
    sys.path[:0] = [str(code)]
    t0 = time.time()
    wp, make, suite, why = adapter_factory(a.family, code)
    plan = json.loads((a.bundle / 'plan.json').read_text())
    E = int(plan['robomme']['exec_horizon'])
    run = json.loads((ROOT / 'runs' / a.run / 'run.json').read_text())
    budget = int(run['max_token_len'])
    res = {'bundle': str(a.bundle), 'family': a.family, 'run': a.run, 'budget': budget, 'exec_steps': E,
           'w1_policy_s1j_branch': hasattr(wp, '_S1J_CONDITIONS'), 'counter': why}
    ok = res['w1_policy_s1j_branch'] and budget == 120
    strings = {c: json.loads((RELEASE / ('prompts-%s.json' % c)).read_text()) for c in (COND, 'I+PM', 'I+PM-KV')}
    adapter = make(COND, budget, E)
    tpl = [s for s in strings[COND] if adapter.audit_template(s)]
    audits = [adapter.budget_audit(s) for s in strings[COND]]
    over = sum(bool(x['truncated']) for x in audits)
    pali = [x['paligemma_tokens'] for x in audits if x.get('paligemma_tokens') is not None]
    refused = {c: sum(bool(adapter.audit_template(s)) for s in strings[c][:500]) for c in ('I+PM', 'I+PM-KV')}
    res['T'] = {'strings': len(strings[COND]), 'template_problems': len(tpl),
                'template_examples': [adapter.audit_template(s) for s in tpl[:2]], 'over_budget': over,
                'paligemma_max': max(pali) if pali else None,
                'other_formats_refused': {c: '%d/%d' % (n, min(500, len(strings[c]))) for c, n in refused.items()}}
    ok = ok and not tpl and not over and all(n == min(500, len(strings[c])) for c, n in refused.items())
    kv, pm = make('I+PM-KV', budget, E), make('I+PM', budget, E)
    keep = {'I+PM-KV accepted': sum(not kv.audit_template(s) for s in strings['I+PM-KV'][:500]),
            'I+PM accepted': sum(not pm.audit_template(s) for s in strings['I+PM'][:500])}
    neg = {'%s: %r' % (c, s): bool(make(c, 120, E).audit_template(s)) for c, s in NEGATIVE}
    res['N'] = {'kept': keep, 'negative_refused': neg}
    ok = ok and keep['I+PM-KV accepted'] == min(500, len(strings['I+PM-KV'])) \
        and keep['I+PM accepted'] == min(500, len(strings['I+PM'])) and all(neg.values())
    if suite is not None:
        pc, info, counter = suite
        n0 = len(pc.CHECKS)
        try:
            pc.protocol_checks('robomme', info, COND, budget, counter, wp, None, COND, E)
            crashed = None
        except Exception as exc:  # noqa: BLE001
            crashed = repr(exc)[:300]
        checks = pc.CHECKS[n0:]
        res['P'] = {'checks': len(checks), 'ok': crashed is None and bool(checks) and all(x['ok'] for x in checks),
                    'failed': [x['check'] for x in checks if not x['ok']], 'crash': crashed}
        ok = ok and res['P']['ok']
    res['seconds'] = round(time.time() - t0, 1)
    res['result'] = 'PASS' if ok else 'FAIL'
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=str) + '\n')
    print(json.dumps({k: res[k] for k in res if k in ('T', 'N', 'P', 'result', 'budget', 'exec_steps')}, default=str))
    print('S1J_FAMILY_VERIFY_%s %s %s' % (res['result'], a.family, a.bundle.name), flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
