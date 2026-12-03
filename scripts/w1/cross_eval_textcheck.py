#!/usr/bin/env python3
"""Text checks of the cross evaluation (Context-for-VLA, 2026-10-06; dev host, read-only).

check  (system python3) every finished episode of the given cross-IPM shards (default: every xev-* shard):
  RoboMME   each chunk prompt == '<task_goal>\\nprogress: <p>\\nmemory: <m>' of the logged chunk fields (robomme_context
            pm_prompt = render_prompt('I+PM')); context version and module sha256 equal to the paired I+PM own episode's;
            chunk-0 prompt and first-frame hashes equal to the I+PM own episode of the same (task, episode) (same start
            state, so the same first fields); first-frame hashes equal to the own (I) and drop (I+PM) episodes';
            the server audits logged by the runner: condition I+PM, no template problem, tokens <= max_token_len.
  RoboCasa  each chunk prompt whose length guard did not fire == render_prompt('I+PM', instruction, p, m) of the logged
            fields; guard firings counted; every prompt's tokens <= the guard budget (the server's max_token_len);
            context version equal to the I+PM own episode's; chunk-0 prompt equal to it when the scene (ep_meta) is.
  server    the identity line of every attempt's policy-server.log: run, train condition I, eval condition I+PM, step.
  Writes the unique prompts per (family, env) and one checkpoint per family/env to --prompts-out.
count  --tokenizer paligemma|groot|hy over --prompts-out, run with the matching runtime python:
  paligemma  pi0.5 count (BOS + text with '_' and newlines as spaces + newline) -- the protocol budget of all families
  groot      GR00T's own text tokens (checkpoint processor's Eagle tokenizer; GR00T never truncates) and the processor
             verbatim check (prompt unchanged inside the chat-template text) on the 25 longest prompts
  hy         Hy tokens of prompt + assistant tag (checkpoint tokenizer, truncation off), server limit max_text_tokens
Usage (dev host, from $ROOT):
  python3 scripts/w1/cross_eval_textcheck.py check [--shards a,b] --out runs/xev-cross-eval/textcheck.json \\
      --prompts-out runs/xev-cross-eval/prompts.json
  /tmp/context-vla-runtime-20260918/policy/bin/python scripts/w1/cross_eval_textcheck.py count --tokenizer paligemma
  /tmp/context-vla-groot-n16-20261003/venv/bin/python scripts/w1/cross_eval_textcheck.py count --tokenizer groot
  /tmp/context-vla-hyvla-20261004/venv/bin/python scripts/w1/cross_eval_textcheck.py count --tokenizer hy
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import collections
import json
import os
import sys
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
RUNS = ROOT / 'runs'
EVAL = RUNS / 'w1-eval'
RECEIPTS = RUNS / 'xev-cross-eval'
TOKENIZER = ROOT / 'cache/big_vision/paligemma_tokenizer.model'
BUDGET = {'robomme': 120, 'robocasa': 152}          # PaliGemma protocol budget (run.json max_token_len per mode)
HY_MAX = {'robomme': 128, 'robocasa': 192}          # Hy checkpoint sidecar max_text_tokens
DONE = {'robomme': ('outcome', ('success', 'fail', 'timeout')), 'robocasa': ('status', ('success', 'failure'))}


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def ep_name(env, e):
    return ('ep%03d.json' if env == 'robomme' else 'ep%04d.json') % e


def episode_index(run_id, step, env, kind):
    """{(task, ep): episode json path} of a unit (OSMesa-moved tasks only from their OSMesa shards)."""
    rec = load(EVAL / 'units' / ('%s_k%d_%s_%s.json' % (run_id, step, env, kind)))
    if not rec:
        return {}
    moved, out = set(rec.get('osmesa_tasks', [])), {}
    for s in rec['shards']:
        for t in s['tasks']:
            if s.get('render') != 'osmesa' and t in moved:
                continue
            for e in s['episodes']:
                out[(t, e)] = EVAL / s['name'] / 'out' / 'episodes' / t / ep_name(env, e)
    return out


def pm(instruction, progress, memory):
    return '%s\nprogress: %s\nmemory: %s' % (instruction, progress, memory)


def robomme_prompts(r):
    c = r.get('context') or {}
    return [c['prompts_unique'][i] for i in c.get('chunk_prompt_index', [])], [tuple(f) for f in c.get('chunk_fields', [])]


def robocasa_prompts(r):
    p = r.get('prompts') or {}
    return [p['strings'][i] for i in p.get('index_per_chunk', [])], [(f['progress'], f['memory'])
                                                                       for f in r.get('fields_per_chunk', [])]


def server_identity(attempt):
    """The identity JSON logged at server start (W1/GR00T/Hy servers all log '<NAME>_SERVER_IDENTITY {...}')."""
    log = attempt / 'policy-server.log'
    if not log.is_file():
        return None
    for line in log.read_text(errors='replace').splitlines():
        if 'SERVER_IDENTITY ' in line:
            try:
                return json.loads(line.split('SERVER_IDENTITY ', 1)[1])
            except ValueError:
                return None
    return None


def check(a):
    shards = ([EVAL / s for s in a.shards.split(',')] if a.shards
              else sorted(p for p in EVAL.glob('xev-*') if (p / 'shard.json').is_file()))
    report, prompts, problems = [], collections.defaultdict(set), []
    ckpts, totals = {}, collections.Counter()
    audited = collections.defaultdict(dict)  # key -> {prompt: [(count, source)]}: server / runner counts to re-check
    for sdir in shards:
        spec = load(sdir / 'shard.json')
        env, run, step = spec['env'], spec['run_id'], spec['step']
        fam, pm_run = spec['cross_eval']['family'], spec['cross_eval']['paired_ipm_run']
        key = '%s/%s' % (fam, env)
        ckpts.setdefault(key, str(RUNS / run / 'checkpoints' / str(step)))
        refs = {'own_IPM': episode_index(pm_run, step, env, 'own') if pm_run else {},
                'drop_IPM': episode_index(pm_run, step, env, 'drop') if pm_run else {},
                'own_I': episode_index(run, step, env, 'own')}
        row = collections.Counter()
        idents = []
        for att in sorted(sdir.glob('a[0-9][0-9]')):
            ident = server_identity(att)
            if ident is None:
                continue
            ok = (ident.get('run_id') == run and ident.get('train_condition') == 'I' and
                  ident.get('eval_condition') == 'I+PM' and int(ident.get('step', -1)) == step and not ident.get('probe'))
            idents.append({'attempt': att.name, 'ok': ok, **{k: ident.get(k) for k in (
                'run_id', 'train_condition', 'eval_condition', 'step', 'probe', 'max_token_len', 'model_family',
                'hy_max_text_tokens', 'prompt_budget_enforced', 'stub_model')}})
            if not ok:
                problems.append({'shard': sdir.name, 'attempt': att.name, 'problem': 'server identity', 'identity': idents[-1]})
        field, done = DONE[env]
        for t in spec['tasks']:
            for e in spec['episodes']:
                r = load(sdir / 'out' / 'episodes' / t / ep_name(env, e))
                if not r or r.get(field) not in done:
                    continue
                row['episodes'] += 1
                if r.get('condition') != 'I+PM':
                    problems.append({'shard': sdir.name, 'episode': [t, e], 'problem': 'runner condition %s' % r.get('condition')})
                ref = load(refs['own_IPM'][(t, e)]) if (t, e) in refs['own_IPM'] else None
                if env == 'robomme':
                    texts, fields = robomme_prompts(r)
                    row['chunks'] += len(texts)
                    bad = [i for i, (x, f) in enumerate(zip(texts, fields)) if x != pm(r['task_goal'], *f)]
                    if bad or len(texts) != len(fields) or len(texts) != r.get('chunks'):
                        problems.append({'shard': sdir.name, 'episode': [t, e], 'problem': 'prompt != render(fields)',
                                         'chunks': bad[:5]})
                    row['rendered_equal'] += len(texts) - len(bad)
                    ctx = r['context']
                    for au in r.get('context_audit') or []:
                        row['audits'] += 1
                        c = au.get('chunk_index')
                        if isinstance(c, int) and c < len(texts):
                            seen = audited[key].setdefault(texts[c], [])
                            seen.append([au.get('tokens'), au.get('token_source', 'paligemma')])
                            if au.get('paligemma_tokens') is not None and au.get('token_source') not in (None, 'paligemma'):
                                seen.append([au['paligemma_tokens'], 'paligemma'])
                        if au.get('condition') != 'I+PM' or au.get('template_problems') or au.get('truncated') or \
                                (au.get('max_token_len') and au.get('tokens', 0) > au['max_token_len'] and
                                 au.get('token_source', 'paligemma') == 'paligemma'):
                            problems.append({'shard': sdir.name, 'episode': [t, e], 'problem': 'server audit', 'audit': au})
                        row['audit_tokens_max'] = max(row['audit_tokens_max'], int(au.get('tokens') or 0))
                    starts = {k: (load(v) or {}).get('reset_frame_sha256') for k, v in
                              ((k, refs[k].get((t, e))) for k in refs) if v}
                    for k, h in starts.items():
                        row['start_same_%s' % k] += h == r.get('reset_frame_sha256')
                        row['start_pairs_%s' % k] += 1
                    if ref:
                        rt, _ = robomme_prompts(ref)
                        rc = ref['context']
                        row['ref_version_same'] += (rc.get('version'), rc.get('module_sha256')) == \
                            (ctx.get('version'), ctx.get('module_sha256'))
                        row['ref_first_prompt_same'] += bool(rt) and bool(texts) and rt[0] == texts[0]
                        row['ref_pairs'] += 1
                else:
                    texts, fields = robocasa_prompts(r)
                    guard = (r.get('length_guard') or {})
                    fired = [g[0] for g in guard.get('per_chunk', [])]
                    row['chunks'] += len(texts)
                    row['guard_fired_chunks'] += sum(fired)
                    instr = (r.get('instruction') or '').strip()
                    bad = [i for i, (x, f) in enumerate(zip(texts, fields)) if not (fired[i] if i < len(fired) else 0)
                           and x != pm(instr, *f)]
                    if bad or len(texts) != len(fields):
                        problems.append({'shard': sdir.name, 'episode': [t, e], 'problem': 'prompt != render(fields)',
                                         'chunks': bad[:5]})
                    row['rendered_equal'] += len(texts) - len(bad)
                    toks = (r.get('prompts') or {}).get('tokens') or []
                    row['logged_tokens_max'] = max([row['logged_tokens_max']] + toks)
                    for s, n in zip((r.get('prompts') or {}).get('strings') or [], toks):
                        audited[key].setdefault(s, []).append([n, 'paligemma'])   # the runner's length-guard count
                    if guard.get('max_tokens') != BUDGET['robocasa'] or any(x > BUDGET['robocasa'] for x in toks):
                        problems.append({'shard': sdir.name, 'episode': [t, e], 'problem': 'guard budget',
                                         'max_tokens': guard.get('max_tokens'), 'tokens_max': max(toks or [0])})
                    scenes = {k: ((load(v) or {}).get('scene') or {}).get('ep_meta') for k, v in
                              ((k, refs[k].get((t, e))) for k in refs) if v}
                    mine = (r.get('scene') or {}).get('ep_meta')
                    for k, h in scenes.items():
                        row['scene_same_%s' % k] += h == mine
                        row['scene_pairs_%s' % k] += 1
                    if ref:
                        rt, _ = robocasa_prompts(ref)
                        row['ref_version_same'] += ref.get('context_version') == r.get('context_version')
                        row['ref_pairs'] += 1
                        if (ref.get('scene') or {}).get('ep_meta') == mine:
                            row['ref_first_prompt_same'] += bool(rt) and bool(texts) and rt[0] == texts[0]
                            row['ref_first_prompt_pairs'] += 1
                prompts[key].update(texts)
        totals.update({k: v for k, v in row.items() if not k.endswith('_max')})
        report.append({'shard': sdir.name, 'family': fam, 'env': env, 'run': run, 'paired_ipm_run': pm_run,
                       'server_identity': idents, **dict(row)})
    out = {'shards': len(report), 'totals': dict(totals), 'problems': problems, 'per_shard': report}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str) + '\n')
    Path(a.prompts_out).write_text(json.dumps({'checkpoints': ckpts,
                                               'prompts': {k: sorted(v) for k, v in sorted(prompts.items())},
                                               'audited': {k: v for k, v in sorted(audited.items())}}) + '\n')
    print(json.dumps({'shards': len(report), 'totals': dict(totals), 'problems': len(problems),
                      'unique_prompts': {k: len(v) for k, v in sorted(prompts.items())}}, indent=1))
    for p in problems[:20]:
        print('PROBLEM', json.dumps(p, default=str)[:400])


def recount(data, key, source, fn):
    """Agreement of this count with the counts the servers / runners logged for the same strings."""
    agree = differ = 0
    examples = []
    for s, seen in (data.get('audited') or {}).get(key, {}).items():
        for n, src in seen:
            if src != source or n is None:
                continue
            if fn(s) == n:
                agree += 1
            else:
                differ += 1
                examples.append([n, fn(s), s[:80]])
    return {'logged_%s_agree' % source: agree, 'logged_%s_differ' % source: differ, 'examples': examples[:3]}


def count(a):
    data = json.loads(Path(a.prompts_out).read_text())
    res = {}
    if a.tokenizer == 'paligemma':
        import sentencepiece
        sp = sentencepiece.SentencePieceProcessor(model_file=str(TOKENIZER))
        nl = len(sp.encode('\n'))
        n = lambda s: len(sp.encode(s.strip().replace('_', ' ').replace('\n', ' '), add_bos=True)) + nl  # noqa: E731
        for key, texts in data['prompts'].items():
            env = key.split('/')[1]
            counts = [n(s) for s in texts]
            res[key] = {'prompts': len(texts), 'max': max(counts, default=0), 'budget': BUDGET[env],
                        'over_budget': sum(c > BUDGET[env] for c in counts), **recount(data, key, 'paligemma', n)}
    elif a.tokenizer == 'groot':
        for k in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'NO_ALBUMENTATIONS_UPDATE'):
            os.environ.setdefault(k, '1')
        for key, texts in data['prompts'].items():
            fam, env = key.split('/')
            if fam != 'g16':
                continue
            ckpt = Path(data['checkpoints'][key])
            spec = load(next(p for p in EVAL.glob('xev-%s-*' % ckpt.parent.parent.name) if (p / 'shard.json').is_file())
                        / 'shard.json')
            code = RUNS / spec['bundle'] / 'code'
            sys.path[:0] = [str(code)]
            import groot_policy as gp
            import groot_policy_check as gc
            import torch  # noqa: F401
            import gr00t.model  # noqa: F401  (registers the GR00T processor classes, as processor_checks does)
            from transformers import AutoProcessor
            tok = AutoProcessor.from_pretrained(str(ckpt)).processor.tokenizer
            n = lambda s: len(tok(s, add_special_tokens=False)['input_ids'])  # noqa: E731  (= GrootModel.text_tokens)
            counts = [n(s) for s in texts]
            io_file = code / ('groot_io_%s.json' % env)
            io = gp.IOSpec.load(env, str(io_file) if io_file.is_file() else None)
            sample = sorted(texts, key=len)[-25:]
            gc.CHECKS.clear()
            gc.processor_checks(ckpt, io, env, sample)
            verbatim = [c for c in gc.CHECKS if 'verbatim' in c['check']]
            res[key] = {'prompts': len(texts), 'groot_tokens_max': max(counts, default=0),
                        'verbatim_checked': len(verbatim), 'verbatim_ok': sum(c['ok'] for c in verbatim),
                        'processor_checks_failed': [c['check'] for c in gc.CHECKS if not c['ok']],
                        'checkpoint': str(ckpt), **recount(data, key, 'groot', n)}
            sys.path.remove(str(code))
    else:
        from transformers import AutoTokenizer
        tag = '<｜hy_Assistant｜>'
        for key, texts in data['prompts'].items():
            fam, env = key.split('/')
            if fam != 'hy':
                continue
            ckpt = data['checkpoints'][key]
            side = load(Path(ckpt) / 'cvla_hyvla.json')
            tok = AutoTokenizer.from_pretrained(ckpt)
            # the model input path (hyvla_model.tokenize: truncation off, raises above max_text_tokens) and the server
            # audit's count (HyModel.text_tokens: the tokenizer's default call), compared with the logged audit values
            n = lambda s: len(tok(s + tag, add_special_tokens=False, padding=False, truncation=False)['input_ids'])  # noqa: E731
            n_audit = lambda s: len(tok(s + tag, add_special_tokens=False)['input_ids'])  # noqa: E731
            counts = [n(s) for s in texts]
            res[key] = {'prompts': len(texts), 'hy_tokens_max': max(counts, default=0),
                        'max_text_tokens': side['max_text_tokens'],
                        'over': sum(c > int(side['max_text_tokens']) for c in counts),
                        'audit_count_equal_model_count': all(n_audit(s) == c for s, c in zip(texts, counts)),
                        'checkpoint': ckpt, **recount(data, key, 'hy-embodied', n_audit)}
    out = Path(a.prompts_out).with_name('tokens-%s.json' % a.tokenizer)
    out.write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['check', 'count'])
    ap.add_argument('--shards', default='')
    ap.add_argument('--out', default=str(RECEIPTS / 'textcheck.json'))
    ap.add_argument('--prompts-out', default=str(RECEIPTS / 'prompts.json'))
    ap.add_argument('--tokenizer', choices=['paligemma', 'groot', 'hy'], default='paligemma')
    a = ap.parse_args()
    check(a) if a.mode == 'check' else count(a)


if __name__ == '__main__':
    main()
