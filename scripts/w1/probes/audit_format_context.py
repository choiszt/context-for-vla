"""Offline prompt preflight. This never executes a policy or prepares a GPU job.

Uses the recorded original prompts and the pinned PaliGemma tokenizer with the
W1 continuous-state preprocessing path. The runtime integration must separately
verify that branch and enforce the same bound on every new rollout prompt.
"""
import argparse
import collections
import datetime
import hashlib
import json
from pathlib import Path
import statistics

from format_context import ARMS, audit, parse, render


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--tokenizer', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    import sentencepiece as spm
    source_raw = args.source.read_bytes()
    source = json.loads(source_raw)
    token_bytes = args.tokenizer.read_bytes()
    digest = hashlib.sha256(token_bytes).hexdigest()
    if digest != source['tokenizer']['sha256'] or len(token_bytes) != source['tokenizer']['bytes']:
        raise SystemExit('Tokenizer differs from the frozen bundle')
    sp = spm.SentencePieceProcessor(model_proto=token_bytes)

    def count(text):
        clean = text.strip().replace('_', ' ').replace('\n', ' ')
        return len(sp.encode(clean, add_bos=True)) + len(sp.encode('\n'))

    counts = {arm: [] for arm in ARMS}
    overflow_tasks = {arm: collections.Counter() for arm in ARMS}
    identities = set()
    contexts = {}
    affected_episodes = set()
    task_counts = collections.Counter()
    for record in source['records']:
        identity = (record['task'], record['episode'])
        if identity in identities or not record['prompts']:
            raise SystemExit('Duplicate identity or missing prompts')
        identities.add(identity)
        task_counts[record['task']] += 1
        if record['module_sha256'] != source['context_sha256']:
            raise SystemExit('Recorded generator identity differs from the frozen bundle')
        if record['exec_horizon'] != 5:
            raise SystemExit('Unexpected action execution horizon')
        for prompt in record['prompts']:
            context = parse(prompt, 'native')
            if render(context, 'native') != prompt:
                raise SystemExit('Native prompt changed')
            contexts[prompt] = context
            report = audit(context, count, source['max_token_len'])
            for arm in ARMS:
                n = report['arms'][arm]['tokens']
                counts[arm].append(n)
                if n > source['max_token_len']:
                    overflow_tasks[arm][record['task']] += 1
                    affected_episodes.add(identity)
    summaries = {}
    for arm, ns in counts.items():
        ns.sort()
        summaries[arm] = dict(min=min(ns), mean=statistics.mean(ns), max=max(ns),
                             p95=ns[int(.95 * (len(ns) - 1))],
                             overflow_records=sum(overflow_tasks[arm].values()),
                             overflow_by_task=dict(overflow_tasks[arm]))
    examples = []
    for context in list(contexts.values())[:3]:
        examples.append(audit(context, count, source['max_token_len']))
    result = dict(
        verified_at_sgt=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        status='blocked-token-budget' if affected_episodes else 'recorded-prompts-fit-runtime-check-pending',
        new_gpu_jobs=0, new_closed_loop_results=0,
        episodes=len(identities), episodes_by_task=dict(task_counts),
        unique_native_prompts=len(contexts), episode_unique_prompt_records=len(counts['native']),
        native_parity=True, semantic_roundtrip_all_arms=True,
        counting_unit='Each distinct prompt within an episode, not frequency-weighted policy calls',
        source_sha256=hashlib.sha256(source_raw).hexdigest(),
        bundle_sha256=source['bundle_sha256'], tokenizer_sha256=digest,
        sentencepiece_version=spm.__version__, token_limit=source['max_token_len'],
        counter_scope='Frozen tokenizer bytes; W1 continuous-state tokenizer branch. Runtime integration still pending.',
        tokens=summaries, episodes_with_any_arm_overflow=len(affected_episodes), examples=examples,
        limitations=['Recorded native trajectories only; alternative-format rollouts can visit new states.',
                     'No checkpoint weight rehash, simulation, model inference, immutable bundle or queue admission performed.',
                     'These are string-preserving serializations, not deeper typed predicates or executable plans.'])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k:result[k] for k in ('status','episodes','unique_native_prompts','tokens','episodes_with_any_arm_overflow')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
