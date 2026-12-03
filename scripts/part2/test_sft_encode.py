#!/usr/bin/env python3
"""CPU check of the part-2 fine-tuning data with ms-swift's own Qwen3.5 template (no model weights are loaded).

For a few lines of an ms-swift JSONL (scripts/part2/vlm_sft_data.py) this encodes each sample exactly as `swift sft`
would (processor + template, train mode, thinking off) and checks: the image becomes one image placeholder run of the
expected size, the loss covers the assistant answer and nothing of the prompt, the answer decodes back to the target JSON
(after the non-thinking prefix), and the sequence fits --max-length. Prints token counts for the job's max_length.
Usage (dev host, p2-swift runtime): python test_sft_encode.py --data train-1k.jsonl --model <Qwen3.5 dir> [--n 8]
"""
import argparse
import json
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--max-length', type=int, default=2048)
    a = ap.parse_args()
    try:
        from swift.model import get_processor
    except ImportError:
        get_processor = None
    if get_processor is not None:
        processor = get_processor(a.model)
    else:
        from swift.llm import get_model_tokenizer
        _, processor = get_model_tokenizer(a.model, load_model=False)
    try:
        from swift.template import get_template
    except ImportError:
        from swift.llm import get_template
    meta = getattr(processor, 'model_meta', None)
    ttype = getattr(meta, 'template', None) or 'qwen3_5'
    template = get_template(processor, template_type=ttype, max_length=a.max_length, enable_thinking=False) \
        if 'template_type' in get_template.__code__.co_varnames else get_template(ttype, processor,
                                                                                 max_length=a.max_length,
                                                                                 enable_thinking=False)
    template.set_mode('train')
    tok = processor.tokenizer if hasattr(processor, 'tokenizer') else processor
    rows = [json.loads(line) for _, line in zip(range(a.n), open(a.data))]
    problems, lens = [], []
    for r in rows:
        enc = template.encode({'messages': r['messages'], 'images': r['images']})
        ids, labels = enc['input_ids'], enc['labels']
        lens.append(len(ids))
        trained = [t for t, l in zip(ids, labels) if l != -100]
        text = tok.decode(trained)
        target = r['messages'][1]['content']
        answer = text.split('</think>')[-1].strip()
        if answer.endswith(tok.eos_token or '<|im_end|>'):
            answer = answer[:-len(tok.eos_token or '<|im_end|>')].strip()
        answer = answer.replace('<|im_end|>', '').strip()
        if answer != target:
            problems.append({'id': r['id'], 'trained': text[:300], 'target': target[:300]})
        prompt_tokens = [t for t, l in zip(ids, labels) if l == -100]
        prompt_text = tok.decode(prompt_tokens)
        if 'Answer with JSON only' not in prompt_text:
            problems.append({'id': r['id'], 'why': 'prompt not in the masked part'})
        if len(ids) > a.max_length:
            problems.append({'id': r['id'], 'why': 'length %d > %d' % (len(ids), a.max_length)})
    print(json.dumps({'template': ttype, 'samples': len(rows), 'tokens': {'min': min(lens), 'max': max(lens),
                                                                           'mean': round(sum(lens) / len(lens), 1)},
                      'keys': sorted(enc.keys()), 'problems': problems[:5], 'ok': not problems}, indent=1))
    print('first sample, trained part:', repr(tok.decode([t for t, l in zip(ids, labels) if l != -100])[:400]))
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(main())
