#!/usr/bin/env python3
"""NEO-VLA tokenizer probe and prompt head (2026-11-07, Context-for-VLA).

  NEO_VLAKIT=<VLAKit tree> python probe_neo_tokenizer.py BACKBONE_DIR

1. VLAKit's own check: neo_vla.data.understanding.load_chat_tokenizer (the special-token ids and the '#' merge probes
   of NEO's training tokenizer) on the backbone directory, with this environment's transformers.
2. The policy prompt for libero_franka_sim / camera:1 / 20 Hz, rendered by neo_vla.serve.prompt.render_prompt, split
   into head / task / tail, and the token count of the whole sections 2-5 (what max_text_tokens bounds) for an empty
   task, so the room left for condition text is known."""
import json
import os
import sys

sys.path.insert(0, os.environ['NEO_VLAKIT'])


def main():
    backbone = sys.argv[1]
    import transformers
    from neo_vla.data.understanding import load_chat_tokenizer
    from neo_vla.serve.prompt import render_prompt
    tok = load_chat_tokenizer(backbone)
    out = {'transformers': transformers.__version__, 'tokenizer_class': type(tok).__name__, 'probe': 'passed'}
    marker = '\u0000TASK\u0000'
    text = render_prompt('libero_franka_sim', 'camera:1', 20.0, marker)
    head, tail = text.split(marker)
    out['head'] = head
    out['tail'] = tail
    out['head_tokens'] = len(tok(head + tail, add_special_tokens=False)['input_ids'])
    sample = 'put the white mug on the left plate'
    out['example_tokens'] = len(tok(head + sample + tail, add_special_tokens=False)['input_ids'])
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
