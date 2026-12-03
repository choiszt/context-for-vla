#!/usr/bin/env python3
"""NEO-VLA token budget of the RoboMME C[0,9] (I+Prop) prompt table (2026-11-16, execution session; read-only).

  NEO_VLAKIT=<VLAKit> python neo_iprop_tokens.py PROMPTS_JSON BACKBONE_DIR OUT_JSON

Same count as scripts/neo/neo_token_audit.py (imported, not edited): NEO's own chat tokenizer (load_chat_tokenizer on
the backbone), head + text + tail of render_prompt with the RoboMME clause and robot frame clause, every string of the
table (validation rows included: an upper bound), and the smallest cap in neo_token_audit.CAPS holding them all.
VLAKit refuses a prompt over max_text_tokens rather than truncating it."""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ['NEO_VLAKIT'])
sys.path.insert(0, ('$CVLA_ROOT/scripts/neo').replace("$CVLA_ROOT", CVLA_ROOT))
import neo_token_audit as A  # noqa: E402


def main():
    table, backbone, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    from neo_vla.data.understanding import load_chat_tokenizer
    from neo_vla.serve.prompt import render_prompt
    tok = load_chat_tokenizer(backbone)
    marker = '\u0000TASK\u0000'
    base_head, tail = render_prompt('libero_franka_sim', 'camera:1', 20.0, marker).split(marker)
    head = base_head.replace(A.LIBERO_CLAUSE, A.CLAUSES['robomme']).replace(A.FRAME_CLAUSE['camera'],
                                                                           A.FRAME_CLAUSE[A.FRAME['robomme']])
    strings = json.loads(table.read_text())
    enc = tok([head + s + tail for s in strings], add_special_tokens=False)['input_ids']
    counts = sorted(len(x) for x in enc)
    mx = counts[-1]
    rec = {'table': str(table), 'strings': len(strings),
           'head_tokens': len(tok(head + tail, add_special_tokens=False)['input_ids']),
           'max': mx, 'p50': counts[len(counts) // 2],
           'p99': counts[min(len(counts) - 1, math.ceil(0.99 * len(counts)) - 1)],
           'over_256': sum(c > 256 for c in counts), 'cap_needed': next((c for c in A.CAPS if c >= mx), None),
           'run_cap': 256, 'fits_256': mx <= 256,
           'longest_string': strings[max(range(len(strings)), key=lambda i: len(enc[i]))]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k != 'longest_string'}))


if __name__ == '__main__':
    main()
