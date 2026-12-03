#!/usr/bin/env python3
"""NEO-VLA token budget of the LIBERO C[0,9] (PROP) prompt tables (2026-11-16; project notes;
read-only).

  NEO_VLAKIT=<VLAKit> <NEO runtime python> neo_prop_tokens.py BACKBONE_DIR OUT_JSON TABLE.json [TABLE.json ...]

The count of scripts/neo/neo_token_audit.py (imported, not edited) for LIBERO: NEO's own chat tokenizer (load_chat_tokenizer on
the backbone), head + text + tail of VLAKit's render_prompt('libero_franka_sim', 'camera:1', 20 Hz) (the LIBERO clause and the
camera frame clause, as neo_token_audit's heads['libero']), every string of each table (validation rows included: an upper
bound), and the smallest cap in neo_token_audit.CAPS holding them all. NEO's runs use max_text_tokens 256
(prepare_neo_runs.py; a raised cap halves the per-GPU batch, so a table over 256 is "not done"); VLAKit refuses a longer prompt
rather than truncating it."""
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

RUN_CAP = 256


def main():
    backbone, out, tables = sys.argv[1], Path(sys.argv[2]), [Path(x) for x in sys.argv[3:]]
    from neo_vla.data.understanding import load_chat_tokenizer
    from neo_vla.serve.prompt import render_prompt
    tok = load_chat_tokenizer(backbone)
    marker = '\u0000TASK\u0000'
    base_head, tail = render_prompt('libero_franka_sim', 'camera:1', 20.0, marker).split(marker)
    head = base_head.replace(A.LIBERO_CLAUSE, A.CLAUSES['libero']).replace(A.FRAME_CLAUSE['camera'],
                                                                          A.FRAME_CLAUSE[A.FRAME['libero']])
    if head != base_head:
        raise SystemExit('the LIBERO head is not render_prompt\'s own')
    recs = []
    for table in tables:
        strings = json.loads(table.read_text())
        enc = tok([head + s + tail for s in strings], add_special_tokens=False)['input_ids']
        counts = sorted(len(x) for x in enc)
        mx = counts[-1]
        recs.append({'table': str(table), 'strings': len(strings),
                     'head_tokens': len(tok(head + tail, add_special_tokens=False)['input_ids']),
                     'max': mx, 'p50': counts[len(counts) // 2],
                     'p99': counts[min(len(counts) - 1, math.ceil(0.99 * len(counts)) - 1)],
                     'over_256': sum(c > RUN_CAP for c in counts), 'cap_needed': next((c for c in A.CAPS if c >= mx), None),
                     'run_cap': RUN_CAP, 'fits_run_cap': mx <= RUN_CAP,
                     'longest_string': strings[max(range(len(strings)), key=lambda i: len(enc[i]))]})
        print(json.dumps({k: v for k, v in recs[-1].items() if k != 'longest_string'}), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'vlakit': os.environ['NEO_VLAKIT'], 'backbone': backbone, 'head': head, 'tail': tail,
                               'tables': recs}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
