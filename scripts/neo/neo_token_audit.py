#!/usr/bin/env python3
"""NEO-VLA text budget per cell (2026-11-07, Context-for-VLA; read-only).

  NEO_VLAKIT=<VLAKit> python neo_token_audit.py CELL_SOURCES_JSON RUNS_DIR BACKBONE_DIR [--json OUT]

NEO's max_text_tokens bounds sections 2-5 of the policy prompt (frequency, embodiment clause and frame clause,
demonstration, "Instruction: <task>"), and VLAKit refuses a longer prompt rather than truncating it
(VLAKit/config/model/neo2b.yaml:21-25). For every cell of cell-sources.json (scripts/neo/neo_cell_sources.py) this
counts, with NEO's own tokenizer (load_chat_tokenizer on the backbone), head + text for every string of the cell's
prompt table (the table its data reference stages; all strings, so validation rows are included: an upper bound), and
picks the smallest cap in CAPS that holds them all.
The head is render_prompt's for libero_franka_sim / camera:1 / 20 Hz; the new keys' heads replace its clause and frame
clause with the ones planned for config/embodiments.yaml (CLAUSES, FRAME)."""
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ['NEO_VLAKIT'])

CAPS = (256, 320, 384, 448, 512, 640, 768, 1024, 1280, 1536)
LIBERO_CLAUSE = 'The robot is a Franka Emika Panda in robosuite simulation with a parallel gripper.'
CLAUSES = {
    'libero': LIBERO_CLAUSE,
    'liberomem': LIBERO_CLAUSE,
    'robomme': 'The robot is a Franka Emika Panda in ManiSkill simulation with a parallel gripper.',
    'robocasa': ('The robot is a Franka Emika Panda arm on an Omron mobile base in robosuite simulation with a '
                 'parallel gripper.'),
}
FRAME = {'libero': 'camera', 'liberomem': 'camera', 'robomme': 'robot', 'robocasa': 'camera'}
FRAME_CLAUSE = {'camera': "Each arm's frame token names the frame that arm's actions and extrinsics are written in.",
                'robot': 'Actions are expressed in the robot base frame.'}
RELEASE_DEST = {'libero': 'data/libero-release/', 'robomme': 'data/robomme/', 'robocasa': 'data/robocasa-release/'}


def prompt_table(cell, runs_dir):
    """(path of the prompt strings json, how it was found) for one cell."""
    ref = cell['data_ref']
    if cell['env'] == 'liberomem':
        return Path(ref['release']) / ('prompts-%s.json' % cell['condition']), 'release'
    run = json.loads((runs_dir / ref['run'] / 'run.json').read_text())
    names = []
    for name in (run.get('condition'), run.get('slug'), cell['condition']):
        if name and name not in names:
            names.append(name)
    manifest = json.loads((runs_dir / ref['run'] / 'stage-manifest.json').read_text())
    staged = {f['destination']: f['source'] for f in manifest['files']}
    for name in names:
        dest = RELEASE_DEST[cell['env']] + 'prompts-%s.json' % name
        if dest in staged:
            return Path(staged[dest]), dest
    raise FileNotFoundError('no prompt table for %s among %s' % (cell['cell'], names))


def main():
    cells = json.loads(Path(sys.argv[1]).read_text())
    runs_dir, backbone = Path(sys.argv[2]), sys.argv[3]
    out_json = sys.argv[sys.argv.index('--json') + 1] if '--json' in sys.argv else None
    from neo_vla.data.understanding import load_chat_tokenizer
    from neo_vla.serve.prompt import render_prompt
    tok = load_chat_tokenizer(backbone)
    marker = '\u0000TASK\u0000'
    base_head, base_tail = render_prompt('libero_franka_sim', 'camera:1', 20.0, marker).split(marker)
    heads = {}
    for env, clause in CLAUSES.items():
        head = base_head.replace(LIBERO_CLAUSE, clause).replace(FRAME_CLAUSE['camera'], FRAME_CLAUSE[FRAME[env]])
        heads[env] = (head, base_tail)
    rows = []
    for cell in cells:
        path, how = prompt_table(cell, runs_dir)
        strings = json.loads(path.read_text())
        head, tail = heads[cell['env']]
        counts = []
        for i in range(0, len(strings), 4096):   # batched: the fast tokenizer encodes a batch in parallel
            enc = tok([head + s + tail for s in strings[i:i + 4096]], add_special_tokens=False)['input_ids']
            counts.extend(len(x) for x in enc)
        mx = max(counts)
        cap = next((c for c in CAPS if c >= mx), None)
        counts.sort()
        rec = {'n': cell['n'], 'cell': cell['cell'], 'env': cell['env'], 'condition': cell['condition'],
               'strings': len(strings), 'head_tokens': len(tok(head + tail, add_special_tokens=False)['input_ids']),
               'max': mx, 'p99': counts[min(len(counts) - 1, math.ceil(0.99 * len(counts)) - 1)],
               'over_256': sum(c > 256 for c in counts), 'cap': cap, 'table': str(path), 'found': how}
        rows.append(rec)
        print('%2d %-40s %-9s head=%3d max=%4d p99=%4d over256=%5d cap=%s' % (
            rec['n'], rec['cell'], rec['env'], rec['head_tokens'], mx, rec['p99'], rec['over_256'], cap), flush=True)
    caps = {}
    for r in rows:
        caps.setdefault(r['cap'], []).append(r['n'])
    print('caps', {k: len(v) for k, v in caps.items()})
    if out_json:
        Path(out_json).write_text(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
