#!/usr/bin/env python3
"""Build the part-2 step-0a runner overlay: the w7 RoboMME runner plus the coordinate-probe hook (Context-for-VLA,
2026-10-26; the pattern of scripts/w7/make_w7_overlay.py).

Source: scripts/w7/eval_overlay/robomme_eval_w1.py, byte-identical to the runner of the eval bundle
w1-eval-bundle-w7s-v1 (the only RoboMME runner that renders both the coordinate texts I+PM / I+M and the quadrant text
I+M-g2). It is not edited in place; scripts/part2/eval_overlay/robomme_eval_w1.py is a copy with exact, anchored
insertions (each anchor must occur exactly once) that only act when the environment carries P2C_PROBE:

  globals      P2C = {"spec": None}
  setup_p2c    reads P2C_PROBE (coord_probe.load_spec) and imports coord_probe.py from --context-dir; called in main()
               before load_context, which then also builds the PaliGemma counter (token check of every served prompt)
  run_episode  one coord_probe.EpisodeCoordProbe per episode; at every chunk start the condition's own prompt and the
               true W1 memory (ctx.fields()) go through EpisodeCoordProbe.serve, whose result is sent; chunk_fields keep
               the true fields, prompts_unique the served prompts; rec["coord_probe"] = the per-episode log
  main         runner["coord_probe"] = the spec and module sha256
Without P2C_PROBE the overlay runner behaves exactly like its source.
Output: scripts/part2/eval_overlay/robomme_eval_w1.py and OVERLAY.json (sha256 of the source and the output, the
patches). --check verifies the existing overlay against the current source without writing.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'w7' / 'eval_overlay' / 'robomme_eval_w1.py'
OUT = HERE / 'eval_overlay'
NAME = 'robomme_eval_w1.py'
NOTE = 'part 2 step 0a (2026-10-26, eval overlay of scripts/part2, scripts/part2/make_coord_overlay.py)'

SETUP = '''def setup_p2c(args):
    """%s:
    the coordinate probe of this runner (P2C_PROBE, see coord_probe.py), loaded from --context-dir; None without one."""
    if not os.environ.get("P2C_PROBE", "").strip():
        return None
    if not args.condition:
        raise SystemExit("P2C_PROBE needs --condition")
    for d in [args.context_dir, str(pathlib.Path(__file__).resolve().parent)]:
        if d and (pathlib.Path(d) / "coord_probe.py").exists():
            if d not in sys.path:
                sys.path.insert(0, d)
            break
    import coord_probe as cp
    spec = cp.load_spec()
    if spec["condition"] != args.condition:
        raise SystemExit("P2C_PROBE condition %%s != --condition %%s" %% (spec["condition"], args.condition))
    P2C.update(spec=spec, cp=cp)
    return {"spec": spec, "version": cp.VERSION, "module_sha256": cp.module_sha256()}


''' % NOTE

# (anchor, text, mode): 'after' / 'before' insert text next to the anchor
PATCHES = [
    ('runner-<id>.json. Aggregate with --summarize <out>.\n',
     'Part 2 step 0a (2026-10-26, scripts/part2/eval_overlay): with P2C_PROBE set (a JSON spec, see coord_probe.py next\n'
     'to this file) every chunk prompt goes through coord_probe.EpisodeCoordProbe.serve, which perturbs the memory\n'
     'coordinates (noise, bias, grid, quadrant centres) and renders them in the trained format (coordinates or the 2x2\n'
     'quadrant words of I+M-g2); episode["coord_probe"] logs every change. Without P2C_PROBE nothing changes.\n',
     'after'),
    ('STALL_S = 1.0\n',
     '# %s:\n'
     '# test-time position error on the memory coordinates (P2C_PROBE); stays {"spec": None} -- and nothing below\n'
     '# changes -- without it\n'
     'P2C = {"spec": None}\n' % NOTE, 'after'),
    ('def load_context(args):\n', SETUP, 'before'),
    ('    needs_tokenizer = args.condition == "N" or args.condition in dose_conditions or args.condition == "C+PM"\n',
     '    needs_tokenizer = needs_tokenizer or P2C["spec"] is not None  # part 2: token check of every served prompt\n',
     'after'),
    ('    ctx = None\n    chunk_prompts, chunk_fields, step_fields, chunk_guard, step_subgoal = [], [], [], [], []\n',
     '    p2c = None  # part 2 coordinate probe of this episode (P2C["spec"] set); None otherwise\n', 'after'),
    ('        client.call({CONTROL_KEY: {"protocol": PROTOCOL, "command": "reset", "episode_key": key, "seed": noise_seed}})\n',
     '        if P2C["spec"] is not None and ctx is not None:  # part 2 coordinate probe\n'
     '            p2c = P2C["cp"].EpisodeCoordProbe(P2C["spec"], task, ep, args.condition)\n'
     '            P2C["max_tokens"] = int(((client.metadata or {}).get("context_vla") or {}).get("max_token_len") or 120)\n',
     'after'),
    ('                    chunk_prompts.append(chunk_prompt)\n                    chunk_fields.append((progress, memory))\n',
     '                    if p2c is not None:  # part 2: the memory coordinates as the probe shows them (P2C_PROBE)\n'
     '                        chunk_prompt = p2c.serve(chunk_prompt, prompt, memory, counter, P2C.get("max_tokens"))\n',
     'before'),
    ('    rec["finished_unix"] = time.time()\n    if video is not None:\n',
     '    if p2c is not None:\n        rec["coord_probe"] = p2c.summary()\n', 'before'),
    ('    ctxmod, counter, null_specs, dose_specs = load_context(args)\n',
     '    p2c_info = setup_p2c(args)  # part 2 coordinate probe (before load_context, which then builds the counter)\n',
     'before'),
    ('    try:\n        runner["render_device_summary"] = sapien.render.get_device_summary()\n',
     '    if p2c_info is not None:\n        runner["coord_probe"] = p2c_info\n', 'before'),
]


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def apply(text):
    for anchor, add, mode in PATCHES:
        n = text.count(anchor)
        if n != 1:
            raise SystemExit('anchor occurs %d times (needs exactly 1): %r' % (n, anchor[:100]))
        text = text.replace(anchor, add + anchor if mode == 'before' else anchor + add)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check', action='store_true', help='verify the existing overlay; write nothing')
    a = ap.parse_args()
    src = SOURCE.read_text()
    out = apply(src)
    compile(out, NAME, 'exec')
    rec = {'note': NOTE, 'source': str(SOURCE.relative_to(HERE.parent.parent)), 'source_sha256': sha(src),
           'overlay_sha256': sha(out), 'patches': [{'anchor': x, 'text': t, 'mode': m} for x, t, m in PATCHES]}
    if a.check:
        old = json.loads((OUT / 'OVERLAY.json').read_text())
        ok = (OUT / NAME).read_text() == out and old['source_sha256'] == rec['source_sha256']
        print(json.dumps({'current': ok, 'source_sha256': rec['source_sha256'], 'overlay_sha256': rec['overlay_sha256']}))
        sys.exit(0 if ok else 1)
    OUT.mkdir(exist_ok=True)
    (OUT / NAME).write_text(out)
    rec['at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (OUT / 'OVERLAY.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps({k: rec[k] for k in ('source', 'source_sha256', 'overlay_sha256')}))


if __name__ == '__main__':
    main()
