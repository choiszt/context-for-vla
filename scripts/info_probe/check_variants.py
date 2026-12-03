#!/usr/bin/env python3
"""Do the RoboMME length and format variants of C[0,5,6,7]_F[P2] state the same facts? (2026-10-30; information
probes, a project note section 14). Dev host, CPU, no model.

For every frame of the bundle, each variant's prompt (frames-v1/robomme.cond.json, the tables feat_plan.py added) is
reduced to its facts and compared with the I+PM prompt of the same frame:
  coordinates  the ordered list of image coordinates <u, v>
  events       the ordered list of event words, i.e. words of the I+PM content that end in -ed or are 'picked' / 'up'
               (fillers like 'recorded' or 'noted' never occur in I+PM, so they are not event words)
A variant states the same facts on a frame when both lists are equal. Irrelevant facts (Lpad) contain no image
coordinates and none of these event words, so they do not count against it.

  python3 scripts/info_probe/check_variants.py [--out runs/info-probe/content/variants-check.json]
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
BASE = 'I+PM'
VARIANTS = {'I+PM-x2': 'C[0,5,6,7]_F[P2,L2]', 'I+PM-x4': 'C[0,5,6,7]_F[P2,L4]',
            'I+PM-fact1k': 'C[0,5,6,7]_F[P2,Lpad]', 'I+PM-KV': 'C[0,5,6,7]_F[P2,S1]',
            'I+PM-J': 'C[0,5,6,7]_F[P2,S1j]', 'D100': 'C[0,5,6,7]_F[P2]@100%'}
PIXEL = re.compile(r'<\s*(\d+)\s*,\s*(\d+)\s*>')
WORD = re.compile(r'[a-z]+')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--frames', default=str(ROOT / 'runs/info-probe/frames-v1/robomme.cond.json'))
    ap.add_argument('--out', default=str(ROOT / 'runs/info-probe/content/variants-check.json'))
    a = ap.parse_args()
    meta = json.loads(Path(a.frames).read_text())
    frames = meta['frames']
    c0 = meta['c0_condition']
    content = [fr['prompts'][BASE][len(fr['prompts'][c0]):].lower() for fr in frames]
    events = {w for s in content for w in WORD.findall(s) if w.endswith('ed') or w in ('picked', 'up')}

    def facts(text, instruction):
        body = text[len(instruction):].lower() if text.startswith(instruction) else text.lower()
        return PIXEL.findall(body), [w for w in WORD.findall(body) if w in events]

    base = [facts(fr['prompts'][BASE], fr['prompts'][c0]) for fr in frames]
    out = {'frames': len(frames), 'event_words': sorted(events), 'variants': {}}
    for key, name in VARIANTS.items():
        got = [facts(fr['prompts'][key], fr['prompts'][c0]) for fr in frames]
        same_xy = sum(g[0] == b[0] for g, b in zip(got, base))
        same_ev = sum(g[1] == b[1] for g, b in zip(got, base))
        both = [i for i, (g, b) in enumerate(zip(got, base)) if g == b]
        bad = [i for i in range(len(frames)) if got[i] != base[i]]
        out['variants'][key] = {
            'name': name, 'same_coordinates': round(same_xy / len(frames), 4), 'same_events': round(same_ev / len(frames), 4),
            'same_facts': round(len(both) / len(frames), 4),
            'mismatch_tasks': Counter(meta['episodes'][frames[i]['episode']]['task'] if 'episode' in frames[i] else '?'
                                      for i in bad).most_common(5),
            'example_mismatch': None if not bad else {'frame': bad[0], 'base': base[bad[0]], 'variant': got[bad[0]]}}
        print(json.dumps({key: out['variants'][key]['same_facts'], 'coordinates': out['variants'][key]['same_coordinates'],
                          'events': out['variants'][key]['same_events']}))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=list) + '\n')
    print(json.dumps({'wrote': a.out}))


if __name__ == '__main__':
    main()
