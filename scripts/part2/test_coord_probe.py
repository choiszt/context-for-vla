#!/usr/bin/env python3
"""Tests of scripts/part2/coord_probe.py (no simulator; standard library only; dev host or Mac).

Fixtures: test_fixture_prompts.json = chunk prompts and true fields of the own final evaluations of
w1-robomme-IPM-s0, w1-robomme-IM-s0 (episode 0) and w7s-robomme-IMg2-d100-s0 (episodes 0-29) at 29,999, the 9 tasks
whose memory carries coordinates, copied from their episode records on 2026-10-26 ('task_goal' is the first
episode's instruction; every item's own instruction is the first line of its prompt).
  python3 scripts/part2/test_coord_probe.py
"""
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'w7')]
import coord_probe as cp  # noqa: E402
import w7_text  # noqa: E402

FIX = json.loads((HERE / 'test_fixture_prompts.json').read_text())
RUN_COND = {'w1-robomme-IPM-s0': 'I+PM', 'w1-robomme-IM-s0': 'I+M', 'w7s-robomme-IMg2-d100-s0': 'I+M-g2'}
FAILS = []


def check(name, ok, detail=''):
    print(('PASS ' if ok else 'FAIL ') + name + ('' if ok or not detail else ' ' + str(detail)[:300]))
    if not ok:
        FAILS.append(name)


def items():
    for run, cond in RUN_COND.items():
        for task, rec in FIX[run].items():
            for prompt, progress, memory in rec['items']:
                # the instruction of the episode the prompt came from (the g2 items span several episodes)
                yield run, cond, task, prompt.split('\n', 1)[0], prompt, progress, memory


def main():
    # settings
    ok = all(cp.parse_setting(s)['setting'] == s for s in ('cn0', 'cn2', 'cn40', 'cb10', 'g8', 'g64', 'q2c'))
    bad = 0
    for s in ('cn', 'x5', 'g1', 'g300', 'q2', 'cn-1', 'retest'):
        try:
            cp.parse_setting(s)
        except ValueError:
            bad += 1
    check('settings parse; invalid ones refused', ok and bad == 7)
    check('the quadrant split is the frozen w7 one', cp.g2_split() == tuple(w7_text.G2_SPLIT) == (98, 129))

    # draws: deterministic, i.i.d. per chunk for cn, fixed per episode for cb, identical across conditions
    a = cp.make_spec('cn10', 'I+PM')
    b = cp.make_spec('cn10', 'I+M-g2')
    p1 = [cp.perturb(a, 'VideoUnmask', 3, c, 1, 120, 120) for c in range(50)]
    p2 = [cp.perturb(b, 'VideoUnmask', 3, c, 1, 120, 120) for c in range(50)]
    check('noise draws are deterministic and identical for every condition', p1 == p2 and p1 == [
        cp.perturb(a, 'VideoUnmask', 3, c, 1, 120, 120) for c in range(50)])
    check('noise is drawn anew at every chunk', len(set(p1)) > 30, len(set(p1)))
    bias = cp.make_spec('cb10', 'I+PM')
    q = [cp.perturb(bias, 'VideoUnmask', 3, c, 1, 120, 120) for c in range(50)]
    check('bias is one offset per (episode, span)', len(set(q)) == 1 and q[0] != (120, 120)
          and cp.perturb(bias, 'VideoUnmask', 4, 0, 1, 120, 120) != q[0], q[:3])
    for s in (2, 5, 10, 20, 40):
        spec = cp.make_spec('cn%d' % s, 'I+PM')
        dr = [cp.perturb(spec, 'T', e, c, k, 128, 128)[0] - 128 for e in range(20) for c in range(50) for k in range(3)]
        sd = statistics.pstdev(dr)
        mean = statistics.mean(dr)
        # rounding adds variance 1/12; clamping is irrelevant at 128 +- 3 sigma for s <= 40
        check('cn%d: empirical sd %.2f ~ %d, mean %.2f ~ 0 (3000 draws)' % (s, sd, s, mean),
              abs(sd - math.sqrt(s * s + 1 / 12.0)) < 0.06 * s + 0.1 and abs(mean) < 0.1 * s + 0.1)
    z = cp.make_spec('cn0', 'I+PM')
    check('cn0 leaves every position unchanged',
          all(cp.perturb(z, 'T', 0, c, 0, r, col) == (r, col) for c in range(5) for r in (0, 97, 255) for col in (0, 255)))
    edge = cp.make_spec('cn40', 'I+PM')
    pts = [cp.perturb(edge, 'T', e, c, 0, 2, 253) for e in range(30) for c in range(30)]
    check('noisy positions stay inside the 256 x 256 image', all(0 <= r <= 255 and 0 <= c <= 255 for r, c in pts))
    g16 = cp.make_spec('g16', 'I+PM')
    check('grid g16 snaps to cell centres', cp.perturb(g16, 'T', 0, 0, 0, 0, 15) == (8, 8)
          and cp.perturb(g16, 'T', 0, 0, 0, 16, 255) == (24, 248))
    g64 = cp.make_spec('g64', 'I+PM')
    check('grid g64 snaps to cell centres', cp.perturb(g64, 'T', 0, 0, 0, 63, 64) == (32, 96)
          and cp.perturb(g64, 'T', 0, 0, 0, 255, 200) == (224, 224))
    qc = cp.make_spec('q2c', 'I+PM')
    cells = {(r, c): cp.perturb(qc, 'T', 0, 0, 0, r, c) for r in (0, 97, 98, 255) for c in (0, 128, 129, 255)}
    check('q2c moves each point to its quadrant-cell centre (49 / 177 rows, 64 / 192 cols)',
          set(cells.values()) == {(49, 64), (49, 192), (177, 64), (177, 192)} and cells[(97, 128)] == (49, 64)
          and cells[(98, 129)] == (177, 192))
    check('q2c keeps the quadrant of every point',
          all(w7_text.g2_cell('', *k) == w7_text.g2_cell('', *v) for k, v in cells.items()))

    # serve on the recorded own prompts
    n_items = n_same = n_g2own = 0
    for run, cond, task, goal, prompt, progress, memory in items():
        n_items += 1
        probe = cp.EpisodeCoordProbe(cp.make_spec('cn0', cond), task, 0, cond)
        n_same += probe.serve(prompt, goal, memory) == prompt and probe.summary()['own_mismatch'] == 0
        if cond == 'I+M-g2':
            spans = [(int(m.group(1)), int(m.group(2))) for m in cp.SPAN.finditer(memory)]
            n_g2own += prompt == goal + '\nmemory: ' + cp.rewrite_memory(memory, spans, 'g2')
    n_g2 = sum(1 for x in items() if x[1] == 'I+M-g2')
    check('cn0 serves every recorded own prompt unchanged (%d prompts, 9 tasks, 3 models)' % n_items,
          n_same == n_items and n_items >= 60, (n_same, n_items))
    check('the probe\'s quadrant rendering reproduces every recorded I+M-g2 prompt (%d)' % n_g2, n_g2own == n_g2 > 20)

    worst = {}
    for setting in ('cn2', 'cn5', 'cn10', 'cn20', 'cn40', 'cb10', 'cb20', 'g8', 'g16', 'g32', 'g64', 'q2c'):
        changed = consistent = 0
        for run, cond, task, goal, prompt, progress, memory in items():
            probe = cp.EpisodeCoordProbe(cp.make_spec(setting, cond), task, 0, cond)
            for c in range(3):
                out = probe.serve(prompt, goal, memory)
                changed += out != prompt
                if cond == 'I+M-g2':
                    ok_t = out.startswith(goal + '\nmemory: ') and '<' not in out and \
                        w7_text.narration('g2', out.split('\nmemory: ', 1)[1])[0] == \
                        w7_text.narration('g2', prompt.split('\nmemory: ', 1)[1])[0]
                else:
                    ok_t = cp.SPAN.sub('#', out) == cp.SPAN.sub('#', prompt)
                consistent += ok_t
                worst[setting] = max(worst.get(setting, 0), len(out) - len(prompt))
            s = probe.summary()
            if s['own_mismatch'] or s['errors']:
                consistent -= 1000
        total = 3 * n_items
        check('%s: only the positions change (%d / %d prompts consistent, %d changed)' % (setting, consistent, total,
                                                                                       changed),
              consistent == total and changed > 0)
    check('served prompts are at most a few characters longer than the own prompts', max(worst.values()) <= 12, worst)

    # token veto and own-prompt mismatch fall back to the own prompt
    run, cond, task, goal, prompt, progress, memory = next(x for x in items() if x[1] == 'I+PM')
    probe = cp.EpisodeCoordProbe(cp.make_spec('cn40', cond), task, 0, cond)
    out = probe.serve(prompt, goal, memory, counter=lambda t: 999, max_tokens=120)
    check('a served prompt over max_token_len is vetoed (own prompt sent, logged)', out == prompt
          and probe.summary()['vetoed_chunks'] == 1)
    probe = cp.EpisodeCoordProbe(cp.make_spec('cn40', cond), task, 0, cond)
    out = probe.serve(prompt + ' ', goal, memory)
    check('an own prompt the probe cannot reproduce is sent unchanged (logged)', out == prompt + ' '
          and probe.summary()['own_mismatch'] == 1)
    probe = cp.EpisodeCoordProbe(cp.make_spec('cn40', 'I+M'), 'VideoUnmask', 0, 'I+M')
    check('memory none: nothing to change', probe.serve('go\nmemory: none', 'go', 'none') == 'go\nmemory: none')
    try:
        cp.EpisodeCoordProbe(cp.make_spec('cn5', 'I+PM'), 'T', 0, 'I+M')
        check('a condition mismatch is refused', False)
    except ValueError:
        check('a condition mismatch is refused', True)
    env = {'P2C_PROBE': json.dumps(cp.make_spec('g32', 'I+M-g2'))}
    check('load_spec round trip', cp.load_spec(env)['cell'] == 32 and cp.load_spec({}) is None)
    print('%d failed' % len(FAILS))
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
