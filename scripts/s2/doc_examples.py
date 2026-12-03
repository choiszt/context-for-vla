#!/usr/bin/env python3
"""Markdown examples of the S2 padded texts for the operations record (2 per type and amount, from the token checks).

  python3 scripts/s2/doc_examples.py runs/s2-padding-probes/token-check-pi05.json [runs/s2-padding-probes/token-check-groot.json]
"""
import json
import sys


def short(text, head=150, tail=60):
    text = text.replace('\n', ' / ')
    return text if len(text) <= head + tail + 5 else text[:head] + ' … ' + text[-tail:]


def main():
    reps = [json.load(open(p)) for p in sys.argv[1:]]
    for rep in reps:
        fam = rep['family']
        print('\n#### %s（%s）\n' % ({'pi05': 'π0.5', 'groot': 'GR00T'}[fam],
                                    {'pi05': 'PaliGemma token', 'groot': 'Eagle token'}[fam]))
        print('| 设置 | 条件 | 任务/局 | own token | 加了 | 追加的文字（`/` 为换行；中间省略） |')
        print('|---|---|---|---|---|---|')
        for key, exs in sorted(rep['examples'].items(), key=lambda kv: (kv[0].split('|')[0].split('-a')[0],
                                                                        int(kv[0].split('|')[0].split('-a')[1]),
                                                                        kv[0].split('|')[1])):
            setting, cond = key.split('|')
            if setting == 'zero-a0':
                continue
            for ex in exs[:2]:
                added = ex['served'][len(ex['own']):]
                print('| %s | %s | %s/%d | %d | %d | `%s` |' % (setting, cond, ex['task'], ex['episode'], ex['own_tokens'],
                                                              ex['pad_tokens'], short(added).replace('|', '\\|')))
        print('\n汇总（全部 own 文字）：\n')
        print('| 设置 | 文字条数 | 加的量 − 目标（最小, 最大） | 送入最长 | 整局不变 | 非可加 | 布局改变 |')
        print('|---|---|---|---|---|---|---|')
        for setting, row in rep['settings'].items():
            print('| %s | %d | %s | %d%s | %s | %d | %d |' % (
                setting, row['prompts'], row['pad_minus_amount_min_max'], row['max_served_tokens'],
                (' / %d' % row['budget']) if 'budget' in row else '', row['episodes_constant_padding'],
                row['not_additive'], row['layout_changed']))
        print('\nproblems: %s' % rep['problems'])


if __name__ == '__main__':
    main()
