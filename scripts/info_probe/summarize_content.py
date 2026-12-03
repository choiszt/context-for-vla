#!/usr/bin/env python3
"""Tables of the per-content information probes: reads runs/info-probe/content/<env>-all.{json,npz} and
<env>-<family>.{json,npz} (probe_content.py), writes markdown.

  python3 scripts/info_probe/summarize_content.py [--out runs/info-probe/content/summary.md]

Per environment: (1) V_text (= I(C), the text alone) of every content set, C[0] = 0, on every bundle episode; (2) RoboMME: the same by task
category; (3) precision and wording variants of one content, as differences to the most precise variant with paired
bootstrap intervals; (4) RoboMME leave-one-out from C[0,1,...,7]; (5) V_VL and V_extra per family on the validation
episodes next to V_text on the same frames (V_VL is the feature read-out whose difference to the C[0] checkpoint's is I_feat). Values in nats per decision point; intervals: task -> episode bootstrap 95 %.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(('$CVLA_ROOT').replace("$CVLA_ROOT", CVLA_ROOT))
sys.path.insert(0, str(ROOT / 'scripts/info_probe'))
from probe import bootstrap   # noqa: E402

RES = ROOT / 'runs/info-probe/content'
ENVS = [('libero', 'LIBERO'), ('robomme', 'RoboMME'), ('robocasa', 'RoboCasa365')]
FAMS = [('pi05', 'π0.5'), ('groot', 'GR00T'), ('hy', 'Hy'), ('xvla', 'X-VLA'), ('oft', 'OFT')]
NOT_RUN = {('robocasa', 'xvla'), ('robocasa', 'oft')}
TARGETS = [('target_pos', '下一次抓放的位置'), ('target_delta', '到下一次抓放的位移'), ('move', '未来 10 步位移'),
           ('events_done', '已做抓放次数'), ('events_left', '剩余抓放次数'), ('subtask_idx', '当前子任务序号'),
           ('subtask', '当前子任务序号'), ('stage', '子任务阶段'), ('phase', '动作阶段'), ('goal', '选中的目标'),
           ('satisfied', '已满足的目标谓词数'), ('holding', '是否抓着东西'), ('completed', '是否已做完')]
CONTENT = {1: '当前这一步', 2: '剩余计划', 3: 'motion', 4: 'displacement', 5: 'progress', 6: 'fact',
           7: 'demonstration', 8: '外观', 10: '动态状态', 11: 'spatial', 12: 'robot'}
CATS = [('计数', ['BinFill', 'PickXtimes', 'StopCube', 'SwingXtimes']),
        ('物体恒存', ['ButtonUnmask', 'ButtonUnmaskSwap', 'VideoUnmask', 'VideoUnmaskSwap']),
        ('指代', ['PickHighlight', 'VideoPlaceButton', 'VideoPlaceOrder', 'VideoRepick']),
        ('模仿', ['InsertPeg', 'MoveCube', 'PatternLock', 'RouteStick'])]
# (title, [(set key, label)]): the first set is the reference the others are compared with
VARIANTS = {
    'libero': [('C4 displacement 的精度', [('A2', 'P2·厘米'), ('A3', 'P2·米'), ('A1', 'P1 方向词')]),
               ('C8 外观的长度', [('OB4', 'L4'), ('OB3', 'L3'), ('OB2', 'L2')])],
    'robomme': [('C1 当前这一步的精度', [('G2', 'P2 像素坐标'), ('G-ord', 'P1·序数'), ('C', 'P0 只有名称')]),
                ('C6、C7 记忆的精度', [('I+M', 'P2 像素坐标'), ('I+M-met', 'P2·厘米'), ('I+M-g2', 'P1·2×2'),
                                     ('I+M-ord', 'P1·序数'), ('I+M-nc', 'P0 只有名称')]),
                ('C4 displacement 的精度', [('I+Disp', 'P2·厘米'), ('I+Disp-st', 'P2·厘米（写成目标在哪）'),
                                          ('I+Disp-p1', 'P1 方向词'), ('I+Disp-p0', 'P0 只说朝哪个物体')]),
                ('C10–C12 状态的精度', [('I+St-xy', 'P2 坐标'), ('I+St', 'P1·2×2')])],
    'robocasa': [],
}
LOO = [('C0234567', [1]), ('C0134567', [2]), ('C0124567', [3]), ('C0123567', [4]), ('C0123467', [5]),
       ('C012345', [6, 7]), ('C012567', [3, 4])]
SINGLE = {'robomme': {1: 'C', 2: 'I+Plan', 3: 'I+Mot', 4: 'I+Disp', 5: 'I+P', 6: 'I+M', 7: 'I+M'}}


def load(name):
    j, z = RES / (name + '.json'), RES / (name + '.npz')
    if not (j.is_file() and z.is_file()):
        return None, None
    return json.loads(j.read_text()), np.load(z, allow_pickle=True)


def cell(x, ci):
    return '%.2f (%.2f, %.2f)' % (x, ci[0], ci[1])


def paired(z, target, a, b, rows=None, reps=500):
    """Weighted mean of CE(a) - CE(b) per frame with the task -> episode bootstrap; None if missing."""
    ka, kb = '%s|%s' % (target, a), '%s|%s' % (target, b)
    if ka not in z.files or kb not in z.files:
        return None
    d, t, e, w = z[ka] - z[kb], z['_task'], z['_episode'], z['_weight']
    if rows is not None:
        d, t, e, w = d[rows], t[rows], e[rows], w[rows]
    return float(np.average(d, weights=w)), bootstrap(d, t, e, w, reps)


def codes(s):
    return '、'.join('C%d %s' % (c, CONTENT.get(c, '')) for c in s['contents']) or '无信息对照'


def main():
    global RES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--res', default=str(RES), help='results directory (content/ and content-cpu/)')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    RES = Path(a.res)
    a.out = a.out or str(RES / 'summary.md')
    L = ['# 每种内容的信息量（自动生成）', '',
         '单位：每个决策点的 nats。V_text = CE(Y | 指令、状态、任务) − CE(Y | 再加这段文字)，C[0] 为 0；'
         'V_extra 是 C[0] 模型的特征 R 已经在输入里时这段文字还能加多少。读出器：梯度提升树，'
         '按任务做 1-SE 回退。括号里是任务 → 局自助 95% 区间。', '']
    for env, env_name in ENVS:
        j, z = load(env + '-all')
        L += ['## ' + env_name, '']
        if j is None:
            L += ['待出', '']
            continue
        targets = [(t, n) for t, n in TARGETS if t in j['targets']]
        L += ['全部局：%d 个决策点、%d 局、%d 个任务。' % (j['n']['frames'], j['n']['episodes'], j['n']['tasks']), '']
        L += ['### 单独加进去的信息量 V_text', '']
        head = ['文字', '内容', '类型'] + [n for _, n in targets]
        L += ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
        L.append('| C[0] | 指令 | 参照 | ' + ' | '.join(['0'] * len(targets)) + ' |')
        order = {'single': 0, 'precision': 1, 'combo': 2, 'control': 3}
        for k, s in sorted(j['sets'].items(), key=lambda kv: (order[kv[1]['kind']], kv[1]['contents'][:1] or [99])):
            row = [s['name'], codes(s), {'single': '单项', 'precision': '同一内容换写法', 'combo': '组合',
                                         'control': '无信息对照'}[s['kind']]]
            for t, _ in targets:
                v = j['targets'][t]['V_text'][k]
                row.append(cell(v['value'], v['ci95']))
            L.append('| ' + ' | '.join(row) + ' |')
        L += ['', '基线 CE(B)：' + '；'.join('%s %.2f' % (n, j['targets'][t]['ce']['B']) for t, n in targets), '']
        if env == 'robomme':
            L += ['### 按任务类别（V_text）', '']
            keys = [k for k in ('C', 'G2', 'I+Plan', 'I+Mot', 'I+Disp', 'I+P', 'I+M', 'I+M-met', 'I+M-g2', 'I+M-nc',
                                'I+St', 'I+St-xy', 'C01234567', 'N') if k in j['sets']]
            for t, n in [x for x in targets if x[0] in ('target_pos', 'events_left', 'move')]:
                L += ['**%s**' % n, '', '| 文字 | ' + ' | '.join(c for c, _ in CATS) + ' |', '|---|' + '---|' * len(CATS)]
                for k in keys:
                    row = [j['sets'][k]['name']]
                    for _, tasks in CATS:
                        r = paired(z, t, 'B', 'B+T|' + k, np.isin(z['_task'], tasks), reps=300)
                        row.append(cell(*r) if r else '—')
                    L.append('| ' + ' | '.join(row) + ' |')
                L.append('')
        for title, var in VARIANTS[env]:
            var = [(k, lab) for k, lab in var if k in j['sets']]
            if len(var) < 2:
                continue
            ref, ref_lab = var[0]
            L += ['### ' + title + '（与 %s 相比少多少）' % ref_lab, '']
            tsel = [x for x in targets if x[0] in ('target_pos', 'target_delta', 'move', 'events_left')]
            L += ['| 写法 | ' + ' | '.join('%s：V_text | 比 %s 少' % (n, ref_lab) for _, n in tsel) + ' |',
                  '|---|' + '---|---|' * len(tsel)]
            for k, lab in var:
                row = ['%s %s' % (lab, j['sets'][k]['name'])]
                for t, _ in tsel:
                    v = j['targets'][t]['V_text'][k]
                    r = None if k == ref else paired(z, t, 'B+T|' + k, 'B+T|' + ref)
                    row += [cell(v['value'], v['ci95']), cell(*r) if r else '—']
                L.append('| ' + ' | '.join(row) + ' |')
            L.append('')
        if env == 'robomme' and 'C01234567' in j['sets']:
            L += ['### 去掉一项后少多少（从 C[0,1,…,7] 出发）', '',
                  '“去掉后少”= CE(去掉它) − CE(全部)；“单独”= 这项单独加进去的 V_text。单独大、去掉后少得小，说明别的内容里有它。', '']
            tsel = [x for x in targets if x[0] in ('target_pos', 'target_delta', 'move', 'events_left', 'completed')]
            L += ['| 去掉 | ' + ' | '.join('%s：去掉后少 | 单独' % n for _, n in tsel) + ' |', '|---|' + '---|---|' * len(tsel)]
            L.append('| （全部 C[0,1,…,7] 的 V_text） | ' + ' | '.join(
                '%s | —' % cell(j['targets'][t]['V_text']['C01234567']['value'],
                                j['targets'][t]['V_text']['C01234567']['ci95']) for t, _ in tsel) + ' |')
            for k, removed in LOO:
                if k not in j['sets']:
                    continue
                row = ['、'.join('C%d %s' % (c, CONTENT[c]) for c in removed)]
                for t, _ in tsel:
                    r = paired(z, t, 'B+T|' + k, 'B+T|C01234567')
                    alone = [SINGLE['robomme'].get(c) for c in removed]
                    alone = alone[0] if len(set(alone)) == 1 and alone[0] in j['sets'] else None
                    v = j['targets'][t]['V_text'][alone] if alone else None
                    row += [cell(*r) if r else '—', cell(v['value'], v['ci95']) if v else '—']
                L.append('| ' + ' | '.join(row) + ' |')
            L.append('')
        fams = [(f, n) for f, n in FAMS if (env, f) not in NOT_RUN]
        runs = {f: load('%s-%s' % (env, f)) for f, _ in fams}
        got = [(f, n) for f, n in fams if runs[f][0] is not None]
        L += ['### 模型已经看得到多少：V_extra（验证局）', '']
        if not got:
            L += ['待出', '']
            continue
        j0 = runs[got[0][0]][0]
        L += ['验证局：%d 个决策点、%d 局。V_text 与 V_extra 在同一批帧上；V_VL 是 C[0] 模型特征本身的信息量。'
              % (j0['n']['frames'], j0['n']['episodes']), '']
        for t, n in [x for x in targets if x[0] in j0['targets']]:
            L += ['**%s**' % n, '', '| 文字 | V_text | ' + ' | '.join('V_extra %s' % fn for _, fn in got) + ' |',
                  '|---|---|' + '---|' * len(got)]
            vl = ['V_VL（特征本身）', '—'] + [cell(runs[f][0]['targets'][t]['V_VL']['value'],
                                                runs[f][0]['targets'][t]['V_VL']['ci95']) for f, _ in got]
            L.append('| ' + ' | '.join(vl) + ' |')
            for k, s in j0['sets'].items():
                v = j0['targets'][t]['V_text'][k]
                row = [s['name'], cell(v['value'], v['ci95'])]
                for f, _ in got:
                    e = runs[f][0]['targets'][t]['V_extra'].get(k)
                    row.append(cell(e['value'], e['ci95']) if e else '—')
                L.append('| ' + ' | '.join(row) + ' |')
            L.append('')
        missing = [n for f, n in fams if runs[f][0] is None]
        if missing:
            L += ['未出：' + '、'.join(missing), '']
    Path(a.out).write_text('\n'.join(L) + '\n')
    print(a.out)


if __name__ == '__main__':
    main()
