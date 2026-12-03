#!/usr/bin/env python3
"""Part 2 VLM clip samples, prototype (Context-for-VLA, 2026-10-27; a project note): the last
N execution frames of a demo as a video, with events computed from the simulator state of every frame. No language
model writes any label. Same sources and per-frame labels as scripts/part2/vlm_frames.py (W1 release / ladder corpus
images, w8 replay records); this module only adds the frames between the chunk starts and the events.

Clip at chunk start t (t = 5, 10, ...; frame 0 is an image sample only): frames t-N+1 .. t (N = 10, frame 0 repeated
when t < N-1), each the 256 x 512 mosaic. The VLM gets the clip as a video plus frame t as an image (2x, for the points);
target = the objects of frame t (vlm_schema.target_entries) and the events of the clip, each at the first clip frame
(1..N) that shows the new state:
  picked up X / put down X    X held (simulator grasp) from frame k on / no longer held
  pressed X                   button X pressed at k, not at k-1
  covered X / uncovered X     cube X visible in no camera (segmentation < 20 px) with a container's projection within
                              25 px of its own, i.e. under the container / no longer (the arm hiding a cube is no event)
  highlighted X               RoboMME PickHighlight: X's highlight disk visible from k on
A change counts only when frame k-1 is inside the clip, the old state held for the D frames before k and the new state
holds for the D frames from k inside the clip (D = 3), so a target depends only on frames up to t (one-frame flicker is
no event). Clips overlap by N-5 frames, so every event falls inside at least one clip.
Usage (dev host, the policy runtime python: h5py, PIL):
  vlm_clips.py example --env MME|LIB --task T [--episode ID] [--t T] --out DIR   (default: most event kinds)
  vlm_clips.py stats --env MME|LIB --per-task K --out DIR [--workers 3]
"""
import argparse
import collections
import concurrent.futures as cf
import gzip
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vlm_frames as vf  # noqa: E402
import vlm_schema as vs  # noqa: E402

N, CHUNK, D = 10, 5, 3
CLIP_PROMPT = (
    "The video shows the last {n} frames of a robot workspace, oldest first, numbered 1 to {n}, one control step apart. "
    "Every frame shows two camera views at the same moment: the TOP half is the {main} camera, the BOTTOM half is the "
    "wrist camera on the robot's gripper. The image after the video is frame {n} again, at a higher resolution.\n"
    "Objects in this task: {vocab}.\n"
    "1. \"objects\": list every object from this list that you can see in frame {n}, as for a single image: \"label\", "
    "\"point\" ([x, y] in the TOP half of the image, integers from 0 to 1000 relative to the whole image; null if only "
    "the wrist camera shows it), \"held\": true if the gripper holds it{extra}.\n"
    "2. \"events\": what changed during the video, in order, each {{\"frame\": the first frame showing the change, "
    "\"event\": one of {kinds}, \"label\": the object}}. Use an empty list if nothing changed.\n"
    "Answer with JSON only, in the form {{\"objects\": [...], \"events\": [...]}}.")
KINDS = ('picked up', 'put down', 'pressed', 'covered', 'uncovered', 'highlighted')


# ------------------------------------------------------------------------------------------------- episodes
def mme_episodes(task=None, role='train'):
    rows = json.loads((vf.MME_RELEASE / 'episodes.json').read_text())
    return [r for r in rows if r['role'] == role and (task is None or r['task'] == task)]


def lib_episodes(task=None, role='train'):
    rows = json.loads((vf.LIB_RELEASE / 'episodes.json').read_text())
    return [r for r in rows if r['role'] == role and (task is None or '%s/%d' % (r['suite'], r['task_id']) == task)]


def mme_load(e, images=False):
    """Episode -> (per-frame rows without images, frame source); the record of the w8 release, as vlm_frames."""
    sys.path.insert(0, str(vf.ROOT / 'scripts/w8'))
    import build_w8_release as bwr
    import h5py
    w8 = {x['episode_id']: x for x in json.loads(vf.MME_W8_EPISODES.read_text())}[e['episode_id']]
    rec, info = bwr.load_replay([w8['replay_source']], e, ())
    if rec is None or not info.get('w1_full_match') or rec['_host'] != w8['record_host']:
        raise RuntimeError('the w8 release record is not reproduced: %s' % e['episode_id'])
    rows = []
    for k, r in enumerate(rec['records']):
        objs, state, _ = vf.mme_frame_labels(rec['scene'], r)
        rows.append({'env': 'MME', 'task': e['task'], 'frame': k, 'layout': vf.LAYOUT_MME, 'objects': objs,
                     'state': state, 'instruction': e['instruction']})
    pics = None
    if images:
        with h5py.File(vf.MME_RELEASE / e['h5'], 'r') as h:
            pics = [(h['front_jpeg'][k], h['wrist_jpeg'][k]) for k in range(len(h['front_jpeg']))]
        if len(pics) != len(rows):
            raise RuntimeError('frame count %d vs %d' % (len(pics), len(rows)))
    return rows, pics


def lib_load(e, images=False):
    import h5py
    rec = None
    for d in vf.LIB_REPLAYS:
        f = d / ('episode_%06d.w8.json.gz' % e['episode_index'])
        if f.is_file():
            r = json.loads(gzip.decompress(f.read_bytes()))
            if r.get('error') is None and all(r.get(k) == '%d/%d' % (e['frames'], e['frames'])
                                              for k in ('ann_match', 'state_match', 'image_match')):
                rec = r
                break
    if rec is None:
        raise RuntimeError('no fully matching w8 record: episode %d' % e['episode_index'])
    rows = []
    goals = vf.lib_goals(e['instruction'])
    for k, r in enumerate(rec['records']):
        objs, state, _ = vf.lib_frame_labels(rec['entities'], rec['parents'], r, goals)
        rows.append({'env': 'LIB', 'task': '%s/%d' % (e['suite'], e['task_id']), 'frame': k, 'layout': vf.LAYOUT_LIB,
                     'objects': objs, 'state': state, 'instruction': e['instruction']})
    pics = None
    if images:
        with h5py.File(vf.LIB_CORPUS / ('episode_%06d.h5' % e['episode_index']), 'r') as h:
            pics = [(h['image'][k][0], h['image'][k][1]) for k in range(h['image'].shape[0])]
    return rows, pics


# ------------------------------------------------------------------------------------------------- events
def frame_state(row):
    """{(kind, key): bool} of one frame: held, pressed, highlighted, covered (a cube visible in no camera with a
    container's projection within COVER_PX of its own: under the container; a cube that only the arm hides is not)."""
    s = {}
    cont = [o['sim']['rc_any'] for o in row['objects'] if o['kind'] == 'container' and o['sim'].get('rc_any')]
    for o in row['objects']:
        s[('held', o['key'])] = bool(o['grasped'])
        if o['kind'] == 'button':
            s[('pressed', o['key'])] = bool(row['state']['buttons'].get(o['key'], False))
        if o['kind'] == 'cube' and cont and o['sim'].get('rc_any'):
            r, c = o['sim']['rc_any']
            near = any((r - a) ** 2 + (c - b) ** 2 <= COVER_PX ** 2 for a, b in cont)
            s[('cov', o['key'])] = bool(near and not (o['vis'][0] or o['vis'][1]))
    for k in row['state'].get('highlighted', []):
        s[('hl', k)] = True
    return s


COVER_PX = 25
NAME = {('held', True): 'picked up', ('held', False): 'put down', ('pressed', True): 'pressed',
        ('cov', True): 'covered', ('cov', False): 'uncovered', ('hl', True): 'highlighted'}


def clip_frames(t):
    return [max(0, t - N + 1 + i) for i in range(N)]


def clip_events(states, labels, t):
    """Events inside the clip ending at frame t: [{frame (1..N), event, label}] sorted by frame, label."""
    first = t - N + 1
    out = []
    for k in range(max(1, first + 1), t - D + 2):
        for key, new in states[k].items():
            if NAME.get((key[0], new)) is None or states[k - 1].get(key, False) == new:
                continue
            if any(states[j].get(key, False) != new for j in range(k, k + D)):
                continue
            if any(states[j].get(key, False) == new for j in range(max(0, k - D), k)):
                continue
            out.append({'frame': k - first + 1, 'event': NAME[(key[0], new)], 'label': labels[key[1]]})
    out.sort(key=lambda e: (e['frame'], e['label'], e['event']))
    return out


def episode_clips(rows):
    states = [frame_state(r) for r in rows]
    labels = {o['key']: o['label'] for r in rows for o in r['objects']}
    return [(t, clip_events(states, labels, t)) for t in range(CHUNK, len(rows), CHUNK)]


# ------------------------------------------------------------------------------------------------- commands
def cmd_example(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    eps = (mme_episodes if a.env == 'MME' else lib_episodes)(a.task)
    e = next(x for x in eps if not a.episode or x.get('episode_id', 'LIB-ep%06d' % x.get('episode_index', -1)) == a.episode)
    rows, pics = (mme_load if a.env == 'MME' else lib_load)(e, images=True)
    clips = episode_clips(rows)
    if a.t:
        t, events = next(c for c in clips if c[0] == a.t)
    else:
        t, events = max(clips, key=lambda c: (len({x['event'] for x in c[1]}), len(c[1]), -c[0]))
    from PIL import Image, ImageDraw
    frames = clip_frames(t)
    tiles = [Image.open(io.BytesIO(vf.mosaic_jpeg(*pics[k]))) for k in frames]
    ev_frames = {x['frame'] for x in events}
    sheet = Image.new('RGB', (5 * (vf.PANEL + 8), 2 * (2 * vf.PANEL + 30)), 'white')
    for i, im in enumerate(tiles):
        x, y = (i % 5) * (vf.PANEL + 8), (i // 5) * (2 * vf.PANEL + 30)
        sheet.paste(im, (x, y + 26))
        d = ImageDraw.Draw(sheet)
        d.text((x + 4, y + 6), 'frame %d (t=%d)%s' % (i + 1, frames[i], '  * event' if i + 1 in ev_frames else ''),
               fill=(200, 0, 0) if i + 1 in ev_frames else (0, 0, 0))
        if i + 1 in ev_frames:
            d.rectangle([x, y + 26, x + vf.PANEL - 1, y + 26 + 2 * vf.PANEL - 1], outline=(220, 0, 0), width=3)
    sheet.save(out / 'clip-sheet.png')
    last = Image.open(io.BytesIO(vf.mosaic_jpeg(*pics[t])))
    last.resize((2 * last.width, 2 * last.height), Image.BICUBIC).save(out / 'clip-last-2x.jpg', quality=95)
    row = dict(rows[t])
    vocab = vs.load_vocab(vf.ROOT / 'datasets/p2-vlm-frames-20261027' / ('robomme' if a.env == 'MME' else 'libero')
                          / 'vocab.json')
    labels = vs.vocabulary(row, vocab)
    extra = ('; for a button, "pressed": true or false' if 'button' in labels else '') + \
            ('; for a cube, "highlighted": true if a highlight disk is shown under it' if vs.has_highlight(row) else '')
    kinds = [k for k in KINDS if (k != 'pressed' or 'button' in labels) and (k != 'highlighted' or vs.has_highlight(row))
             and (k not in ('covered', 'uncovered') or 'container' in labels)]
    sample = {'episode': e.get('episode_id', 'LIB-ep%06d' % e.get('episode_index', -1)), 'task': row['task'],
              'instruction': row['instruction'], 't': t, 'clip_frames': frames,
              'image_prompt': vs.prompt_text(row, True, vocab), 'image_target': vs.target_json(row),
              'clip_prompt': CLIP_PROMPT.format(n=N, main=vs.main_camera(row), vocab='; '.join(labels), extra=extra,
                                                kinds=', '.join('"%s"' % k for k in kinds)),
              'clip_target': json.dumps({'objects': vs.target_entries(row), 'events': events}, separators=(', ', ': ')),
              'episode_events': [[c[0], c[1]] for c in clips if c[1]]}
    (out / 'sample.json').write_text(json.dumps(sample, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps({k: sample[k] for k in ('episode', 'task', 't', 'clip_frames', 'clip_target')}, indent=1))


def stats_one(job):
    try:
        e = job['episode']
        rows, _ = (mme_load if job['env'] == 'MME' else lib_load)(e)
        clips = episode_clips(rows)
        c = collections.Counter(clips=len(clips), with_event=sum(1 for _, ev in clips if ev), steps=len(rows))
        for _, ev in clips:
            for x in ev:
                c['ev:' + x['event']] += 1
        return {'task': rows[0]['task'], 'counts': dict(c)}
    except Exception as exc:  # noqa: BLE001
        return {'task': None, 'error': repr(exc)[:300]}


def cmd_stats(a):
    eps = (mme_episodes if a.env == 'MME' else lib_episodes)()
    key = (lambda r: r['task']) if a.env == 'MME' else (lambda r: '%s/%d' % (r['suite'], r['task_id']))
    per, sel = collections.Counter(), []
    for r in sorted(eps, key=lambda r: (key(r), r['episode_index'])):
        if per[key(r)] < a.per_task:
            per[key(r)] += 1
            sel.append(r)
    tot, by_task, errors = collections.Counter(), collections.defaultdict(collections.Counter), []
    with cf.ProcessPoolExecutor(a.workers) as pool:
        for res in pool.map(stats_one, [{'env': a.env, 'episode': e} for e in sel]):
            if res.get('error'):
                errors.append(res['error'])
                continue
            tot.update(res['counts'])
            by_task[res['task']].update(res['counts'])
            by_task[res['task']]['episodes'] += 1
    rep = {'env': a.env, 'episodes': len(sel) - len(errors), 'errors': errors[:5], 'total': dict(tot),
           'by_task': {k: dict(v) for k, v in sorted(by_task.items())}}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / ('stats-%s.json' % a.env)).write_text(json.dumps(rep, indent=1) + '\n')
    print(json.dumps({k: rep[k] for k in ('env', 'episodes', 'errors', 'total')}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    x = sub.add_parser('example')
    x.add_argument('--env', required=True, choices=['MME', 'LIB'])
    x.add_argument('--task', required=True)
    x.add_argument('--episode', default='')
    x.add_argument('--t', type=int, default=0, help='the clip ending at this chunk start (default: most event kinds)')
    x.add_argument('--out', required=True)
    s = sub.add_parser('stats')
    s.add_argument('--env', required=True, choices=['MME', 'LIB'])
    s.add_argument('--per-task', type=int, default=5)
    s.add_argument('--workers', type=int, default=3)
    s.add_argument('--out', required=True)
    a = ap.parse_args()
    {'example': cmd_example, 'stats': cmd_stats}[a.cmd](a)


if __name__ == '__main__':
    main()
