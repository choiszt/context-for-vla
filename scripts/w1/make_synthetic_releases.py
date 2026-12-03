#!/usr/bin/env python3
"""Build tiny spec-conformant W1 test releases from real RoboMME / RoboCasa samples (CPU, test fixtures only).

NOT the Wave-1 data: the prompt texts are synthetic (progress = completed subgoals / subtasks seen so far,
memory = a fixed synthetic fact) and exist only to exercise the training pipeline end to end:
  * RoboMME: raw MME-VLA HDF5 (StopCube, VideoUnmask), execution frames only (is_video_demo False),
    obs_k paired with a_k exactly as stored in timestep_k (the official builder's pairing), state = 7 joints
    + first finger, per-demo HDF5 with JPEG q95 front/wrist frames (PIL, RGB);
  * RoboCasa: official LeRobot v2.1 episodes (videos untouched, symlinked), state/actions reordered to the
    official policy order, prompts from the per-frame subtask annotation.
Outputs follow the release contract of w1_data.py (manifest, episodes, state/actions, prompt tables, files,
alignment sample) so the same checks run on them as on the real releases.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w1_data  # noqa: E402

RAW_STATE_TO_POLICY = (7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15)
RAW_ACTION_TO_POLICY = (5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4)
SPLIT_SEED = 'w1-synthetic-20260929'


def order_key(task, episode_id):
    return hashlib.sha256(('%s:%s:%s' % (SPLIT_SEED, task, episode_id)).encode()).hexdigest()


def assign_roles(episodes, validation=5, fraction=0.25):
    """Per task: fixed hash order, first `validation` episodes validation, d025 = first quarter of the rest."""
    by_task = {}
    for e in episodes:
        by_task.setdefault(e['task'], []).append(e)
    for task, eps in by_task.items():
        eps.sort(key=lambda e: order_key(task, e['episode_id']))
        train = eps[validation:]
        small = {id(e) for e in train[:max(1, int(round(len(train) * fraction)))]}
        for i, e in enumerate(eps):
            e['role'] = 'validation' if i < validation else 'train'
            e['subsets'] = [] if i < validation else (['d100', 'd025'] if id(e) in small else ['d100'])


def render(condition, instruction, progress, memory):
    if condition == 'I':
        return instruction
    if condition == 'I+P':
        return '%s\nprogress: %s' % (instruction, progress)
    if condition == 'I+M':
        return '%s\nmemory: %s' % (instruction, memory)
    return '%s\nprogress: %s\nmemory: %s' % (instruction, progress, memory)


def filler_for(sp, instruction, target_tokens):
    """Task-constant N text: I+PM template, fields filled with 'none', length = target (+-1 token)."""
    best = None
    for p_words in range(1, 120):
        for m_words in (p_words, p_words - 1):
            if m_words < 1:
                continue
            text = render('I+PM', instruction, ' '.join(['none'] * p_words), ' '.join(['none'] * m_words))
            n = w1_data.token_count(sp, text)
            if best is None or abs(n - target_tokens) < abs(best[1] - target_tokens):
                best = (text, n)
            if n >= target_tokens:
                return best[0]
    return best[0]


def task_constant_filler(episodes, texts, sp):
    """Per-frame N texts: the episode's own instruction line plus 'none' fields sized so that every N text
    of a task is as long as the task's longest I+PM text (+-1 token); constant within an episode."""
    cache, longest = {}, {}
    for e in episodes:
        for row in range(e['start'], e['end']):
            text = texts['I+PM'][row]
            if text not in cache:
                cache[text] = w1_data.token_count(sp, text)
            longest[e['task']] = max(longest.get(e['task'], 0), cache[text])
    return [filler for e in episodes for filler in [filler_for(sp, e['instruction'], longest[e['task']])] * e['frames']]


def write_release(out, env, episodes, state, actions, texts, sp, files, alignment, extra_manifest):
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'state.npy', np.asarray(state, dtype=np.float32))
    np.save(out / 'actions.npy', np.asarray(actions, dtype=np.float32))
    audit = {}
    for cond in w1_data.CONDITIONS:
        strings = list(dict.fromkeys(texts[cond]))
        lookup = {s: i for i, s in enumerate(strings)}
        index = np.asarray([lookup[s] for s in texts[cond]], dtype=np.int32)
        np.save(out / ('prompts-%s.npy' % cond), index)
        (out / ('prompts-%s.json' % cond)).write_text(json.dumps(strings) + '\n')
        lengths = np.asarray([w1_data.token_count(sp, s) for s in strings])[index]
        audit[cond] = {'unique_strings': len(strings), 'min_tokens': int(lengths.min()),
                       'max_tokens': int(lengths.max()), 'mean_tokens': float(lengths.mean())}
    counts = {s: {'episodes': sum(e['role'] == 'train' and s in e['subsets'] for e in episodes),
                  'frames': sum(e['frames'] for e in episodes if e['role'] == 'train' and s in e['subsets'])}
              for s in w1_data.SUBSETS}
    manifest = {'release': out.name, 'env': env, 'synthetic': True, 'status': 'test_fixture_not_for_training',
                'text_version': 'w1-synthetic-test', 'conditions': list(w1_data.CONDITIONS),
                'subsets': {'d100': 1.0, 'd025': 0.25}, 'subset_counts': counts, 'validation_per_task': 5,
                'validation': {'episodes': sum(e['role'] == 'validation' for e in episodes),
                               'frames': sum(e['frames'] for e in episodes if e['role'] == 'validation')},
                'frames': int(len(state)), 'tasks': sorted({e['task'] for e in episodes}),
                'token_audit': audit, 'max_token_len': w1_data.MAX_TOKEN_LEN,
                'consistency_audit': {'agreement': 1.0, 'frames_compared': int(len(state)),
                                      'note': 'synthetic texts are computed offline only'},
                **extra_manifest}
    (out / 'episodes.json').write_text(json.dumps(episodes) + '\n')
    (out / 'files.json').write_text(json.dumps(files) + '\n')
    (out / 'alignment-sample.json').write_text(json.dumps(alignment, indent=1) + '\n')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def file_entry(root, rel):
    path = Path(root) / rel
    return {'path': rel, 'bytes': path.stat().st_size, 'sha256': w1_data.sha_file(path)}


def pick_alignment(episodes, texts, state, image_means, per_task=2):
    """Rows the release producer replayed online: texts per condition, sim state and decoded image means."""
    rows = []
    by_task = {}
    for e in episodes:
        by_task.setdefault(e['task'], []).append(e)
    for task, eps in sorted(by_task.items()):
        for e in eps[:per_task]:
            for local in (0, e['frames'] // 2):
                row = e['start'] + local
                rows.append({'row': row, 'episode_id': e['episode_id'], 'frame': local,
                             'texts': {c: texts[c][row] for c in w1_data.CONDITIONS},
                             'state': [float(x) for x in state[row]], 'image_mean_rgb': image_means(e, local)})
    return {'version': 'w1-alignment-v1', 'source': 'synthetic fixture (offline texts)', 'rows': rows}


def build_robomme(raw_dir, out, data_root, sp, episodes_per_task):
    import h5py
    from PIL import Image
    tasks = {'StopCube': 'record_dataset_StopCube.h5', 'VideoUnmask': 'record_dataset_VideoUnmask.h5'}
    episodes, states, actions, texts = [], [], [], {c: [] for c in w1_data.CONDITIONS}
    frames_rgb = {}
    offset = 0
    for task, name in tasks.items():
        with h5py.File(Path(raw_dir) / name, 'r') as f:
            keys = sorted((k for k in f if k.startswith('episode_')), key=lambda k: int(k.split('_')[1]))
            for key in keys[:episodes_per_task]:
                ep = f[key]
                steps = sorted((k for k in ep if k.startswith('timestep_')), key=lambda k: int(k.split('_')[1]))
                goal = ep['setup']['task_goal'][()]
                goal = goal[0] if isinstance(goal, np.ndarray) else goal
                instruction = goal.decode() if isinstance(goal, bytes) else str(goal)
                front, wrist, st, ac, subgoals = [], [], [], [], []
                for s in steps:
                    ts = ep[s]
                    if bool(ts['info']['is_video_demo'][()]):
                        continue
                    front.append(ts['obs']['front_rgb'][()])
                    wrist.append(ts['obs']['wrist_rgb'][()])
                    st.append(np.concatenate([ts['obs']['joint_state'][()], ts['obs']['gripper_state'][()][:1]]))
                    ac.append(ts['action']['joint_action'][()])
                    sg = ts['info']['simple_subgoal_online'][()]
                    subgoals.append(sg.decode() if isinstance(sg, bytes) else str(sg))
                episode_id = '%s-%s' % (task, key)
                rel = 'episodes/%s/%s.h5' % (task, key)
                path = Path(data_root) / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                vlen = h5py.vlen_dtype(np.uint8)
                with h5py.File(path, 'w') as g:
                    for cam, images in (('front', front), ('wrist', wrist)):
                        d = g.create_dataset(cam + '_jpeg', (len(images),), dtype=vlen)
                        for i, im in enumerate(images):
                            buf = io.BytesIO()
                            Image.fromarray(im).save(buf, format='JPEG', quality=95)
                            d[i] = np.frombuffer(buf.getvalue(), dtype=np.uint8)
                    g.create_dataset('state', data=np.asarray(st, np.float32))
                    g.create_dataset('actions', data=np.asarray(ac, np.float32))
                    g.attrs['episode_id'] = episode_id
                    g.attrs['task'] = task
                n = len(st)
                done, previous = [], None
                for i in range(n):
                    if previous is not None and subgoals[i] != previous:
                        done.append(previous)
                    previous = subgoals[i]
                    progress = 'none' if not done else 'done ' + '; '.join(done[-3:])
                    memory = 'a demonstration video was shown' if task.startswith('Video') else 'none'
                    for c in ('I', 'I+M', 'I+P', 'I+PM'):
                        texts[c].append(render(c, instruction, progress, memory))
                frames_rgb[episode_id] = (front, wrist)
                episodes.append({'episode_id': episode_id, 'task': task, 'instruction': instruction,
                                 'start': offset, 'end': offset + n, 'frames': n, 'h5': rel,
                                 'source': {'file': name, 'group': key}})
                states.append(np.asarray(st, np.float32))
                actions.append(np.asarray(ac, np.float32))
                offset += n
    assign_roles(episodes)
    texts['N'] = task_constant_filler(episodes, texts, sp)
    state, action = np.concatenate(states), np.concatenate(actions)

    def means(e, local):
        front, wrist = frames_rgb[e['episode_id']]
        return {'front': front[local].reshape(-1, 3).mean(0).tolist(), 'wrist': wrist[local].reshape(-1, 3).mean(0).tolist()}

    files = [file_entry(data_root, e['h5']) for e in episodes]
    alignment = pick_alignment(episodes, texts, state, means)
    return write_release(out, 'robomme', episodes, state, action, texts, sp, files, alignment, {
        'data_root': str(Path(data_root).resolve()),
        'h5_image_keys': {'front': 'front_jpeg', 'wrist': 'wrist_jpeg'}, 'h5_image_encoding': 'jpeg',
        'state_layout': 'joint_state[0:7] + gripper_state[0:1]', 'action_layout': 'absolute joint_action[0:8]',
        'pairing': 'obs_k (after executing a_k) with a_k..a_{k+9}, as timestep_k and the official builder'})


def build_robocasa(sources, out, data_root, sp, episodes_per_task):
    import pyarrow.parquet as pq
    episodes, states, actions, texts = [], [], [], {c: [] for c in w1_data.CONDITIONS}
    offset = 0
    for task, root in sources.items():
        root = Path(root)
        strings = [json.loads(l)['task'] for l in (root / 'meta/tasks.jsonl').read_text().splitlines() if l.strip()]
        parquets = sorted((root / 'data/chunk-000').glob('episode_*.parquet'))[:episodes_per_task]
        for p in parquets:
            index = int(p.stem.split('_')[1])
            t = pq.read_table(p, columns=['observation.state', 'action', 'annotation.human.task_description',
                                          'annotation.human.subtask', 'subtask_idx', 'frame_index'])
            st = np.stack(t.column('observation.state').to_numpy(zero_copy_only=False))[:, RAW_STATE_TO_POLICY]
            ac = np.stack(t.column('action').to_numpy(zero_copy_only=False))[:, RAW_ACTION_TO_POLICY]
            if not np.array_equal(t.column('frame_index').to_numpy(), np.arange(len(st))):
                raise ValueError('frame_index is not 0..T-1 in ' + str(p))
            instruction = strings[int(t.column('annotation.human.task_description').to_numpy()[0])]
            sub = [strings[int(i)] for i in t.column('annotation.human.subtask').to_numpy()]
            idx = t.column('subtask_idx').to_numpy()
            videos = {}
            for cam, key in w1_data.ROBOCASA_CAMERAS.items():
                rel = '%s/videos/chunk-000/%s/episode_%06d.mp4' % (task, key, index)
                dest = Path(data_root) / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    os.symlink(root / 'videos/chunk-000' / key / ('episode_%06d.mp4' % index), dest)
                videos[cam] = rel
            n = len(st)
            done = []
            for i in range(n):
                # Causal: a subtask counts as done once the annotation has moved past it (at frame i).
                if i and idx[i - 1] != idx[i] and sub[i - 1] not in done:
                    done.append(sub[i - 1])
                progress = 'none' if not done else 'done ' + '; '.join(done)
                for c in ('I', 'I+M', 'I+P', 'I+PM'):
                    texts[c].append(render(c, instruction, progress, 'none'))
            episodes.append({'episode_id': '%s-%06d' % (task, index), 'task': task, 'instruction': instruction,
                             'start': offset, 'end': offset + n, 'frames': n, 'videos': videos,
                             'lerobot_episode_index': index})
            states.append(st.astype(np.float32))
            actions.append(ac.astype(np.float32))
            offset += n
    assign_roles(episodes)
    texts['N'] = task_constant_filler(episodes, texts, sp)
    state, action = np.concatenate(states), np.concatenate(actions)

    def means(e, local):
        return {cam: w1_data.decode_video_frame(Path(data_root) / e['videos'][cam], local).reshape(-1, 3).mean(0).tolist()
                for cam in w1_data.ENV_SPEC['robocasa']['cameras']}

    files = [file_entry(data_root, rel) for e in episodes for rel in sorted(e['videos'].values())]
    alignment = pick_alignment(episodes, texts, state, means)
    return write_release(out, 'robocasa', episodes, state, action, texts, sp, files, alignment, {
        'data_root': str(Path(data_root).resolve()),
        'state_layout': 'policy order: eef_pos_rel(3), eef_quat_rel(4), base_pos(3), base_quat(4), gripper_qpos(2)',
        'action_layout': 'policy order: eef_pos(3), eef_rot(3), gripper(1), base_motion(4), control_mode(1)',
        'videos': 'official LeRobot v2.1 mp4, untouched (symlinked in this fixture)', 'fps': 20})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, required=True)
    p.add_argument('--robomme-raw', type=Path, required=True, help='directory with record_dataset_<Task>.h5')
    p.add_argument('--robocasa', action='append', default=[], help='Task=<lerobot dataset root>')
    p.add_argument('--robomme-episodes', type=int, default=12)
    p.add_argument('--robocasa-episodes', type=int, default=14)
    a = p.parse_args()
    import sentencepiece
    sp = sentencepiece.SentencePieceProcessor(model_file=str(a.tokenizer))
    sources = dict(item.split('=', 1) for item in a.robocasa)
    summary = {}
    m = build_robomme(a.robomme_raw, a.out / 'w1-robomme-synth', a.out / 'robomme-data', sp, a.robomme_episodes)
    summary['robomme'] = {k: m[k] for k in ('frames', 'subset_counts', 'validation', 'token_audit')}
    m = build_robocasa(sources, a.out / 'w1-robocasa-synth', a.out / 'robocasa-data', sp, a.robocasa_episodes)
    summary['robocasa'] = {k: m[k] for k in ('frames', 'subset_counts', 'validation', 'token_audit')}
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
