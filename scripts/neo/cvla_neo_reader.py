"""NEO-VLA data side, part 1: our releases as VLAKit episode readers.

NEO trains through VLAKit's own engine. The dataset class (cvla_neo_data.CvlaNeoDataset) subclasses VLAKit's
RobotDataset, so every sample is assembled by RobotDataset.sample_fields itself: history step, dropout, state noise,
reference frame, unit and gripper conversion, rotation into the wrist camera, normalisation and masks. VLAKit states that
a corpus "staged some other way can be read by supplying" an EpisodeReader (VLAKit/neo_vla/data/dataset.py:502-546);
this module is that reader for our releases, plus the two things the subclass replaces:

  * readers   kept episodes = the run's training subset, in the pi0.5 loader's own order. rows() returns the stored
              state and action columns the way VLAKit's CacheReader does (float32, padded with 0 past the episode end,
              valid false there); frames_at() returns the pictures the evaluation runner sends, as float [3, H, W] in
              [0, 1] like CacheReader: LIBERO / LIBERO-Mem / RoboCasa = resize_with_pad to 224 of the corpus / clean
              re-rendered frame (as pi0.5, Hy and X-VLA trained; NEO's smart_resize then upsamples to 256), RoboMME =
              the release JPEG decode at its native 256 (the RoboMME runner sends 256; the server adds the q95 JPEG
              round trip).
  * stream    draw index i of the run -> pi0.5's stream sample i (LadderDataset.identity / W1Dataset.identity) -> (kept
              episode position, step). Same rows as the other five families; only the order inside a step differs.
  * prompts   the condition's prompt string of the row, pi0.5's verbatim; the NEO head and tail go around it.

The sources are the Hy adapter's (scripts/hyvla/cvla_hyvla_data.py LiberoSource / W1Source, which wrap pi0.5's
ladder_dataset.LadderDataset and w1_data.W1Dataset), so condition handling (text tables, the no-coordinate
conditions' registration) and pixels are those of the other families. Numpy at import; torch, h5py and PIL load lazily.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

VERSION = 'neo-reader-v1'
IMAGE_SIZE = 224

# View keys of the manifest entries (slot order = pi0.5's camera order, main view first) and the source camera names.
VIEWS = {
    'libero': (('agentview', 'image'), ('eye_in_hand', 'wrist_image')),
    'liberomem': (('agentview', 'image'), ('eye_in_hand', 'wrist_image')),
    'robomme': (('front', 'front'), ('wrist', 'wrist')),
    'robocasa': (('agentview_left', 'agentview_left'), ('eye_in_hand', 'eye_in_hand'),
                 ('agentview_right', 'agentview_right')),
}
RESIZE = {'libero': True, 'liberomem': True, 'robomme': False, 'robocasa': True}
# RoboCasa base command a[7:10] (robosuite mobile base, commanded in its own frame: x, y, yaw) -> NEO's body base record
# (cm and rad per step, base frame): the per-axis slope of the base's own motion t -> t+1 (from the base pose state[7:14],
# expressed in the base frame at t) on the command, fitted on 300,265 d100 training rows of 368 episodes (R^2 0.865,
# 0.839, 0.983; in the world frame R^2 0.005: the command is in the base frame; lag 1 fits no better).
# The server divides by the same numbers.
ROBOCASA_BASE_PER_UNIT = (2.85496, 2.98335, 0.06028)


def _torch():
    import torch
    return torch


class StreamReader:
    """Base: kept episodes as (start, end) release rows, the stream map and the VLAKit reader surface."""

    env = None

    def _set_kept(self, kept, episode_ids):
        self.kept_starts = np.asarray([int(s) for s, _ in kept], dtype=np.int64)
        self.kept_ends = np.asarray([int(e) for _, e in kept], dtype=np.int64)
        if len(self.kept_starts) == 0:
            raise ValueError('empty training selection')
        order = np.argsort(self.kept_starts, kind='stable')
        self._by_start = (self.kept_starts[order], order)
        self._episode_ids = np.asarray(episode_ids, dtype=np.int64)
        lengths = self.kept_ends - self.kept_starts
        if (lengths <= 0).any():
            raise ValueError('an episode with no rows')
        self.episode_starts = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)

    # ---- stream
    def position(self, row):
        """Release row -> (kept position, step inside the episode); a row outside the subset raises."""
        starts, order = self._by_start
        k = int(np.searchsorted(starts, int(row), side='right')) - 1
        if k < 0:
            raise IndexError('row %d before the first kept episode' % row)
        pos = int(order[k])
        if not self.kept_starts[pos] <= row < self.kept_ends[pos]:
            raise IndexError('row %d is not in a kept episode' % row)
        return pos, int(row - self.kept_starts[pos])

    def locate(self, index):
        """Draw index -> (kept position, step, release row): pi0.5's stream sample `index`."""
        row = int(self.source.row(int(index)))
        pos, step = self.position(row)
        return pos, step, row

    def prompt(self, position, step):
        return self.source.prompt(int(self.kept_starts[position]) + int(step))

    # ---- VLAKit EpisodeReader surface (VLAKit/neo_vla/data/dataset.py:502-546, reader.py:775-960)
    def bounds(self, episode):
        return int(self.kept_starts[episode]), int(self.kept_ends[episode])

    def episode_ids(self):
        return self._episode_ids.copy()

    def view_keys(self):
        return tuple(k for k, _ in VIEWS[self.env])

    def present_views(self, episode, step):
        first, last = self.bounds(episode)
        if not 0 <= int(step) < last - first:
            raise IndexError('step %d in an episode of %d rows' % (step, last - first))
        return frozenset(self.view_keys())

    def rows(self, episode, start, length):
        torch = _torch()
        first, last = self.bounds(episode)
        span = last - first
        if not 0 <= int(start) < span:
            raise IndexError('start %d in an episode of %d rows' % (start, span))
        length = int(length)
        take = min(length, span - int(start))
        arrays = self.source.arrays()
        lo = first + int(start)
        out = {}
        for name, key in (('state', 'state'), ('action', 'actions')):
            window = np.asarray(arrays[key][lo:lo + take], dtype=np.float32)
            padded = np.zeros((length, window.shape[1]), dtype=np.float32)
            padded[:take] = window
            out[name] = torch.from_numpy(padded)
        valid = torch.zeros(length, dtype=torch.bool)
        valid[:take] = True
        out['valid'] = valid
        for name, values in self.part_rows(arrays, lo, take).items():   # VLAKit's stored v7 columns, NaN-padded
            padded = np.full((length, values.shape[1]), np.nan, dtype=np.float32)
            padded[:take] = values
            out[name] = torch.from_numpy(padded)
        return out

    def part_rows(self, arrays, lo, take):
        """{stored v7 column: [take, width]} beside state / action (VLAKit's observation.joints, action.joints,
        observation.body, action.body); none for LIBERO / LIBERO-Mem."""
        return {}

    def frames(self, episode, step):
        return self.frames_at(episode, (step,))[0]

    def frames_at(self, episode, steps):
        torch = _torch()
        first, last = self.bounds(episode)
        for step in steps:
            if not 0 <= int(step) < last - first:
                raise IndexError('step %d in an episode of %d rows' % (step, last - first))
        rows = [first + int(s) for s in steps]
        decoded = self.source.frames(rows)
        out = []
        for i, _ in enumerate(rows):
            one = {}
            for key, cam in VIEWS[self.env]:
                image = np.asarray(decoded[cam][i])
                if RESIZE[self.env]:
                    image = resize_with_pad(image)
                if not (image.flags.writeable and image.flags.c_contiguous):
                    image = np.array(image)  # PIL / JPEG decodes are read-only views; torch wants a writable buffer
                one[key] = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            out.append(one)
        return out

    def __getstate__(self):
        return dict(self.__dict__)


def resize_with_pad(image, height=IMAGE_SIZE, width=IMAGE_SIZE):
    import cvla_hyvla_data
    return cvla_hyvla_data.resize_with_pad(image, height, width)


class LiberoReader(StreamReader):
    """LIBERO ladder release + lossless corpus HDF5 (cvla_hyvla_data.LiberoSource over ladder_dataset.LadderDataset).

    Kept episodes = LadderDataset.episodes (role train, subset), in its order; episode ids = the corpus episode_index.
    Also exposes suite / task_id per kept position for the geometry tables."""

    env = 'libero'

    def __init__(self, release, episodes_root, level, subset, seed, sample_count=1 << 40, env='libero'):
        """env 'liberomem': the LIBERO-Mem release has the ladder layout and the pi0.5 runs read it through
        LadderDataset too; suite libero_mem."""
        import cvla_hyvla_data
        if env not in ('libero', 'liberomem'):
            raise ValueError(env)
        self.env = env
        self.source = cvla_hyvla_data.LiberoSource(release, episodes_root, level, subset, seed, sample_count)
        eps = self.source.ds.episodes
        self._set_kept([(e['start'], e['end']) for e in eps], [e['episode_index'] for e in eps])
        self.tasks = [(e['suite'], int(e['task_id'])) for e in eps]
        self.instructions = [e['instruction'] for e in eps]


# Conditions w1_data.py does not list itself, registered as the other families register them: pi0.5 and Hy append
# SLUGS entries to their w1_data.py copies, and the evaluation side registers the union; copied from there. Many NEO
# RoboMME / RoboCasa runs name one of these. Canonical name -> path-safe slug; the releases' prompt tables are
# prompts-<canonical>.json/.npy.
W1_EXTRA_SLUGS = {
    'I+PM-nc': 'IPMnc', 'I+M-nc': 'IMnc',                                                   # no-coordinate texts
    'I+M-ord': 'IMord', 'I+M-met': 'IMmet', 'I+M-g2': 'IMg2', 'G2': 'G2',                   # precision variants
    'I+PM-x2': 'IPMx2', 'I+PM-x4': 'IPMx4', 'N-none1k': 'Nnone1k', 'I+PM-none1k': 'IPMnone1k',
    'N-fact1k': 'Nfact1k', 'I+PM-fact1k': 'IPMfact1k',                                       # length variants (fact padding to about 1k tokens)
    'I-fact1k': 'Ifact1k', 'I+St': 'Ist', 'I+St-xy': 'Istxy', 'I+Plan': 'Iplan', 'I+Disp': 'Idisp',
    'I+Disp-p1': 'Idisp1', 'I+Disp-p0': 'Idisp0', 'I+Disp-st': 'Idispst', 'I+Mot': 'Imot',
    'G-ord': 'Gord',                                                                         # ordinal variant
    'I+PM-g2': 'IPMg2',                                                                      # 2x2 grid variant
    'I+PM-J': 'IPMJ',                                                                        # S1j structure variant
    'I+Step': 'Istep', 'I+Prop': 'Iprop', 'OB2': 'OB2', 'OB3': 'OB3', 'OB4': 'OB4',          # RoboCasa365 content
}


def register_w1_conditions(wd):
    """W1_EXTRA_SLUGS into w1_data.SLUGS (wd), so canonical_condition() and EnvRelease.prompt_paths() resolve the run's
    condition (name or slug). Additive: a name w1_data maps to another slug, or a slug another name holds, refuses."""
    holder = {slug: cond for cond, slug in wd.SLUGS.items()}
    for cond, slug in W1_EXTRA_SLUGS.items():
        if wd.SLUGS.get(cond, slug) != slug or holder.get(slug, cond) != cond:
            raise RuntimeError('w1_data.SLUGS conflict: %s -> %s (has %s, slug held by %s)'
                               % (cond, slug, wd.SLUGS.get(cond), holder.get(slug)))
        wd.SLUGS[cond] = slug


class W1Reader(StreamReader):
    """W1 release (RoboMME JPEG HDF5, RoboCasa mp4) through cvla_hyvla_data.W1Source (w1_data.W1Dataset stream).

    Kept episodes = EnvRelease.selection('train', subset) in release order; episode ids = position of the episode in
    the release's episodes.json (sorted by start), since W1 episode ids are strings. The conditions of W1_EXTRA_SLUGS
    are registered first (and again in a loader worker that unpickles the reader)."""

    def __init__(self, env, release_dir, data_root, condition, subset, seed, sample_count=1 << 40, batch_size=256):
        import cvla_hyvla_data
        import w1_data
        register_w1_conditions(w1_data)
        self.env = env
        self.source = cvla_hyvla_data.W1Source(env, release_dir, data_root, condition, subset, seed, sample_count,
                                               batch_size=batch_size)
        release = self.source.release
        chosen = release.selection('train', subset)
        index_of = {e['episode_id']: i for i, e in enumerate(release.episodes)}
        self._set_kept([(e['start'], e['end']) for e in chosen], [index_of[e['episode_id']] for e in chosen])
        self.tasks = [e['task'] for e in chosen]
        self.episode_names = [e['episode_id'] for e in chosen]
        self.instructions = [e['instruction'] for e in chosen]

    def __setstate__(self, state):
        import w1_data
        register_w1_conditions(w1_data)
        self.__dict__.update(state)

    def part_rows(self, arrays, lo, take):
        """RoboMME: the joints (state[0:7], rad) and the absolute pd_joint_pos targets (a[0:7]) as VLAKit's
        observation.joints / action.joints. RoboCasa: the body block (base3_torso3_head2): no body state (a commanded
        base has none, D5; torso and head not recorded) and the base command a[7:10] in cm / rad per step
        (ROBOCASA_BASE_PER_UNIT) as action.body; torso and head NaN (the torso command a[10] is 0 on every row)."""
        if self.env == 'robomme':
            st = np.asarray(arrays['state'][lo:lo + take], dtype=np.float32)
            ac = np.asarray(arrays['actions'][lo:lo + take], dtype=np.float32)
            return {'observation.joints': st[:, 0:7], 'action.joints': ac[:, 0:7]}
        if self.env == 'robocasa':
            ac = np.asarray(arrays['actions'][lo:lo + take], dtype=np.float32)
            command = np.full((take, 8), np.nan, dtype=np.float32)
            command[:, 0:3] = ac[:, 7:10] * np.asarray(ROBOCASA_BASE_PER_UNIT, dtype=np.float32)
            return {'observation.body': np.full((take, 8), np.nan, dtype=np.float32), 'action.body': command}
        return {}


def make_reader(env, data, condition, subset, seed, batch_size=256):
    """Reader for one run: data = the run's data block ({'release', 'episodes_root'} for LIBERO, {'release', 'data_root'}
    for W1), paths already resolved."""
    if env in ('libero', 'liberomem'):
        return LiberoReader(data['release'], data['episodes_root'], condition, subset, seed, env=env)
    if env in ('robomme', 'robocasa'):
        return W1Reader(env, data['release'], data['data_root'], condition, subset, seed, batch_size=batch_size)
    raise ValueError('no NEO reader for env %r yet' % env)


def describe(reader, n=3):
    """A few kept episodes and the first stream draws, for logs and tests."""
    out = {'env': reader.env, 'episodes': int(len(reader.kept_starts)), 'rows': int(reader.episode_starts[-1]),
           'views': list(reader.view_keys()), 'draws': []}
    for i in range(n):
        pos, step, row = reader.locate(i)
        out['draws'].append({'index': i, 'position': pos, 'step': step, 'row': row,
                             'prompt': reader.prompt(pos, step)[:120]})
    return json.loads(json.dumps(out))
