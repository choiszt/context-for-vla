"""NEO-VLA +blind: the vision-blind training of the five families' text-only probe (2026-11-07, Context-for-VLA; a project note: every camera image, at every step, replaced by one constant
image, all zeros; proprioception and text unchanged; training and evaluation of a family the same way).

CvlaNeoBlindDataset is CvlaNeoDataset (scripts/neo/cvla_neo_data.py) whose reader returns, for every camera present at
a step, the all-zero frame of that camera's shape (float [3, H, W] = 0, i.e. pixel value 0 before NEO's [-1, 1]
mapping) at t and at the history step. Everything else (rows, draws, prompts, geometry, masks) is the visible arm's.
Hydra: data.train._target_=cvla_neo_blind.CvlaNeoBlindDataset (scripts/neo/prepare_neo_runs.py, +blind cells)."""
import cvla_neo_data as nd

BLIND_VALUE = 0.0


class BlindReader:
    """VLAKit EpisodeReader over another one: the same rows and presence, constant frames."""

    def __init__(self, inner):
        self.inner = inner

    def rows(self, episode, start, length):
        return self.inner.rows(episode, start, length)

    def present_views(self, episode, step):
        return self.inner.present_views(episode, step)

    def episode_ids(self):
        return self.inner.episode_ids()

    def frames(self, episode, step):
        return self.frames_at(episode, (step,))[0]

    def frames_at(self, episode, steps):
        return [{key: frame.new_full(frame.shape, BLIND_VALUE) for key, frame in one.items()}
                for one in self.inner.frames_at(episode, steps)]


if getattr(nd, 'CvlaNeoDataset', None) is not None:
    class CvlaNeoBlindDataset(nd.CvlaNeoDataset):
        """+blind: CvlaNeoDataset with every camera frame the constant all-zero frame."""

        def open_reader(self, entry):
            return BlindReader(super().open_reader(entry))
