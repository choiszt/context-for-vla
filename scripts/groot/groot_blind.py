"""+blind (text-only VLA) for GR00T N1.6 (Context-for-VLA, 2026-11-05; a project note,
wave g16blind). Imported by launch_finetune_blind.py (training; frozen into the run's code/) and by the serve_groot_policy.py
of the -blind evaluation bundles (serving; scripts/groot/serve_groot_policy_blind.py); nothing here runs in any other GR00T
run or server.

What +blind changes, and nothing else: every camera image -- every video view (LIBERO: image, wrist_image), every frame of
the video delta indices -- is replaced by ONE constant image, all zeros, uint8, of the frame's own shape, at the raw-frame
level: in the VLAStepData that enters the GR00T processor, i.e. before any GR00T image transform (train: SmallestMaxSize /
RandomCrop / Resize / ColorJitter of the albumentations pipeline; eval: the deterministic crop / resize). Proprio state,
text, actions, normalization, sampling and the model stay as they are. The same function (blank_step) does it in both:

  training  BlindShardedSingleStepDataset.get_datapoint = ShardedSingleStepDataset.get_datapoint of the runtime (Isaac-GR00T
            n1d6 @ 9b37aa1c; source sha256 pinned in UPSTREAM_GET_DATAPOINT_SHA256, refused if it differs) with blank_step()
            between extract_step_data() and the processor. install_dataset() swaps the class of every dataset of the
            trainer's ShardedMixtureDataset (instance __class__, so the DataLoader workers -- fork or spawn -- carry it);
            trainer_class() does that in the trainer's __init__ and adds the callbacks (BlindGuard: refuses to train unless
            every dataset is blind; SaveAtSteps: extra checkpoint saves; BlindMarker: MARKER_NAME in every checkpoint).
  serving   install_policy(Gr00tPolicy): the result of the policy's own _to_vla_step_data() goes through blank_step(), so
            the request images never reach the processor (Gr00tPolicy at the same commit; source pinned as above).

Every checkpoint of a +blind run carries context_vla_blind.json (MARKER_NAME, written at every save, published with the
weights by the standard publisher), which the -blind server checks against the run's run.json "blind" block.
"""
import dataclasses
import datetime
import hashlib
import inspect
import json
import os
from pathlib import Path

import numpy as np

VERSION = 'g16blind-v1'
MARKER_NAME = 'context_vla_blind.json'
RECORD_NAME = 'context_vla_blind_record.json'
FILL = 0  # the constant: every pixel of every channel
WHAT = ('every video view and frame replaced by one constant all-zero uint8 image of the frame shape, in the VLAStepData '
        'entering the GR00T processor (before its image transforms); state, text and actions unchanged')
# inspect.getsource sha256 of the methods this module re-implements / wraps (GR00T runtime groot-n16-20261003, Isaac-GR00T
# n1d6 9b37aa1ce69c73c6d165233fa88128283bba4508); another runtime is refused rather than silently mis-patched
UPSTREAM_GET_DATAPOINT_SHA256 = 'b111252c10330e5e7b9f2f47a8fdd4c931d777afee315f5fb240e22314236596'
UPSTREAM_TO_VLA_STEP_DATA_SHA256 = '071660d75d20c0b7b6390ba318c8a01d24b056aeb970c6c302dd0338d3fce9e4'


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def source_sha256(fn):
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ the one transform


def blank_frames(images):
    """{view: frames} -> {view: all-zero frames of the same shape and dtype}. frames: a list of (H, W, C) arrays (training:
    one per video delta index, from the episode loader) or one (T, H, W, C) array (serving). Only uint8 frames are
    accepted (GR00T's processor requires uint8); the input arrays are never written to."""
    out = {}
    for view, frames in images.items():
        if isinstance(frames, np.ndarray):
            if frames.dtype != np.uint8:
                raise TypeError('+blind: view %s frames are %s, expected uint8' % (view, frames.dtype))
            out[view] = np.zeros_like(frames)
            continue
        new = []
        for f in frames:
            a = np.asarray(f)
            if a.dtype != np.uint8:
                raise TypeError('+blind: view %s frame is %s, expected uint8' % (view, a.dtype))
            new.append(np.zeros_like(a))
        out[view] = new
    return out


def blank_step(step):
    """A copy of a VLAStepData with blank_frames(images); every other field is the same object."""
    if not step.images:
        raise ValueError('+blind: a step without video views (nothing to blank)')
    return dataclasses.replace(step, images=blank_frames(step.images))


# ------------------------------------------------------------------------------------------------ training


def blind_dataset_class():
    """ShardedSingleStepDataset with blank_step() between extract_step_data() and the processor (module-level class:
    picklable by reference for spawned DataLoader workers)."""
    global BlindShardedSingleStepDataset
    try:
        return BlindShardedSingleStepDataset
    except NameError:
        pass
    import gr00t.data.dataset.sharded_single_step_dataset as ssd
    from gr00t.data.types import MessageType

    got = source_sha256(ssd.ShardedSingleStepDataset.get_datapoint)
    if got != UPSTREAM_GET_DATAPOINT_SHA256:
        raise SystemExit('+blind refuses: ShardedSingleStepDataset.get_datapoint source sha256 %s != pinned %s (another GR00T '
                         'runtime; review groot_blind.py)' % (got, UPSTREAM_GET_DATAPOINT_SHA256))

    class BlindShardedSingleStepDataset(ssd.ShardedSingleStepDataset):
        """+blind: upstream get_datapoint with blank_step() on the extracted step (groot_blind.VERSION)."""
        _context_vla_blind = VERSION

        def get_datapoint(self, episode_data, step_index):
            assert self.processor is not None, "Processor must be set before getting datapoints"
            vla_step_data = ssd.extract_step_data(
                episode_data,
                step_index,
                self.modality_configs,
                self.embodiment_tag,
                self.allow_padding,
            )
            vla_step_data = blank_step(vla_step_data)
            messages = [{"type": MessageType.EPISODE_STEP.value, "content": vla_step_data}]
            return self.processor(messages)

    BlindShardedSingleStepDataset.__module__ = __name__
    BlindShardedSingleStepDataset.__qualname__ = 'BlindShardedSingleStepDataset'
    globals()['BlindShardedSingleStepDataset'] = BlindShardedSingleStepDataset
    return BlindShardedSingleStepDataset


def __getattr__(name):
    """PEP 562: a spawned DataLoader worker unpickling a blind dataset looks the class up here before anything built it."""
    if name == 'BlindShardedSingleStepDataset':
        return blind_dataset_class()
    raise AttributeError('module %r has no attribute %r' % (__name__, name))


def install_dataset(mixture):
    """Make every dataset of a ShardedMixtureDataset blind (in place); returns a summary. Refuses anything that is not a
    plain ShardedSingleStepDataset (or already blind)."""
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
    cls = blind_dataset_class()
    datasets = getattr(mixture, 'datasets', None)
    if not datasets:
        raise SystemExit('+blind refuses: training dataset %s has no .datasets' % type(mixture).__name__)
    out = []
    for ds in datasets:
        if type(ds) not in (ShardedSingleStepDataset, cls):
            raise SystemExit('+blind refuses: dataset of type %s (expected ShardedSingleStepDataset)' % type(ds))
        ds.__class__ = cls
        video = ds.modality_configs.get('video')
        out.append({'dataset_path': str(ds.dataset_path), 'class': cls.__module__ + '.' + cls.__name__,
                    'video_keys': list(video.modality_keys) if video is not None else [],
                    'video_delta_indices': list(video.delta_indices) if video is not None else []})
    return out


def all_blind(mixture):
    cls = blind_dataset_class()
    return bool(getattr(mixture, 'datasets', None)) and all(type(ds) is cls for ds in mixture.datasets)


def make_callbacks(settings, trainer_ref):
    from transformers import TrainerCallback

    class BlindGuard(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            t = trainer_ref[0]
            if t is None or not all_blind(t.train_dataset):
                raise RuntimeError('+blind: the training dataset is not blind at train start')
            return control

    class SaveAtSteps(TrainerCallback):
        """A (full) checkpoint save at exactly these optimizer steps, in addition to the Trainer's own save_steps."""

        def __init__(self, at):
            self.at = frozenset(int(s) for s in at)

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step in self.at:
                control.should_save = True
            return control

    class BlindMarker(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if not state.is_world_process_zero:
                return
            ckpt = Path(args.output_dir) / ('checkpoint-%d' % state.global_step)
            rec = marker_record(settings, state.global_step)
            tmp = ckpt / (MARKER_NAME + '.tmp')
            tmp.write_text(json.dumps(rec, indent=1) + '\n')
            os.replace(tmp, ckpt / MARKER_NAME)

    cbs = [BlindGuard(), BlindMarker()]
    if settings.get('save_at_steps'):
        cbs.insert(0, SaveAtSteps(settings['save_at_steps']))
    return cbs


def marker_record(settings, step):
    return {'version': VERSION, 'blind': True, 'fill': FILL, 'what': WHAT, 'run_id': settings.get('run_id'),
            'step': int(step), 'video_keys': settings.get('video_keys'), 'at_utc': now()}


def trainer_class(base, settings):
    """Subclass of the GR00T trainer class gr00t.experiment.experiment.run instantiates, for a +blind run."""

    class Gr00tTrainerBlind(base):
        _context_vla_blind = settings

        def __init__(self, *args, **kwargs):
            self._blind_ref = [None]
            super().__init__(*args, **kwargs)
            self._blind_ref[0] = self
            self._blind_datasets = install_dataset(self.train_dataset)
            for cb in make_callbacks(settings, self._blind_ref):
                self.add_callback(cb)
            if int(os.environ.get('RANK', '0')) == 0:
                print('[context-vla] blind: %d dataset(s) blind (%s), extra saves at %s'
                      % (len(self._blind_datasets), VERSION, settings.get('save_at_steps')), flush=True)

    Gr00tTrainerBlind.__qualname__ = 'Gr00tTrainerBlind'
    return Gr00tTrainerBlind


# ------------------------------------------------------------------------------------------------ serving


def install_policy(policy):
    """Make a gr00t.policy.gr00t_policy.Gr00tPolicy instance blind: its _to_vla_step_data result goes through blank_step.
    Returns a summary for the server identity."""
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    if not isinstance(policy, Gr00tPolicy):
        raise SystemExit('+blind refuses: policy of type %s (expected Gr00tPolicy)' % type(policy))
    got = source_sha256(Gr00tPolicy._to_vla_step_data)
    if got != UPSTREAM_TO_VLA_STEP_DATA_SHA256:
        raise SystemExit('+blind refuses: Gr00tPolicy._to_vla_step_data source sha256 %s != pinned %s'
                         % (got, UPSTREAM_TO_VLA_STEP_DATA_SHA256))
    if getattr(policy, '_context_vla_blind', None):
        return policy._context_vla_blind
    original = policy._to_vla_step_data

    def to_vla_step_data(observation):
        return blank_step(original(observation))

    policy._to_vla_step_data = to_vla_step_data
    video = policy.modality_configs.get('video')
    info = {'version': VERSION, 'enabled': True, 'fill': FILL, 'what': WHAT,
            'level': 'Gr00tPolicy._to_vla_step_data (raw request frames, before the processor eval transform)',
            'video_keys': list(video.modality_keys) if video is not None else []}
    policy._context_vla_blind = info
    return info


# ------------------------------------------------------------------------------------------------ run.json / checkpoint


def run_blind(run):
    """The run.json "blind" block if the run is +blind (enabled), else None; refuses a malformed block."""
    b = (run or {}).get('blind')
    if b is None or b is False:
        return None
    if not isinstance(b, dict) or b.get('enabled') is not True or b.get('version') != VERSION or b.get('fill') != FILL:
        raise SystemExit('run.json blind block %r is not a %s block' % (b, VERSION))
    return b


def checkpoint_marker(checkpoint):
    p = Path(checkpoint) / MARKER_NAME
    if not p.is_file():
        return None
    return json.loads(p.read_text())
