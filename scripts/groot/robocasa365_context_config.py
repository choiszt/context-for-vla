"""GR00T N1.6 modality config for datasets/groot-robocasa-20261003 (Context-for-VLA, 2026-10-03).

Same keys, order and horizons as the official RoboCasa365 config (github.com/Abhiram824/grootn16 @a21fc9af,
gr00t/configs/data/robocasa365_config.py; identical to the config saved with HF Abhi03/grootn16_robocasa365_multitask_learning,
experiment_cfg/config.yaml), registered under EmbodimentTag.NEW_EMBODIMENT like the official run. The only change is the
language key, chosen per text condition with the environment variable CVLA_GROOT_CONDITION (all ranks inherit it):

  unset or "official"     annotation.human.task_description   (official key; same strings as condition I)
  I | IP | IM | IPM | N   annotation.human.cond_<C>           (also accepted: I+P, I+M, I+PM)

  CVLA_GROOT_CONDITION=IPM python -m gr00t.experiment.launch_finetune \
      --modality-config-path $CVLA_ROOT/scripts/groot/robocasa365_context_config.py \
      --embodiment-tag NEW_EMBODIMENT ...

The prompts contain ':' ',' '/' and newlines: train with formalize_language=False (the official checkpoint used True,
which lower-cases and strips punctuation). At evaluation the client must send the prompt under the same key, e.g.
obs["annotation.human.cond_IPM"] = (prompt,) for Gr00tSimPolicyWrapper.
"""
import os

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ModalityConfig

LANGUAGE_KEYS = {
    'official': 'annotation.human.task_description',
    'I': 'annotation.human.cond_I',
    'IP': 'annotation.human.cond_IP', 'I+P': 'annotation.human.cond_IP',
    'IM': 'annotation.human.cond_IM', 'I+M': 'annotation.human.cond_IM',
    'IPM': 'annotation.human.cond_IPM', 'I+PM': 'annotation.human.cond_IPM',
    'N': 'annotation.human.cond_N',
}
CONDITION = os.environ.get('CVLA_GROOT_CONDITION', 'official') or 'official'
if CONDITION not in LANGUAGE_KEYS:
    raise ValueError('CVLA_GROOT_CONDITION=%r, expected one of %s' % (CONDITION, sorted(LANGUAGE_KEYS)))
LANGUAGE_KEY = LANGUAGE_KEYS[CONDITION]


def make_config(language_key=LANGUAGE_KEY):
    return {
        'video': ModalityConfig(
            delta_indices=[0],
            modality_keys=['robot0_eye_in_hand', 'robot0_agentview_left', 'robot0_agentview_right'],
        ),
        'state': ModalityConfig(
            delta_indices=[0],
            modality_keys=['end_effector_position_relative', 'end_effector_rotation_relative', 'gripper_qpos',
                           'base_position', 'base_rotation'],
        ),
        'action': ModalityConfig(
            delta_indices=list(range(0, 16)),
            modality_keys=['end_effector_position', 'end_effector_rotation', 'gripper_close', 'base_motion',
                           'control_mode'],
        ),
        'language': ModalityConfig(delta_indices=[0], modality_keys=[language_key]),
    }


ROBOCASA365_CONTEXT_CONFIG = make_config()

if os.environ.get('CVLA_GROOT_NO_REGISTER') != '1':
    register_modality_config(ROBOCASA365_CONTEXT_CONFIG, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
