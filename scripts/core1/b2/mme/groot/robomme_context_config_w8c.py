"""GR00T N1.6 modality config for datasets/groot-robomme-20261003 (Context-for-VLA, 2026-10-03), batch-2 combined-
content copy (make_groot_w8c.py): robomme_context_config.py of the single-content runs plus the eight combo keys of
datasets/groot-robomme-20261018-w8c (additive). The single-content docstring follows:

GR00T N1.6 modality config for datasets/groot-robomme-20261003 (Context-for-VLA, 2026-10-03), batch-2 copy
(2026-10-18): scripts/core1/groot/robomme_context_config.py (the scripts/groot file plus the nocoord keys) plus the w8
keys of datasets/groot-robomme-20261018-w8 (marked below); nothing else differs.

RoboMME has no official GR00T config, so this is a new embodiment registered under EmbodimentTag.NEW_EMBODIMENT
(projector slot 'new_embodiment'; the N1.6 base checkpoint only carries statistics for gr1, behavior_r1_pro and
robocasa_panda_omron). Keys follow the dataset's meta/modality.json:

  video     front, wrist          observation.images.front / .wrist, 256x256 RGB, 20 fps, 1 frame (delta 0)
  state     arm (7)               Panda joint positions [rad]
            gripper (1)           first finger position [m] (0 in the stick tasks PatternLock / RouteStick)
  action    arm (7)               absolute pd_joint_pos targets -> RELATIVE to state.arm of the chunk's frame
                                  (GR00T subtracts the current joints in training and adds the request's joints back
                                  at inference; the same 7-joint delta the pi0.5 W1 runs used)
            gripper (1)           -1 / +1 command, ABSOLUTE
            horizon ACTION_HORIZON = 16 (GR00T's default for new embodiments; the pi0.5 runs used 10)
  language  one key, chosen per text condition with CVLA_GROOT_CONDITION (all ranks inherit it), or overridden by
            scripts/groot/launch_finetune_ctx.py --language-key:
              unset or "official"     annotation.human.task_description  (modality.json alias of task_index =
                                      the native instruction = condition I)
              I | IP | IM | IPM | N   annotation.human.cond_<C>          (also accepted: I+P, I+M, I+PM)
              D0 | D25 | D50 | D100 | C | CPM | IPMKV   annotation.human.cond_<C> (also accepted: C+PM, I+PM-KV):
                                      the W2-text columns, present only in datasets/groot-robomme-20261003-v2
                                      (scripts/groot/convert_robomme_v2.py; v1 lacks them, launch_finetune_ctx.py's
                                      --language-key check then fails up front)

Normalisation is GR00T's default for this config: min/max to [-1, 1] with clipping (base processor:
use_percentiles False, clip_outliers True, no sin/cos or mean/std keys). The arm actions are normalised with
relative_stats.json (per chunk step, horizon-specific), which GR00T writes into the dataset's meta/ on the first run
if it is missing; delete it if ACTION_HORIZON or the action keys change. meta/stats.json ships with every view.

  CVLA_GROOT_CONDITION=IPM python launch_finetune_ctx.py --embodiment-tag NEW_EMBODIMENT \
      --modality-config-path $CVLA_ROOT/scripts/groot/robomme_context_config.py \
      --dataset-path <extracted>/groot-robomme-20261003/views/train-d100 ...

The prompts contain newlines, '<', '>', ',', ':' and '/': train with formalize_language=False. At evaluation the
client sends the prompt under the same language key, e.g. obs["language"]["annotation.human.cond_IPM"] = [[prompt]]
for Gr00tPolicy, with video.front / video.wrist = the raw env front_rgb_list[-1] / wrist_rgb_list[-1] (uint8 256x256,
no flip) and state.arm / state.gripper = joint_state[:7] / gripper_state[:1] (float32).
"""
import os

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

ACTION_HORIZON = 16
LANGUAGE_KEYS = {
    'official': 'annotation.human.task_description',
    'I': 'annotation.human.cond_I',
    'IP': 'annotation.human.cond_IP', 'I+P': 'annotation.human.cond_IP',
    'IM': 'annotation.human.cond_IM', 'I+M': 'annotation.human.cond_IM',
    'IPM': 'annotation.human.cond_IPM', 'I+PM': 'annotation.human.cond_IPM',
    'N': 'annotation.human.cond_N',
}
# W2-text conditions (2026-10-03; datasets/groot-robomme-20261003-v2 only), slugs = scripts/w1/w1_data.SLUGS. Additive:
# every key above is unchanged.
LANGUAGE_KEYS.update({
    'D0': 'annotation.human.cond_D0', 'D25': 'annotation.human.cond_D25', 'D50': 'annotation.human.cond_D50',
    'D100': 'annotation.human.cond_D100', 'C': 'annotation.human.cond_C',
    'CPM': 'annotation.human.cond_CPM', 'C+PM': 'annotation.human.cond_CPM',
    'IPMKV': 'annotation.human.cond_IPMKV', 'I+PM-KV': 'annotation.human.cond_IPMKV',
})
# core wave 1 (2026-10-17; datasets/groot-robomme-20261017-nc only, scripts/core1/groot/convert_robomme_groot_nc.py):
# memory without image coordinates, slugs = scripts/w1/w1_data / scripts/hyvla SLUG (IPMnc / IMnc). Additive: every key
# above is unchanged (a versioned copy of scripts/groot/robomme_context_config.py; that file is not edited).
LANGUAGE_KEYS.update({
    'IPMnc': 'annotation.human.cond_IPMnc', 'I+PM-nc': 'annotation.human.cond_IPMnc',
    'IMnc': 'annotation.human.cond_IMnc', 'I+M-nc': 'annotation.human.cond_IMnc',
})
# batch 2 (2026-10-18; datasets/groot-robomme-20261018-w8 only, scripts/core1/b2/mme/groot/convert_robomme_groot_w8.py): the
# w8 text conditions, slugs = scripts/w8/w8_text.SLUGS. Additive: every key above is unchanged.
_W8 = {'I-fact1k': 'Ifact1k', 'I+St': 'Ist', 'I+St-xy': 'Istxy', 'I+Plan': 'Iplan', 'I+Disp': 'Idisp', 'I+Disp-p1': 'Idisp1',
       'I+Disp-p0': 'Idisp0', 'I+Disp-st': 'Idispst', 'I+Mot': 'Imot', 'G-ord': 'Gord'}
for _c, _s in _W8.items():
    LANGUAGE_KEYS[_s] = LANGUAGE_KEYS[_c] = 'annotation.human.cond_' + _s
# batch 2 combined contents (2026-10-18; datasets/groot-robomme-20261018-w8c only): id = slug. Additive.
for _c in ('C012567', 'C01234567', 'C0234567', 'C0134567', 'C0124567', 'C0123567', 'C0123467', 'C012345'):
    LANGUAGE_KEYS[_c] = 'annotation.human.cond_' + _c
CONDITION = os.environ.get('CVLA_GROOT_CONDITION', 'official') or 'official'
if CONDITION not in LANGUAGE_KEYS:
    raise ValueError('CVLA_GROOT_CONDITION=%r, expected one of %s' % (CONDITION, sorted(LANGUAGE_KEYS)))
LANGUAGE_KEY = LANGUAGE_KEYS[CONDITION]


def make_config(language_key=LANGUAGE_KEY, action_horizon=ACTION_HORIZON):
    return {
        'video': ModalityConfig(delta_indices=[0], modality_keys=['front', 'wrist']),
        'state': ModalityConfig(delta_indices=[0], modality_keys=['arm', 'gripper']),
        'action': ModalityConfig(
            delta_indices=list(range(action_horizon)),
            modality_keys=['arm', 'gripper'],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT,
                             state_key='arm'),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
        'language': ModalityConfig(delta_indices=[0], modality_keys=[language_key]),
    }


ROBOMME_CONTEXT_CONFIG = make_config()

if os.environ.get('CVLA_GROOT_NO_REGISTER') != '1':
    register_modality_config(ROBOMME_CONTEXT_CONFIG, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
