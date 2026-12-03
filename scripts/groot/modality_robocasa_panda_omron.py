"""Register the robocasa_panda_omron modality config for N1.6 fine-tuning.

Pass this file with --modality-config-path when fine-tuning with --embodiment-tag ROBOCASA_PANDA_OMRON
(launch_finetune.py or launch_finetune_ctx.py). Isaac-GR00T n1d6 (9b37aa1) has no code-side modality
config for this pretraining embodiment: it exists only in the base checkpoint's processor_config.json,
so without this module Config.validate() raises KeyError('robocasa_panda_omron').

Registers exactly the checkpoint's config (cameras res256_image_side_0/side_1/wrist_0; state
end_effector_position_relative, end_effector_rotation_relative, gripper_qpos, base_position, base_rotation;
16-step actions end_effector_position, end_effector_rotation, gripper_close, base_motion, control_mode, all
ABSOLUTE; language annotation.human.action.task_description). Projector index 13 and the pretraining
statistics then apply.

Source file: $GROOT_N16_BASE_PROCESSOR_CONFIG if set (e.g. the staged local copy of
weights/GR00T-N1.6-3B/processor_config.json), else the NAS copy below.
"""
import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import json
import os
from pathlib import Path

from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS, register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ModalityConfig


TAG = EmbodimentTag.ROBOCASA_PANDA_OMRON
SOURCE = Path(os.environ.get(
    "GROOT_N16_BASE_PROCESSOR_CONFIG",
    ("$CVLA_ROOT/weights/GR00T-N1.6-3B/processor_config.json").replace("$CVLA_ROOT", CVLA_ROOT),
))
_cfg = json.loads(SOURCE.read_text())["processor_kwargs"]["modality_configs"][TAG.value]
if TAG.value not in MODALITY_CONFIGS:
    register_modality_config({m: ModalityConfig(**c) for m, c in _cfg.items()}, embodiment_tag=TAG)
