"""RoboCasa365 <-> pi05 observation/action conventions shared by runner, servers and checks.

Source of truth: robocasa-benchmark/openpi @5a6beda9ff99da30b4e1b59320f6a32971d7c397
(examples/robocasa/main.py and src/openpi/policies/robocasa_policy.py, config pi05_pretrain_human300).
Only numpy and openpi_client.image_tools are needed, so this imports in both the simulator and the policy environments.
"""
import hashlib

import numpy as np

PROTOCOL = "robocasa-eval-v1"
CONTROL_KEY = "_context_vla"  # experiment control block; servers pop it before the official transforms
FORK_REFERENCE = "robocasa-benchmark/openpi@5a6beda9ff99da30b4e1b59320f6a32971d7c397:pi05_pretrain_human300"

# policy input key -> gym observation key (main.py: agentview_left = base image, eye_in_hand = wrist image,
# agentview_right = right image, which pi05 requires).
CAMERAS = (
    ("observation/image", "video.robot0_agentview_left"),
    ("observation/wrist_image", "video.robot0_eye_in_hand"),
    ("observation/right_image", "video.robot0_agentview_right"),
)
# main.py state order (NOT the LeRobot parquet order): 3 + 4 + 3 + 4 + 2 = 16
STATE_KEYS = (
    "state.end_effector_position_relative",
    "state.end_effector_rotation_relative",
    "state.base_position",
    "state.base_rotation",
    "state.gripper_qpos",
)
STATE_DIM = 16
# RobocasaOutputs keeps actions[:, :12] in this order; robocasa.utils.env_utils.convert_action splits it.
ACTION_LAYOUT = (("end_effector_position", 3), ("end_effector_rotation", 3), ("gripper_close", 1),
                 ("base_motion", 4), ("control_mode", 1))
ACTION_DIM = 12
MODEL_ACTION_DIM = 32
ACTION_HORIZON = 50
REPLAN_STEPS = 5  # main.py Args.replan_steps
RESIZE = 224      # main.py Args.resize_size
PROMPT_KEY = "annotation.human.task_description"
# LeRobot parquet (raw) order -> policy order, from meta/modality.json of every RoboCasa365 dataset and
# openpi groot_openpi_dataset._load_norm_stats_from_groot_dataset.
RAW_STATE_TO_POLICY = (7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15)
RAW_ACTION_TO_POLICY = (5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4)


def policy_state(obs):
    """16-d float32 state in the order main.py concatenates it."""
    return np.concatenate([np.asarray(obs[k], dtype=np.float32).reshape(-1) for k in STATE_KEYS])


def policy_images(obs, resize=RESIZE):
    from openpi_client import image_tools
    return {key: image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs[gym_key]),
                                                                         resize, resize))
            for key, gym_key in CAMERAS}


def build_element(obs, prompt=None, resize=RESIZE):
    """The request main.py sends: three 224x224 uint8 images, 16-d state and the episode instruction."""
    element = policy_images(obs, resize)
    element["observation/state"] = policy_state(obs)
    element["prompt"] = str(obs[PROMPT_KEY] if prompt is None else prompt)
    return element


def validate_element(element, resize=RESIZE):
    """Raise ValueError unless element has exactly the official request layout."""
    expected = {key for key, _ in CAMERAS} | {"observation/state", "prompt"}
    keys = set(element) - {CONTROL_KEY}
    if keys != expected:
        raise ValueError("request keys %s != %s" % (sorted(keys), sorted(expected)))
    for key, _ in CAMERAS:
        image = np.asarray(element[key])
        if image.shape != (resize, resize, 3) or image.dtype != np.uint8:
            raise ValueError("%s: %s %s" % (key, image.shape, image.dtype))
    state = np.asarray(element["observation/state"])
    if state.shape != (STATE_DIM,) or not np.all(np.isfinite(state)):
        raise ValueError("observation/state shape %s" % (state.shape,))
    if not isinstance(element["prompt"], str) or not element["prompt"].strip():
        raise ValueError("prompt must be a non-empty string")


def stable_seed(*parts, bits=31):
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "little") % (1 << bits)


def episode_seed(base_seed, task, split, episode):
    """Per-episode scene seed: env.reset(seed=...) re-seeds the robocasa env rng before the scene is sampled."""
    return stable_seed("robocasa365-scene", base_seed, task, split, episode)


def noise_seed(base_seed, task, split, episode, chunk):
    return stable_seed("robocasa365-noise", base_seed, task, split, episode, chunk, bits=63)


def noise_array(seed, horizon=ACTION_HORIZON, dim=MODEL_ACTION_DIM):
    """Flow-matching initial noise for one chunk (same shape/dtype the model samples internally)."""
    return np.random.default_rng(int(seed)).standard_normal((horizon, dim)).astype(np.float32)


def sha(array_or_bytes):
    if isinstance(array_or_bytes, (bytes, bytearray)):
        return hashlib.sha256(array_or_bytes).hexdigest()
    return hashlib.sha256(np.ascontiguousarray(array_or_bytes).tobytes()).hexdigest()
