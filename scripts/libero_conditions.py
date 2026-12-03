"""Current-state oracle conditions and bookkeeping, compatible with Python 3.8.

No reward, goal predicate, demonstration action, or future state is read here.
Object identities are preregistered from the five LIBERO-10 task descriptions.
Geometry is privileged simulator state, not a claim of visual perception.
"""
import hashlib
import itertools
import json
import math
import re
import time


CONDITIONS = ("baseline", "correct", "mismatched", "redundant")
PROTOCOL_VERSION = "context-vla-libero-v1"
TASK_IDS = tuple(range(5))
TASK_OBJECT_PAIRS = {
    0: (("alphabet_soup_1", "basket_1"), ("tomato_sauce_1", "basket_1")),
    1: (("cream_cheese_1", "basket_1"), ("butter_1", "basket_1")),
    2: (("moka_pot_1", "flat_stove_1"),),
    3: (("akita_black_bowl_1", "white_cabinet_1"),),
    4: (("porcelain_mug_1", "white_yellow_mug_1"),),
}
LABELS = {
    "alphabet_soup_1": "alphabet soup", "tomato_sauce_1": "tomato sauce",
    "basket_1": "basket", "cream_cheese_1": "cream cheese box", "butter_1": "butter",
    "moka_pot_1": "moka pot", "flat_stove_1": "stove",
    "akita_black_bowl_1": "black bowl", "white_cabinet_1": "cabinet",
    "porcelain_mug_1": "white mug", "white_yellow_mug_1": "yellow and white mug",
}
INVERSE_RELATIONS = {"left of": "right of", "right of": "left of",
                     "above": "below", "below": "above", "near": "far from"}


def stable_seed(*parts):
    payload = json.dumps(parts, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def episode_key(task_id, init_id, condition):
    return "task%02d-init%02d-%s" % (task_id, init_id, condition)


def plan(smoke=False, baseline_only=False):
    conditions = ("baseline",) if baseline_only else CONDITIONS
    return [(task, init, condition) for task, init, condition in itertools.product(
        TASK_IDS, range(1 if smoke else 20), conditions)]


def projected_relation(subject_uv, reference_uv, near_threshold=0.03):
    """Classify body-origin projections in normalized *policy image* coordinates."""
    dx = float(subject_uv[0]) - float(reference_uv[0])
    dy = float(subject_uv[1]) - float(reference_uv[1])
    if not all(math.isfinite(v) for v in (dx, dy)):
        raise ValueError("Non-finite projected position")
    if math.hypot(dx, dy) < near_threshold:
        relation = "near"
    elif abs(dx) >= abs(dy):
        relation = "right of" if dx > 0 else "left of"
    else:
        relation = "below" if dy > 0 else "above"
    return relation, [dx, dy]


def opencv_to_policy_uv(u, v, width, height, image_convention):
    """Account for robosuite's raw observation convention and OpenPI [::-1,::-1].

    robosuite's calibration projects to OpenCV top-left pixels. Its default
    OpenGL observations have an inverted row axis; OpenPI reverses both axes.
    Hence OpenGL + OpenPI leaves rows upright and mirrors columns. An OpenCV
    observation followed by OpenPI reverses both rows and columns.
    """
    if image_convention not in ("opengl", "opencv"):
        raise ValueError("Unsupported robosuite IMAGE_CONVENTION: " + str(image_convention))
    return [(width - 1 - float(u)) / (width - 1),
            (float(v) if image_convention == "opengl" else height - 1 - float(v)) / (height - 1)]


def current_oracle_facts(env, task_id, image_shape):
    """Read only current body/camera poses; do not invoke success predicates."""
    import numpy as np
    from robosuite import macros
    from robosuite.utils.camera_utils import get_camera_transform_matrix

    start = time.perf_counter()
    height, width = image_shape[:2]
    sim = env.sim
    domain = env.env
    pairs = TASK_OBJECT_PAIRS[task_id]
    ids = domain.obj_body_id
    needed = sorted(set(name for pair in pairs for name in pair))
    missing = [name for name in needed if name not in ids]
    if missing:
        raise ValueError("Task identity/object mapping mismatch: " + repr(missing))
    matrix = get_camera_transform_matrix(sim, "agentview", height, width)
    points = {}
    for name in needed:
        xyz = np.asarray(sim.data.body_xpos[ids[name]], dtype=float).copy()
        projected = matrix @ np.r_[xyz, 1.0]
        depth = float(projected[2])
        if not np.isfinite(projected).all() or depth <= 0:
            raise ValueError("Object behind camera or invalid projection: " + name)
        u, v = projected[:2] / depth
        uv = opencv_to_policy_uv(u, v, width, height, macros.IMAGE_CONVENTION)
        points[name] = {"body_id": int(ids[name]), "world_xyz": xyz.tolist(),
                        "policy_uv": uv, "camera_depth": depth,
                        "in_frame": 0 <= uv[0] <= 1 and 0 <= uv[1] <= 1}
    facts = []
    for subject, reference in pairs:
        relation, delta = projected_relation(points[subject]["policy_uv"], points[reference]["policy_uv"])
        facts.append({"subject": subject, "reference": reference, "relation": relation,
                      "inverse_relation": INVERSE_RELATIONS[relation], "delta_policy_uv": delta,
                      "subject_label": LABELS[subject], "reference_label": LABELS[reference]})
    return {"facts": facts, "points": points, "producer": "oracle_current_mujoco_body_camera_poses",
            "producer_ms": (time.perf_counter() - start) * 1000,
            "camera": "agentview", "image_convention": macros.IMAGE_CONVENTION,
            "camera_projection": np.asarray(matrix).tolist(), "source_resolution": [height, width],
            "near_threshold_normalized": 0.03, "visibility_verified": False,
            "coordinate_frame": "body-origin projections in the rotated front image",
            "privileged": True, "reads_future_or_reward": False}


def make_condition(task_instruction, oracle, condition):
    if condition not in CONDITIONS:
        raise ValueError("Unknown condition: " + condition)
    if not task_instruction.strip():
        raise ValueError("Empty original task instruction")
    facts = oracle["facts"]
    if not facts:
        raise ValueError("No oracle facts")
    def render(wrong):
        return "In the front image, " + "; ".join(
            "the %s is %s the %s" % (f["subject_label"],
                f["inverse_relation"] if wrong else f["relation"], f["reference_label"])
            for f in facts) + "."
    correct = render(False)
    wrong = render(True)
    # Repeat complete original instructions; approximate word-count match only.
    # Exact model-token lengths and differences are recorded by the server.
    target_words = len(correct.split())
    candidates = [(abs(n * len(task_instruction.split()) - target_words), n) for n in range(1, 9)]
    repeats = min(candidates)[1]
    redundant = " ".join([task_instruction] * repeats)
    additions = {"baseline": "", "correct": correct, "mismatched": wrong, "redundant": redundant}
    addition = additions[condition]
    return {"prompt": task_instruction + (" " + addition if addition else ""),
            "original_instruction": task_instruction, "condition": condition,
            "addition": addition, "correct_addition": correct,
            "redundant_repeats": repeats if condition == "redundant" else 0,
            "length_match": "closest complete-instruction repeat by word count, not exact model tokens",
            "addition_word_count": len(addition.split()), "correct_addition_word_count": target_words,
            "mismatch_rule": "invert each currently true projected relation" if condition == "mismatched" else None}


def read_jsonl(path, tolerate_final_partial=True):
    """A killed final append is not a terminal episode; reject earlier corruption."""
    if not path.exists():
        return []
    raw_lines = path.read_bytes().splitlines(keepends=True)
    rows = []
    for index, line in enumerate(raw_lines):
        try:
            rows.append(json.loads(line))
        except (ValueError, UnicodeDecodeError):
            if tolerate_final_partial and index == len(raw_lines) - 1 and not line.endswith(b"\n"):
                break
            raise ValueError("Corrupt JSONL record %d in %s" % (index + 1, path))
    return rows


def completed_keys(rows, output_dir):
    """Only durable terminal outcomes count; errors and missing videos retry."""
    result = set()
    for row in rows:
        if row.get("status") not in ("completed_success", "completed_failure"):
            continue
        video = row.get("video")
        trace = row.get("trace")
        if (video and trace and (output_dir / video).is_file()
                and (output_dir / video).stat().st_size > 0
                and (output_dir / trace).is_file() and row.get("artifact_complete") is True):
            result.add(row["episode_key"])
    return result
