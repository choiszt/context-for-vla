"""Shared helpers for the LIBERO-Plus / LIBERO-PRO evaluation-only integration.

Imported as a flat module (this directory is added to PYTHONPATH alongside the project's
existing scripts/, matching how run_ladder_eval.py imports ladder_text/posttrain_context).
Nothing here is imported by, or imports, anything under scripts/phase0/.
"""
import json
import os
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
TRAINING_VOCAB_PATH = HERE / "training_object_vocab.json"


def training_vocab():
    """Goal-referenced object/site names across the 40 original LIBERO tasks (ladder training
    corpus). Extracted once (the project notes) from the vendored
    third_party/openpi/third_party/libero bddl files' (:goal ...) blocks, via the project's own
    already-working sim venv/runtime (read-only; nothing there was installed into or modified).
    """
    return set(json.loads(TRAINING_VOCAB_PATH.read_text()))


def default_path_dict(repo_root):
    """Same layout libero.libero.get_default_path_dict() computes for custom_location=None,
    i.e. what the fork would write itself if its first-run prompt were answered with defaults."""
    benchmark_root = os.path.join(str(repo_root), "libero", "libero")
    return {
        "benchmark_root": benchmark_root,
        "bddl_files": os.path.join(benchmark_root, "bddl_files"),
        "init_states": os.path.join(benchmark_root, "init_files"),
        "datasets": os.path.join(str(repo_root), "libero", "datasets"),
        "assets": os.path.join(benchmark_root, "assets"),
    }


def ensure_libero_config(repo_root, config_dir):
    """Pre-write ~/.libero-equivalent config.yaml so importing libero.libero never hits the
    forks' interactive "custom dataset path?" prompt (added on top of vanilla LIBERO, which has
    no such prompt) and never touches another fork's or the vanilla runtime's config. Must run
    before the first `import libero.libero` (or any submodule) in the process. Caller sets
    LIBERO_CONFIG_PATH=config_dir before importing libero for this to take effect.
    """
    import yaml
    config_dir = pathlib.Path(config_dir)
    config_dir.mkdir(parents=True, exist_ok=True)
    config_file = config_dir / "config.yaml"
    if not config_file.exists():
        config_file.write_text(yaml.safe_dump(default_path_dict(repo_root)))
    return config_file


def goal_entity_names(domain):
    """Object/site names referenced by the task's own BDDL goal predicates (the only names
    posttrain_context.produce() ever looks up), independent of how many other objects/distractors
    the perturbation added to the scene."""
    goals = domain.parsed_problem["goal_state"]
    return sorted({name for goal in goals for name in goal[1:]})


def libero_plus_task_texts(task, tasks_table):
    """(canonical_instruction, display_text) for a LIBERO-Plus `benchmark.get_task(i)` result.

    LIBERO-Plus's task *file names* always extend one of the 40 original names with a
    perturbation suffix (e.g. `pick_up_the_alphabet_soup_and_place_it_in_the_basket_table_15`),
    so the canonical base is recovered by matching `task.name` against the 40 canonical file
    names (`ladder_text.TASKS` keys with spaces -> underscores) as a `_`-delimited prefix -- this
    works for all 7 perturbation dimensions, unlike matching on the instruction *text*, which
    breaks for language rewrites (no shared prefix at all; see display_text below).
    `canonical_instruction` is what Scene:/Progress: formatting needs (`ladder_text`'s per-task
    goal-order table and object-name overrides are keyed on it, not on the displayed wording).
    `display_text` is what the policy is actually shown: `task.language` itself for a language-
    rewrite task (LIBERO-Plus's own `grab_language_from_filename` reads the real rewritten
    sentence for these, marked by `_language_` in the file name -- including the fork's blank-
    instruction rewrites, which come back as an empty string here), else `canonical_instruction`
    (for every other dimension, `task.language` is the file name's own words including
    machine-generated suffix tokens like "table 15", which is not a real utterance).
    LIBERO-PRO's position/environment perturbations keep the file name unchanged, so
    `task.language` is already canonical and this function is not needed for them.
    """
    file_prefixes = {instr.replace(" ", "_"): instr for instr in tasks_table}
    # LIBERO-10 file names carry a scene prefix the instruction does not have
    # (LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket_view_...).
    import re
    scene = re.match(r"[A-Z][A-Z_]*_SCENE[0-9]+_", task.name)
    base = task.name[scene.end():] if scene else task.name
    matches = [canon for prefix, canon in file_prefixes.items()
               if base == prefix or base.startswith(prefix + "_")]
    if not matches:
        raise ValueError("Cannot recover a canonical task for: " + task.name)
    canonical = max(matches, key=len)
    display = task.language if "_language_" in task.name else canonical
    return canonical, display


def alias_renamed_table_regions(ladder_text_module, canonical_instruction, annotation):
    """LIBERO-PRO's environment perturbation replaces the main table, and a goal region on the table is renamed
    with it (main_table_stove_front_region -> living_room_table_stove_front_region). ladder_text's scene facts
    are keyed on the canonical task's entity names, so a missing main_table_* goal region is aliased to the
    perturbed scene's single region with the same suffix on another table: the fact is then computed from the
    perturbed scene's own region. No-op for every cell whose goal regions all exist (every other cell).
    2026-10-26 (code bundle v6): the 3-D positions (world_xyz, read by the A1 action hint) are aliased by the same
    rule; the image positions, and so every L4/L5 text, are unchanged."""
    uv = (annotation or {}).get('policy_uv')
    task = getattr(ladder_text_module, 'TASKS', {}).get(canonical_instruction)
    if not isinstance(uv, dict) or not task:
        return annotation
    missing = [e for goal in task[3] if len(goal) == 3 for e in goal[1:] if e.startswith('main_table_') and e not in uv]
    if not missing:
        return annotation
    uv = dict(uv)
    xyz = annotation.get('world_xyz')
    xyz = dict(xyz) if isinstance(xyz, dict) else None
    for entity in missing:
        suffix = entity[len('main_table'):]
        candidates = [k for k in uv if k.endswith(suffix) and k[:-len(suffix)].endswith('table')]
        if len(candidates) == 1:
            uv[entity] = uv[candidates[0]]
            if xyz is not None and candidates[0] in xyz:
                xyz[entity] = xyz[candidates[0]]
    aliased = dict(annotation, policy_uv=uv)
    if xyz is not None:
        aliased['world_xyz'] = xyz
    return aliased


def render_with_display_text(ladder_text_module, level, canonical_instruction, display_text, annotation):
    """ladder_text.render(level, canonical_instruction, annotation) with the leading instruction
    text swapped for `display_text` afterward -- see libero_plus_task_texts for why the two
    differ. A no-op splice when display_text == canonical_instruction (every cell except a
    LIBERO-Plus Language Instructions one)."""
    annotation = alias_renamed_table_regions(ladder_text_module, canonical_instruction, annotation)
    rendered = ladder_text_module.render(level, canonical_instruction, annotation)
    if display_text == canonical_instruction:
        return rendered
    if not rendered.startswith(canonical_instruction):
        raise ValueError("Unexpected render() output shape: " + rendered[:80])
    return display_text + rendered[len(canonical_instruction):]


def vocab_check(domain, vocab=None):
    """(ok, unknown_names) for the task's goal-referenced entities against the training vocabulary.
    unknown names are exactly what the task instructions ask to flag: a perturbation that renamed
    (rather than merely repositioned, retextured or added distractors around) a goal object."""
    vocab = vocab if vocab is not None else training_vocab()
    names = goal_entity_names(domain)
    unknown = [n for n in names if n not in vocab]
    return (len(unknown) == 0), unknown
