"""Labels of a RoboMME episode prefix, with the source frame of every field (Context-for-VLA). The entry point for the observability audit
(scripts/audit/observability_audit.py): the release builder and the eval overlay produce exactly these texts.

  episode_labels(scene, records, instruction, task, conditions=None, upto=None, pads=None)
    -> [{'frame': k, 'texts': {condition: prompt}, 'sources': {condition: {line: [frame, ...]}}} for k in 0..upto]

records = the frame records of one episode in order (the replay output 'records'; the eval overlay builds the same
record from the live env with w8_state.frame_record). Only records[0..upto] are read, so the labels of a truncated
episode are a prefix of the full episode's labels by construction (check 1). Sources (check 2 asks which observations a
label may depend on):
  I+St / I+St-xy / I+Disp* / G-ord   every line from frame k only (visibility from frame k's segmentation; the
                                     subgoal and its grounding from frame k's benchmark state)
  I+Plan                             frame k (the current subgoal index) + the task list (the instruction's plan)
  I+Mot                              frame k, the previous frame, the frame the subgoal began, the frames the remembered
                                     values came from (target object last seen, phase starts, latches, gripper events)
                                     -- w8_motion.Tracker.provenance
  I-fact1k                           no frame (a fixed per-task block of facts that are true in every frame)
    combined contents (C012567 ...)    each line as its single-content condition; progress / memory are the causal
                                       tracker's fields at frame k (robomme_context)
"""
from __future__ import annotations

import os as _cvla_os  # release mirror: internal paths come from the environment (see README)
CVLA_ROOT = _cvla_os.environ.get('CVLA_ROOT', '/path/to/context-for-vla')
import w8_motion
import w8_text as wt

STATE_LINES = {"I+St": ("status", "layout", "robot"), "I+St-xy": ("status", "layout", "robot")}


PADS = ("$CVLA_ROOT/datasets/w7l-robomme-text-20261016/w7l-tables/pad-1k.json").replace("$CVLA_ROOT", CVLA_ROOT)


def episode_labels(scene, records, instruction, task, conditions=None, upto=None, pads=None):
    conds = tuple(conditions or wt.W8_CONDITIONS)
    if "I-fact1k" in conds and pads is None:
        import json
        with open(PADS) as fh:
            pads = json.load(fh)["blocks"]
    n = len(records) if upto is None else min(len(records), int(upto) + 1)
    prefix = records[:n]
    mot = (w8_motion.episode_texts(scene, prefix, provenance=True)
           if any(c in wt.MOTION_CONDITIONS for c in conds) else None)
    out = []
    for k, f in enumerate(prefix):
        texts, sources = {}, {}
        for c in conds:
            if c == "I-fact1k":
                texts[c] = wt.w8_prompt(c, instruction, pads=pads, task=task)
                sources[c] = {"facts": []}
                continue
            if c == "I+Mot":
                texts[c] = wt.w8_prompt(c, instruction, motion=mot[k][0])
                sources[c] = {"motion": list(mot[k][2]["source_frames"])}
                continue
            texts[c] = wt.w8_prompt(c, instruction, scene, f,
                                    motion=mot[k][0] if c in wt.MOTION_CONDITIONS else None)
            _, lines = wt.split_lines(c, texts[c])
            sources[c] = {line: (list(mot[k][2]["source_frames"]) if line == "motion" else [k]) for line in lines}
        out.append({"frame": k, "texts": texts, "sources": sources})
    return out
