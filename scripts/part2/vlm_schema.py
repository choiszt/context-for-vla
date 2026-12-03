#!/usr/bin/env python3
"""Part 2 VLM perception schema.

The VLM reads one camera mosaic (main camera on top, wrist camera below; scripts/part2/vlm_frames.py) and reports what
it sees now -- no history, no memory of its own. The harness gives it the task's object vocabulary (the categories the
task involves, e.g. 'red cube', 'container', 'button'; never positions, counts or which object is hidden where) and
turns the reports of successive calls into progress and memory text. The same prompt is used zero-shot and after
fine-tuning; the fine-tuning target is target_json() of the frame's simulator labels.

Output (JSON only):
  {"objects": [{"label": <a vocabulary entry>, "point": [x, y] | null, "held": true, "pressed": bool,
                "highlighted": true}, ...]}
  one entry per visible instance (several entries can share a label); 'point' is the centre of the object's reference
  point in the TOP (main camera) panel in Qwen's convention, integers 0-1000 relative to the WHOLE mosaic (x to the right,
  y down), null when the object is visible only in the wrist camera; 'held' only when the gripper holds it; 'pressed'
  for every button; 'highlighted' only for a cube whose highlight disk is visible (RoboMME PickHighlight).
  LIBERO (v2; the same fields as RoboCasa365): "in": <a vocabulary entry> when the object is in or on that goal
  entity and both are visible; "state": "open" / "closed" / "partly open" or "on" / "off" for the entities the row's
  task-level 'fields' name (scripts/part2/vlm_frames.py). The prompt asks for them only when 'fields' does.
Target (fine-tuning): every object visible in either camera (segmentation >= 20 px), its point when visible in the main
camera, held / pressed / highlighted from the simulator; entries sorted by label, then x, then y (point-less last).
Hidden objects are never listed (observability: a target contains only what the current images show).
Standard library only (vLLM runtime, policy runtime).
"""
from __future__ import annotations

import json
import math
import re

VERSION = 'p2-perception-schema-v2'     # v2: LIBERO in / state (RoboMME prompts and targets unchanged)
MAX_TOKENS = 700

PROMPT = (
    "The image shows two camera views of a robot workspace at the same moment: the TOP half (y from 0 to 500) is the "
    "{main} camera, the BOTTOM half (y from 500 to 1000) is the wrist camera on the robot's gripper.\n"
    "Objects in this task: {vocab}.\n"
    "List every object from this list that you can see in either view; several objects can share a name, list each "
    "one. For each object give:\n"
    "- \"label\": its name from the list;\n"
    "- \"point\": [x, y], the centre of the object in the TOP half, integers from 0 to 1000 relative to the whole "
    "image (x to the right, y down); null if the object is visible only in the wrist camera;\n"
    "- \"held\": true if the robot's gripper is holding it (omit otherwise);\n"
    "{extra}"
    "Do not list an object you cannot see, for example a cube hidden under a container.\n"
    "Answer with JSON only, in the form {{\"objects\": [...]}}.")
EXTRA_BUTTON = "- for a button, \"pressed\": true if it is pressed down, false if not;\n"
EXTRA_HIGHLIGHT = "- for a cube, \"highlighted\": true if a highlight disk is shown under it (omit otherwise);\n"
EXTRA_IN = "- \"in\": the object or region from the list that it is in or on (omit otherwise);\n"
EXTRA_STATE = {'open': "- for the {label}, \"state\": \"open\", \"closed\" or \"partly open\";\n",
               'on': "- for the {label}, \"state\": \"on\" or \"off\";\n"}
PROMPT_NOVOCAB = (
    "The image shows two camera views of a robot workspace at the same moment: the TOP half (y from 0 to 500) is the "
    "{main} camera, the BOTTOM half (y from 500 to 1000) is the wrist camera on the robot's gripper.\n"
    "List every object on the table that the robot could manipulate or that marks a place (cubes, containers, buttons, "
    "targets, pegs, bowls, plates, drawers, ...), naming each by its colour and type, for example \"red cube\". For each "
    "object give:\n"
    "- \"label\": its name;\n"
    "- \"point\": [x, y], the centre of the object in the TOP half, integers from 0 to 1000 relative to the whole "
    "image (x to the right, y down); null if the object is visible only in the wrist camera;\n"
    "- \"held\": true if the robot's gripper is holding it (omit otherwise);\n"
    "{extra}"
    "Do not list an object you cannot see.\n"
    "Answer with JSON only, in the form {{\"objects\": [...]}}.")

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["objects"],
          "properties": {"objects": {"type": "array", "items": {
              "type": "object", "additionalProperties": False, "required": ["label", "point"],
              "properties": {"label": {"type": "string"},
                             "point": {"anyOf": [{"type": "null"},
                                                 {"type": "array", "items": {"type": "integer"},
                                                  "minItems": 2, "maxItems": 2}]},
                             "held": {"type": "boolean"}, "pressed": {"type": "boolean"},
                             "highlighted": {"type": "boolean"}, "in": {"type": "string"},
                             "state": {"type": "string"}}}}}}


def main_camera(row):
    return 'agentview' if row['env'] == 'LIB' else 'front'


def load_vocab(path):
    """{task: [labels]}: the fixed vocabulary of every task (scripts/part2/vlm_frames.py vocab: the union of the labels
    of all training demos of the task), so the vocabulary never tells which objects one episode has."""
    with open(path) as f:
        return json.load(f)['tasks']


def vocabulary(row, table=None):
    """The task's object categories, sorted, no counts: the task-level table when given, else the frame's own labels."""
    if table and row['task'] in table:
        return list(table[row['task']])
    return sorted({o['label'] for o in row['objects']})


def has_highlight(row):
    return row['env'] == 'MME' and row['task'] == 'PickHighlight'


def relation_extra(row):
    """LIBERO: the 'in' / 'state' lines the row's task-level fields call for (none for RoboMME)."""
    f = row.get('fields') or {}
    return ((EXTRA_IN if f.get('in') else '') +
            ''.join(EXTRA_STATE[kind].format(label=label) for label, kind in sorted((f.get('state') or {}).items())))


def prompt_text(row, vocab=True, table=None):
    labels = vocabulary(row, table)
    extra = (EXTRA_BUTTON if 'button' in labels else '') + (EXTRA_HIGHLIGHT if has_highlight(row) else '')
    if vocab:
        return PROMPT.format(main=main_camera(row), vocab='; '.join(labels), extra=extra + relation_extra(row))
    return PROMPT_NOVOCAB.format(main=main_camera(row), extra=extra)


# ------------------------------------------------------------------------------------------------- coordinates
def rc_to_xy(rc, layout):
    """[row, col] in the main panel (pixels) -> [x, y] in 0-1000 of the whole mosaic (pixel centres)."""
    w, h = layout['size']
    x0, y0 = layout['panels'][0]['box'][:2]
    return [int(round(1000.0 * (x0 + rc[1] + 0.5) / w)), int(round(1000.0 * (y0 + rc[0] + 0.5) / h))]


def xy_to_rc(xy, layout):
    """[x, y] in 0-1000 of the whole mosaic -> (row, col) floats in the main panel; None if not in the main panel."""
    w, h = layout['size']
    box = layout['panels'][0]['box']
    try:
        x, y = float(xy[0]), float(xy[1])
    except (TypeError, ValueError, IndexError):
        return None
    col, row = x * w / 1000.0 - 0.5 - box[0], y * h / 1000.0 - 0.5 - box[1]
    if not (-0.5 <= col <= box[2] - box[0] - 0.5 and -0.5 <= row <= box[3] - box[1] - 0.5):
        return None
    return row, col


# ------------------------------------------------------------------------------------------------- target
def target_entries(row):
    out = []
    for o in row['objects']:
        if not (o['vis'][0] or o['vis'][1]):
            continue                        # hidden: never in a target
        e = {'label': o['label'], 'point': rc_to_xy(o['rc'], row['layout']) if o['rc'] else None}
        if o['grasped']:
            e['held'] = True
        if o['kind'] == 'button':
            e['pressed'] = bool(row['state']['buttons'].get(o['key'], False))
        if o['key'] in row['state'].get('highlighted', []):
            e['highlighted'] = True
        if o.get('in'):
            e['in'] = o['in']
        if o.get('state'):
            e['state'] = o['state']
        out.append(e)
    out.sort(key=lambda e: (e['label'], e['point'] is None, (e['point'] or [0, 0])[0], (e['point'] or [0, 0])[1]))
    return out


def target_json(row):
    return json.dumps({'objects': target_entries(row)}, separators=(', ', ': '))


# ------------------------------------------------------------------------------------------------- parsing
def parse_output(text):
    """Model text -> list of entries (dicts), or None if no JSON object with 'objects' can be read."""
    if text is None:
        return None
    t = text.strip()
    if '</think>' in t:
        t = t.split('</think>')[-1]
    m = re.search(r'```(?:json)?\s*(.*?)```', t, re.S)
    if m:
        t = m.group(1)
    start = t.find('{')
    if start < 0:
        return None
    dec = json.JSONDecoder()
    for i in range(start, len(t)):
        if t[i] != '{':
            continue
        try:
            obj, _ = dec.raw_decode(t[i:])
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get('objects'), list):
            ents = []
            for e in obj['objects']:
                if not isinstance(e, dict) or not isinstance(e.get('label'), str):
                    continue
                p = e.get('point')
                if not (isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(v, (int, float)) and
                                                                            math.isfinite(v) for v in p)):
                    p = None
                ents.append({'label': e['label'].strip().lower(), 'point': p, 'held': bool(e.get('held', False)),
                             'pressed': e.get('pressed') if isinstance(e.get('pressed'), bool) else None,
                             'highlighted': bool(e.get('highlighted', False)),
                             'in': e['in'].strip().lower() if isinstance(e.get('in'), str) else None,
                             'state': e['state'].strip().lower() if isinstance(e.get('state'), str) else None})
            return ents
    return None
