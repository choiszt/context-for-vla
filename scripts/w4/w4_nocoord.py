"""RoboMME memory without image coordinates: conditions I+PM-nc and I+M-nc (Context-for-VLA, 2026-10-03).

The W1 RoboMME memory field refers to objects by their current pixel position in the 256x256 front image,
"<row, col>" (robomme_context.FrontCamera / EpisodeContext._at). The nocoord variant keeps every word of the
memory field except those coordinate phrases. It is a pure text transform of the (progress, memory) strings
robomme_context.EpisodeContext.fields() returns, applied identically

  offline  build_w4_nocoord_release.py: to the (instruction, progress, memory) of every row of the published
           w1-robomme-20260929 I+PM table (the generator's own output for that frame), and
  online   robomme_context.render_prompt(<nc condition>, ...) in the eval runner (eval overlay,
           scripts/w4/eval_overlay/robomme_context.py imports this module), on the live fields() of the episode.

Coordinate phrases (all formats of the published release, checked on every row by the release builder):
  "... hidden under the container now at <r, c>"          -> "... hidden under the container"      (4 unmask tasks)
  "highlighted cubes: blue cube at <r, c>, ..."            -> "highlighted cubes: blue cube, ..."    (PickHighlight)
  "the red cube picked up in the video is now at <r, c>"   -> "the red cube picked up in the video"  (VideoRepick)
  "placed the cube on the target now at <r, c>"            -> "placed the cube on the target"        (VideoPlace*)
  "picked up the peg now at <r, c> by grasping the near end" -> "picked up the peg by grasping the near end"
                                                                                                   (InsertPeg)
Every other word, the item order and separators, and the progress line are unchanged; "none" stays "none".
Progress never carries coordinates (checked on the whole release).

Standard library only: imported by the policy runtime (training checks, release builder) and by the RoboMME
simulator runtime (eval runner).
"""
from __future__ import annotations

import hashlib
import re

VERSION = "w4-robomme-nocoord-v1"
NONE = "none"
# condition -> (path-safe slug, the W1 condition it is derived from, the field lines it carries, in order)
NOCOORD = {
    "I+PM-nc": {"slug": "IPMnc", "base": "I+PM", "fields": ["progress", "memory"]},
    "I+M-nc": {"slug": "IMnc", "base": "I+M", "fields": ["memory"]},
}
NOCOORD_CONDITIONS = tuple(NOCOORD)
SLUGS = {c: v["slug"] for c, v in NOCOORD.items()}
FIELDS = {c: list(v["fields"]) for c, v in NOCOORD.items()}
# " is now at <r, c>" (VideoRepick), " now at <r, c>" (unmask, VideoPlace*, InsertPeg), " at <r, c>" (PickHighlight)
COORD_PHRASE = re.compile(r"(?: is)? (?:now )?at <-?\d+, -?\d+>")
ANY_COORD = re.compile(r"<-?\d+, -?\d+>")


class NocoordError(ValueError):
    pass


def nocoord_memory(memory: str) -> str:
    """Memory field without its image-coordinate phrases (see the module docstring)."""
    if memory is None:
        raise NocoordError("memory is None")
    out = COORD_PHRASE.sub("", memory)
    if ANY_COORD.search(out) or "<" in out or ">" in out:
        raise NocoordError("coordinate left after the nocoord rewrite: %r" % (out[:200],))
    return out


def nocoord_prompt(condition: str, instruction: str, progress: str, memory: str) -> str:
    """The nc condition's prompt from the generator's (instruction, progress, memory), as the runner renders it."""
    if condition == "I+PM-nc":
        return "%s\nprogress: %s\nmemory: %s" % (instruction, progress, nocoord_memory(memory))
    if condition == "I+M-nc":
        return "%s\nmemory: %s" % (instruction, nocoord_memory(memory))
    raise NocoordError("not a nocoord condition: %r" % (condition,))


def split_pm(text: str):
    """'<instruction>\\nprogress: <p>\\nmemory: <m>' (the W1 I+PM template) -> (instruction, progress, memory)."""
    lines = text.split("\n")
    if len(lines) != 3 or not lines[1].startswith("progress: ") or not lines[2].startswith("memory: "):
        raise NocoordError("not an I+PM prompt: %r" % (text[:200],))
    return lines[0], lines[1][len("progress: "):], lines[2][len("memory: "):]


def split_m(text: str):
    """'<instruction>\\nmemory: <m>' (the W1 I+M template) -> (instruction, memory)."""
    lines = text.split("\n")
    if len(lines) != 2 or not lines[1].startswith("memory: "):
        raise NocoordError("not an I+M prompt: %r" % (text[:200],))
    return lines[0], lines[1][len("memory: "):]


def fields_of(condition: str, text: str) -> dict:
    """Parse an nc prompt back into its lines (used by checks; the server parses with w1_data.split_prompt)."""
    lines = text.split("\n")
    want = NOCOORD[condition]["fields"]
    if len(lines) != 1 + len(want):
        raise NocoordError("%s prompt has %d lines: %r" % (condition, len(lines), text[:200]))
    out = {"instruction": lines[0]}
    for field, line in zip(want, lines[1:]):
        if not line.startswith(field + ": "):
            raise NocoordError("%s line %r does not start with %r" % (condition, line[:60], field + ": "))
        out[field] = line[len(field) + 2:]
    if ANY_COORD.search(text):
        raise NocoordError("%s prompt carries a coordinate: %r" % (condition, text[:200]))
    return out


def module_sha256() -> str:
    with open(__file__, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
