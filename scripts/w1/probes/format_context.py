"""Lossless, inference-only surface-format candidates; no simulator or policy access.

The instruction stays outside the payload and is byte-identical across arms.
JSON and Python carry the same two strings, so Python syntax adds no actions,
plans, object identities, inferred predicates or extra observations. The Python
arm is text for the VLA, never executable robot code. Typed fact decomposition
is a different intervention and is deliberately absent from this first probe.
This module does not install a hook into any frozen runner or enqueue work.
"""
import ast
import hashlib
import json
from dataclasses import dataclass


ARMS = ("native", "structured-json", "code-python")


@dataclass(frozen=True)
class Context:
    instruction: str
    progress: str
    memory: str

    def __post_init__(self):
        for value in (self.instruction, self.progress, self.memory):
            if not isinstance(value, str) or "\n" in value or "\r" in value:
                raise ValueError("This probe requires the original single-line string fields")

    def digest(self):
        raw = json.dumps([self.instruction, self.progress, self.memory], ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()


def render(context, arm):
    if arm == "native":
        return f"{context.instruction}\nprogress: {context.progress}\nmemory: {context.memory}"
    payload = dict(progress=context.progress, memory=context.memory)
    if arm == "structured-json":
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    elif arm == "code-python":
        body = "context = " + repr(payload)
    else:
        raise ValueError(f"Unknown arm: {arm}")
    return context.instruction + "\n" + body


def parse(text, arm):
    instruction, body = text.split("\n", 1)
    if arm == "native":
        lines = body.split("\n")
        if len(lines) != 2 or not lines[0].startswith("progress: ") or not lines[1].startswith("memory: "):
            raise ValueError("Not an exact native context")
        return Context(instruction, lines[0][10:], lines[1][8:])
    if arm == "structured-json":
        def pairs(items):
            if len(items) != len(dict(items)):
                raise ValueError("Duplicate JSON key")
            return dict(items)
        payload = json.loads(body, object_pairs_hook=pairs)
    elif arm == "code-python":
        tree = ast.parse(body, mode="exec")
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assign):
            raise ValueError("Expected one declarative context assignment")
        assignment = tree.body[0]
        if len(assignment.targets) != 1 or not isinstance(assignment.targets[0], ast.Name) or assignment.targets[0].id != "context":
            raise ValueError("Unexpected assignment target")
        if not isinstance(assignment.value, ast.Dict):
            raise ValueError("Expected a literal dictionary")
        keys = [ast.literal_eval(key) for key in assignment.value.keys]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate Python key")
        payload = ast.literal_eval(assignment.value)
    else:
        raise ValueError(f"Unknown arm: {arm}")
    if not isinstance(payload, dict) or set(payload) != {"progress", "memory"}:
        raise ValueError("Added or missing context field")
    return Context(instruction, payload["progress"], payload["memory"])


def audit(context, counter=None, limit=None):
    """Check all arms together; an overflow never falls back to another arm.

    counter must be the exact frozen model tokenizer/preprocessing path. Without
    it this is only a semantic check, explicitly not a submission-ready receipt.
    """
    if (counter is None) != (limit is None):
        raise ValueError("Supply both the model counter and its frozen limit")
    arms = {}
    for arm in ARMS:
        text = render(context, arm)
        if parse(text, arm) != context:
            raise ValueError(f"Round-trip mismatch: {arm}")
        count = counter(text) if counter is not None else None
        arms[arm] = dict(text=text, tokens=count,
                         within_limit=count <= limit if count is not None else None,
                         sha256=hashlib.sha256(text.encode()).hexdigest())
    return dict(semantic_sha256=context.digest(), arms=arms, token_limit=limit,
                all_arms_fit=all(a["within_limit"] for a in arms.values()) if counter is not None else None,
                tokenizer_verified=counter is not None)
