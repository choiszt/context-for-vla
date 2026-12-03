#!/usr/bin/env python3
"""Fail-fast checks for datasets/w2-robomme-text-20260929 (Context-for-VLA, 2026-09-29).

Reuses scripts/w1/w1_checks.py and w1_data.py UNMODIFIED (imported, never edited):
  - the 5 original conditions (I/I+M/I+P/I+PM/N) are checked with w1_checks.check_release(..., conditions=
    w1_data.CONDITIONS) exactly as the training job checks the w1 release itself, run against w2's own copies
    of those tables (byte-identical to w1's, verified separately by build_w2_robomme_release.py's sha256
    comparison at build time);
  - the alignment sample is checked with w1_checks.check_alignment_sample(..., conditions=<any list>), which is
    already generic over the condition list -- no changes needed there either.
The one thing that needs a new, small subclass is w1_data.EnvRelease.prompts(): it resolves a condition name to
prompts-<cond>.{json,npy} through canonical_condition(), which only recognises the 5 original names/slugs.
W2Release below overrides just that method to also resolve the 7 new condition names (falling back to the
parent implementation for the 5 original ones, so their behaviour is byte-for-byte the original).

New-condition checks not covered by check_release's original template-shape logic (its `expect` map only knows
I/I+M/I+P/I+PM/N): token bound <= runtime_max_token_len, D0/D25/D50/D100 length within +-1 of dose_template's
target, D100 content == I+PM content, D0<=D25<=D50<=D100 rank nesting, progress=none at every episode's first
frame for D0/D25/D50/D100, I+PM-KV <-> I+PM mutual convertibility, and the C+PM length guard never leaves a
prompt over the limit.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PM_RE = re.compile(r"^(.*)\nprogress: (.*)\nmemory: (.*)$", re.S)


class CheckError(RuntimeError):
    pass


def require(cond, msg):
    if not cond:
        raise CheckError(msg)


def make_w2_release_class(wd):
    class W2Release(wd.EnvRelease):
        """EnvRelease with prompts()/prompt_paths() also resolving the wave-2 condition names, used only by
        this file's own checks and by w1_checks.check_alignment_sample (generic, unmodified)."""

        def prompt_paths(self, condition):
            if condition in NEW_CONDITIONS:
                p = self.dir / ("prompts-%s.json" % condition)
                n = self.dir / ("prompts-%s.npy" % condition)
                if p.is_file() and n.is_file():
                    return p, n
                raise FileNotFoundError("No prompt table for %s in %s" % (condition, self.dir))
            return super().prompt_paths(condition)

        def prompts(self, condition):
            if condition in NEW_CONDITIONS:
                if condition not in self._prompts:
                    import json as _json

                    import numpy as _np
                    p, n = self.prompt_paths(condition)
                    self._prompts[condition] = (_json.loads(p.read_text()), _np.load(n, mmap_mode="r"))
                return self._prompts[condition]
            return super().prompts(condition)

    return W2Release


NEW_CONDITIONS = ("D0", "D25", "D50", "D100", "C", "C+PM", "I+PM-KV")


def check_new_conditions(release, rc, sp, manifest, limit, sample_frames=3000, seed=20260929):
    import numpy as np
    out = {}
    episodes = release.episodes
    dose_template = manifest["dose_template"]

    # token bound: every new condition's recounted length is <= limit (the pin truncates silently otherwise)
    for cond in NEW_CONDITIONS:
        strings, index = release.prompts(cond)
        require(index.shape[0] == release.frames, "%s prompts-%s.npy length %s != %d frames"
                % (release.env, cond, index.shape, release.frames))
        counts = np.asarray([_tok(sp, s) for s in strings])
        out.setdefault("tokens", {})[cond] = {"max": int(counts.max()), "unique_strings": len(strings)}
        require(int(counts.max()) <= limit, "%s %s has a %d-token prompt > %d" % (release.env, cond, int(counts.max()), limit))

    rng = np.random.default_rng(seed)
    rows = sorted(set(int(r) for r in rng.integers(0, release.frames, size=min(sample_frames, release.frames)))
                 | {int(e["start"]) for e in episodes} | {int(e["end"]) - 1 for e in episodes})

    tables = {c: release.prompts(c) for c in NEW_CONDITIONS}
    ipm_strings, ipm_index = release.prompts("I+PM")
    first_rows = {int(e["start"]) for e in episodes}

    nest_bad, d100_bad, len_bad, kv_bad, guard_bad, firstframe_bad = [], [], [], [], [], []
    for row in rows:
        ei = release.episode_index_of_row(row)
        e = episodes[ei]
        task = e["task"]
        spec = dose_template[task]
        pm = PM_RE.match(ipm_strings[int(ipm_index[row])])
        instr, progress, memory = pm.group(1), pm.group(2), pm.group(3)

        rendered = {}
        for pct in (0, 25, 50, 100):
            cond = "D%d" % pct
            strings, index = tables[cond]
            text = strings[int(index[row])]
            rendered[pct] = text
            n = _tok(sp, text)
            if abs(n - spec["target_tokens"]) > 1:
                len_bad.append((task, e["episode_id"], row, cond, n, spec["target_tokens"]))
        d100_p = rc.dose_render_field(progress, task, "progress", e["episode_id"], 100, spec["universe"]["progress"])
        d100_m = ("none" if task in rc._ALWAYS_NONE_MEMORY else
                  rc.dose_render_field(memory, task, "memory", e["episode_id"], 100, spec["universe"]["memory"]))
        if d100_p != progress or d100_m != memory:
            d100_bad.append((task, e["episode_id"], row))
        for lo, hi in ((0, 25), (25, 50), (50, 100)):
            for kind, ukey in (("progress", "progress"), ("memory", "memory")):
                text = progress if kind == "progress" else memory
                a = rc.dose_render_field(text, task, kind, e["episode_id"], lo, spec["universe"][ukey])
                b = rc.dose_render_field(text, task, kind, e["episode_id"], hi, spec["universe"][ukey])
                ai = rc.split_items(a, task, kind) if a != "none" else []
                bi = rc.split_items(b, task, kind) if b != "none" else []
                for x, y in zip(ai, bi):
                    if x != rc.MISSING and x != y:
                        nest_bad.append((task, e["episode_id"], row, lo, hi, kind))
        if row in first_rows:
            # D<pct> shares I+PM's template ("instr\nprogress: ..\nmemory: .."); at an episode's first frame
            # nothing has happened yet, so progress must start with the word "none" (the fully-withheld item
            # list is also empty at frame 0, since T(frame 0) is empty regardless of dose/eligibility).
            for pct in (0, 25, 50, 100):
                mm = PM_RE.match(rendered[pct])
                if mm is None or not (mm.group(2) == "none" or mm.group(2).startswith("none ")):
                    firstframe_bad.append((task, e["episode_id"], row, pct, rendered[pct][:80]))

        kv_strings, kv_index = tables["I+PM-KV"]
        kv_text = kv_strings[int(kv_index[row])]
        back = rc.kv_parse(kv_text)
        if back != (instr, progress, memory):
            kv_bad.append((task, e["episode_id"], row))

        cpm_strings, cpm_index = tables["C+PM"]
        cpm_text = cpm_strings[int(cpm_index[row])]
        if _tok(sp, cpm_text) > limit:
            guard_bad.append((task, e["episode_id"], row, _tok(sp, cpm_text)))

    require(not len_bad, "%s: %d dose rows below target by >1 token, e.g. %s" % (release.env, len(len_bad), len_bad[:3]))
    require(not d100_bad, "%s: %d rows where D100 content != I+PM content, e.g. %s" % (release.env, len(d100_bad), d100_bad[:3]))
    require(not nest_bad, "%s: %d dose-nesting violations, e.g. %s" % (release.env, len(nest_bad), nest_bad[:3]))
    require(not kv_bad, "%s: %d I+PM-KV rows do not round-trip to I+PM's content, e.g. %s" % (release.env, len(kv_bad), kv_bad[:3]))
    require(not guard_bad, "%s: %d C+PM rows exceed the runtime limit despite the guard, e.g. %s" % (release.env, len(guard_bad), guard_bad[:3]))
    require(not firstframe_bad, "%s: %d dose rows at an episode's first frame have non-'none' progress, e.g. %s"
            % (release.env, len(firstframe_bad), firstframe_bad[:3]))
    out.update(rows_checked=len(rows), nesting_ok=True, d100_matches_ipm=True, kv_roundtrip_ok=True,
               guard_within_limit=True, dose_length_ok=True)
    return out


def _tok(sp, text):
    cleaned = text.strip().replace("_", " ").replace("\n", " ")
    return len(sp.encode(cleaned, add_bos=True)) + len(sp.encode("\n"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=None, help="default: manifest.data_root")
    ap.add_argument("--w1-code-dir", type=Path, required=True, help="scripts/w1 (for w1_data.py / w1_checks.py, unmodified)")
    ap.add_argument("--context-dir", type=Path, required=True, help="dir holding robomme_context.py")
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--subset", default="d100")
    ap.add_argument("--limit", type=int, default=120, help="RUNTIME_MAX_TOKEN_LEN")
    ap.add_argument("--no-files", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(a.w1_code_dir))
    sys.path.insert(0, str(a.context_dir))
    import w1_checks as wc
    import w1_data as wd

    import robomme_context as rc
    import sentencepiece
    sp = sentencepiece.SentencePieceProcessor(model_file=str(a.tokenizer))

    manifest = json.loads((a.release / "manifest.json").read_text())
    data_root = a.data_root or Path(manifest.get("data_root") or a.release)
    W2Release = make_w2_release_class(wd)
    release = W2Release(a.release, "robomme", data_root)

    print("=== old conditions (w1_checks.check_release, UNMODIFIED, conditions=wd.CONDITIONS) ===")
    old = wc.check_release(release, a.subset, sp, conditions=wd.CONDITIONS, check_files=not a.no_files)
    print(json.dumps({k: v for k, v in old.items() if k != "alignment"}, indent=1, default=str))

    print("=== new conditions ===")
    new = check_new_conditions(release, rc, sp, manifest, a.limit)
    print(json.dumps(new, indent=1, default=str))

    print("=== alignment sample, new conditions (w1_checks.check_alignment_sample, UNMODIFIED) ===")
    align = wc.check_alignment_sample(release, conditions=NEW_CONDITIONS, decode_images=not a.no_files)
    print(json.dumps(align, indent=1, default=str))

    print("W2_RELEASE_CHECK_PASS %s %s" % (release.env, manifest.get("release")))


if __name__ == "__main__":
    main()
