#!/usr/bin/env python3
"""Served-pipeline check fixture for a RoboCasa365 content-condition eval bundle (2026-11-03, Context-for-VLA). Policy runtime python.

The content bundles kept the W1 fixture (prompts of I / I+M / I+P / I+PM / N, expectations at max_token_len 152 only),
so their policy servers fail w1_policy_check (KeyError on the run's condition; no expectations for 160 / 168). This
builds the fixture with the content training code's own w1_policy_check.build_fixture, unchanged, over the same rows
of the W1 base release as before, with two additions: the content conditions of that code (CASA_CONTENT_CONDITIONS)
join CONDITIONS for the build, their prompts read from the content release; and expectations per max_token_len.
The two releases must be row-aligned (identical state.npy, actions.npy, episodes.json), checked before building.
usage: build_content_fixture.py TRAIN_W1_CODE BASE_RELEASE CONTENT_RELEASE NORM_ROOT OUT_STEM LENS OPENPI_ROOT
"""
import argparse
import hashlib
import json
import pathlib
import sys

code, base_rel, content_rel, norm_root, out, lens, openpi = sys.argv[1:8]
root = pathlib.Path(openpi).resolve()
for extra in (root / 'packages/openpi-client/src', root / 'src', pathlib.Path(code)):
    sys.path.insert(0, str(extra))
import w1_data as wd  # noqa: E402
import w1_policy_check as pc  # noqa: E402

base_rel, content_rel = pathlib.Path(base_rel), pathlib.Path(content_rel)
for name in ('state.npy', 'actions.npy', 'episodes.json'):
    shas = [hashlib.sha256((d / name).read_bytes()).hexdigest() for d in (base_rel, content_rel)]
    if shas[0] != shas[1]:
        raise SystemExit('releases not row-aligned: %s differs (%s vs %s)' % (name, shas[0][:12], shas[1][:12]))
manifest = json.loads((base_rel / 'manifest.json').read_text())
data = pathlib.Path(manifest.get('data_root') or base_rel)
content_conditions = tuple(wd.CASA_CONTENT_CONDITIONS)
CONTENT = wd.EnvRelease(content_rel, 'robocasa', data)
_Base = wd.EnvRelease


class Composite(_Base):
    def prompts(self, condition):
        if wd.canonical_condition(condition) in content_conditions:
            return CONTENT.prompts(condition)
        return _Base.prompts(self, condition)


wd.EnvRelease = Composite
wd.CONDITIONS = tuple(wd.CONDITIONS) + content_conditions
a = argparse.Namespace(envs=['robocasa'], max_token_lens=lens, robocasa_release=base_rel, robocasa_data=data,
                       norm_root=pathlib.Path(norm_root), subset='d100', rows=6, out=pathlib.Path(out))
result = pc.build_fixture(a)
result.update(conditions=list(wd.CONDITIONS), content_conditions=list(content_conditions), lengths=lens,
              base_release=str(base_rel), content_release=str(content_rel), data_root=str(data),
              train_code=code, norm_root=norm_root)
print(json.dumps(result))
