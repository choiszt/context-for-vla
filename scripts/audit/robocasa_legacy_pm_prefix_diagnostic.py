#!/usr/bin/env python3
"""Five fixed, complete-prefix legacy-PM diagnostics; never a release producer.

Reuses w8rc_replay.Worker.episode unchanged. In-process, temporary observation
hooks copy the predicates actually returned by extract, post-observe tracker
state, and the actual fields() return used by the original comparator. No extra
extract/observe/state updates are made. Run one episode in a fresh process under
an external heavy lock and hard timeout, with the original EGL renderer.
Importing this module or running its CPU fixtures imports no simulator.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

VERSION = 'robocasa-legacy-pm-prefix-diagnostic-v1'
PREFIX_ENDS = dict(zip(('HeatKebabSandwich-' + n for n in
                       ('000001', '000055', '000163', '000310', '000420')),
                      (390, 447, 667, 768, 786)))
TARGETS = {eid: end - 2 for eid, end in PREFIX_ENDS.items()}
DIAGNOSTIC_SHA = '1e53bab4c1759b8ecb5c1bc28e37258729dbacc9b05f9adec2a982f4cd631ad6'
W1_PINS = {
    'episodes.json': '6c4f87e3e02794dba6be27bd610801e3368bf5c94574da727d70d3d3cc05194c',
    'manifest.json': 'acc15c32f5cd96b4ce1b1758d289c3ae7dde92b286fca97156b949c903565e17',
    'prompts-I+PM.json': '0ef9d827b42d97b9bff4683da9b8d65288d5993478d43d416820dee068a24f5e',
    'prompts-I+PM.npy': 'e61c191fb1965956e3181ff4bccfa6665c9459d2762cc891e0485b694063bbd6',
}
ORIGINAL_VERSION_KEYS = ('robocasa_context_sha256', 'robocasa_context_v23_sha256',
                         'w8rc_state_sha256', 'w8rc_text_sha256', 'robocasa_eval_sha256')


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def identity(path):
    s = Path(path).stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


class Inputs:
    def __init__(self):
        self.files = {}

    def bind(self, path, expected=None, load=False):
        path = Path(path).resolve()
        before = identity(path)
        raw = path.read_bytes() if load else None
        sha = hashlib.sha256(raw).hexdigest() if load else sha_file(path)
        if identity(path) != before or (expected is not None and sha != expected):
            raise ValueError('input identity/SHA mismatch: ' + str(path))
        prior = self.files.get(str(path))
        if prior and (prior['sha256'] != sha or prior['identity'] != before):
            raise ValueError('previously pinned input changed: ' + str(path))
        self.files[str(path)] = {'sha256': sha, 'identity': before}
        if load:
            return json.loads(gzip.decompress(raw) if path.suffix == '.gz' else raw)

    def unchanged(self):
        for path, entry in self.files.items():
            if identity(path) != entry['identity']:
                raise ValueError('input changed during diagnostic: ' + path)


def plain(value):
    """Copy numerical predicates immediately without mutating their return value."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError('nonfinite trace value')
        return value
    if isinstance(value, dict):
        if all(isinstance(k, str) for k in value):
            return {k: plain(v) for k, v in value.items()}
        return {'key_value_pairs': [[plain(k), plain(v)] for k, v in value.items()]}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, set):
        return sorted((plain(v) for v in value), key=lambda v: json.dumps(v, sort_keys=True))
    if hasattr(value, 'tolist'):
        return plain(value.tolist())
    if all(hasattr(value, k) for k in ('value', 'candidate', 'count', 'frames')):
        return {k: plain(getattr(value, k)) for k in ('value', 'candidate', 'count', 'frames')}
    raise TypeError('unsupported trace type: ' + type(value).__name__)


def stable_state(ctx):
    return {'objects': plain(ctx.obj),
            'fixtures': [{'reference': plain(key[0]), 'feature': plain(key[1]), 'state': plain(value)}
                         for key, value in ctx.fx.items()],
            'door_ext': plain(ctx.door_ext), 'door_armed': plain(ctx.door_armed),
            'events': plain([e for e in ctx.events if e['t'] == ctx.t]),
            'fixture_words': plain(ctx.spec.fx_lang), 'object_words': plain(ctx.spec.lang)}


class Capture:
    def __init__(self, end):
        self.end = end
        self.rows = {'v22': [], 'v23': []}
        self.active = {}

    def begin(self, label, ctx):
        frame = ctx.t + 1
        if label in self.active or frame != len(self.rows[label]) or not 0 <= frame <= self.end:
            raise ValueError('skipped/repeated/out-of-cap observation')
        self.active[label] = {'frame': frame, 'extract_calls': 0, 'fields_calls': 0}

    def extracted(self, label, row):
        target = self.active[label]
        target['extract_calls'] += 1
        if target['extract_calls'] != 1:
            raise ValueError('expected exactly one original extract call per observe')
        target['raw_predicates'] = plain(row)

    def observed(self, label, ctx, row):
        target = self.active.pop(label)
        if target['extract_calls'] != 1 or ctx.t != target['frame']:
            raise ValueError('missing extract or unexpected tracker clock')
        target['post_observe_predicates'] = plain(row)
        target['instruction'] = ctx.instruction
        target['stable'] = stable_state(ctx)
        self.rows[label].append(target)

    def fields(self, label, ctx, fields):
        if ctx.t < 0 or ctx.t >= len(self.rows[label]):
            raise ValueError('fields outside observed prefix')
        target = self.rows[label][ctx.t]
        copied = plain(fields)
        if target['fields_calls'] and target['fields'] != copied:
            raise ValueError('fields changed within one frame')
        target['fields_calls'] += 1
        target['fields'] = copied

    def complete(self):
        if self.active:
            raise ValueError('unfinished observe call')
        for rows in self.rows.values():
            if len(rows) != self.end + 1 or any(r['fields_calls'] != 1 for r in rows):
                raise ValueError('missing frames or comparator field calls')


@contextmanager
def hooked_contexts(worker, capture):
    """Restore original module attributes even when simulation or capture fails."""
    restore = []
    try:
        if worker.rc is worker.rc23:
            raise ValueError('v2.2 and v2.3 must be distinct modules')
        for label, module in (('v22', worker.rc), ('v23', worker.rc23)):
            base, extract = module.EpisodeContext, module.extract

            def make_class(base, label):
                class Traced(base):
                    def observe(self, env):
                        capture.begin(label, self)
                        row = super().observe(env)
                        capture.observed(label, self, row)
                        return row

                    def fields(self):
                        result = super().fields()
                        capture.fields(label, self, result)
                        return result
                return Traced

            def make_extract(original, label):
                def traced(*args, **kwargs):
                    result = original(*args, **kwargs)
                    capture.extracted(label, result)
                    return result
                return traced

            restore.append((module, base, extract))
            module.EpisodeContext, module.extract = make_class(base, label), make_extract(extract, label)
        yield
    finally:
        for module, base, extract in reversed(restore):
            module.EpisodeContext, module.extract = base, extract


def absolute_path(value):
    path = Path(value)
    if not path.is_absolute():
        raise ValueError('explicit input paths must be absolute')
    return path.resolve()


def prefix_args(eid, *, replay_code_dir, release, eval_code_dir, data_root):
    if eid not in PREFIX_ENDS:
        raise ValueError('episode not in the fixed five-prefix scope')
    return SimpleNamespace(code=str(absolute_path(eval_code_dir)),
                           release=str(absolute_path(release)),
                           data_root=str(absolute_path(data_root)),
                           replay_code_dir=str(absolute_path(replay_code_dir)),
                           max_frames=PREFIX_ENDS[eid] + 1, reuse_env=False,
                           verify_clean_rgb=False, renderer='egl')


def snapshot_paths(args):
    return {'replay': Path(args.replay_code_dir) / 'w8rc_replay.py',
            'v23': Path(args.replay_code_dir) / 'robocasa_context_v23.py',
            'state': Path(args.replay_code_dir) / 'w8rc_state.py',
            'text': Path(args.replay_code_dir) / 'w8rc_text.py',
            'v22': Path(args.code) / 'robocasa_context.py',
            'eval': Path(args.code) / 'robocasa_eval.py',
            'obs': Path(args.code) / 'robocasa_obs.py'}


def validate_loaded_modules(modules, paths):
    for key, expected in paths.items():
        if Path(modules[key].__file__).resolve() != expected:
            raise ValueError('loaded module outside explicit snapshot: ' + key)


@contextmanager
def hooked_dataset_inputs(worker, episode, sink):
    """Hash the actual decoded source returned to the unmodified restore path."""
    originals = {}
    expected_dir = (Path(worker.a.data_root) / episode['dataset']).resolve()
    try:
        for name in ('get_episode_states', 'get_episode_model_xml', 'get_episode_meta'):
            original = getattr(worker.LU, name)
            originals[name] = original

            def make(original, name):
                def traced(dataset_dir, index, *args, **kwargs):
                    if Path(dataset_dir).resolve() != expected_dir or int(index) != episode['lerobot_episode_index']:
                        raise ValueError('unexpected dataset identity requested by replay')
                    result = original(dataset_dir, index, *args, **kwargs)
                    if name == 'get_episode_states':
                        array = worker.np.ascontiguousarray(result)
                        if len(array) != episode['frames']:
                            raise ValueError('decoded state count differs from manifest')
                        raw = array.tobytes()
                        description = {'dtype': str(array.dtype), 'shape': list(array.shape)}
                    else:
                        raw = result.encode() if isinstance(result, str) else \
                            json.dumps(plain(result), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
                        description = {'encoding': 'utf-8' if isinstance(result, str) else 'canonical-json'}
                    bound = dict(description, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
                    prior = sink.setdefault(name, {'calls': 0, **bound})
                    if any(prior[k] != value for k, value in bound.items()):
                        raise ValueError('decoded source changed between restore/worker reads')
                    prior['calls'] += 1
                    return result
                return traced
            setattr(worker.LU, name, make(original, name))
        yield
        if set(sink) != set(originals):
            raise ValueError('restore did not consume every required source')
    finally:
        for name, original in originals.items():
            setattr(worker.LU, name, original)


def assemble(e, raw, fresh, capture, worker, reference, reference_sha):
    eid, end = e['episode_id'], PREFIX_ENDS[e['episode_id']]
    capture.complete()
    if fresh['frames'] != end + 1 or len(fresh['records']) != end + 1:
        raise ValueError('worker did not return the exact bounded prefix')
    observed_bad, diffs, trace = [], [], []
    for t in range(end + 1):
        v22, v23 = capture.rows['v22'][t], capture.rows['v23'][t]
        want_id = int(worker.pm_index[e['start'] + t])
        want = worker.pm_strings[want_id]
        fields = v22['fields']
        got = '%s\nprogress: %s\nmemory: %s' % (v22['instruction'], fields['progress'], fields['memory'])
        if want != got:
            observed_bad.append(t)
        oldrow, newrow = raw['records'][t], fresh['records'][t]
        changed = [k for k in ('obj', 'fx', 'px', 'fing', 'eef', 'ok', 'tg') if oldrow.get(k) != newrow.get(k)]
        oldtext = [raw['strings'][i] for i in oldrow['s']]
        newtext = [fresh['strings'][i] for i in newrow['s']]
        if oldtext != newtext:
            changed.append('resolved_v23_strings')
        if changed:
            diffs.append({'frame': t, 'fields': changed})
        trace.append({'frame': t, 'release_row': e['start'] + t, 'old_prompt_id': want_id,
                      'original_retained_bad_frame': t in raw['fields_mismatch_frames'],
                      'want_historical_W1': want, 'got_actual_v22': got, 'v22_matches_W1': want == got,
                      'v22': v22, 'v23': v23,
                      'original_stable': {'obj': oldrow['obj'], 'fx': oldrow['fx'], 'px': oldrow['px']},
                      'original_v23_strings': oldtext, 'replayed_v23_strings': newtext,
                      'clean_reference_sha256': reference_sha,
                      'reference_rgb_hashes_only': {c: reference['frame_sha256_16'][c][t]
                                                     for c in reference['frame_sha256_16']}})
    if fresh['fields_match'] != '%d/%d' % (end + 1 - len(observed_bad), end + 1) \
            or fresh['fields_mismatch_frames'] != observed_bad[:50]:
        raise ValueError('captured actual want/got disagrees with original Worker comparator')
    return {'version': VERSION, 'result': 'diagnostic_complete', 'accepted_for_release': False,
            'training_labels_produced': False, 'complete_episode': False,
            'episode_id': eid, 'dataset': e['dataset'], 'lerobot_episode_index': e['lerobot_episode_index'],
            'prefix_end_inclusive': end, 'prefix_frames': end + 1, 'full_episode_frames': e['frames'],
            'renderer': 'egl', 'clean_reference_bound': True, 'clean_rgb_verified': False,
            'history_path': 'unmodified w8rc_replay.Worker.episode, every frame 0..prefix_end',
            'original_fields_match': raw['fields_match'],
            'original_retained_bad_frames': raw['fields_mismatch_frames'],
            'original_bad_frame_list_is_first_50_only': True,
            'new_mismatch_frames_in_prefix': observed_bad,
            'original_bad_frames_in_prefix_not_reproduced': [t for t in raw['fields_mismatch_frames']
                                                           if t <= end and t not in observed_bad],
            'original_raw_prefix_differences': diffs, 'original_versions': raw['versions'],
            'original_scene': raw.get('scene'), 'replayed_scene': fresh.get('scene'),
            'scene_metadata_equal': raw.get('scene') == fresh.get('scene'),
            'loaded_versions': fresh['versions'], 'replay_state_max_abs_diff': fresh['state_max_abs_diff'],
            'instruction_match': fresh['instruction_match'],
            'segmentation_rgb_unchanged_frame0': fresh['rgb_unchanged_after_seg'],
            'limitations': ['No publication or observability acceptance is performed.',
                            'Only five fixed prefixes; later mismatches remain outside scope.',
                            'Clean references are identity/hash bound; this script does not verify RGB.'],
            'trace': trace}


def run(args):
    root = absolute_path(args.root)
    eid = args.episode
    wk_args = prefix_args(eid, replay_code_dir=args.replay_code_dir, release=args.release,
                          eval_code_dir=args.eval_code_dir, data_root=args.data_root)
    end = PREFIX_ENDS[eid]
    if os.environ.get('MUJOCO_GL') != 'egl':
        raise ValueError('original EGL renderer required; no OSMesa fallback')
    output = Path(args.out).resolve()
    if output.exists() or not output.parent.is_dir() or output.suffixes[-2:] != ['.json', '.gz']:
        raise ValueError('new .json.gz diagnostic output with existing parent required')
    if not output.is_relative_to(root / 'logs') or output.is_relative_to(root / 'logs/w8-20261017'):
        raise ValueError('output must be a separate diagnostic under logs, not the replay tree')
    inputs = Inputs()
    inputs.bind(__file__, args.expected_script_sha256)
    diag_path = root / 'logs/robocasa-perception-20261027/heatkebab-diagnostic-v1/diagnostic.json'
    diag = inputs.bind(diag_path, DIAGNOSTIC_SHA, load=True)
    previous = next(d for d in diag['details'] if d['episode_id'] == eid)
    release = Path(wk_args.release)
    for name, expected in W1_PINS.items():
        inputs.bind(release / name, expected)
    eps = json.loads((release / 'episodes.json').read_text())
    e = next(e for e in eps if e['episode_id'] == eid)
    if e['frames'] <= end or e['task'] != 'HeatKebabSandwich' or e['role'] != 'train':
        raise ValueError('fixed diagnostic episode identity changed')
    raw = inputs.bind(root / previous['source_record'], previous['source_record_sha256'], load=True)
    if TARGETS[eid] not in raw['fields_mismatch_frames']:
        raise ValueError('target is not a retained original bad frame')
    for key in ('episode_id', 'task', 'start', 'frames', 'instruction', 'role'):
        if raw.get(key) != e.get(key):
            raise ValueError('raw/manifest identity mismatch: ' + key)
    if raw.get('mujoco_gl') != 'egl' or len(raw['records']) != e['frames'] or raw.get('error'):
        raise ValueError('original record is not the complete original EGL record')
    expected_modules = snapshot_paths(wk_args)
    inputs.bind(expected_modules['replay'], args.expected_replay_sha256)
    original_sources = dict(zip(('v22', 'v23', 'state', 'text', 'eval'), ORIGINAL_VERSION_KEYS))
    for label, key in original_sources.items():
        if not raw['versions'].get(key):
            raise ValueError('missing original source identity: ' + key)
        inputs.bind(expected_modules[label], raw['versions'][key])
    inputs.bind(expected_modules['obs'])
    sys.path.insert(0, wk_args.replay_code_dir)
    import w8rc_replay as replay
    if Path(replay.__file__).resolve() != Path(wk_args.replay_code_dir) / 'w8rc_replay.py':
        raise ValueError('replay was not loaded from the explicit frozen snapshot')
    reference_path = root / 'datasets/w1-robocasa-rerender-20261011/records' / (eid + '.json')
    reference = inputs.bind(reference_path, load=True)
    reference_sha = inputs.files[str(reference_path.resolve())]['sha256']
    check = replay.CleanRGBCheck(e, reference_path)
    if check.sha != reference_sha or reference.get('renderer') != 'egl' or \
            any(reference.get(k) != e.get(k) for k in ('dataset', 'lerobot_episode_index', 'role')):
        raise ValueError('clean reference identity/renderer mismatch')
    rendered_path = reference_path.parent.parent / 'rendered-episodes.json'
    rendered = inputs.bind(rendered_path, load=True)
    matches = [r for r in rendered if r['episode_id'] == eid]
    if len(matches) != 1 or matches[0]['record_sha256'] != reference_sha:
        raise ValueError('clean reference SHA not bound by rendered episode index')
    worker = replay.Worker(wk_args)
    try:
        for key in ORIGINAL_VERSION_KEYS:
            if not raw['versions'].get(key) or worker.versions.get(key) != raw['versions'][key]:
                raise ValueError('loaded original source mismatch: ' + key)
        modules = {'replay': replay, 'v22': worker.rc, 'v23': worker.rc23, 'state': worker.st,
                   'text': worker.tx, 'eval': worker.rce, 'obs': worker.ro, 'lerobot_utils': worker.LU}
        validate_loaded_modules(modules, expected_modules)
        for module in modules.values():
            inputs.bind(module.__file__)
        capture = Capture(end)
        decoded_inputs = {}
        with hooked_contexts(worker, capture), hooked_dataset_inputs(worker, e, decoded_inputs):
            fresh = worker.episode(e)
        report = assemble(e, raw, fresh, capture, worker, reference, reference_sha)
        report.update(inputs=inputs.files, source_module_paths={k: str(Path(m.__file__).resolve())
                                                               for k, m in modules.items()},
                      at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      decoded_dataset_inputs=decoded_inputs,
                      host=fresh['host'], renderer_identity=fresh['renderer'], replay_error=fresh.get('error'))
        inputs.unchanged()
        # Output cannot be mistaken for a raw replay or a published label manifest.
        payload = gzip.compress(json.dumps(report, separators=(',', ':'), allow_nan=False).encode(), mtime=0)
        with output.open('xb') as f:
            f.write(payload)
        print(json.dumps({'result': report['result'], 'accepted_for_release': False,
                          'episode_id': eid, 'prefix_frames': end + 1,
                          'mismatches': len(report['new_mismatch_frames_in_prefix']),
                          'output': str(output), 'sha256': hashlib.sha256(payload).hexdigest()}))
    finally:
        worker.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True)
    p.add_argument('--replay-code-dir', required=True, help='absolute frozen {CODE}/w8 directory')
    p.add_argument('--release', required=True, help='absolute verified local {LOCAL}/release; four W1 files')
    p.add_argument('--eval-code-dir', required=True, help='absolute frozen {CODE}/bundle directory')
    p.add_argument('--data-root', required=True, help='absolute target/composite extras root')
    p.add_argument('--episode', required=True, choices=sorted(PREFIX_ENDS))
    p.add_argument('--out', required=True)
    p.add_argument('--expected-script-sha256', required=True)
    p.add_argument('--expected-replay-sha256', required=True)
    a = p.parse_args(argv)
    for value in (a.expected_script_sha256, a.expected_replay_sha256):
        if len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            p.error('source pins must be 64 lowercase hex digits')
    run(a)


if __name__ == '__main__':
    main()
