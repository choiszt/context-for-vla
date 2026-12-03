#!/usr/bin/env python3
"""Audit legacy C5/C6 against aligned v2.3.1 replay, without simulation or mutations.

This is a *source audit*, not a release gate or a training launcher. Byte changes,
entity-preserving renames, observable content changes, source-rule violations and
unresolved cases are separate. Missing replay/aliases never mean a pass. A run is
affected only when a confirmed violation intersects its exact training selection
and a verified text-lineage binding; validation examples never imply retraining.

Requires numpy only for memory-mapping the released prompt index. Full scans on
the development host must be wrapped in flock /tmp/context-vla-heavy.lock.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime
import fnmatch
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

VERSION = 'robocasa-text-diff-v1'
FIELDS = ('progress', 'memory')
COND_FIELDS = {'I+P': ('progress',), 'I+M': ('memory',), 'I+PM': FIELDS}
ON_OBJECT = ('plate', 'board', 'tray', 'pancake', 'scale')
ON_FIXTURE = ('counter', 'stove', 'table', 'island', 'scale', 'burner')


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def file_identity(path):
    s = Path(path).stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def load_json(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if str(path).endswith('.gz') else data)


def identity(e):
    """Task-local IDs alone do not identify a versioned source dataset."""
    return (e.get('dataset'), e.get('task'), e.get('episode_id'), e.get('lerobot_episode_index'))


def split_prompt(text, instruction):
    prefix = instruction + '\nprogress: '
    if not text.startswith(prefix) or '\nmemory: ' not in text[len(prefix):]:
        raise ValueError('released prompt does not match instruction/C5/C6 schema')
    p, m = text[len(prefix):].split('\nmemory: ', 1)
    if '\n' in p or '\n' in m:
        raise ValueError('unexpected extra fields in released prompt')
    return p, m


def verify_field_projection(release):
    """Prove P/M release rows equal the corresponding PM field (bounded arrays).

    This is required before applying a PM source audit to an I+P/I+M run.
    It checks actual prompt indices at every source frame, not just table values.
    """
    import numpy as np
    release = Path(release)
    pm_paths = [release / ('prompts-I+PM' + suffix) for suffix in ('.json', '.npy')]
    pm_before = [file_identity(p) for p in pm_paths]
    pm_strings = load_json(release / 'prompts-I+PM.json')
    pm_index = np.load(release / 'prompts-I+PM.npy', mmap_mode='r', allow_pickle=False)
    report = {}
    for condition, field in (('I+P', 'progress'), ('I+M', 'memory')):
        paths = [release / ('prompts-' + condition + suffix) for suffix in ('.json', '.npy')]
        before = [file_identity(p) for p in paths]
        strings = load_json(paths[0])
        lookup = {text: i for i, text in enumerate(strings)}
        if len(lookup) != len(strings):
            raise ValueError('duplicate prompt table entries: ' + condition)
        index = np.load(paths[1], mmap_mode='r', allow_pickle=False)
        if index.shape != pm_index.shape or index.ndim != 1 or index.dtype.kind not in 'iu':
            raise ValueError('projection index shape/dtype mismatch: ' + condition)
        projected = []
        for text in pm_strings:
            instruction, rest = text.split('\nprogress: ', 1)
            progress, memory = rest.split('\nmemory: ', 1)
            target = instruction + '\n' + field + ': ' + (progress if field == 'progress' else memory)
            if target not in lookup:
                raise ValueError('projected field absent from table: ' + condition)
            projected.append(lookup[target])
        projected = np.asarray(projected, dtype=np.int64)
        for start in range(0, len(index), 262144):
            ids = pm_index[start:start + 262144]
            if len(ids) and (int(ids.min()) < 0 or int(ids.max()) >= len(projected)):
                raise ValueError('PM prompt index out of bounds')
            if not np.array_equal(projected[ids], index[start:start + 262144]):
                raise ValueError('field projection differs at a source frame: ' + condition)
        evidence = [{'path': str(p), 'sha256': sha_file(p)} for p in paths]
        if [file_identity(p) for p in paths] != before:
            raise ValueError('projection source changed while reading')
        report[condition] = {'frames': len(index), 'exact': True, 'evidence': evidence}
    if [file_identity(p) for p in pm_paths] != pm_before:
        raise ValueError('PM source changed during projection verification')
    return report


def record_problems(e, rec, expected_sha=None, exclude_hosts=()):
    problems = []
    n = e['frames']
    if rec.get('error'):
        problems.append('replay_error')
    for k in ('episode_id', 'task', 'start', 'frames', 'instruction', 'role'):
        if rec.get(k) != e.get(k):
            problems.append('identity_mismatch:' + k)
    if rec.get('release_frames') != n or len(rec.get('records', [])) != n:
        problems.append('frame_count_mismatch')
    for k in ('fields_match', 'tracker_v22_v23_equal'):
        if rec.get(k) != '%d/%d' % (n, n):
            problems.append(k + '_not_exact')
    if rec.get('state_max_abs_diff') != 0 or not rec.get('instruction_match'):
        problems.append('state_or_instruction_not_exact')
    if rec.get('rgb_unchanged_after_seg') is not True:
        problems.append('rgb_not_verified')
    scene = rec.get('scene', {})
    if scene.get('seg_method') != 'nomsaa-context':
        problems.append('unverified_segmentation_method')
    if scene.get('missing_roots') or scene.get('shared_roots'):
        problems.append('ambiguous_segmentation_ownership')
    if scene.get('vis_min_px') != 20:
        problems.append('unexpected_visibility_threshold')
    if expected_sha and rec.get('versions', {}).get('robocasa_context_v23_sha256') != expected_sha:
        problems.append('generator_sha_mismatch')
    if not rec.get('host') or any(fnmatch.fnmatch(rec['host'], p) for p in exclude_hosts):
        problems.append('unknown_or_excluded_host')
    return problems


class View:
    def __init__(self, rec, old_scene=None):
        self.rec, self.scene, self.rows = rec, rec['scene'], rec['records']
        self.objects = {o['key']: o for o in self.scene['objects']}
        self.fixtures = {f['key']: f for f in self.scene['fixtures']}
        self.groups = collections.defaultdict(list)
        for o in self.objects.values():
            self.groups[o['cat']].append(o['key'])
        self.first, self.last = {}, {}
        self.visible = []
        for t, row in enumerate(self.rows):
            if len(row['px']) != len(self.scene['entities']):
                raise ValueError('segmentation entity/row length mismatch')
            vis = {ent for ent, px in zip(self.scene['entities'], row['px']) if max(px) >= 20}
            self.visible.append(vis)
            for ent in vis:
                self.first.setdefault(ent, t)
        self.new_alias = {o['lang']: 'obj:' + o['key'] for o in self.objects.values() if o.get('lang')}
        # A category's unique object keeps its category name in the old generator.
        # Multi-object groups need the old scene; do not infer old left/right names
        # from the new first-seen numbering or from the final camera projection.
        self.old_alias = {cat: 'obj:' + keys[0] for cat, keys in self.groups.items() if len(keys) == 1}
        if old_scene:
            for o in old_scene.get('objects', []):
                new = self.objects.get(o['key'])
                if new and new['cat'] == o['cat'] and o.get('lang'):
                    self.old_alias[o['lang']] = 'obj:' + o['key']
        for f in self.fixtures.values():
            self.new_alias[f['word']] = 'fx:' + f['key']
            self.old_alias[f['word']] = 'fx:' + f['key']
        self.old_scene = old_scene
        self.alias_rx = {}

    def update(self, t):
        for ent in self.visible[t]:
            self.last[ent] = t

    def mentions(self, text, aliases):
        # Match longest phrases in one pass so "bowl" does not consume "left bowl".
        key = id(aliases)
        if key not in self.alias_rx:
            self.alias_rx[key] = re.compile(r'(?<!\w)(?:' + '|'.join(re.escape(s) for s in sorted(aliases, key=lambda s: (-len(s), s))) + r')(?!\w)') if aliases else None
        rx = self.alias_rx[key]
        return [(m.group(), aliases[m.group()]) for m in rx.finditer(text)] if rx else []

    def canonical(self, text, aliases):
        rx = self.alias_rx.get(id(aliases))
        if rx is None:
            self.mentions(text, aliases)
            rx = self.alias_rx.get(id(aliases))
        return rx.sub(lambda m: '<' + aliases[m.group()] + '>', text) if rx else text

    def memory_item(self, item):
        for alias, ent in sorted(self.old_alias.items(), key=lambda z: -len(z[0])):
            if not ent.startswith('obj:') or not item.startswith(alias + ' '):
                continue
            tail = item[len(alias) + 1:]
            closed = tail.endswith(' (closed)')
            if closed:
                tail = tail[:-9]
            mt = re.fullmatch(r'(in|on) (.+)', tail)
            if not mt or mt[2] not in self.old_alias:
                return None
            return ent, self.old_alias[mt[2]], mt[1], closed
        return None

    def expected_preposition(self, support):
        if support.startswith('obj:') and support[4:] in self.objects:
            return 'on' if any(w in self.objects[support[4:]]['cat'] for w in ON_OBJECT) else 'in'
        if support.startswith('fx:') and support[3:] in self.fixtures:
            return 'on' if any(w in self.fixtures[support[3:]]['word'] for w in ON_FIXTURE) else 'in'
        return None

    def instruction_may_supply(self, ent, support, instruction):
        # This deliberately does NOT turn keyword co-occurrence into entailment.
        # It withholds a violation verdict until the actual user-given fact is reviewed.
        def label(e):
            return self.objects[e[4:]]['cat'] if e.startswith('obj:') else self.fixtures[e[3:]]['word']
        return all(re.search(r'\b' + re.escape(label(e)) + r'\b', instruction, re.I) for e in (ent, support))


def audit_episode(e, rec, old_prompts, old_scene=None, expected_sha=None, exclude_hosts=()):
    result = {k: e.get(k) for k in ('episode_id', 'task', 'dataset', 'lerobot_episode_index', 'role', 'subsets', 'frames')}
    result.update(status='audited', problems=[], differences={}, confirmed={}, unresolved={}, examples=[])
    result['problems'] = record_problems(e, rec, expected_sha, exclude_hosts)
    if result['problems']:
        result['status'] = 'unverified_replay'
        return result
    v = View(rec, old_scene)
    diffs, confirmed, unresolved = collections.Counter(), collections.Counter(), collections.Counter()
    example_keys = set()

    def note(level, field, code, t, item, **extra):
        counter = confirmed if level == 'confirmed' else unresolved
        counter[field + ':' + code] += 1
        key = (level, field, code)
        if key not in example_keys:
            example_keys.add(key)
            result['examples'].append(dict(level=level, field=field, code=code, frame=t, text=item, **extra))

    prev = []
    for t, prompt in enumerate(old_prompts):
        old = split_prompt(prompt, e['instruction'])
        frame = v.rows[t]
        new = tuple(rec['strings'][i] for i in frame['s'][:2])
        v.update(t)
        for field, a, b in zip(FIELDS, old, new):
            if a == b:
                category = 'byte_identical'
            elif v.canonical(a, v.old_alias) == v.canonical(b, v.new_alias):
                category = 'entity_equivalent_rename'
            else:
                category = 'content_changed_or_unresolved_alias'
            diffs[field + ':' + category] += 1
            # Old names derived from an unobserved member of a category are a
            # scientific issue even when the text's non-name content is identical.
            for alias, ent in v.mentions(a, v.old_alias):
                if not ent.startswith('obj:'):
                    continue
                cat = v.objects[ent[4:]]['cat']
                members = v.groups[cat]
                ordering = bool(re.match(r'^(left|right|smaller|larger) ', alias) or re.search(r' \d+$', alias))
                missing = ['obj:' + k for k in members if 'obj:' + k not in v.last]
                if len(members) > 1 and ordering and missing:
                    # If the instruction contains this exact name, its intended
                    # referent can be supplied by the user; do not override it.
                    level = 'unresolved' if alias.lower() in e['instruction'].lower() else 'confirmed'
                    note(level, field, 'unobserved_initial_name_dependency', t, a, entity=ent, unseen=missing)
        # Memory source check runs even if old/new text is byte-identical.
        for item in ([] if old[1] == 'none' else old[1].split('; ')):
            parsed = v.memory_item(item)
            if parsed is None:
                note('unresolved', 'memory', 'unparsed_entity_or_relation', t, item)
                continue
            ent, support, prep, closed = parsed
            lv = v.last.get(ent)
            if lv is None:
                instruction_possible = v.instruction_may_supply(ent, support, e['instruction'])
                note('unresolved' if instruction_possible else 'confirmed', 'memory',
                     'never_observed_instruction_review' if instruction_possible else 'never_observed',
                     t, item, entity=ent, support=support, first_visible=v.first.get(ent))
            else:
                observed = v.rows[lv]['obj'][ent[4:]][3]
                if observed != support or v.expected_preposition(support) != prep:
                    # A stale relation can be a previously observed memory, and
                    # multiple fixtures can share the same textual alias. Neither
                    # is proof of an unseen fact. Require semantic/source review.
                    note('unresolved', 'memory', 'support_differs_from_last_observation', t, item,
                         entity=ent, last_visible=lv, observed_support=observed)
            if closed:
                if not support.startswith('fx:'):
                    note('unresolved', 'memory', 'closed_nonfixture', t, item)
                else:
                    lf = v.last.get(support)
                    state = v.rows[lf].get('fx', {}).get(support[3:], {}) if lf is not None else {}
                    if not state.get('closed'):
                        note('unresolved', 'memory', 'closed_not_observed', t, item,
                             support=support, last_visible=lf)
        # An event is not established by seeing an unrelated entity in its phrase.
        # The replay cannot establish that all event predicates were perceptually
        # observable, so questionable progress events remain unresolved, not a
        # proof of retraining. Never silently reuse the old any-entity rule.
        items = [] if old[0] == 'none' else old[0].split('; ')
        rest = collections.Counter(prev)
        for item in items:
            if rest[item]:
                rest[item] -= 1
                continue
            if re.fullmatch(r'\d+ earlier steps', item):
                continue
            ents = {ent for _, ent in v.mentions(item, v.old_alias)}
            if not ents:
                note('unresolved', 'progress', 'event_entities_unparsed', t, item)
            else:
                missing = [ent for ent in ents if not any(ent in v.visible[j] for j in range(max(0, t - 10), t + 1))]
                if missing:
                    note('unresolved', 'progress', 'event_predicate_requires_review', t, item, not_recently_visible=missing)
        prev = items
    result['differences'], result['confirmed'], result['unresolved'] = dict(diffs), dict(confirmed), dict(unresolved)
    result['alias_coverage'] = {'old_scene_supplied': old_scene is not None,
                                'ambiguous_categories': [c for c, ks in v.groups.items() if len(ks) > 1 and old_scene is None]}
    if result['alias_coverage']['ambiguous_categories']:
        result['unresolved']['all_fields:legacy_names_not_reconstructed'] = 1
    # Even a zero-count result is only a bounded source check; not H-rec or a pass.
    result['verdict'] = 'confirmed_source_violation' if confirmed else 'requires_review' if result['unresolved'] else 'no_source_violation_found'
    return result


def conservative_relation_reclassification(result):
    """Upgrade v1/v2 scan receipts without rereading unchanged replay records.

    Relation mismatch was initially too strong: a fixture name may be ambiguous
    and a memory need not assert its subject's current location. Keep the raw
    receipt, move these findings to review, and recompute the source verdict.
    This produces the same evidence levels as the current source checker.
    """
    result = dict(result)
    result['confirmed'] = dict(result.get('confirmed', {}))
    result['unresolved'] = dict(result.get('unresolved', {}))
    keys = {'memory:support_differs_from_last_observation', 'memory:closed_not_observed'}
    for key in keys:
        n = result['confirmed'].pop(key, 0)
        if n:
            result['unresolved'][key] = result['unresolved'].get(key, 0) + n
    result['examples'] = [dict(e, level='unresolved') if e.get('field') + ':' + e.get('code') in keys else e
                          for e in result.get('examples', [])]
    if result.get('status') == 'audited':
        result['verdict'] = ('confirmed_source_violation' if result['confirmed'] else
                             'requires_review' if result['unresolved'] else 'no_source_violation_found')
    return result


def map_runs(registry, bindings, release_sha, episodes, reports):
    """Bindings must prove released texts AND split/selection, not just a run name.

    Format: {runs:[{run_id, condition, subset, release_manifest_sha256,
      selection_episodes: [{dataset,task,episode_id,lerobot_episode_index}],
      evidence:[{path,sha256}], text_lineage_verified:true}]}. Evidence files are
    checked before bindings are used. The audit never guesses d025 vs d025b.
    A detector flag alone is insufficient to invalidate training. At least one
    exact, semantically reviewed witness must intersect the selected corpus.
    """
    by_id = {b['run_id']: b for b in bindings.get('runs', [])}
    all_eps = {identity(e): e for e in episodes}
    by_ep = {identity(r): r for r in reports}
    reviewed = collections.defaultdict(set)
    for w in bindings.get('reviewed_source_witnesses', []):
        ep = by_ep.get(identity(w))
        if not ep or w.get('reviewed') is not True or not w.get('review_reason'):
            continue
        if w.get('record_sha256') != ep.get('record', {}).get('sha256'):
            continue
        if any(x.get('field') == w.get('field') and x.get('code') == w.get('code')
               and x.get('frame') == w.get('frame') and x.get('text') == w.get('text')
               and x.get('entity') == w.get('entity') and x.get('level') == 'confirmed'
               for x in ep.get('examples', [])):
            reviewed[identity(w)].add(w['field'])
    output = []
    evidence_hashes = {}
    for r in registry:
        if r.get('row_type') != 'train' or r.get('env') not in ('robocasa', 'joint'):
            continue
        cond = r.get('condition_id')
        if cond not in COND_FIELDS:
            continue
        row = {k: r.get(k) for k in ('run_id', 'new_name', 'condition_id', 'subset', 'status', 'class', 'latest_step')}
        row['verdict'] = 'unresolved_lineage'
        b = by_id.get(r['run_id'])
        if not b:
            output.append(row)
            continue
        evidence = b.get('evidence', [])
        for z in evidence:
            if z['path'] not in evidence_hashes:
                evidence_hashes[z['path']] = sha_file(z['path']) if Path(z['path']).is_file() else None
        good = bool(evidence) and all(evidence_hashes[z['path']] == z['sha256'] for z in evidence)
        if not (good and b.get('text_lineage_verified') is True and b.get('release_manifest_sha256') == release_sha
                and b.get('condition') == cond and b.get('subset') == r.get('subset')):
            row['binding_problem'] = 'evidence_or_identity_not_verified'
            output.append(row)
            continue
        selected = [identity(e) for e in b.get('selection_episodes', [])]
        if not selected or len(selected) != len(set(selected)) or any(k not in all_eps or all_eps[k]['role'] != 'train' for k in selected):
            row['binding_problem'] = 'selection_missing_duplicate_or_not_training'
            output.append(row)
            continue
        used, affected, flagged, uncertain = [], [], [], []
        for k in selected:
            ep = by_ep.get(k)
            if not ep or ep.get('status') != 'audited':
                uncertain.append(k)
                continue
            used.append(k)
            if any(key.split(':')[0] in COND_FIELDS[cond] for key in ep['confirmed']):
                flagged.append(k)
                if reviewed[k].intersection(COND_FIELDS[cond]):
                    affected.append(k)
                else:
                    uncertain.append(k)
            if any(key.split(':')[0] in (*COND_FIELDS[cond], 'all_fields') for key in ep['unresolved']):
                uncertain.append(k)
        row.update(training_episodes=len(selected), audited_episodes=len(used), confirmed_affected_episodes=len(affected),
                   source_flagged_episodes=len(flagged), unresolved_episodes=len(set(uncertain)),
                   examples=[list(k) for k in affected[:10]], evidence=evidence,
                   binding_method=b.get('binding_method'))
        if affected:
            trained = (r.get('latest_step') or 0) > 0 or r.get('status') == 'finished'
            row['verdict'] = 'confirmed_affected_training' if trained else 'affected_input_not_confirmed_trained'
        else:
            row['verdict'] = 'unresolved_coverage_or_semantics' if uncertain else 'no_source_violation_found'
        output.append(row)
    return output


def atomic_json(path, obj):
    tmp = path.with_name('.' + path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--release', required=True, type=Path)
    ap.add_argument('--replay', required=True, type=Path)
    ap.add_argument('--old-replay', type=Path, action='append', default=[])
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--episodes', type=Path, help='JSON list of episode IDs (a partial audit is labelled)')
    ap.add_argument('--limit', type=int, default=0, help='limit selected source episodes; zero audits all available')
    ap.add_argument('--expected-generator-sha', required=True)
    ap.add_argument('--exclude-hosts', type=Path, help='JSON list of patterns, captured from current policy')
    ap.add_argument('--read-workers', type=int, default=8, help='bounded independent record readers (1-16)')
    ap.add_argument('--registry', type=Path)
    ap.add_argument('--bindings', type=Path)
    ap.add_argument('--reviewed-witnesses', type=Path, help='individually reviewed source witnesses; required for confirmed run impact')
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit('refusing to overwrite an existing audit directory')
    if not 1 <= a.read_workers <= 16:
        raise SystemExit('read-workers must be in 1..16')
    import numpy as np
    t0 = time.monotonic()
    episodes_path, manifest_path = a.release / 'episodes.json', a.release / 'manifest.json'
    table_path, index_path = a.release / 'prompts-I+PM.json', a.release / 'prompts-I+PM.npy'
    source_paths = (episodes_path, manifest_path, table_path, index_path)
    signatures = {str(p): file_identity(p) for p in source_paths}
    inputs = {str(p): sha_file(p) for p in source_paths}
    episodes, strings = load_json(episodes_path), load_json(table_path)
    index = np.load(index_path, mmap_mode='r', allow_pickle=False)
    if index.ndim != 1 or index.dtype.kind not in 'iu':
        raise SystemExit('prompt index must be a one-dimensional integer array')
    want = set(load_json(a.episodes)) if a.episodes else None
    exclude = load_json(a.exclude_hosts) if a.exclude_hosts else []
    a.out.mkdir(parents=True)
    reports, counts, findings = [], collections.Counter(), collections.Counter()
    def one(e):
        p = a.replay / e['task'] / (e['episode_id'] + '.w8rc.json.gz')
        common = {k: e.get(k) for k in ('episode_id', 'task', 'dataset', 'lerobot_episode_index', 'role', 'subsets', 'frames')}
        if not p.is_file():
            result = dict(common, status='missing_replay')
        else:
            try:
                before = file_identity(p)
                payload = p.read_bytes()
                if file_identity(p) != before:
                    raise ValueError('replay changed while reading')
                rec = json.loads(gzip.decompress(payload))
                old_scene = None
                old_scene_source = None
                for root in a.old_replay:
                    op = root / e['task'] / p.name
                    if op.is_file():
                        other = load_json(op)
                        if all(other.get(k) == e.get(k) for k in ('episode_id', 'task', 'frames', 'start', 'instruction')):
                            scene = other.get('scene', {})
                            if not any('named_at' in o for o in scene.get('objects', [])):
                                old_scene, old_scene_source = scene, {'path': str(op), 'sha256': sha_file(op)}
                                break
                indices = index[e['start']:e['end']]
                if len(indices) and (int(indices.min()) < 0 or int(indices.max()) >= len(strings)):
                    raise ValueError('released prompt index out of bounds')
                prompts = [strings[int(i)] for i in indices]
                if len(prompts) != e['frames']:
                    raise ValueError('released text index is incomplete')
                result = audit_episode(e, rec, prompts, old_scene, a.expected_generator_sha, exclude)
                result['record'] = {'path': str(p), 'sha256': hashlib.sha256(payload).hexdigest()}
                result['old_scene_source'] = old_scene_source
            except (ValueError, KeyError, IndexError, OSError, TypeError) as err:
                result = dict(common, status='invalid_input', error=str(err)[:300])
        return result

    def bounded_results():
        # At most 2*workers episodes are in flight: no unbounded NAS fan-out or
        # accumulation of decoded replay records. Output keeps release order.
        submitted = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.read_workers) as pool:
            pending = collections.deque()
            for e in episodes:
                common = {k: e.get(k) for k in ('episode_id', 'task', 'dataset', 'lerobot_episode_index', 'role', 'subsets', 'frames')}
                if (want is not None and e['episode_id'] not in want) or (a.limit and submitted >= a.limit):
                    pending.append(dict(common, status='outside_requested_sample'))
                else:
                    # The limit counts selected source episodes, including missing
                    # records; missing coverage must remain visible in the report.
                    submitted += 1
                    pending.append(pool.submit(one, e))
                if len(pending) >= 2 * a.read_workers:
                    r = pending.popleft()
                    yield r.result() if isinstance(r, concurrent.futures.Future) else r
            for r in pending:
                yield r.result() if isinstance(r, concurrent.futures.Future) else r

    with (a.out / 'episodes.jsonl').open('w') as fp:
        for i, result in enumerate(bounded_results(), 1):
            counts[result['status']] += 1
            for key, n in result.get('confirmed', {}).items():
                findings['confirmed:' + key] += n
            for key, n in result.get('unresolved', {}).items():
                findings['unresolved:' + key] += n
            reports.append(result)
            fp.write(json.dumps(result, ensure_ascii=False) + '\n')
            if i % 500 == 0:
                print(json.dumps({'episodes': i, 'elapsed_s': round(time.monotonic() - t0, 1), 'counts': counts}), flush=True)
    summary = {'schema': VERSION, 'created_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'source_inputs_sha256': inputs, 'generator_sha256': a.expected_generator_sha,
               'expected_episodes': len(episodes), 'coverage': dict(counts), 'findings': dict(findings),
               'elapsed_s': round(time.monotonic() - t0, 1),
               'limits': ['No H-rec counterfactual or full release acceptance is claimed.',
                          'Keyword overlap with instructions is unresolved, not an exemption or a violation.',
                          'Byte differences alone never imply retraining.',
                          'Uncovered, mismatched or unparsed records never count as a pass.',
                          'Training-set intersection establishes exposure in the selected corpus, not exact optimizer sample consumption.']}
    if a.registry:
        registry = [json.loads(line) for line in a.registry.read_text().splitlines() if line.strip()]
        bindings = load_json(a.bindings) if a.bindings else {}
        if a.reviewed_witnesses:
            bindings['reviewed_source_witnesses'] = load_json(a.reviewed_witnesses)['reviewed_source_witnesses']
        runs = map_runs(registry, bindings, inputs[str(manifest_path)], episodes, reports)
        atomic_json(a.out / 'runs.json', runs)
        summary['run_verdicts'] = dict(collections.Counter(r['verdict'] for r in runs))
    changed = [str(p) for p in source_paths if file_identity(p) != signatures[str(p)]]
    if changed:
        atomic_json(a.out / 'INVALID.json', {'reason': 'source changed during audit', 'paths': changed})
        raise SystemExit('source changed during audit; report is invalid')
    summary['source_file_identity'] = {k: list(v) for k, v in signatures.items()}
    atomic_json(a.out / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
