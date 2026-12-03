"""CPU fixtures for scientific attribution, not the simulator or scheduler."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('audit_diff', Path(__file__).with_name('robocasa_text_diff_audit.py'))
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


def fixture(role='train', instruction='Put the cup on the table.'):
    e = dict(episode_id='Task-000001', task='Task', dataset='Task/v1/lerobot', lerobot_episode_index=1,
             role=role, subsets=['d100'] if role == 'train' else [], start=0, end=2, frames=2, instruction=instruction)
    rec = dict(e, release_frames=2, error=None, fields_match='2/2', tracker_v22_v23_equal='2/2',
               state_max_abs_diff=0, instruction_match=True, rgb_unchanged_after_seg=True, host='fixture-host',
               versions={'robocasa_context_v23_sha256': 'generator'},
               scene=dict(seg_method='nomsaa-context', vis_min_px=20, missing_roots=[], shared_roots=[],
                          entities=['obj:cup', 'obj:straw', 'fx:drawer'],
                          objects=[dict(key='cup', lang='cup', cat='cup', named_at=0),
                                   dict(key='straw', lang='straw', cat='straw', named_at=None)],
                          fixtures=[dict(key='drawer', word='drawer', features=['door'])]),
               strings=['none', 'straw in drawer'], records=[])
    for _ in range(2):
        rec['records'].append(dict(px=[[30, 0, 0], [0, 0, 0], [30, 0, 0]],
                                   obj={'cup': [1, 2, 1, 'fx:drawer', 0], 'straw': [1, 2, 1, 'fx:drawer', 0]},
                                   fx={'drawer': {'closed': False}}, s=[0, 0, 0]))
    text = instruction + '\nprogress: none\nmemory: straw in drawer'
    return e, rec, [text, text]


class AuditTest(unittest.TestCase):
    def test_identical_text_still_fails_hidden_source(self):
        e, r, texts = fixture()
        for f in r['records']:
            f['s'][1] = 1
        out = A.audit_episode(e, r, texts)
        self.assertEqual(out['differences']['memory:byte_identical'], 2)
        self.assertEqual(out['confirmed']['memory:never_observed'], 2)

    def test_known_instruction_overlap_is_not_silently_exempted(self):
        e, r, texts = fixture(instruction='Take a straw from the drawer.')
        out = A.audit_episode(e, r, texts)
        self.assertFalse(out['confirmed'])
        self.assertEqual(out['unresolved']['memory:never_observed_instruction_review'], 2)

    def test_mismatched_replay_cannot_confirm_violation(self):
        e, r, texts = fixture()
        r['fields_match'] = '1/2'
        out = A.audit_episode(e, r, texts)
        self.assertEqual(out['status'], 'unverified_replay')
        self.assertFalse(out['confirmed'])

    def test_wrong_generator_or_excluded_host_is_rejected(self):
        e, r, texts = fixture()
        out = A.audit_episode(e, r, texts, expected_sha='wrong', exclude_hosts=['fixture-*'])
        self.assertIn('generator_sha_mismatch', out['problems'])
        self.assertIn('unknown_or_excluded_host', out['problems'])

    def test_same_source_rename_not_retraining(self):
        e, r, texts = fixture()
        r['scene']['objects'][1].update(cat='cup', lang='cup 2')
        r['scene']['objects'][0]['lang'] = 'cup 1'
        old = copy.deepcopy(r['scene'])
        old['objects'][0]['lang'], old['objects'][1]['lang'] = 'left cup', 'right cup'
        r['strings'] = ['none', 'left cup in drawer', 'cup 1 in drawer']
        for f in r['records']:
            f['px'][1] = [30, 0, 0]
            f['s'] = [0, 2, 0]
        texts = [e['instruction'] + '\nprogress: none\nmemory: left cup in drawer'] * 2
        out = A.audit_episode(e, r, texts, old_scene=old)
        self.assertEqual(out['differences']['memory:entity_equivalent_rename'], 2)
        self.assertFalse(out['confirmed'])

    def test_unknown_old_names_are_not_guessed_from_new_names(self):
        e, r, texts = fixture()
        r['scene']['objects'][1].update(cat='cup', lang='cup 2')
        out = A.audit_episode(e, r, texts)
        self.assertIn('memory:unparsed_entity_or_relation', out['unresolved'])
        self.assertFalse(out['confirmed'])

    def test_one_visible_entity_does_not_validate_event(self):
        e, r, texts = fixture()
        texts = [e['instruction'] + '\nprogress: put straw in drawer\nmemory: none'] * 2
        out = A.audit_episode(e, r, texts)
        self.assertEqual(out['unresolved']['progress:event_predicate_requires_review'], 1)

    def test_heldout_example_does_not_imply_training_exposure(self):
        e, r, texts = fixture(role='validation')
        out = A.audit_episode(e, r, texts)
        train = dict(e, episode_id='Task-000002', lerobot_episode_index=2, role='train', subsets=['d100'])
        with tempfile.TemporaryDirectory() as td:
            ev = Path(td) / 'proof.json'; ev.write_text('{}')
            binding = dict(run_id='run', condition='I+M', subset='d100', text_lineage_verified=True,
                           release_manifest_sha256='sha', selection_episodes=[train],
                           evidence=[{'path': str(ev), 'sha256': A.sha_file(ev)}])
            registry = [dict(row_type='train', env='robocasa', run_id='run', condition_id='I+M', subset='d100', status='finished')]
            mapped = A.map_runs(registry, {'runs': [binding]}, 'sha', [e, train], [out])
            self.assertEqual(mapped[0]['confirmed_affected_episodes'], 0)
            self.assertEqual(mapped[0]['verdict'], 'unresolved_coverage_or_semantics')

    def test_exact_training_and_field_intersection(self):
        e, r, texts = fixture()
        out = A.audit_episode(e, r, texts)
        out['record'] = {'sha256': 'replay'}
        witness = dict(e, **out['examples'][0], record_sha256='replay', reviewed=True,
                       review_reason='Fixture instruction does not supply the hidden straw fact.')
        with tempfile.TemporaryDirectory() as td:
            ev = Path(td) / 'proof.json'; ev.write_text('{}')
            registry, bindings = [], []
            for cond in ['I+P', 'I+M']:
                registry.append(dict(row_type='train', env='robocasa', run_id=cond, condition_id=cond, subset='d100', status='finished'))
                bindings.append(dict(run_id=cond, condition=cond, subset='d100', text_lineage_verified=True,
                                     release_manifest_sha256='sha', selection_episodes=[e],
                                     evidence=[{'path': str(ev), 'sha256': A.sha_file(ev)}]))
            mapped = A.map_runs(registry, {'runs': bindings, 'reviewed_source_witnesses': [witness]}, 'sha', [e], [out])
            self.assertEqual(mapped[0]['verdict'], 'no_source_violation_found')
            self.assertEqual(mapped[1]['verdict'], 'confirmed_affected_training')
            unreviewed = A.map_runs(registry, {'runs': bindings}, 'sha', [e], [out])
            self.assertEqual(unreviewed[1]['verdict'], 'unresolved_coverage_or_semantics')

    def test_dataset_version_is_part_of_identity(self):
        e, _, _ = fixture()
        self.assertNotEqual(A.identity(e), A.identity(dict(e, dataset='Task/v2/lerobot')))

    def test_relation_mismatch_is_review_not_source_violation(self):
        e, r, texts = fixture()
        for row in r['records']:
            row['px'][1] = [30, 0, 0]
            row['obj']['straw'][3] = 'fx:other'
        out = A.audit_episode(e, r, texts)
        self.assertFalse(out['confirmed'])
        self.assertIn('memory:support_differs_from_last_observation', out['unresolved'])
        legacy = copy.deepcopy(out)
        legacy['confirmed'] = legacy['unresolved']; legacy['unresolved'] = {}
        legacy['examples'] = [dict(x, level='confirmed') for x in legacy['examples']]
        self.assertEqual(A.conservative_relation_reclassification(legacy), out)

    def test_projection_checks_frame_indices_not_only_table_values(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('numpy is required by the production release reader')
        with tempfile.TemporaryDirectory() as td:
            release = Path(td)
            tables = {'I+PM': ['task\nprogress: none\nmemory: none',
                               'task\nprogress: done\nmemory: known'],
                      'I+P': ['task\nprogress: none', 'task\nprogress: done'],
                      'I+M': ['task\nmemory: none', 'task\nmemory: known']}
            for cond, table in tables.items():
                (release / ('prompts-' + cond + '.json')).write_text(json.dumps(table))
                np.save(release / ('prompts-' + cond + '.npy'), np.array([0, 1], dtype=np.int32))
            self.assertEqual(A.verify_field_projection(release)['I+M']['frames'], 2)
            np.save(release / 'prompts-I+M.npy', np.array([1, 0], dtype=np.int32))
            with self.assertRaisesRegex(ValueError, 'differs at a source frame'):
                A.verify_field_projection(release)


if __name__ == '__main__':
    unittest.main()
