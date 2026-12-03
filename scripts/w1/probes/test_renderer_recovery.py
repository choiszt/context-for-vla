#!/usr/bin/env python3
"""Focused recovery contract tests, all files confined to TemporaryDirectory; no simulator or platform."""
import collections
import copy
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent.parent)]
import recover_get_toasted_bread as fix
import eval_text_probes as p


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_runs = p.RUNS
        p.RUNS = Path(self.temp.name)
        self.ctx = types.SimpleNamespace(eval_dir=p.RUNS / 'w1-eval')
        self.u = {'run_id': 'w1-robocasa-IPM-s0', 'step': 29999, 'env': 'robocasa', 'condition': 'I+PM',
                  'seed': 0, 'kind': 'pev-shuf', 'setting': 'shuf'}
        self.task = fix.TASK
        self.shards = [{'name': 'old-probe-egl', 'tasks': [self.task, 'Other'], 'episodes': [0, 1]},
                       {'name': 'old-probe-osm', 'tasks': ['AlreadyOSM'], 'episodes': [0, 1], 'render': 'osmesa'}]
        self.rec = {'unit': p.orch.unit_key(self.u), 'bundle': 'unchanged-bundle',
                    'shards': self.shards, 'osmesa_tasks': ['AlreadyOSM'],
                    'text_probe': {'setting': 'shuf', 'spec': {'kind': 'shuf', 'rate': 1},
                                   'tasks': [self.task, 'Other', 'AlreadyOSM'], 'episodes': [0, 1],
                                   'own_unit': 'original.json', 'own_bundle': 'old-bundle'}}
        self.added = [{'name': 'new-probe-osm-GetToastedBread-r1', 'tasks': [self.task],
                       'episodes': [0, 1], 'render': 'osmesa'}]
        self.sidecar = p.RUNS / 'sidecar' / 'own.json'
        self.revised = fix.revised_record(self.rec, self.added, self.sidecar)
        p.orch.save(p.unit_file(self.u), self.revised)
        own = copy.deepcopy(self.rec)
        own['unit'] = self.rec['unit'].rsplit('/', 1)[0] + '/own'
        own['shards'] = [dict(s, name=s['name'].replace('probe', 'own')) for s in self.shards]
        p.orch.save(p.own_unit_file(self.u['run_id'], 'robocasa'), own)
        side = {'unit': self.rec['unit'].rsplit('/', 1)[0] + '/own-renderer-gettoast-r1',
                'shards': [dict(self.added[0], name='own-sidecar')], 'osmesa_tasks': [self.task]}
        p.orch.save(self.sidecar, side)
        for sh in self.revised['shards'] + own['shards'] + side['shards']:
            for task in sh['tasks']:
                for ep in sh['episodes']:
                    # Deliberately opposite old EGL/new OSM results catch accidental duplicate/old-baseline use.
                    success = not (task == self.task and sh.get('render') != 'osmesa')
                    self.write_episode(sh['name'], task, ep, success)

    def tearDown(self):
        p.RUNS = self.old_runs
        self.temp.cleanup()

    def write_episode(self, shard, task, ep, success):
        path = self.ctx.eval_dir / shard / 'out' / 'episodes' / task / ('ep%04d.json' % ep)
        p.orch.save(path, {'status': 'success' if success else 'failure', 'success': success,
                          'fields_per_chunk': [{'progress': shard, 'memory': 'none'}],
                          'scene': {'ep_meta': {'seed': ep}}, 'probe': {'chunks': 1, 'changed_chunks': 0}})

    def test_coverage_and_idempotence(self):
        expected = collections.Counter((t, e) for t in self.rec['text_probe']['tasks'] for e in [0, 1])
        self.assertEqual(fix.coverage(self.revised), expected)
        self.assertEqual(fix.revised_record(self.revised, self.added, self.sidecar), self.revised)
        self.assertEqual(self.revised['shards'][:2], self.rec['shards'])
        self.assertEqual(self.revised['text_probe']['spec'], self.rec['text_probe']['spec'])
        self.assertEqual(self.revised['revisions'][0]['superseded'][0]['task'], self.task)

    def test_duplicate_and_missing_coverage_rejected(self):
        with self.assertRaises(ValueError):
            fix.revised_record(self.rec, self.added + [dict(self.added[0], name='duplicate')], self.sidecar)
        with self.assertRaises(ValueError):
            fix.revised_record(self.rec, [dict(self.added[0], episodes=[0])], self.sidecar)

    def test_results_use_sidecar_and_exclude_old_egl(self):
        row = p.results(self.ctx, [self.u], {})[0]
        self.assertEqual((row['planned'], row['done'], row['paired_n']), (6, 6, 6))
        self.assertTrue(row['complete'])
        self.assertEqual(row['own_success_same_episodes'], 1)
        self.assertEqual(row['probe_success'], 1)
        self.assertEqual(row['per_task'][self.task]['episodes'], 2)

    def test_missing_sidecar_never_falls_back_to_egl(self):
        self.sidecar.unlink()
        row = p.results(self.ctx, [self.u], {})[0]
        self.assertEqual(row['paired_n'], 4)
        self.assertFalse(row['complete'])
        self.assertEqual(p.own_trace_table(self.u, [self.task], [0, 1])['missing'],
                         [self.task + '/0', self.task + '/1'])

    def test_shuffle_uses_osmesa_own_source(self):
        table = p.own_trace_table(self.u, [self.task], [0, 1])
        self.assertFalse(table['missing'])
        self.assertEqual(table['source_unit'], self.sidecar.name)
        self.assertTrue(all('own-sidecar' in x['source'] for x in table['episodes'].values()))

    def test_wrong_renderer_rejected(self):
        side = p.orch.load(self.sidecar)
        side['shards'][0]['render'] = 'egl'
        side['osmesa_tasks'] = []
        p.orch.save(self.sidecar, side)
        with self.assertRaises(ValueError):
            p.own_episode_sources(self.u)

    def test_retest_not_self_paired_and_baseline_hook_off(self):
        self.assertIsNone(p.probe_spec(dict(self.u, _own_renderer_baseline=True)))
        sources = p.own_episode_sources(self.u)
        self.assertNotIn('new-probe', str(sources[(self.task, 0)]['path']))

    def test_shuffle_preparation_waits_for_own(self):
        self.sidecar.unlink()
        with mock.patch.object(p, 'prepare_shard', side_effect=AssertionError('must not prepare')):
            attempts, counts = fix.prepare_ready(self.ctx, [self.u], {})
        self.assertEqual(attempts, [])
        self.assertEqual(counts, {'waiting_own_trace': 1})

    def test_queued_attempt_is_never_duplicated(self):
        att = self.ctx.eval_dir / self.added[0]['name'] / 'a01'
        p.orch.save(att / 'attempt.json', {'attempt': 'a01'})
        p.orch.save(att / 'group-member.json', {'group': 'recovery-group', 'replica': 0})
        with mock.patch.object(fix, 'validate_prepared'), \
                mock.patch.object(p, 'make_attempt', side_effect=AssertionError('duplicate attempt')):
            attempts, counts = fix.prepare_ready(self.ctx, [self.u], {'recovery-group': 3})
        self.assertEqual(attempts, [])
        self.assertEqual(counts, {'active': 1})

    def test_interrupted_preparation_reuses_ungrouped_attempt(self):
        att = self.ctx.eval_dir / self.added[0]['name'] / 'a01'
        p.orch.save(att / 'attempt.json', {'attempt': 'a01'})
        with mock.patch.object(fix, 'validate_prepared'), \
                mock.patch.object(p, 'make_attempt', side_effect=AssertionError('duplicate attempt')):
            attempts, counts = fix.prepare_ready(self.ctx, [self.u], {})
        self.assertEqual(attempts, [att])
        self.assertEqual(counts, {'ready': 1})


if __name__ == '__main__':
    unittest.main()
