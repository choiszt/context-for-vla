"""CPU-only fixtures; never import or run a simulator."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import robocasa_legacy_pm_prefix_diagnostic as diag


def module_fixture(fail=False):
    module = SimpleNamespace(calls=0, returned=[])

    def extract(env, spec):
        module.calls += 1
        value = {'objects': {'o': {'loc': 'fx:oven', 'visible': False}}, 'fixtures': {'oven': {'open': True}}}
        module.returned.append(value)
        return value

    class Context:
        def __init__(self):
            self.t = -1
            self.instruction = 'task'
            deb = SimpleNamespace(value='fx:oven', candidate=None, count=0, frames=3)
            self.obj = {'o': {'loc': deb, 'held': False}}
            self.fx = {('oven', 'open'): SimpleNamespace(value=True, candidate=None, count=0, frames=2)}
            self.door_ext, self.door_armed, self.events = {}, {}, []
            self.spec = SimpleNamespace(fx_lang={'oven': 'oven'}, lang={'o': 'object'})

        def observe(self, env):
            self.t += 1
            row = module.extract(env, self.spec)
            if fail:
                raise RuntimeError('fixture failure')
            row['objects']['o']['visible'] = True
            return row

        def fields(self):
            return {'progress': 'put object in oven', 'memory': 'none'}

    module.extract, module.EpisodeContext = extract, Context
    return module


def complete_capture(end):
    worker = SimpleNamespace(rc=module_fixture(), rc23=module_fixture())
    capture = diag.Capture(end)
    with diag.hooked_contexts(worker, capture):
        contexts = [worker.rc.EpisodeContext(), worker.rc23.EpisodeContext()]
        for _ in range(end + 1):
            for ctx in contexts:
                ctx.observe(None)
                ctx.fields()
    capture.complete()
    return worker, capture


class DiagnosticTests(unittest.TestCase):
    def paths(self):
        return dict(replay_code_dir='/worker/code/w8', release='/worker/release',
                    eval_code_dir='/worker/code/bundle', data_root='/worker/extras')

    def test_scope_is_exact_five_prefixes_3063_frames(self):
        self.assertEqual(sum(end + 1 for end in diag.PREFIX_ENDS.values()), 3063)
        for eid, end in diag.PREFIX_ENDS.items():
            a = diag.prefix_args(eid, **self.paths())
            self.assertEqual(a.max_frames, end + 1)
            self.assertFalse(a.reuse_env)
            self.assertFalse(a.verify_clean_rgb)
            self.assertEqual(a.renderer, 'egl')
        with self.assertRaises(ValueError):
            diag.prefix_args('HeatKebabSandwich-000072', **self.paths())

    def test_explicit_snapshot_and_local_release_paths_have_no_root_fallback(self):
        a = diag.prefix_args('HeatKebabSandwich-000001', **self.paths())
        self.assertEqual(a.code, '/worker/code/bundle')
        self.assertEqual(a.replay_code_dir, '/worker/code/w8')
        self.assertEqual(a.release, '/worker/release')
        self.assertEqual(a.data_root, '/worker/extras')
        for key in self.paths():
            paths = dict(self.paths(), **{key: 'relative/path'})
            with self.assertRaises(ValueError):
                diag.prefix_args('HeatKebabSandwich-000001', **paths)

    def test_loaded_shared_source_cannot_replace_requested_snapshot(self):
        a = diag.prefix_args('HeatKebabSandwich-000001', **self.paths())
        paths = diag.snapshot_paths(a)
        modules = {k: SimpleNamespace(__file__=str(p)) for k,p in paths.items()}
        diag.validate_loaded_modules(modules, paths)
        modules['v23'].__file__ = '/shared/project/scripts/w8/robocasa/robocasa_context_v23.py'
        with self.assertRaises(ValueError):
            diag.validate_loaded_modules(modules, paths)

    def test_hooks_copy_before_mutation_and_do_not_add_calls(self):
        worker, capture = complete_capture(2)
        self.assertEqual(worker.rc.calls, 3)
        self.assertEqual(worker.rc23.calls, 3)
        for rows in capture.rows.values():
            self.assertEqual([r['frame'] for r in rows], [0, 1, 2])
            self.assertFalse(rows[0]['raw_predicates']['objects']['o']['visible'])
            self.assertTrue(rows[0]['post_observe_predicates']['objects']['o']['visible'])
            self.assertEqual(rows[0]['stable']['fixtures'][0]['state']['value'], True)

    def test_hooks_restored_on_exception(self):
        worker = SimpleNamespace(rc=module_fixture(True), rc23=module_fixture())
        old = (worker.rc.EpisodeContext, worker.rc.extract, worker.rc23.EpisodeContext, worker.rc23.extract)
        with self.assertRaises(RuntimeError):
            with diag.hooked_contexts(worker, diag.Capture(1)):
                worker.rc.EpisodeContext().observe(None)
        self.assertEqual(old, (worker.rc.EpisodeContext, worker.rc.extract,
                               worker.rc23.EpisodeContext, worker.rc23.extract))

    def test_cap_blocks_before_extra_original_observe(self):
        worker = SimpleNamespace(rc=module_fixture(), rc23=module_fixture())
        with diag.hooked_contexts(worker, diag.Capture(0)):
            ctx = worker.rc.EpisodeContext()
            ctx.observe(None)
            ctx.fields()
            with self.assertRaises(ValueError):
                ctx.observe(None)
        self.assertEqual(worker.rc.calls, 1)

    def test_skipped_frame_is_rejected(self):
        worker = SimpleNamespace(rc=module_fixture(), rc23=module_fixture())
        with diag.hooked_contexts(worker, diag.Capture(2)):
            ctx = worker.rc.EpisodeContext()
            ctx.t = 1
            with self.assertRaises(ValueError):
                ctx.observe(None)
        self.assertEqual(worker.rc.calls, 0)

    def test_missing_or_duplicate_fields_do_not_complete(self):
        for calls in (0, 2):
            worker = SimpleNamespace(rc=module_fixture(), rc23=module_fixture())
            capture = diag.Capture(0)
            with diag.hooked_contexts(worker, capture):
                for module in (worker.rc, worker.rc23):
                    ctx = module.EpisodeContext()
                    ctx.observe(None)
                    for _ in range(calls):
                        ctx.fields()
            with self.assertRaises(ValueError):
                capture.complete()

    def test_input_binding_cannot_be_overwritten_after_change(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'input.json'
            p.write_text('{}')
            inputs = diag.Inputs()
            inputs.bind(p, hashlib.sha256(b'{}').hexdigest())
            p.write_text('{"changed":1}')
            with self.assertRaises(ValueError):
                inputs.bind(p)
            with self.assertRaises(ValueError):
                inputs.unchanged()

    def test_same_module_cannot_masquerade_as_two_contexts(self):
        module = module_fixture()
        with self.assertRaises(ValueError):
            with diag.hooked_contexts(SimpleNamespace(rc=module, rc23=module), diag.Capture(0)):
                pass

    def assembly_fixture(self):
        worker, capture = complete_capture(1)
        row = {'obj': {}, 'fx': {}, 'px': [], 'fing': [], 'eef': [], 'ok': 0, 's': [0, 1, 2]}
        raw = {'records': [copy.deepcopy(row) for _ in range(3)], 'strings': ['p', 'm', 's'],
               'fields_match': '2/3', 'fields_mismatch_frames': [1], 'versions': {}}
        fresh = dict(raw, records=raw['records'][:2], frames=2, fields_match='1/2',
                     state_max_abs_diff=0, instruction_match=True, rgb_unchanged_after_seg=True)
        same = 'task\nprogress: put object in oven\nmemory: none'
        worker.pm_strings = [same, 'task\nprogress: picked object\nmemory: none']
        worker.pm_index = [0, 1, 0]
        e = {'episode_id': 'fixture', 'instruction': 'task', 'start': 0, 'frames': 3,
             'dataset': 'fixture/lerobot', 'lerobot_episode_index': 0}
        ref = {'frame_sha256_16': {'left': ['a', 'b', 'c']}}
        return e, raw, fresh, capture, worker, ref, 'a' * 64

    def test_actual_want_got_retained_without_acceptance_claim(self):
        args = self.assembly_fixture()
        with patch.dict(diag.PREFIX_ENDS, {'fixture': 1}):
            result = diag.assemble(*args)
        self.assertEqual(result['new_mismatch_frames_in_prefix'], [1])
        self.assertEqual(result['trace'][1]['got_actual_v22'], args[4].pm_strings[0])
        self.assertEqual(result['result'], 'diagnostic_complete')
        self.assertFalse(result['accepted_for_release'])
        self.assertFalse(result['training_labels_produced'])
        self.assertFalse(result['clean_rgb_verified'])
        self.assertNotIn('records', result)

    def test_capture_disagreement_with_worker_cannot_complete(self):
        args = list(self.assembly_fixture())
        args[2]['fields_match'] = '2/2'
        with patch.dict(diag.PREFIX_ENDS, {'fixture': 1}), self.assertRaises(ValueError):
            diag.assemble(*args)

    def test_short_worker_output_cannot_complete(self):
        args = list(self.assembly_fixture())
        args[2]['frames'] = 1
        with patch.dict(diag.PREFIX_ENDS, {'fixture': 1}), self.assertRaises(ValueError):
            diag.assemble(*args)

    def test_nonfinite_values_refuse_diagnostic_serialization(self):
        with self.assertRaises(ValueError):
            diag.plain(float('nan'))

    def dataset_fixture(self):
        class Array:
            dtype = 'float64'
            shape = (3, 1)
            def __len__(self):
                return 3
            def tobytes(self):
                return b'fixed states'
        array = Array()
        lu = SimpleNamespace(get_episode_states=lambda *a: array,
                             get_episode_model_xml=lambda *a: '<model/>',
                             get_episode_meta=lambda *a: {'task': 'fixture'})
        worker = SimpleNamespace(a=SimpleNamespace(data_root='/data'), LU=lu,
                                 np=SimpleNamespace(ascontiguousarray=lambda x: x))
        e = {'dataset': 'fixture/lerobot', 'lerobot_episode_index': 4, 'frames': 3}
        return worker, e, array

    def test_dataset_hooks_bind_actual_returns_and_restore(self):
        worker, episode, array = self.dataset_fixture()
        original = worker.LU.get_episode_states
        sink = {}
        with diag.hooked_dataset_inputs(worker, episode, sink):
            for _ in range(2):
                self.assertIs(worker.LU.get_episode_states('/data/fixture/lerobot', 4), array)
            worker.LU.get_episode_model_xml('/data/fixture/lerobot', 4)
            worker.LU.get_episode_meta('/data/fixture/lerobot', 4)
        self.assertIs(worker.LU.get_episode_states, original)
        self.assertEqual(sink['get_episode_states']['calls'], 2)
        self.assertEqual(sink['get_episode_states']['sha256'], hashlib.sha256(b'fixed states').hexdigest())

    def test_wrong_or_missing_dataset_reads_refuse_completion(self):
        worker, episode, _ = self.dataset_fixture()
        original = worker.LU.get_episode_states
        with self.assertRaises(ValueError):
            with diag.hooked_dataset_inputs(worker, episode, {}):
                worker.LU.get_episode_states('/different', 4)
        self.assertIs(worker.LU.get_episode_states, original)
        with self.assertRaises(ValueError):
            with diag.hooked_dataset_inputs(worker, episode, {}):
                worker.LU.get_episode_states('/data/fixture/lerobot', 4)


if __name__ == '__main__':
    unittest.main()
