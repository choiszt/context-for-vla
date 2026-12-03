"""Small CPU fixtures for serial supervision; never import a simulator."""
import contextlib
import gzip
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import robocasa_legacy_pm_prefix_batch as batch


class BatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = SimpleNamespace(root=str(self.root), replay_code_dir='/worker/code/w8',
                                    eval_code_dir='/worker/code/bundle', release='/worker/release',
                                    data_root='/worker/code/inputs/prefix-data', out_dir=str(self.root/'out'),
                                    deadline_unix=time.time()+120)
        self.seen = []

    def fake(self, command, log, seconds, stop_requested):
        eid = command[command.index('--episode')+1]
        self.seen.append(eid)
        target = Path(command[command.index('--out')+1])
        count = batch.diagnostic.PREFIX_ENDS[eid]+1
        value = dict(version=batch.diagnostic.VERSION, result='diagnostic_complete', episode_id=eid,
                     prefix_frames=count, prefix_end_inclusive=count-1, accepted_for_release=False,
                     training_labels_produced=False, complete_episode=False, clean_rgb_verified=False,
                     trace=[dict(frame=i) for i in range(count)], new_mismatch_frames_in_prefix=[0])
        target.write_bytes(gzip.compress(json.dumps(value).encode()))
        self.assertGreater(seconds, 0)
        self.assertLessEqual(seconds, 900)
        self.assertEqual(command[command.index('--release')+1], '/worker/release')
        self.assertEqual(command[command.index('--data-root')+1], '/worker/code/inputs/prefix-data')
        return dict(exit_code=0, termination=None, pid=len(self.seen), process_group_cleared=True)

    def run_batch(self, runner):
        with contextlib.redirect_stdout(io.StringIO()):
            return batch.execute(self.args, runner)

    def test_five_serial_fresh_commands_and_nonpublication_summary(self):
        code, result = self.run_batch(self.fake)
        self.assertEqual(code, 0)
        self.assertEqual(self.seen, list(batch.diagnostic.PREFIX_ENDS))
        self.assertEqual([r['pid'] for r in result['rows']], [1, 2, 3, 4, 5])
        self.assertEqual(result['maximum_concurrent_prefixes'], 1)
        self.assertFalse(result['accepted_for_release'])
        self.assertFalse(result['simulation_acceptance'])
        self.assertFalse(result['training_labels_produced'])
        self.assertEqual(result['completed'], 5)

    def test_nonzero_exit_cannot_pass_even_with_complete_output_and_rest_continue(self):
        def fail_one(*args):
            value = self.fake(*args)
            if len(self.seen) == 2:
                value['exit_code'] = 9
            return value
        code, result = self.run_batch(fail_one)
        self.assertEqual(code, 2)
        self.assertEqual(result['completed'], 4)
        self.assertEqual(len(self.seen), 5)
        self.assertEqual(result['rows'][1]['result'], 'failed')

    def test_timeout_is_failed_and_never_trusted_as_complete(self):
        def timeout(*args):
            value = self.fake(*args)
            value['termination'] = 'timeout'
            return value
        code, result = self.run_batch(timeout)
        self.assertEqual(code, 2)
        self.assertEqual(result['completed'], 0)

    def test_expired_deadline_starts_nothing(self):
        self.args.deadline_unix = time.time()-1
        code, result = self.run_batch(self.fake)
        self.assertEqual(code, 2)
        self.assertEqual(self.seen, [])
        self.assertTrue(all(r['termination']=='not_started' for r in result['rows']))

    def test_interruption_or_unreaped_process_stops_new_prefixes(self):
        for why in ('interrupted', 'kill_pending'):
            self.args.out_dir = str(self.root/why)
            self.seen=[]
            def interrupted(*args):
                value=self.fake(*args);value['termination']=why;return value
            code,result=self.run_batch(interrupted)
            self.assertEqual(code,2)
            self.assertEqual(len(self.seen),1)
            self.assertEqual(result['completed'],0)

    def test_acceptance_claim_or_partial_trace_rejected(self):
        def bad_output(*args):
            value=self.fake(*args)
            command=args[0];path=Path(command[command.index('--out')+1])
            report=json.loads(gzip.decompress(path.read_bytes()))
            if len(self.seen)==1:report['accepted_for_release']=True
            else:report['trace'].pop()
            path.write_bytes(gzip.compress(json.dumps(report).encode()))
            return value
        code,result=self.run_batch(bad_output)
        self.assertEqual(code,2)
        self.assertEqual(result['completed'],0)

    def test_actual_child_success_and_timeout_are_reaped(self):
        result=batch.run_one([sys.executable,'-c','print("fixture")'],self.root/'success.log',1,grace=.5)
        self.assertEqual(result['exit_code'],0)
        start=time.monotonic()
        result=batch.run_one([sys.executable,'-c','import time; time.sleep(30)'],self.root/'timeout.log',.1,grace=.5)
        self.assertEqual(result['termination'],'timeout')
        self.assertIsNotNone(result['exit_code'])
        self.assertLess(time.monotonic()-start,2)

    def descendant(self, parent_exits, child_ignores_term):
        ready=self.root/'child-ready'
        child=('import pathlib,signal,time; '
               + ('signal.signal(signal.SIGTERM,signal.SIG_IGN); ' if child_ignores_term else '')
               + 'pathlib.Path('+repr(str(ready))+').write_text("ready"); '
               + '\nwhile True:\n print("pulse",flush=True); time.sleep(.01)')
        parent=('import subprocess,sys,pathlib,time\n'
                +'subprocess.Popen([sys.executable,"-u","-c",'+repr(child)+'])\n'
                +'while not pathlib.Path('+repr(str(ready))+').exists(): time.sleep(.01)\n'
                +('' if parent_exits else 'time.sleep(30)\n'))
        log=self.root/'descendant.log'
        result=batch.run_one([sys.executable,'-c',parent],log,1 if parent_exits else .2,grace=.5)
        before=log.read_bytes();time.sleep(.1)
        self.assertEqual(log.read_bytes(),before,'descendant kept running after supervisor returned')
        self.assertIn(result['termination'], ('descendants_survived','timeout','kill_pending'))
        if not result['process_group_cleared']:
            self.assertEqual(result['termination'],'kill_pending')

    def test_parent_exit_does_not_leave_its_child_running(self):
        self.descendant(parent_exits=True,child_ignores_term=False)

    def test_term_parent_exit_still_kills_term_ignoring_child(self):
        self.descendant(parent_exits=False,child_ignores_term=True)

    def test_unconfirmed_group_cleanup_stops_even_after_exit_zero(self):
        def unconfirmed(*args):
            result=self.fake(*args);result['process_group_cleared']=False;return result
        code,result=self.run_batch(unconfirmed)
        self.assertEqual(code,2)
        self.assertEqual(len(self.seen),1)
        self.assertEqual(result['rows'][0]['termination'],'kill_pending')

    def test_supervisor_exception_still_cleans_process_group(self):
        def broken():
            raise RuntimeError('fixture supervisor interruption')
        result=batch.run_one([sys.executable,'-c','import time; time.sleep(30)'],
                             self.root/'error.log',1,stop_requested=broken,grace=.5)
        self.assertEqual(result['termination'],'supervisor_error')
        self.assertTrue(result['process_group_cleared'])

    def test_cleanup_exception_is_unconfirmed_and_cannot_continue(self):
        original=batch.clear_group
        def failed_check(proc,grace):
            original(proc,grace)
            raise RuntimeError('fixture cleanup verification failed')
        with patch.object(batch,'clear_group',side_effect=failed_check):
            result=batch.run_one([sys.executable,'-c','import time; time.sleep(30)'],
                                 self.root/'cleanup-error.log',.1,grace=.5)
        self.assertEqual(result['termination'],'kill_pending')
        self.assertFalse(result['process_group_cleared'])

    def test_total_term_and_kill_confirmation_budget_is_twenty_seconds(self):
        clock=[0.0]
        def sleep(seconds):
            clock[0]+=seconds
        proc=SimpleNamespace(pid=123,poll=lambda: None)
        with patch.object(batch,'group_alive',return_value=True), \
                patch.object(batch.os,'killpg') as send, \
                patch.object(batch.time,'monotonic',side_effect=lambda: clock[0]), \
                patch.object(batch.time,'sleep',side_effect=sleep):
            self.assertFalse(batch.clear_group(proc,20))
        self.assertAlmostEqual(clock[0],20)
        self.assertEqual([call.args[1] for call in send.call_args_list],
                         [batch.signal.SIGTERM,batch.signal.SIGKILL])

    def test_prior_output_directory_never_overwritten(self):
        self.run_batch(self.fake)
        before=(Path(self.args.out_dir)/'batch-summary.json').read_bytes()
        with self.assertRaises(FileExistsError):self.run_batch(self.fake)
        self.assertEqual((Path(self.args.out_dir)/'batch-summary.json').read_bytes(),before)


if __name__=='__main__':
    unittest.main()
