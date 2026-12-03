#!/usr/bin/env python3
"""Small CPU fixtures for release/audit failures; no simulator or dataset required."""
import argparse
import contextlib
from copy import deepcopy
import gzip
import io
import json
import pathlib
import random
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

HERE = pathlib.Path(__file__).resolve().parent
SCRIPTS = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SCRIPTS / "w8/robocasa"))
import robocasa_steps_audit as audit
import robocasa_steps as rs
import robocasa_steps_verify as verify


def step(key="place", subject=(), uses=("in:a>b",)):
    return {"key": key, "requires": [], "persistent": True, "subject": list(subject), "moved": False,
            "release": False, "uses": list(uses), "entities": ["obj:a", "obj:b"]}


def fixture():
    plan = [step()]
    frames = [("0", "0", "1", "0", "")] * 4
    labels, events = rs.replay_bits(plan, frames)
    records = [{"c": c, "p": p, "f": f, "s": s, "h": h, "v": [False], "d": "0",
                "cur": l["cur"], "ph": l["phase"]} for (c, p, f, s, h), l in zip(frames, labels)]
    res = {"episode_id": "Task-000000", "task": "Task", "start": 0, "frames": 4, "error": None,
           "meta": {"plan": plan, "signals": ["in:a>b"], "signal_entities": {"in:a>b": ["obj:a", "obj:b"]},
                    "success": {"uses": ["in:a>b"], "entities": ["obj:a", "obj:b"]}},
           "records": records, "events": events, "first_ok": None, "ok": "0000", "selfcheck": {},
           "versions": {"robocasa_steps_sha256": audit.sha(SCRIPTS / "w8/robocasa/robocasa_steps.py"),
                        "replay_driver_sha256": audit.sha(SCRIPTS / "w8/robocasa/robocasa_steps_replay.py")}}
    vr = {"episode_id": res["episode_id"], "task": "Task", "start": 0, "frames": 4, "error": None,
          "scene": {"entities": ["obj:a", "obj:b"]},
          "records": [{"px": [[30, 0, 0], [30, 0, 0]]} for _ in records],
          "versions": {"seg_method": "nomsaa-context",
                       "robocasa_context_v23_sha256": audit.sha(SCRIPTS / "w8/robocasa/robocasa_context_v23.py"),
                       "w8rc_state_sha256": audit.sha(SCRIPTS / "w8/robocasa/w8rc_state.py")}}
    return res, vr


def dump_gz(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump(obj, f)


class RecordsTest(unittest.TestCase):
    def run_records(self, res=None, vr=None, extra_manifest=False, two_versions=False):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            if res is not None:
                dump_gz(root / "steps/Task/Task-000000.steps.json.gz", res)
            if vr is not None:
                dump_gz(root / "vis/Task/Task-000000.w8rc.json.gz", vr)
            manifest = [{"episode_id": "Task-000000", "task": "Task", "start": 0, "frames": 4}]
            if extra_manifest:
                manifest.append({"episode_id": "Other-000001", "task": "Other"})
            (root / "episodes.json").write_text(json.dumps(manifest))
            args = argparse.Namespace(steps=[str(root / "steps")], w8rc=[str(root / "vis")],
                                      scripts=str(SCRIPTS), expect=str(root / "episodes.json"), cuts=2,
                                      seed=0, out=str(root / "audit.json"))
            if two_versions:
                args.w8rc.append(str(root / "old"))
            with contextlib.redirect_stdout(io.StringIO()):
                ok = audit.cmd_records(args)
            return ok, json.loads((root / "audit.json").read_text())

    def assert_block(self, result, check):
        ok, obj = result
        self.assertFalse(ok)
        self.assertEqual(obj["meta"]["release_gate"]["status"], "blocked")
        self.assertTrue(any(r["check"] == check and r["status"] == "fail" for r in obj["results"]))

    def test_missing_visibility_cannot_pass(self):
        self.assert_block(self.run_records(fixture()[0]), "coverage:visibility-record")

    def test_missing_expected_episode_cannot_pass(self):
        self.assert_block(self.run_records(*fixture(), extra_manifest=True), "coverage:steps-record")

    def test_empty_audit_cannot_pass(self):
        self.assert_block(self.run_records(), "coverage:empty-audit")

    def test_old_version_fallback_forbidden(self):
        self.assert_block(self.run_records(*fixture(), two_versions=True), "coverage:visibility-version")

    def test_wrong_segmentation_code_cannot_pass(self):
        res, vr = fixture()
        vr["versions"]["w8rc_state_sha256"] = "old-source"
        self.assert_block(self.run_records(res, vr), "coverage:visibility-identity")

    def test_equal_frame_count_different_start_cannot_pass(self):
        res, vr = fixture()
        vr["start"] = 1
        self.assert_block(self.run_records(res, vr), "coverage:visibility-identity")

    def test_truncated_record_with_full_length_header_cannot_pass(self):
        res, vr = fixture()
        res["records"].pop()
        self.assert_block(self.run_records(res, vr), "coverage:steps-manifest")

    def test_missing_entity_channel_blocks(self):
        res, vr = fixture()
        vr["scene"]["entities"] = ["obj:a"]
        for frame in vr["records"]:
            frame["px"] = frame["px"][:1]
        self.assert_block(self.run_records(res, vr), "coverage:entity-channel")

    def test_all_objects_visible_still_does_not_prove_field_visibility(self):
        self.assert_block(self.run_records(*fixture()), "unresolved:field-witness")

    def test_one_visible_relation_endpoint_not_enough(self):
        res, _ = fixture()
        vis = [{"obj:a": [True, False, False], "obj:b": [False] * 3}] * 4
        self.assertFalse(any(row[0] for row in audit.candidate_support(res, vis)[0]))

    def test_disjoint_camera_views_do_not_witness_relation(self):
        res, _ = fixture()
        vis = [{"obj:a": [True, False, False], "obj:b": [False, True, False]}] * 4
        self.assertFalse(any(row[0] for row in audit.candidate_support(res, vis)[0]))

    def test_independent_signals_can_have_different_observation_times(self):
        res, _ = fixture()
        res["meta"]["signals"] = ["a", "b"]
        res["meta"]["signal_entities"] = {"a": ["obj:a"], "b": ["obj:b"]}
        res["meta"]["plan"][0]["uses"] = ["a", "b"]
        for r in res["records"]:
            r["v"] = [True, True]
        vis = [{"obj:a": [True, False, False]}, {"obj:b": [True, False, False]}, {}, {}]
        supported = audit.candidate_support(res, vis)[0]
        self.assertEqual([s[0] for s in supported], [False, True, True, True])
        res["records"][2]["v"][0] = False
        self.assertFalse(audit.candidate_support(res, vis)[0][2][0])

    def test_hidden_held_identity_is_not_passed_through(self):
        frames = [("00", "00", "11", "0", "a"), ("00", "00", "11", "0", "b")]
        rem, perturbed, held_only = audit.remembered_frames(frames, [[True, True]] * 2, [True] * 2,
                                                          [True, False], random.Random(0))
        self.assertEqual(rem[1][-1], "a")
        self.assertEqual(held_only[1][-1], "a")
        self.assertNotEqual(perturbed[1][-1], "b")
        plan = [step("a", ["a"]), step("b", ["b"])]
        actual = rs.replay_bits(plan, frames)[0]
        changed = rs.replay_bits(plan, held_only)[0]
        self.assertNotEqual(actual[1]["cur"], changed[1]["cur"])

    def test_tsim_error_is_blocking_not_only_metadata(self):
        agg, errors = audit.oa.Agg(), []
        audit.add_sim_result(agg, errors, ("Task", "Task-000000", 2, None, {"error": "bad replay"}))
        self.assertEqual(len(errors), 1)
        self.assertEqual(agg.rows()[0]["status"], "fail")
        self.assertEqual(agg.rows()[0]["check"], "coverage:T-sim-execution")


class PrefetchTest(unittest.TestCase):
    def make_inputs(self, root, count):
        paths, vis_idx, manifest = [], {}, []
        for i in range(count):
            res, vr = fixture()
            eid = "Task-%06d" % i
            res["episode_id"] = vr["episode_id"] = eid
            # Vary hidden evidence so each episode consumes different random
            # draws, making an out-of-order audit observable in the RNG trace.
            for t, frame in enumerate(vr["records"]):
                if (i + t) % 3:
                    frame["px"] = [[0, 0, 0], [0, 0, 0]]
            path = root / "steps/Task" / (eid + ".steps.json.gz")
            vp = root / "vis/Task" / (eid + ".w8rc.json.gz")
            dump_gz(path, res)
            dump_gz(vp, vr)
            paths.append(str(path))
            vis_idx[eid] = str(vp)
            manifest.append({"episode_id": eid, "task": "Task", "start": 0, "frames": 4})
        (root / "episodes.json").write_text(json.dumps(manifest))
        return paths, vis_idx, manifest

    def args(self, root, workers):
        return argparse.Namespace(steps=[str(root / "steps")], w8rc=[str(root / "vis")],
                                  scripts=str(SCRIPTS), expect=str(root / "episodes.json"),
                                  cuts=3, seed=17, read_workers=workers,
                                  out=str(root / ("audit-%d.json" % workers)))

    def run_audit(self, args):
        with contextlib.redirect_stdout(io.StringIO()):
            ok = audit.cmd_records(args)
        obj = json.loads(pathlib.Path(args.out).read_text())
        prefetch = obj["meta"].pop("input_prefetch")
        self.assertEqual(prefetch["read_workers"], args.read_workers)
        self.assertEqual(prefetch["max_episode_buffers"], args.read_workers)
        return ok, obj

    def test_parallel_matches_serial_results_and_rng_with_reordered_reads(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            self.make_inputs(root, 12)
            original_load, original_remember = audit.oa.load_json, audit.remembered_frames
            outputs, traces = [], []
            for workers in (1, 8):
                completion, trace = [], []
                second_done = threading.Event()
                def delayed_load(path):
                    path = str(path)
                    if workers == 8 and path.endswith("Task-000000.steps.json.gz"):
                        if not second_done.wait(5):
                            raise AssertionError("parallel input did not start")
                    value = original_load(path)
                    if path.endswith(".steps.json.gz"):
                        completion.append(pathlib.Path(path).name)
                        if path.endswith("Task-000001.steps.json.gz"):
                            second_done.set()
                    return value
                def traced_remember(*args):
                    before = args[-1].getstate()
                    value = original_remember(*args)
                    trace.append((before, args[-1].getstate(), deepcopy(value)))
                    return value
                with patch.object(audit.oa, "load_json", side_effect=delayed_load), \
                        patch.object(audit, "remembered_frames", side_effect=traced_remember):
                    outputs.append(self.run_audit(self.args(root, workers)))
                traces.append(trace)
                if workers == 8:
                    self.assertLess(completion.index("Task-000001.steps.json.gz"),
                                    completion.index("Task-000000.steps.json.gz"))
            self.assertEqual(outputs[0], outputs[1])
            self.assertEqual(traces[0], traces[1])
            self.assertEqual(len(traces[0]), 12)

    def test_one_shared_read_budget_and_eight_episode_window(self):
        paths = ["Task-%06d.steps.json.gz" % i for i in range(24)]
        vis_idx = {p.split(".")[0]: p.replace(".steps.", ".w8rc.") for p in paths}
        lock, first_wave = threading.Lock(), threading.Barrier(8)
        active = peak_active = peak_buffered = 0
        buffered, kinds, consumed = set(), set(), []
        caller = threading.get_ident()
        def load(path):
            nonlocal active, peak_active, peak_buffered
            eid = path.split(".")[0]
            is_steps = ".steps." in path
            with lock:
                active += 1
                peak_active = max(peak_active, active)
                kinds.add("steps" if is_steps else "visibility")
                buffered.add(eid)
                peak_buffered = max(peak_buffered, len(buffered))
            try:
                if is_steps and int(eid.rsplit("-", 1)[1]) < 8:
                    first_wave.wait(5)
                time.sleep(0.002)
                return {"error": None, "episode_id": eid}
            finally:
                with lock:
                    active -= 1
        def consume(path, res, steps_error, vr, visibility_error):
            self.assertEqual(threading.get_ident(), caller)
            self.assertIsNone(steps_error)
            self.assertIsNone(visibility_error)
            self.assertEqual(res["episode_id"], vr["episode_id"])
            # Let queued reads advance while this episode still owns its slot.
            time.sleep(0.003)
            with lock:
                self.assertLessEqual(len(buffered), 8)
                buffered.remove(res["episode_id"])
            consumed.append(path)
        with patch.object(audit.oa, "load_json", side_effect=load):
            audit.consume_record_inputs(paths, vis_idx, {}, consume, workers=8)
        self.assertEqual(consumed, paths)
        self.assertEqual(peak_active, 8)
        self.assertEqual(peak_buffered, 8)
        self.assertEqual(kinds, {"steps", "visibility"})
        self.assertFalse(buffered)

    def test_read_errors_remain_per_episode_blockers_and_later_rows_survive(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            paths, vis_idx, _ = self.make_inputs(root, 7)
            with gzip.open(paths[0], "wt") as out:
                out.write("not json")
            p = pathlib.Path(paths[1])
            p.write_bytes(p.read_bytes()[:-8])
            with gzip.open(vis_idx["Task-000002"], "wt") as out:
                out.write("not json")
            p = pathlib.Path(vis_idx["Task-000003"])
            p.write_bytes(p.read_bytes()[:-8])
            original_load = audit.oa.load_json
            def load(path):
                if str(path) == paths[4]:
                    raise OSError("fixture steps read failure")
                if str(path) == vis_idx["Task-000005"]:
                    raise OSError("fixture visibility read failure")
                return original_load(path)
            with patch.object(audit.oa, "load_json", side_effect=load):
                serial = self.run_audit(self.args(root, 1))
                parallel = self.run_audit(self.args(root, 8))
            self.assertEqual(serial, parallel)
            ok, obj = parallel
            self.assertFalse(ok)
            self.assertEqual(obj["meta"]["episodes"], 4)
            self.assertEqual(obj["meta"]["episodes_with_visibility"], 1)
            for check, ids in (("coverage:steps-record", {0, 1, 4}),
                               ("coverage:visibility-record", {2, 3, 5})):
                row = next(r for r in obj["results"] if r["check"] == check)
                self.assertEqual(row["violations"], 3)
                self.assertEqual({x["episode"] for x in row["examples"]},
                                 {"Task-%06d" % i for i in ids})
            self.assertTrue(any(r["check"] == "unresolved:field-witness" for r in obj["results"]))

    def test_outside_scope_is_not_read_and_worker_limit_is_enforced(self):
        got = []
        with patch.object(audit.oa, "load_json", side_effect=AssertionError("outside scope read")):
            audit.consume_record_inputs(["Task-000000.steps.json.gz"], {}, {"other": {}},
                                        lambda *row: got.append(row))
        self.assertEqual(got, [("Task-000000.steps.json.gz", None, None, None, None)])
        for workers in (0, 9, True):
            with self.subTest(workers=workers), self.assertRaises(ValueError):
                audit.consume_record_inputs([], {}, {}, lambda *row: None, workers)


class ReleaseListTest(unittest.TestCase):
    def row(self):
        return {"episode_id": "Task-000000", "first_success": None, "complete_at": 12,
                "label_mismatch_frames": 0, "violations": [], "selfcheck": {}, "never_done": [],
                "pass": False, "reasons": [], "annotation_done_start": 10}

    def release(self, row):
        args = argparse.Namespace(expect=None, replay=["fixture"])
        return verify.release_lists({"Task": [row]}, [], {row["episode_id"]}, args)

    def test_only_unreproduced_success_can_be_flagged(self):
        out = self.release(self.row())
        self.assertEqual(len(out["flag"]), 1)
        self.assertFalse(out["excluded_episode_ids"])

    def test_common_failures_precede_no_success_exception(self):
        for field, bad in (("label_mismatch_frames", 1), ("violations", [{"step": "x"}]),
                           ("selfcheck", {"contact": 1})):
            with self.subTest(field=field):
                r = self.row()
                r[field] = bad
                r["reasons"] = [field]
                out = self.release(r)
                self.assertFalse(out["flag"])
                self.assertEqual(len(out["failing"]), 1)
                self.assertEqual(out["excluded_episode_ids"], [r["episode_id"]])


if __name__ == "__main__":
    unittest.main()
