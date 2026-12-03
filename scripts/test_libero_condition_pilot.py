"""CPU-only checks for experimental controls and the adapted official loop."""
import contextlib
import io
import json
import pathlib
import tempfile
import types
import unittest
import zipfile
from unittest import mock

import libero_conditions as conditions
import run_libero_condition_pilot as runner
import serve_condition_policy as server

try:
    import numpy as np
except ImportError:
    np = None


def example_oracle():
    return {"facts": [{"subject_label": "white mug", "reference_label": "yellow and white mug",
                        "relation": "left of", "inverse_relation": "right of"}],
            "points": {}, "producer_ms": 0.2, "reads_future_or_reward": False}


def write_pairing_fixture(root, row, offset=0):
    """Real, minimal numeric NPZ evidence in this test's temporary directory."""
    states = {"after_step_09": np.array([0., 1. + offset]),
              "after_step_09__policy_state": np.zeros(8),
              "after_step_09__image_sha256": np.zeros(32, dtype=np.uint8),
              "after_step_09__wrist_image_sha256": np.ones(32, dtype=np.uint8)}
    path = root / (row["episode_key"] + "-settle.npz")
    runner.save_settle_states(np, path, states)
    row.update(settle_states=path.name, settle_states_sha256=runner.sha_file(path),
               pairing_state_sha256=runner.reset_state_digest(states, "after_step_09"))
    return states


class ConditionsTests(unittest.TestCase):
    def test_preregistered_plan_and_paired_seed(self):
        self.assertEqual(len(conditions.plan()), 400)
        self.assertEqual(len(set(conditions.plan())), 400)
        self.assertEqual(len(conditions.plan(smoke=True)), 20)
        self.assertEqual(set(t for t, _, _ in conditions.plan()), set(range(5)))
        self.assertEqual(set(i for _, i, _ in conditions.plan()), set(range(20)))
        self.assertNotEqual(conditions.stable_seed(7, 0, 0, 0), conditions.stable_seed(7, 0, 0, 1))

    def test_prompt_preservation_and_controlled_counterfactual(self):
        instruction = "put the white mug on the plate"
        packets = {name: conditions.make_condition(instruction, example_oracle(), name)
                   for name in conditions.CONDITIONS}
        self.assertEqual(packets["baseline"]["prompt"], instruction)
        self.assertTrue(all(p["prompt"].startswith(instruction) for p in packets.values()))
        self.assertEqual(packets["correct"]["addition"].replace("left of", "right of"),
                         packets["mismatched"]["addition"])
        self.assertEqual(packets["redundant"]["addition"], " ".join(
            [instruction] * packets["redundant"]["redundant_repeats"]))
        self.assertEqual(len(set(p["prompt"] for p in packets.values())), 4)

    def test_current_geometry_and_observation_orientation(self):
        # Calibration coordinates use top-left origin; actual official pixels
        # mirror columns for OpenGL observations and both axes for OpenCV ones.
        self.assertEqual(conditions.opencv_to_policy_uv(20, 30, 101, 101, "opengl"), [0.8, 0.3])
        self.assertEqual(conditions.opencv_to_policy_uv(20, 30, 101, 101, "opencv"), [0.8, 0.7])
        self.assertEqual(conditions.projected_relation([0.8, 0.3], [0.2, 0.3])[0], "right of")
        self.assertEqual(conditions.projected_relation([0.5, 0.2], [0.5, 0.8])[0], "above")
        self.assertEqual(conditions.projected_relation([0.5, 0.5], [0.501, 0.501])[0], "near")
        with self.assertRaises(ValueError):
            conditions.projected_relation([float("nan"), 0], [0, 0])

    def test_resume_does_not_skip_errors_or_missing_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / "video.mp4").write_bytes(b"encoded")
            (root / "trace.jsonl").write_text("{}\n")
            rows = [{"episode_key": "a", "status": "error", "video": "video.mp4",
                     "trace": "trace.jsonl", "artifact_complete": True},
                    {"episode_key": "b", "status": "completed_failure", "video": "video.mp4",
                     "trace": "trace.jsonl", "artifact_complete": True},
                    {"episode_key": "c", "status": "completed_success", "video": "missing.mp4",
                     "trace": "trace.jsonl", "artifact_complete": True}]
            self.assertEqual(conditions.completed_keys(rows, root), {"b"})

    @unittest.skipIf(np is None, "numpy required for NPZ evidence")
    def test_rejected_attempt_does_not_poison_committed_pair_anchor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / "video.mp4").write_bytes(b"encoded")
            (root / "trace.jsonl").write_text("{}\n")
            committed = {"episode_key": "baseline", "status": "completed_success",
                         "video": "video.mp4", "trace": "trace.jsonl", "artifact_complete": True,
                         "task_id": 3, "init_id": 12}
            write_pairing_fixture(root, committed)
            rejected = dict(committed, episode_key="mismatched", status="error",
                            artifact_complete=False, pairing_state_sha256="rejected")
            rows = [committed, rejected]
            self.assertEqual(runner.load_paired_states(rows, root), {"3:12": committed["pairing_state_sha256"]})
            self.assertEqual(rows[-1]["pairing_state_sha256"], "rejected")
            self.assertEqual(runner.load_paired_states([rejected], root), {})

    @unittest.skipIf(np is None, "numpy required for NPZ evidence")
    def test_conflicting_committed_states_remain_fatal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / "video.mp4").write_bytes(b"encoded")
            (root / "trace.jsonl").write_text("{}\n")
            committed = {"episode_key": "baseline", "status": "completed_success",
                         "video": "video.mp4", "trace": "trace.jsonl", "artifact_complete": True,
                         "task_id": 3, "init_id": 12}
            write_pairing_fixture(root, committed)
            conflicting = dict(committed, episode_key="correct")
            write_pairing_fixture(root, conflicting, offset=0.01)
            with self.assertRaisesRegex(runner.PilotError, "Stored paired states differ"):
                runner.load_paired_states([committed, conflicting], root)
            del committed["pairing_state_sha256"]
            with self.assertRaisesRegex(runner.PilotError, "pairing digest does not match"):
                runner.load_paired_states([committed], root)

    @unittest.skipIf(np is None, "numpy required for NPZ evidence")
    def test_committed_missing_empty_corrupt_or_mismatched_npz_fails_closed(self):
        for damage in ("missing", "empty", "corrupt", "file_sha", "pairing_digest", "missing_sha"):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as directory:
                root = pathlib.Path(directory)
                (root / "video.mp4").write_bytes(b"encoded")
                (root / "trace.jsonl").write_text("{}\n")
                row = {"episode_key": "baseline", "status": "completed_success", "artifact_complete": True,
                       "video": "video.mp4", "trace": "trace.jsonl", "task_id": 0, "init_id": 0}
                write_pairing_fixture(root, row)
                path = root / row["settle_states"]
                if damage == "missing":
                    path.unlink()
                    (root / "video.mp4").unlink()  # Must not silently skip this committed row either.
                elif damage == "empty":
                    path.write_bytes(b"")
                elif damage == "corrupt":
                    path.write_bytes(b"not an NPZ")
                    row["settle_states_sha256"] = runner.sha_file(path)
                elif damage == "file_sha":
                    row["settle_states_sha256"] = "0" * 64
                elif damage == "pairing_digest":
                    row["pairing_state_sha256"] = "0" * 64
                else:
                    del row["settle_states_sha256"]
                saved_row = dict(row)
                with self.assertRaisesRegex(runner.PilotError, "Invalid committed pairing evidence"):
                    runner.load_paired_states([row], root)
                self.assertEqual(row, saved_row)

    @unittest.skipIf(np is None, "numpy required for NPZ evidence")
    def test_npz_object_arrays_and_oversize_expansion_are_rejected(self):
        for damage in ("object_array", "expanded_size", "declared_shape"):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as directory:
                root = pathlib.Path(directory)
                row = {"episode_key": "baseline"}
                states = write_pairing_fixture(root, row)
                path = root / row["settle_states"]
                if damage == "object_array":
                    states["extra"] = np.array([{"untrusted": True}], dtype=object)
                    np.savez(path, **states)
                elif damage == "expanded_size":
                    states["extra"] = np.zeros(1024 * 1024, dtype=np.uint8)
                    np.savez_compressed(path, **states)
                    self.assertLess(path.stat().st_size, 8192)
                else:
                    header = io.BytesIO()
                    np.lib.format.write_array_header_1_0(header, {"descr": "<f8", "fortran_order": False,
                                                                 "shape": (2 ** 40,)})
                    with zipfile.ZipFile(path, "w") as archive:
                        archive.writestr("huge.npy", header.getvalue())
                row["settle_states_sha256"] = runner.sha_file(path)
                with mock.patch.object(runner, "MAX_SETTLE_ARCHIVE_BYTES", 8192), \
                        self.assertRaisesRegex(runner.PilotError, "Invalid committed pairing evidence"):
                    runner.validate_pairing_evidence(row, root)

    def test_killed_jsonl_tail_is_preserved_and_retryable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "episodes.jsonl"
            path.write_bytes(b'{"status":"error"}\n{"partial":')
            self.assertEqual(len(conditions.read_jsonl(path)), 1)
            runner.repair_last_append(path)
            runner.append_jsonl(path, {"status": "completed_failure"})
            self.assertEqual(len(conditions.read_jsonl(path)), 2)
            self.assertEqual(len(list(path.parent.glob("*.partial-*"))), 1)

    def test_project_snapshot_does_not_require_git(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(runner.git_revision(pathlib.Path(directory), required=False))

    def test_orphan_attempt_artifacts_are_not_reused_or_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            for name in ("traces", "videos", "diagnostics"):
                (root / name).mkdir()
            key = conditions.episode_key(0, 0, "baseline")
            orphan = root / "traces" / (key + "-attempt001.jsonl")
            orphan.write_bytes(b'{"event":"policy_request","partial":')
            self.assertEqual(runner.next_attempt(root, key, []), 2)
            (root / "videos" / (key + "-attempt003.mp4")).write_bytes(b"unfinished")
            (root / "diagnostics" / (key + "-attempt004.png")).write_bytes(b"image")
            self.assertEqual(runner.next_attempt(root, key, []), 5)
            self.assertEqual(runner.next_attempt(root, key, [{"episode_key": key, "attempt": 8}]), 9)
            self.assertEqual(orphan.read_bytes(), b'{"event":"policy_request","partial":')

    def test_smoke_requires_baseline_success_and_complete_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            args = types.SimpleNamespace(output_dir=root, smoke=True, baseline_only=False)
            (root / "video.mp4").write_bytes(b"encoded")
            (root / "trace.jsonl").write_text("{}\n")
            rows = [{"episode_key": conditions.episode_key(t, i, c), "condition": c,
                     "status": "completed_failure", "success": False, "video": "video.mp4",
                     "trace": "trace.jsonl", "artifact_complete": True}
                    for t, i, c in conditions.plan(smoke=True)]
            summary = runner.summarize(args, conditions.plan(smoke=True), rows, 0)
            self.assertEqual(summary["exit_code"], 3)
            self.assertFalse(summary["smoke_passed"])
            rows[0].update(status="completed_success", success=True)
            summary = runner.summarize(args, conditions.plan(smoke=True), rows, 0)
            self.assertTrue(summary["smoke_passed"])
            (root / "video.mp4").unlink()
            summary = runner.summarize(args, conditions.plan(smoke=True), rows, 0)
            self.assertFalse(summary["smoke_passed"])

    @unittest.skipIf(np is None, "numpy required for NPZ evidence")
    def test_smoke_and_full_can_use_different_runtime_performance_gates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / "video.mp4").write_bytes(b"encoded")
            (root / "trace.jsonl").write_text("{}\n")
            rows = [{"episode_key": conditions.episode_key(t, i, c), "condition": c, "task_id": t, "init_id": i,
                     "status": "completed_success", "success": True, "video": "video.mp4",
                     "trace": "trace.jsonl", "artifact_complete": True}
                    for t, i, c in conditions.plan(smoke=True)]
            for row in rows:
                write_pairing_fixture(root, row)
            (root / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            (root / "summary.json").write_text(json.dumps({"smoke_passed": True, "planned_episodes": 20}))
            scientific_spec = {"experiment_seed": 7, "render_backend": "egl"}
            (root / "manifest.json").write_text(json.dumps({"specification": scientific_spec,
                                                           "runtime": {"max_env_step_seconds": 5}}))
            runner.validate_smoke(root, scientific_spec)
            (root / rows[0]["settle_states"]).unlink()
            with self.assertRaisesRegex(runner.PilotError, "Invalid committed pairing evidence"):
                runner.validate_smoke(root, scientific_spec)


@unittest.skipIf(np is None, "numpy required for model-interface/loop mocks")
class ServerTests(unittest.TestCase):
    def setUp(self):
        class SentencePiece:
            def encode(self, text, add_bos=False):
                return ([1] if add_bos else []) + list(text.encode("utf-8"))
        sp = SentencePiece()
        self.base = mock.Mock()
        def transform(obs):
            text = obs["prompt"].strip().replace("_", " ").replace("\n", " ")
            tokens = sp.encode(text, add_bos=True) + sp.encode("\n")
            n = min(200, len(tokens))
            return {"tokenized_prompt": np.array(tokens[:200] + [0] * max(0, 200 - len(tokens))),
                    "tokenized_prompt_mask": np.array([True] * n + [False] * (200 - n))}
        self.base._input_transform.side_effect = transform
        self.base.infer.side_effect = lambda obs, noise: {"actions": noise[:, :7].copy()}
        config = types.SimpleNamespace(discrete_state_input=False, max_token_len=200, action_horizon=10, action_dim=32)
        self.adapter = server.ConditionPolicy(self.base, config, types.SimpleNamespace(_tokenizer=sp))

    def infer(self, key, prompt, chunk=0):
        self.adapter.infer({server.CONTROL_KEY: {"protocol": conditions.PROTOCOL_VERSION,
                           "command": "reset", "episode_key": key}})
        return self.adapter.infer({"prompt": prompt, "observation/state": np.zeros(8),
            server.CONTROL_KEY: {"protocol": conditions.PROTOCOL_VERSION, "command": "infer",
            "episode_key": key, "experiment_seed": 7, "task_id": 0, "init_id": 0, "chunk_index": chunk}})

    def test_noise_pairs_conditions_but_changes_chunks(self):
        a = self.infer("correct", "a useful prompt")
        b = self.infer("wrong", "a wrong prompt")
        c = self.infer("wrong", "a wrong prompt", chunk=1)
        self.assertEqual(a["context_audit"]["noise_sha256"], b["context_audit"]["noise_sha256"])
        self.assertNotEqual(a["context_audit"]["noise_sha256"], c["context_audit"]["noise_sha256"])
        self.assertEqual(a["context_audit"]["noise_shape"], [10, 32])
        self.assertNotIn(server.CONTROL_KEY, self.base.infer.call_args[0][0])
        self.assertEqual(self.base.reset.call_count, 3)

    def test_truncation_prevents_model_forward(self):
        result = self.infer("a", "x" * 201)
        self.assertEqual(result["error"], "prompt_truncated")
        self.assertTrue(result["context_audit"]["truncated"])
        self.base.infer.assert_not_called()

    def test_missing_reset_and_tokenizer_mismatch_fail_closed(self):
        with self.assertRaises(ValueError):
            self.adapter.infer({server.CONTROL_KEY: {"protocol": conditions.PROTOCOL_VERSION,
                "command": "infer", "episode_key": "not-reset"}})
        self.base._input_transform.side_effect = lambda obs: {
            "tokenized_prompt": np.array([999]), "tokenized_prompt_mask": np.array([True])}
        with self.assertRaisesRegex(ValueError, "tokenization differs"):
            self.infer("a", "prompt")


@unittest.skipIf(np is None, "numpy required for official-loop mock")
class LoopTests(unittest.TestCase):
    def setup_case(self, directory, inference_failure=False):
        root = pathlib.Path(directory)
        for subdir in ("videos", "traces", "diagnostics"):
            (root / subdir).mkdir()
        args = types.SimpleNamespace(output_dir=root, seed=7, request_timeout=10,
                                     smoke=True, baseline_only=False)
        observation = {"agentview_image": np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3),
                       "robot0_eye_in_hand_image": np.zeros((8, 8, 3), dtype=np.uint8),
                       "robot0_eef_pos": np.zeros(3), "robot0_eef_quat": np.array([0., 0., 0., 1.]),
                       "robot0_gripper_qpos": np.zeros(2)}
        class Env:
            def __init__(self):
                self.actions = []
            def seed(self, value):
                self.seed_value = value
            def reset(self):
                self.actions = []
            def set_init_state(self, value):
                return observation
            def get_sim_state(self):
                return np.array([len(self.actions), 0., 1.])
            def step(self, action):
                self.actions.append(action)
                return observation, 0.0, len(self.actions) >= 17, {}
        env = Env()
        class Writer:
            def __init__(self, path, fps):
                pathlib.Path(path).write_bytes(b"fake-video")
            def append_data(self, image):
                pass
            def close(self):
                pass
        official = types.SimpleNamespace(np=np, LIBERO_DUMMY_ACTION=[0.] * 6 + [-1.],
            imageio=types.SimpleNamespace(get_writer=Writer),
            image_tools=types.SimpleNamespace(convert_to_uint8=lambda x: x,
                                               resize_with_pad=lambda x, h, w: x),
            _quat2axisangle=lambda q: np.zeros(3))
        client = mock.Mock()
        requests = []
        def infer(obs):
            control = obs[runner.CONTROL_KEY]
            if control["command"] == "reset":
                return {"context_audit": {"reset": True}}
            requests.append(obs)
            if inference_failure:
                raise RuntimeError("simulated policy disconnect")
            return {"actions": np.zeros((10, 7)), "context_audit": {
                "protocol": conditions.PROTOCOL_VERSION, "episode_key": control["episode_key"],
                "chunk_index": control["chunk_index"], "prompt": obs["prompt"],
                "noise_seed": conditions.stable_seed(7, 0, 0, control["chunk_index"]),
                "tokens_before_truncation": 20, "truncated": False}}
        client.infer.side_effect = infer
        return args, official, client, env, observation, requests

    def test_official_wait_flip_chunk_and_terminal_success(self):
        with tempfile.TemporaryDirectory() as directory:
            args, official, client, env, obs, requests = self.setup_case(directory)
            with mock.patch.object(runner, "current_oracle_facts", return_value=example_oracle()), \
                    mock.patch.object(runner, "projected_debug_image"):
                row, code = runner.run_episode(official, client, env, "pick the mug", 0, 0, "baseline",
                                               np.array([1., 2.]), args, 1, {})
            self.assertEqual(code, 0)
            self.assertEqual(row["status"], "completed_success")
            self.assertEqual(env.actions[:10], [official.LIBERO_DUMMY_ACTION] * 10)
            self.assertEqual(row["control_steps"], 7)
            self.assertEqual(row["policy_calls"], 2)
            np.testing.assert_array_equal(requests[0]["observation/image"], obs["agentview_image"][::-1, ::-1])
            self.assertEqual(requests[0]["prompt"], "pick the mug")
            self.assertEqual(row["frames"], 7)
            self.assertEqual(row["settle_states_sha256"], runner.sha_file(args.output_dir / row["settle_states"]))
            self.assertEqual(runner.validate_pairing_evidence(row, args.output_dir), row["pairing_state_sha256"])
            self.assertEqual(conditions.completed_keys(conditions.read_jsonl(args.output_dir / "episodes.jsonl"),
                                                      args.output_dir), {row["episode_key"]})

    def test_exception_is_retryable_error_not_success_or_terminal_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            args, official, client, env, obs, requests = self.setup_case(directory, inference_failure=True)
            with mock.patch.object(runner, "current_oracle_facts", return_value=example_oracle()), \
                    mock.patch.object(runner, "projected_debug_image"):
                row, code = runner.run_episode(official, client, env, "pick the mug", 0, 0, "correct",
                                               np.array([1., 2.]), args, 1, {})
            self.assertEqual(code, 2)
            self.assertEqual(row["status"], "error")
            self.assertFalse(row["success"])
            self.assertEqual(conditions.completed_keys([row], args.output_dir), set())

    def test_pair_mismatch_keeps_exact_settle_states_and_never_infers(self):
        with tempfile.TemporaryDirectory() as directory:
            args, official, client, env, obs, requests = self.setup_case(directory)
            anchors = {"0:0": "different-state-hash"}
            row, code = runner.run_episode(official, client, env, "pick the mug", 0, 0, "mismatched",
                                           np.array([1., 2.]), args, 1, anchors)
            self.assertEqual(code, 5)
            self.assertEqual(row["status"], "error")
            self.assertEqual(row["control_steps"], 0)
            self.assertEqual(requests, [])
            self.assertEqual(anchors, {"0:0": "different-state-hash"})
            with np.load(args.output_dir / row["settle_states"], allow_pickle=False) as states:
                self.assertEqual(len([name for name in states.files if "__" not in name]), 12)
                np.testing.assert_array_equal(states["restored"], [0., 0., 1.])
                np.testing.assert_array_equal(states["after_step_09"], [10., 0., 1.])
                self.assertEqual(runner.hashlib.sha256(states["after_step_09"].tobytes()).hexdigest(),
                                 row["settled_state_sha256"])
            trace = conditions.read_jsonl(args.output_dir / row["trace"])
            state_event = next(event for event in trace if event["event"] == "settled_state")
            self.assertFalse(state_event["matches_anchor"])
            self.assertEqual(state_event["anchor_sha256"], "different-state-hash")
            self.assertEqual(trace[-1]["status"], "error")

    def test_reset_diagnostics_copy_hidden_state_without_rng_or_simulation_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            args, official, client, env, obs, requests = self.setup_case(directory)
            warmstart = np.array([1., 2.])
            body_pos = np.array([[3., 4., 5.]])
            initial_joint = np.array([6., 7.])
            env.sim = types.SimpleNamespace(data=types.SimpleNamespace(qacc_warmstart=warmstart),
                                            model=types.SimpleNamespace(body_pos=body_pos))
            controller = types.SimpleNamespace(initial_joint=initial_joint, new_update=True)
            env.env = types.SimpleNamespace(robots=[types.SimpleNamespace(controller=controller)])
            before = np.random.get_state()
            states = runner.capture_reset_state(np, env, "restored")
            after = np.random.get_state()
            np.testing.assert_array_equal(before[1], after[1])
            self.assertEqual(before[2:], after[2:])
            self.assertEqual(env.actions, [])
            warmstart[:] = 0
            body_pos[:] = 0
            initial_joint[:] = 0
            np.testing.assert_array_equal(states["restored__data__qacc_warmstart"], [1., 2.])
            np.testing.assert_array_equal(states["restored__model__body_pos"], [[3., 4., 5.]])
            np.testing.assert_array_equal(states["restored__controller_0__initial_joint"], [6., 7.])

    def test_pair_digest_detects_fixture_changes_with_identical_flat_state(self):
        states = {"settled": np.array([1., 2.]),
                  "settled__model__body_pos": np.array([[0.1, 0.2, 0.3]])}
        original = runner.reset_state_digest(states, "settled")
        states["settled__model__body_pos"][0, 0] += 0.01
        self.assertNotEqual(runner.reset_state_digest(states, "settled"), original)
        np.testing.assert_array_equal(states["settled"], [1., 2.])

    def test_changed_initial_image_fails_pairing_even_with_identical_flat_state(self):
        with tempfile.TemporaryDirectory() as directory:
            args, official, client, env, obs, requests = self.setup_case(directory)
            anchors = {}
            with mock.patch.object(runner, "current_oracle_facts", return_value=example_oracle()), \
                    mock.patch.object(runner, "projected_debug_image"):
                baseline, code = runner.run_episode(official, client, env, "pick the mug", 0, 0,
                                                     "baseline", np.array([1., 2.]), args, 1, anchors)
                self.assertEqual(code, 0)
                inferred = len(requests)
                obs["agentview_image"][0, 0, 0] ^= 1
                changed, code = runner.run_episode(official, client, env, "pick the mug", 0, 0,
                                                   "correct", np.array([1., 2.]), args, 1, anchors)
            self.assertEqual(code, 5)
            self.assertEqual(len(requests), inferred)
            self.assertEqual(changed["settled_state_sha256"], baseline["settled_state_sha256"])
            self.assertNotEqual(changed["initial_image_sha256"], baseline["initial_image_sha256"])
            self.assertNotEqual(changed["pairing_state_sha256"], baseline["pairing_state_sha256"])

    def test_fresh_constructor_randomness_is_paired_across_prior_history(self):
        created = []
        def constructor(task, resolution, seed):
            env = object()
            created.append((env, np.random.uniform(), runner.random.random(), seed))
            return env, "instruction"
        official = types.SimpleNamespace(np=np, LIBERO_ENV_RESOLUTION=256, _get_libero_env=constructor)
        args = types.SimpleNamespace(seed=7, request_timeout=10)
        runner.create_episode_env(official, "task3", args, 3, 12)
        np.random.uniform(size=100)
        for _ in range(100):
            runner.random.random()
        runner.create_episode_env(official, "task3", args, 3, 12)
        self.assertIsNot(created[0][0], created[1][0])
        self.assertEqual(created[0][1:], created[1][1:])

    def test_disabled_performance_gate_preserves_slow_successful_loop(self):
        with tempfile.TemporaryDirectory() as directory:
            args, official, client, env, obs, requests = self.setup_case(directory)
            clock = [0.0]
            original_step = env.step
            def slow_step(action):
                result = original_step(action)
                clock[0] += 6
                return result
            env.step = slow_step
            with mock.patch.object(runner.time, "perf_counter", side_effect=lambda: clock[0]), \
                    mock.patch.object(runner, "current_oracle_facts", return_value=example_oracle()), \
                    mock.patch.object(runner, "projected_debug_image"):
                row, code = runner.run_episode(official, client, env, "pick the mug", 0, 0, "baseline",
                                               np.array([1., 2.]), args, 1, {})
            self.assertEqual(code, 0)
            self.assertEqual(row["status"], "completed_success")
            self.assertEqual(row["control_steps"], 7)
            self.assertEqual(row["policy_calls"], 2)
            self.assertEqual(row["runtime_diagnostics"]["max_env_step_seconds"], 0)
            self.assertEqual(env.actions[:10], [official.LIBERO_DUMMY_ACTION] * 10)

    def test_slow_control_step_is_persisted_technical_error_even_if_done(self):
        with tempfile.TemporaryDirectory() as directory:
            args, official, client, env, obs, requests = self.setup_case(directory)
            args.max_env_step_seconds = 5
            clock = [0.0]
            original_step = env.step
            def slow_step(action):
                result = original_step(action)
                if len(env.actions) > 10:
                    clock[0] += 6
                    return result[0], result[1], True, result[3]
                return result
            env.step = slow_step
            with mock.patch.object(runner.time, "perf_counter", side_effect=lambda: clock[0]), \
                    mock.patch.object(runner, "current_oracle_facts", return_value=example_oracle()), \
                    mock.patch.object(runner, "projected_debug_image"):
                row, code = runner.run_episode(official, client, env, "pick the mug", 0, 0, "baseline",
                                               np.array([1., 2.]), args, 1, {})
            self.assertEqual(code, 7)
            self.assertEqual(row["status"], "error")
            self.assertFalse(row["success"])
            self.assertFalse(row["artifact_complete"])
            self.assertEqual(row["control_steps"], 1)  # The action was actually executed.
            self.assertEqual(len(env.actions), 11)
            self.assertEqual(row["policy_calls"], 1)
            self.assertEqual(row["error"]["reason"], "performance_gate_failed")
            self.assertEqual(row["error"]["phase"], "env_step")
            self.assertEqual(row["error"]["elapsed_seconds"], 6)
            self.assertEqual(row["error"]["max_env_step_seconds"], 5)
            persisted = conditions.read_jsonl(args.output_dir / "episodes.jsonl")
            self.assertEqual(persisted[-1]["error"]["reason"], "performance_gate_failed")
            self.assertEqual(conditions.completed_keys(persisted, args.output_dir), set())
            trace = conditions.read_jsonl(args.output_dir / row["trace"])
            self.assertEqual(trace[-1]["event"], "episode_end")
            self.assertEqual(trace[-1]["error"]["reason"], "performance_gate_failed")
            summary = runner.summarize(args, [(0, 0, "baseline")], persisted, code)
            self.assertEqual(summary["completed_episodes"], 0)
            self.assertEqual(summary["error_attempts"], 1)
            self.assertFalse(summary["smoke_passed"])

    def test_slow_settle_step_stops_before_policy_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            args, official, client, env, obs, requests = self.setup_case(directory)
            args.max_env_step_seconds = 5
            clock = [0.0]
            original_step = env.step
            def slow_step(action):
                result = original_step(action)
                clock[0] += 6
                return result
            env.step = slow_step
            with mock.patch.object(runner.time, "perf_counter", side_effect=lambda: clock[0]), \
                    mock.patch.object(runner, "current_oracle_facts", return_value=example_oracle()), \
                    mock.patch.object(runner, "projected_debug_image"):
                row, code = runner.run_episode(official, client, env, "pick the mug", 0, 0, "baseline",
                                               np.array([1., 2.]), args, 1, {})
            self.assertEqual(code, 7)
            self.assertEqual(row["error"]["phase"], "settle_step")
            self.assertEqual(row["control_steps"], 0)
            self.assertEqual(row["policy_calls"], 0)
            self.assertEqual(requests, [])
            self.assertEqual(env.actions, [official.LIBERO_DUMMY_ACTION])
            self.assertEqual(conditions.completed_keys([row], args.output_dir), set())


if __name__ == "__main__":
    unittest.main()
