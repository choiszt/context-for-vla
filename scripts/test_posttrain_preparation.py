"""Scientific pairing and asset-integrity invariants for post-training prep."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from prepare_posttrain_assets import download, safe_relative, valid_file
from prepare_posttrain_matrix import build_matrix, build_splits


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((Path(__file__).resolve().parents[1] / "configs/posttrain-20260920.json").read_text())
        self.config["dataset"].update(expected_episodes=80, expected_tasks=2)
        self.episodes = [{"episode_index": i, "tasks": ["task_" + str(i // 40)], "length": 100 + i}
                         for i in range(80)]

    def test_nested_disjoint_task_preserving_splits(self):
        split = build_splits(self.episodes, self.config)
        previous = set()
        validation = set(split["validation"])
        for fraction in self.config["dataset"]["fractions"]:
            subset = split["subsets"][str(fraction)]
            current = set(subset["episodes"])
            self.assertFalse(current & validation)
            self.assertLessEqual(previous, current)
            self.assertEqual(set(subset["per_task_count"]), {"task_0", "task_1"})
            previous = current
        self.assertEqual(previous | validation, set(range(80)))
        self.assertEqual(build_splits(list(reversed(self.episodes)), self.config), split)

    def test_reject_ambiguous_identity(self):
        duplicate = copy.deepcopy(self.episodes)
        duplicate[-1]["episode_index"] = duplicate[0]["episode_index"]
        with self.assertRaises(ValueError):
            build_splits(duplicate, self.config)
        multi = copy.deepcopy(self.episodes)
        multi[0]["tasks"].append("task_1")
        with self.assertRaises(ValueError):
            build_splits(multi, self.config)

    def test_matrix_pairing_and_budget(self):
        matrix = build_matrix(self.config, build_splits(self.episodes, self.config))
        self.assertEqual(matrix["run_count"], 60)
        self.assertEqual(matrix["stage_counts"], {"main": 12, "data_scaling": 36, "context_mixing": 9, "redundancy": 3})
        for fraction in self.config["dataset"]["fractions"]:
            matched = [r for r in matrix["runs"] if r["data_fraction"] == fraction]
            self.assertEqual(len({r["episode_ids_sha256"] for r in matched}), 1)
            self.assertEqual(len({(r["global_batch_size"], r["num_train_steps"]) for r in matched}), 1)
        resources = self.config["resources"]
        self.assertEqual(resources["gpus_per_training_job"] * resources["max_parallel_training_jobs"] +
                         resources["evaluation_gpu_ceiling"], resources["pool_gpu_ceiling"])
        self.assertTrue(all(r["status"] == "awaiting_release_gates" for r in matrix["runs"]))

    def test_asset_hash_detects_same_size_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample"
            raw = b"verified source payload"
            path.write_bytes(raw)
            for kind in ("md5", "sha256", "git_blob_sha1"):
                data = ("blob {}\0".format(len(raw)).encode() + raw) if kind == "git_blob_sha1" else raw
                algorithm = "sha1" if kind == "git_blob_sha1" else kind
                item = {"size": len(raw), "hash_type": kind, "hash": hashlib.new(algorithm, data).hexdigest()}
                self.assertTrue(valid_file(path, item))
                path.write_bytes(b"X" + raw[1:])
                self.assertFalse(valid_file(path, item))
                path.write_bytes(raw)
        for unsafe in ("/absolute", "../escape", "a/../../escape"):
            with self.assertRaises(ValueError):
                safe_relative(unsafe)

    def test_empty_source_marker_download_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "empty-marker"
            item = {"path": "empty-marker", "size": 0, "hash_type": "md5",
                    "hash": hashlib.md5(b"").hexdigest()}
            # No URL is needed: a zero-byte object must be created and validated.
            download(item, path)
            self.assertTrue(path.is_file())
            self.assertTrue(valid_file(path, item))
            self.assertFalse(path.with_name(path.name + ".part").exists())
            download(item, path)


if __name__ == "__main__":
    unittest.main()
