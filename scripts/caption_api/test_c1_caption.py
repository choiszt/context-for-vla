"""Boundary tests for causal API annotation, without credentials or network."""
import json
from pathlib import Path
import tempfile
import unittest

from c1_caption import build_request, history_indices, validate_response, with_images


class CausalCaptionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "rgb.png").write_bytes(b"test image bytes")
        self.packet = {"instruction": "Wash the lettuce.", "current_frame": 4,
                       "frames": [{"frame": 0, "image": "rgb.png"},
                                  {"frame": 4, "image": "rgb.png"}]}

    def tearDown(self):
        self.tmp.cleanup()

    def test_future_suffix_cannot_change_request(self):
        baseline = build_request(self.packet, self.root)
        self.packet["frames"].append({"frame": 999, "image": "does-not-exist.png"})
        self.assertEqual(baseline, build_request(self.packet, self.root))

    def test_simulator_fields_cannot_enter_request(self):
        self.packet["simulator_state"] = {"hidden_object": "secret"}
        with self.assertRaises(ValueError):
            build_request(self.packet, self.root)

    def test_request_identity_pins_image_bytes(self):
        first = build_request(self.packet, self.root)
        (self.root / "rgb.png").write_bytes(b"another observation")
        self.assertNotEqual(first["id"], build_request(self.packet, self.root)["id"])
        with self.assertRaises(ValueError):
            with_images(first)

    def test_response_cannot_cite_unseen_frame(self):
        request = build_request(self.packet, self.root)
        obj = {"status": "supported", "caption": "rinse the lettuce", "action": "rinse",
               "object": "lettuce", "target": "sink", "uncertainty": "",
               "evidence": [{"frame": 5, "observation": "lettuce under water"}]}
        res = {"ok": True, "finish_reason": "stop", "content": json.dumps(obj)}
        self.assertFalse(validate_response(res, request)["valid"])
        obj["evidence"][0]["frame"] = 4
        res["content"] = json.dumps(obj)
        result = validate_response(res, request)
        self.assertTrue(result["valid"])
        self.assertEqual(result["semantic_gate"], "PENDING")
        res["finish_reason"] = "length"
        self.assertFalse(validate_response(res, request)["valid"])

    def test_history_uses_no_future_and_includes_current(self):
        for t in [0, 1, 4, 40, 41, 500, 10000]:
            ids = history_indices(t)
            self.assertEqual(ids[0], 0)
            self.assertEqual(ids[-1], t)
            self.assertLessEqual(len(ids), 8)
            self.assertEqual(ids, sorted(set(ids)))


if __name__ == "__main__":
    unittest.main()
