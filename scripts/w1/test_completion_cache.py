"""Completion receipt caching must not hide newly finished, revised, or deleted results."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import w1_eval_groups_live as orch


class CompletionCacheTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / 'completion.json'
        orch._COMPLETION_CACHE.clear()

    def tearDown(self):
        self.temp.cleanup()

    def test_stable_receipt_avoids_repeated_content_reads(self):
        self.path.write_text(json.dumps({'done': 16, 'planned': 16}))
        with patch.object(orch, 'load', wraps=orch.load) as read:
            for _ in range(5):
                self.assertEqual(orch.load_completion(self.path)['done'], 16)
            self.assertEqual(read.call_count, 1)

    def test_missing_then_created_is_visible(self):
        self.assertIsNone(orch.load_completion(self.path))
        self.path.write_text('{"done": 16}')
        self.assertEqual(orch.load_completion(self.path)['done'], 16)

    def test_replacement_with_preserved_size_and_mtime_is_visible(self):
        self.path.write_text('{"done": 16}')
        self.assertEqual(orch.load_completion(self.path)['done'], 16)
        st = self.path.stat()
        replacement = self.path.with_suffix('.new')
        replacement.write_text('{"done": 12}')
        os.utime(replacement, ns=(st.st_atime_ns, st.st_mtime_ns))
        replacement.replace(self.path)
        self.assertEqual(orch.load_completion(self.path)['done'], 12)

    def test_deleted_or_corrupt_receipt_does_not_reuse_completion(self):
        self.path.write_text('{"done": 16}')
        self.assertIsNotNone(orch.load_completion(self.path))
        self.path.unlink()
        self.assertIsNone(orch.load_completion(self.path))
        self.path.write_text('{')
        self.assertIsNone(orch.load_completion(self.path))
        self.path.write_text('{"done": 12}')
        self.assertEqual(orch.load_completion(self.path)['done'], 12)


if __name__ == '__main__':
    unittest.main()
