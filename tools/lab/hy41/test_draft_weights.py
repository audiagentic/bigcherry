"""Offline checks for the private DFly plane conversion and workload."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import draft_weights
import draft_workload


class DraftInputs(unittest.TestCase):
    def test_packed_codes(self):
        self.assertEqual(draft_weights.widen(bytes.fromhex("10 87 f9")), bytes([248, 249, 255, 0, 1, 7]))

    def test_reject_model_before_creating_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "stock"
            source.write_bytes(b"wrong model")
            with self.assertRaisesRegex(ValueError, "file length"):
                draft_weights.replace(source, source, source, Path(tmp) / "candidate")
            self.assertEqual(list(Path(tmp).iterdir()), [source])

    def test_plane_match_is_exact(self):
        source = io.BytesIO(b"headerXYab")
        entries = {"test": [(6, 2), (8, 2)]}
        with self.assertRaisesRegex(ValueError, "plane 1 data"):
            draft_weights.check(source, entries, {"test": [b"XY", b"aa"]})
        with self.assertRaisesRegex(ValueError, "plane 1 length"):
            draft_weights.check(source, entries, {"test": [b"XY", b"a"]})

    @patch.object(draft_weights, "FILE_SIZE", 4)
    @patch.object(draft_weights, "directory", return_value={"ab": [(1, 2)]})
    def test_publish_after_readback_only(self, _directory):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "candidate"
            partial = Path(tmp) / "candidate.partial"
            src = io.BytesIO(b"1234")
            with self.assertRaisesRegex(ValueError, "plane 0 data"):
                draft_weights.publish(src, path, [(1, b"XY")], {"ab": [b"ZZ"]})
            self.assertEqual(list(path.parent.iterdir()), [])
            draft_weights.publish(src, path, [(1, b"XY")], {"ab": [b"XY"]})
            self.assertEqual(path.read_bytes(), b"1XY4")
            self.assertFalse(partial.exists())
            with self.assertRaises(FileExistsError):
                draft_weights.publish(src, path, [], {})
            self.assertEqual(path.read_bytes(), b"1XY4")
            partial = path.with_name("other.partial")
            partial.write_bytes(b"earlier")
            with self.assertRaises(FileExistsError):
                draft_weights.publish(src, partial.with_suffix(""), [], {})
            self.assertEqual(partial.read_bytes(), b"earlier")

    def test_no_cached_prompts(self):
        prompts = [text for i in range(3) for _, text in draft_workload.workloads(i)]
        self.assertEqual(len(set(prompts)), 12)
        data = {"choices": [{"message": {"content": "A"}}], "timings": {},
                "usage": {"prompt_tokens_details": {"cached_tokens": 1}}}
        with patch.object(draft_workload, "post", return_value=io.StringIO(json.dumps(data))), \
                self.assertRaises(ValueError):
            draft_workload.measure(18417, prompts[0], 128)
