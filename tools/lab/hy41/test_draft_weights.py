"""Offline checks for the private DFly plane conversion and workload."""

import io
import json
import struct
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

    def test_draft_inputs_allow_new_bytes_but_require_matching_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "draft"
            names = [f"model.dfly_layers.{i}" for i in range(131)]
            rows = {name: dict(dtype="BF16", shape=[2], data_offsets=[4*i, 4*i+4])
                    for i, name in enumerate(names)}

            def write(value):
                header = json.dumps(rows).encode()
                path.write_bytes(struct.pack("<Q", len(header)) + header + bytes([value])*524)

            write(0)
            spec, _ = draft_weights.tensors(path)
            write(1)
            self.assertEqual(draft_weights.tensors(path, spec)[1]["0"], bytes([1])*4)
            for field, value in (("shape", [1, 2]), ("dtype", "I32"), ("data_offsets", [4, 8])):
                with self.subTest(field=field), patch.dict(rows[names[0]], {field: value}):
                    write(2)
                    with self.assertRaises(ValueError):
                        draft_weights.tensors(path, spec)

    def test_reject_directory_outside_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            blob = bytearray(256)
            struct.pack_into("<4sIQQ", blob, 0, b"RAD1", 2, len(blob), 0)
            struct.pack_into("<8Q", blob, 56, 240, 10, 0, 0, 240, 2, 241, 2)
            struct.pack_into("<QQ", blob, 168, 256, 0)
            path = Path(tmp) / "bad"
            path.write_bytes(blob)
            with path.open("rb") as model, self.assertRaisesRegex(ValueError, "directory bounds"):
                draft_weights.directory(model)

    def test_plane_match_is_exact(self):
        source = io.BytesIO(b"headerXYab")
        entries = {"test": [(6, 2), (8, 2)]}
        with self.assertRaisesRegex(ValueError, "plane 1 data"):
            draft_weights.check(source, entries, {"test": [b"XY", b"aa"]})
        with self.assertRaisesRegex(ValueError, "plane 1 length"):
            draft_weights.check(source, entries, {"test": [b"XY", b"a"]})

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
