import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

script = Path(__file__).resolve().parents[2] / "lab/radiance/nck04_depth.py"
spec = importlib.util.spec_from_file_location("depth", script)
depth = importlib.util.module_from_spec(spec)
spec.loader.exec_module(depth)


class Depth(unittest.TestCase):
    def test_boundary_in_ids(self):
        with (
            patch.object(depth, "encode", return_value=[9]),
            patch.object(depth, "post", return_value={"content": "42"}) as call,
        ):
            self.assertEqual(
                depth.answer_text("", {"token_ids": [7, 8, 9, 42]}, 4), "42"
            )
            call.assert_called_once_with("", "/detokenize", tokens=[42])
            self.assertEqual(depth.answer_text("", {"token_ids": [7, 9]}, 2), "")
            with self.assertRaises(ValueError):
                depth.answer_text("", {"token_ids": [7]}, 2)

    def test_exact(self):
        for size in (32768, 262144, 1048576):
            ids, pos = depth.assemble(size, [8], [9, 10], [44] * size, [[3], [4], [5]])
            self.assertEqual(len(ids) + 512, size)
            self.assertEqual(pos, [(size - 512) * n // 100 for n in (10, 50, 90)])
            self.assertEqual([ids[i] for i in pos], [3, 4, 5])
            self.assertEqual(ids[-2:], [9, 10])

    def test_score(self):
        codes = [123456, 234567, 345678]
        answer = "123456 234567 345678"
        self.assertTrue(depth.score(answer, codes))
        for wrong in (
            "9" + answer,
            answer + " 444444",
            answer + "</think>none",
            "234567 123456 345678",
        ):
            self.assertFalse(depth.score(wrong, codes))

    def test_repeatable(self):
        def tokenizer(url, **fields):
            return (
                list(("BOS" + fields["messages"][0]["content"] + "EOS").encode())
                if "messages" in fields
                else list(fields["content"].encode())
            )

        with patch.object(depth, "encode", tokenizer):
            a = depth.build("", 32768, 41)
            self.assertEqual(a, depth.build("", 32768, 41))
            self.assertNotEqual(a, depth.build("", 32768, 42))
            for i, num in zip(a[1], a[2]):
                self.assertIn(str(num).encode(), bytes(a[0][i : i + 130]))

    def test_retry_changes_only_output_budget(self):
        codes = [123456, 234567, 345678]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                depth, "build", return_value=([1, 2, 3], [0, 1, 2], codes)
            ) as build,
            patch.object(depth, "answer_text", return_value="123456 234567 345678"),
            patch.object(depth, "post") as post,
        ):
            hashes = []
            for finish, budget in (("length", 512), ("stop", 2048)):
                out = Path(tmp) / finish
                post.return_value = {
                    "usage": {"prompt_tokens": 3, "completion_tokens": budget},
                    "choices": [{"finish_reason": finish}],
                }
                self.assertEqual(
                    depth.probe("", 34816, 4732, out, max_tokens=budget),
                    finish == "stop",
                )
                build.assert_called_with("", 34816, 4732, whole_records=False)
                self.assertEqual(post.call_args.kwargs["max_tokens"], budget)
                result = json.loads(out.read_text())
                self.assertEqual(result["finish_reason"], finish)
                hashes.append(result["input_sha256"])
            self.assertEqual(hashes[0], hashes[1])

    def test_whole_records(self):
        filler = list(b"AAA.\nBBB.\nCCC.\nDDD.\n")
        ids = filler.copy()
        ids[8:12] = b"FACT"
        depth.clear_fragments(ids, [(0, 8), (12, 20)], filler, list(b".\n"), 10, 4)
        self.assertEqual(bytes(ids), b"AAA.\n\n\n\nFACT\n\n\nDDD.\n")
        with self.assertRaises(ValueError):
            depth.clear_fragments(ids, [(0, 8)], filler, [42], 10, 4)
