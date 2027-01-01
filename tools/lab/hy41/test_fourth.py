"""Offline tests of the private fourth device launcher and build guards."""
import argparse
import importlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

HERE = Path(__file__).resolve().parent


class Fourth(unittest.TestCase):
    def test_build_accepts_no_model_or_layout_arguments(self):
        result = subprocess.run(["bash", HERE / "rebuild.sh", "model", "heat",
                                 "source", "sdk", "reference", "output"], capture_output=True)
        self.assertEqual(result.returncode, 2)

    def test_shared_prefix_is_explicit(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, "path", [str(HERE), *sys.path]):
            growth = importlib.import_module("growth")

            args = argparse.Namespace(
                tokens=131072, expected_cached=0, position=33, key="key",
                out=Path(tmp) / "cold", port=18417, warm_tail=True, restore=False,
            )
            reply = {
                "usage": {"prompt_tokens": 131066, "prompt_tokens_details": {"cached_tokens": 8192}},
                "answer": "key", "timings": {"prompt_per_second": 1},
            }
            with (
                patch.object(growth, "prepare", return_value={}),
                patch.object(growth, "measure", return_value=reply),
                patch.object(growth, "warm_tail") as warm,
                patch.object(growth, "restore_probe") as restore,
                patch("builtins.print"),
            ):
                with self.assertRaisesRegex(ValueError, "cached prefix"):
                    growth.trial(args)
                warm.assert_not_called()
                restore.assert_not_called()
                args.restore = True
                args.out = Path(tmp) / "shared"
                args.expected_cached = 8192
                growth.trial(args)
                warm.assert_called_once()
                self.assertEqual(restore.call_args_list, [call(args, returning=False), call(args, returning=True)])

    def test_warm_prefix_moving_to_ram(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, "path", [str(HERE), *sys.path]):
            growth = importlib.import_module("growth")
            args = argparse.Namespace(port=18417, out=Path(tmp), tokens=1048576)

            def sessions(tokens):
                return io.BytesIO(json.dumps({"sessions": [{"resume_tokens": n} for n in tokens]}).encode())

            with (
                patch.object(growth, "sample", return_value={"kv_tokens_used": 993216}),
                patch.object(growth, "urlopen", side_effect=[
                    sessions([1047552, 4096]), sessions([555000, 555000]), sessions([]),
                ]),
            ):
                growth.check_warm_capacity(args, 1047769)
                for _ in range(2):
                    with self.assertRaisesRegex(ValueError, "resumable"):
                        growth.check_warm_capacity(args, 1047769)
            with (
                patch.object(growth, "check_warm_capacity"),
                patch.object(growth, "post", return_value=io.BytesIO(b'{"input_tokens":1047769}')),
                patch.object(growth, "measure", return_value={"usage": {
                    "prompt_tokens": 1047769, "prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens": 128,
                }}),
                self.assertRaisesRegex(ValueError, "uncached"),
            ):
                growth.warm_tail(args, {"messages": [{"content": "x" * 5000}]})
