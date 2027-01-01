"""Offline tests of the private fourth device launcher and build guards."""
import argparse
import importlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

HERE = Path(__file__).resolve().parent


class Fourth(unittest.TestCase):
    def test_invalid_builds_refused_before_copy(self):
        for flags in ([], ["--owner", "172"], ["--owner", "164", "--dfly", "--draft-pair"],
                      ["--owner", "164", "--dfly", "--draft-pair", "--prefetch"]):
            run = subprocess.run(
                [sys.executable, HERE / "build.py", "missing", "unused", "--fourth", *flags],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertIn("--fourth requires", run.stderr)

    def test_fourth_row_limit(self):
        for flags in (["--fourth-rows", "24"], ["--fourth", "--fourth-rows", "25"]):
            run = subprocess.run(
                [sys.executable, HERE / "build.py", "missing", "unused", *flags],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertIn("--fourth-rows", run.stderr)

    def test_launcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            launcher = root / "radiance"
            launcher.write_bytes((HERE / "fourth_engine.sh").read_bytes())
            (root / "device_roles.sh").write_bytes((HERE.parent / "integrated/device_roles.sh").read_bytes())
            devices = root / "devices"
            devices.write_bytes((HERE / "devices").read_bytes())
            # Intercept the final exec so this works on noexec scratch.
            probe = (
                'function exec() { [[ $1 == "$here/pressure" ]] || exit 3; shift; '
                'echo "${HY41_PIN_OWNER:+owner }${HY41_INITIAL_LAYERS:-}${HY41_XTX_BANK:+xtx }${HY41_XTX_PIN:+pin }${HY41_XTX_FIXED:+fixed }${HY41_FOURTH_PAIR:+sync }$ROCR_VISIBLE_DEVICES ${HY41_FOURTH_I8:-0} '
                '${HY41_FOURTH_GRAPH:-0} ${HY41_FOURTH_QUEUES:-0} ${HY41_FOURTH_FLOOR:-none} ${HY41_FOURTH_SPREAD:-0} ${HY41_FOURTH_SUM:-0} $1"; exit 0; }; '
                'source "$0" "$@"'
            )
            for name in ("model", "heat"):
                (root / name).touch()

            def run(*args, mask="2,0,1"):
                return subprocess.run(
                    ["bash", "-c", probe, launcher, *args],
                    env={"PATH": os.environ["PATH"], "ROCR_VISIBLE_DEVICES": mask,
                         "HIP_VISIBLE_DEVICES": "0,1,2"},
                    capture_output=True, check=False, text=True,
                )

            inspect = run("--bc-inspect-native-config", mask="-1")
            self.assertEqual(inspect.returncode, 0, inspect.stderr)
            self.assertEqual(inspect.stdout.strip(), "-1 0 0 0 none 0 0 --bc-inspect-native-config")
            serve = ["--config", "lab", "--bc-admission-fd", "9"]
            for mode, flags in (
                ("fp8", "0 0 0"), ("int8", "1 0 0"), ("replay", "1 1 0"),
                ("queue", "1 0 1"), ("split", "1 0 2"),
            ):
                (root / "policy").write_text(f"{mode} 8 96\n")
                result = run(*serve)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), f"2,0,1,3 {flags} 8 0 0 --config")
            for mode, lanes in (("queue", 1), ("split", 2), ("sync", 1)):
                for scope, summed in (("all", 0), ("all+sum", 1)):
                    (root / "policy").write_text(f"{mode} 8 96 {scope}\n")
                    result = run(*serve)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    prefix = "sync " if mode == "sync" else ""
                    self.assertEqual(result.stdout.strip(), f"{prefix}2,0,1,3 1 0 {lanes} 8 1 {summed} --config")
            for scope, flags in (("xtx", "xtx"), ("pinned", "xtx pin"), ("fixed", "xtx pin fixed")):
                (root / "policy").write_text(f"queue 24 96 {scope}\n")
                result = run(*serve)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), f"{flags} 2,0,1,3 1 0 1 24 1 1 --config")
            (root / "policy").write_text("queue 32 96 resident\n")
            self.assertEqual(run(*serve).stdout.strip(), "owner xtx pin fixed 2,0,1,3 1 0 1 32 1 1 --config")
            self.assertNotEqual(run(*serve, mask="0,1,2").returncode, 0)
            devices.write_text("3,2,0 1\n")
            self.assertIn("3,2,0,1 ", run(*serve, mask="3,2,0").stdout)
            for bad in ("2,0,1 1", "2,0,1 03", "2,0,1 -1", "2,0,1 3,4", "2,0,1 3 extra",
                        "2,0,1 3\n2,0,1 3", "2,0,1 ", "2,0 1", ""):
                devices.write_text(bad + "\n")
                self.assertNotEqual(run(*serve).returncode, 0, bad)
            devices.write_bytes((HERE / "devices").read_bytes())
            (root / "policy").write_text("queue 40 96 pinned\n")
            self.assertEqual(run(*serve).returncode, 0)
            for count in (0, 1, 2, 41):
                (root / "policy").write_text(f"queue 24 96 pinned {count}\n")
                self.assertTrue(run(*serve).stdout.startswith(f"{count}xtx pin "))
            for policy in ("queue 24 96 pinned 42", "queue 24 96 pinned -1", "queue 24 96 fixed 1",
                           "queue 24 96 pinned 1 2", "queue 41 96 pinned", "bad 8 96", "fp8 97 128", "int8 8 0", "fp8 -1 96",
                           "queue 33 96 all", "int8 8 96 all+sum", "queue 8 96 other", "queue 8 96 all extra"):
                (root / "policy").write_text(policy + "\n")
                self.assertNotEqual(run(*serve).returncode, 0)

    def test_grouped_prompt_quarantined(self):
        for prefix in ([], ["--locked", "model", "heat"], ["--locked-native", "model", "heat"],
                       ["--locked-trace", "model", "heat"]):
            result = subprocess.run(
                ["bash", HERE / "rebuild.sh", *prefix, "source", "sdk", "reference", "output"],
                env={**os.environ, "HY41_XTX_PROMPT": "1"},
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("HY41_XTX_PROMPT is disabled", result.stderr)

    def test_combined_admission(self):
        source = HERE.parent / "integrated/device_roles.sh"
        with tempfile.TemporaryDirectory() as tmp:
            devices = Path(tmp) / "devices"
            devices.write_text("0,1 2,3\n")
            for mask, logical, valid in (("0,1,2,3", "0,1,2,3", True), ("0,1,3,2", "0,1,2,3", False),
                                         ("0,1", "0,1", False), ("0,1,2,3", "0,1,3,2", False)):
                result = subprocess.run(
                    ["bash", "-eu", "-c", 'source "$0"; device_roles "$1" complete 2 2', source, devices],
                    env={"PATH": os.environ["PATH"], "ROCR_VISIBLE_DEVICES": mask,
                         "HIP_VISIBLE_DEVICES": logical},
                    capture_output=True, check=False, text=True,
                )
                self.assertEqual(result.returncode == 0, valid, result.stderr)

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
