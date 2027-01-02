"""Card-free checks for the DFly2.1 split experiment."""

import subprocess
import sys
import unittest
from pathlib import Path

from check_draft_pair import verify, verify_spare

HERE = Path(__file__).resolve().parent
ENGINE = """--kv-cache-dtype i8
--ngram-placement ram
I speculation: 'dfly2.1' proposes 2 token(s)
HY01 draft rank=0 attention=1 ffn=0 vocab=[0,0) local_correction=1
HY01 draft rank=1 attention=0 ffn=4608 vocab=[0,60416) local_correction=1
HY01 draft rank=2 attention=0 ffn=4608 vocab=[60416,120832) local_correction=1
"""
SIZES = [9228471680, 295040, 295040]
LAUNCH = "kv-cache-tokens 1048576 config\n" + "".join(
    f"weights in RAM 12 bytes  host pool 42 bytes  KV {n} bytes\n" for n in SIZES
)


class PairChecks(unittest.TestCase):
    def test_distributed_gate_keeps_one_pool(self):
        lines = [f"HY01 split gate rank={r} max_rows=8\n" for r in range(3)]
        log = ENGINE + "".join(lines)
        self.assertEqual(verify(LAUNCH, log, attention={"gate_rows": 8}), SIZES)
        for receipt, options in (
            (log.replace(lines[1], ""), {"gate_rows": 8}),
            (log, {"gate_rows": 4}),
            (log, {"gate_rows": 8, "projection_heads": 16}),
            (log, {"gate_rows": 8, "window_heads": 8}),
        ):
            with self.assertRaises(ValueError):
                verify(LAUNCH, receipt, attention=options)
        with self.assertRaises(ValueError):
            verify(LAUNCH.replace("295040", "9332000000"), log, attention={"gate_rows": 8})

    def test_partitions(self):
        self.assertEqual(verify(LAUNCH, ENGINE), SIZES)
        for before, after in (
            ("[60416", "[60417"), ("[60416", "[60415"), ("120832", "120831"),
            ("rank=1", "rank=2"), ("attention=0", "attention=1"), ("ffn=4608", "ffn=3072"),
            ("proposes 2", "proposes 0"), ("i8", "bf16"), ("ram\n", "disk\n"),
        ):
            with self.subTest(change=before), self.assertRaises(ValueError):
                verify(LAUNCH, ENGINE.replace(before, after, 1))

    def test_single_owner_and_depth(self):
        log = ENGINE.replace("proposes 2", "proposes 4").replace(
            "attention=1 ffn=0 vocab=[0,0)", "attention=1 ffn=9216 vocab=[0,120832)"
        ).replace("ffn=4608 vocab=[0,60416)", "ffn=0 vocab=[0,0)").replace(
            "ffn=4608 vocab=[60416,120832)", "ffn=0 vocab=[0,0)"
        )
        self.assertEqual(verify(LAUNCH, ENGINE.replace("proposes 2", "proposes 4"), depth=4), SIZES)
        with self.assertRaises(ValueError):
            verify(LAUNCH, log)
        with self.assertRaises(ValueError):
            verify(LAUNCH, log, depth=4)
        with self.assertRaises(ValueError):
            verify(LAUNCH, log.replace("proposes 4", "proposes 5"), depth=5, solo=True)
        for depth in (3, 4):
            self.assertEqual(verify(LAUNCH, log.replace("proposes 4", f"proposes {depth}"),
                                    depth=depth, solo=True), SIZES)
        solo = log.replace("proposes 4", "proposes 2")
        self.assertEqual(verify(LAUNCH, solo, solo=True), SIZES)
        for invalid in (ENGINE, solo.replace("ffn=9216", "ffn=4608"),
                        solo.replace("rank=2", "rank=1"), solo + ENGINE):
            with self.assertRaises(ValueError):
                verify(LAUNCH, invalid, solo=True)

    def test_pool(self):
        for before, after in (("1048576", "32768"), ("295040", "9228471680")):
            with self.assertRaises(ValueError):
                verify(LAUNCH.replace(before, after), ENGINE)

    def test_long_pages_and_sliding_windows_are_charged_separately(self):
        for pairs in range(4):
            for share in (0, 8, 16):
                plan = {"layer_pairs": pairs, "window_heads": share}
                peer = pairs * 720 + (177 if share else 0)
                values = [(12 - pairs * 2) * 720 + 178, peer, peer]
                sizes = [v * 2**20 + 1024 for v in values]
                run = LAUNCH.replace(str(SIZES[0]), str(sizes[0])).replace(str(SIZES[1]), str(sizes[1]))
                self.assertEqual(verify(run, ENGINE, attention=plan), sizes)
                for size in set(sizes):
                    with self.assertRaises(ValueError):
                        verify(run.replace(str(size), str(size + 720 * 2**20)), ENGINE, attention=plan)

    def test_host_spare_and_draft_off(self):
        log = "--kv-cache-dtype i8 --ngram-placement ram --num-speculative-tokens 0 config"
        self.assertEqual(verify(LAUNCH, log, depth=0), SIZES)
        with self.assertRaises(ValueError):
            verify(LAUNCH, ENGINE, depth=0)
        verify_spare(log, 0)
        ok = log + " +4608 MiB donor headroom"
        verify_spare(ok, 1536)
        for invalid in (log, ok + " +4609 MiB donor headroom", log + " +34370 MiB donor headroom"):
            with self.assertRaises(ValueError):
                verify_spare(invalid, 1536)

    def test_build_has_no_legacy_modes(self):
        for flags in (
            ["--draft-pair", "--owner", "172"],
            ["--dfly", "--draft-pair", "--owner", "204"],
            ["--dfly", "--draft-pair", "--owner", "172", "--overlap"],
            ["--dfly", "--draft-pair", "--owner", "172", "--switch-at", "8"],
            ["--owner", "184"],
            ["--dfly", "--owner", "172", "--draft-local"],
            ["--dfly", "--owner", "172", "--fourth", "--draft-local", "--draft-pair"],
        ):
            run = subprocess.run(
                [sys.executable, HERE / "build.py", "missing", "unused", *flags],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertIn("unrecognized arguments", run.stderr)
