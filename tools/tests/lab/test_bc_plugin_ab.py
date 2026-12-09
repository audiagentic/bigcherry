"""gfx1100 plugin A/B (KAB08): the card-free parts."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

PATH = Path(__file__).resolve().parents[2] / "lab" / "radiance" / "bc_plugin_ab.py"
spec = importlib.util.spec_from_file_location("bc_plugin_ab", PATH)
ab = importlib.util.module_from_spec(spec)
sys.modules["bc_plugin_ab"] = ab
spec.loader.exec_module(ab)


def key(op, n=0):
    return (op, "kern", "lib", ("k", n))


class PluginAbTests(unittest.TestCase):
    def test_op_with_no_case_is_unproven_not_passed(self):
        r = ab.classify({key("gemm"): ("ok", 0.0)}, {key("gemm"): ("ok", 0.0)}, [], ["gemm", "attn"])
        self.assertEqual(r["gemm"]["status"], "identical")
        self.assertEqual(r["attn"], {"status": "unproven", "cases": 0, "unmatched": 0})

    def test_equal_rel_l2_and_ok_verdicts_are_identical_otherwise_differs(self):
        a = {key("g", 1): ("ok", 0.25), key("g", 2): ("ok", 0.0)}
        timing = [{"op": "g", "ratio_b_over_a": 0.9}, {"op": "g", "ratio_b_over_a": 1.0}, {"op": "x", "ratio_b_over_a": 5.0}]
        same = ab.classify(a, dict(a), timing, ["g"])["g"]
        self.assertEqual((same["status"], same["cases"], same["best_ratio"], same["worst_ratio"]), ("identical", 2, 0.9, 1.0))
        moved = ab.classify(a, {**a, key("g", 1): ("ok", 0.26)}, [], ["g"])["g"]
        self.assertEqual(moved["status"], "differs")
        bad = ab.classify(a, {**a, key("g", 2): ("FAIL", 0.0)}, [], ["g"])["g"]
        self.assertEqual(bad["status"], "differs")
        timed_only = ab.classify({key("g"): ("timed", None)}, {key("g"): ("timed", None)}, [], ["g"])["g"]
        self.assertEqual(timed_only["status"], "differs")   # a timing-only report proves nothing about the output

    def test_unmatched_cases_keep_an_op_from_being_identical(self):
        a = {key("g", 1): ("ok", 0.0), key("g", 2): ("ok", 0.0)}
        r = ab.classify(a, {key("g", 1): ("ok", 0.0)}, [], ["g"])["g"]
        self.assertEqual((r["status"], r["unmatched"]), ("partial", 1))

    def test_a_prefix_of_another_op_name_is_not_that_op(self):
        r = ab.classify({key("gdn_x"): ("ok", 0.0)}, {key("gdn_x"): ("ok", 0.0)}, [], ["gdn"])
        self.assertEqual(r["gdn"]["status"], "unproven")

    def test_reference_build_must_carry_its_pieces(self):
        with tempfile.TemporaryDirectory() as t:
            build = Path(t)
            with self.assertRaises(ab.AbError):
                ab.reference_parts(build)
            (build / "radiance_home" / "kernels").mkdir(parents=True)
            (build / "bin").mkdir()
            for f in ("bin/rad-kbench", "radiance_home/kernels/libr3d-bc.so", "radiance_home/kernels.rkb"):
                (build / f).write_bytes(b"x")
            self.assertEqual(sorted(ab.reference_parts(build)), ["binary", "fixture", "home", "plugin"])

    def test_candidate_home_replaces_only_the_plugin(self):
        with tempfile.TemporaryDirectory() as t:
            build, out = Path(t) / "ref", Path(t) / "out"
            (build / "radiance_home" / "kernels").mkdir(parents=True)
            (build / "radiance_home" / "vectors").mkdir()
            (build / "bin").mkdir()
            for f in ("bin/rad-kbench", "radiance_home/kernels/libr3d-bc.so", "radiance_home/kernels/libr3d.so", "radiance_home/kernels.rkb"):
                (build / f).write_bytes(b"x")
            out.mkdir()
            cand = out / "cand.so"
            cand.write_bytes(b"y")
            home = ab.candidate_home(out, ab.reference_parts(build), cand)
            self.assertEqual((home / "kernels" / "libr3d-bc.so").resolve(), cand.resolve())
            self.assertEqual((home / "kernels" / "libr3d.so").resolve(), (build / "radiance_home/kernels/libr3d.so").resolve())
            self.assertEqual((home / "vectors").resolve(), (build / "radiance_home/vectors").resolve())
            self.assertEqual((home / "bin" / "rad-kbench").resolve(), (build / "bin/rad-kbench").resolve())

    def test_candidate_plugin_is_listed_first(self):
        self.assertEqual(ab.libraries()[0], "libr3d-bc")


if __name__ == "__main__":
    unittest.main()
