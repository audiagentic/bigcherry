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


def case(op, a="ok", b="ok", ma=0.5, mb=0.5, ratio=1.0):
    return {"op": op, "a_verdict": a, "b_verdict": b, "a_margin": ma, "b_margin": mb, "ratio_b_over_a": ratio}


class PluginAbTests(unittest.TestCase):
    def test_op_with_no_case_is_unproven_not_passed(self):
        r = ab.classify({"cases": [case("gemm")], "only_a": [], "only_b": []}, ["gemm", "attn"])
        self.assertEqual(r["gemm"]["status"], "identical")
        self.assertEqual(r["attn"]["status"], "unproven")
        self.assertEqual(r["attn"]["cases"], 0)

    def test_equal_margins_and_verdicts_are_identical_otherwise_differs(self):
        same = ab.classify({"cases": [case("g"), case("g", ratio=0.9)], "only_a": [], "only_b": []}, ["g"])["g"]
        self.assertEqual((same["status"], same["best_ratio"], same["worst_ratio"]), ("identical", 0.9, 1.0))
        moved = ab.classify({"cases": [case("g", mb=0.4)], "only_a": [], "only_b": []}, ["g"])["g"]
        self.assertEqual(moved["status"], "differs")
        bad = ab.classify({"cases": [case("g", b="FAIL")], "only_a": [], "only_b": []}, ["g"])["g"]
        self.assertEqual(bad["status"], "differs")

    def test_unmatched_cases_keep_an_op_from_being_identical(self):
        r = ab.classify({"cases": [case("g")], "only_a": [{"op": "g"}], "only_b": []}, ["g"])["g"]
        self.assertEqual(r["status"], "partial")
        self.assertEqual(r["unmatched"], 1)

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
