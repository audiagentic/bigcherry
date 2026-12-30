"""Compose check (RCS19 gates 1 and 2): the gates on the production radiance composition and on failing fixtures.

The fixtures edit a copy of the composed source the way a colliding patch would and expect the matching gate to fail
with its diagnostic; they need the pinned radiance checkout and the ROCm compiler and are skipped without them.
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path

from bigcherry.core import engines, paths
from bigcherry.core.component_coupling import component_build_text
from bigcherry.patch import compose_check as cc

ENGINE = "radiance"
IQR = "libr4d/r4d_gemm_iqr.hip"
MOE = "libr4d/r4d_moe.hip"
HEADER = "libr4d/r4d_gemm_8a8_prefill.h"


class UnitSelectionTests(unittest.TestCase):
    def test_gfx1030_configures_rdna2_plugins_and_checks_the_affected_wrappers(self):
        arch = cc.ARCHES["gfx1030"]
        tree = Path("target")
        report = cc.Report()
        units = [("wrapper.hip", ["clang", "-x", "hip", "--offload-arch=gfx1030"])]
        with (patch.object(cc, "composed_units", return_value=units) as configure,
              patch.object(cc, "_dependencies", return_value={(tree / MOE).resolve()}),
              patch.object(cc.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run,
              ThreadPoolExecutor(max_workers=1) as executor):
            cc._compile_composed(ENGINE, arch, Path("clang"), tree, [MOE], "syntax", Path("scratch"), report, executor)
        self.assertEqual([(c.args[1], c.args[-1]) for c in configure.call_args_list],
                         [("libr2d", "gfx1030"), ("libr2d-bc", "gfx1030")])
        self.assertEqual(len(report.checked), 4)
        self.assertTrue(all("--offload-arch=gfx1030" in c.args[0] for c in run.call_args_list))
        self.assertIn("gfx1030 libr2d-bc/wrapper (device pass, syntax)", report.checked)

    def test_exchange_checks_only_units_for_the_requested_architecture(self):
        self.assertIn("libexchange", cc.ARCHES["gfx1100"].composed_by)
        units = [("host.cpp", []), ("entry.hip", ["--offload-arch=gfx1201"]),
                 ("wrapper.hip", ["--offload-arch=gfx1100"]),
                 ("shared.hip", ["--offload-arch=gfx1201", "--offload-arch=gfx1100"])]
        with patch.object(cc, "_dependencies", return_value=set()) as deps, ThreadPoolExecutor(max_workers=1) as executor:
            cc._compile_units(cc.ARCHES["gfx1100"], "libexchange", units, Path("."), set(),
                              "syntax", Path("."), cc.Report(), set(), executor)
        self.assertEqual([call.args[:2] for call in deps.call_args_list],
                         [("host.cpp", []), ("wrapper.hip", ["--offload-arch=gfx1100"]),
                          ("shared.hip", ["--offload-arch=gfx1100"])])


    def test_nano_gfx11_wrappers_are_not_excluded(self):
        # The full composition gate needs ROCm. Check the wrapper list in offline CI too.
        cmake = component_build_text(paths.REPO_ROOT / "engines/radiance/components/libr3d-bc")
        self.assertIn("if(grouped_owned)", cmake)
        block = cmake.split("if(grouped_owned)", 1)[1].split("endforeach(", 1)[0]
        units = re.search(r"foreach\(unit\s+([^)]+)\)", block)
        self.assertIsNotNone(units)
        self.assertEqual(set(units.group(1).split()).intersection(cc.not_built(ENGINE)), set())

    def test_units_and_include_closure(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp)
            lib = tree / "libr4d"
            lib.mkdir()
            (lib / "CMakeLists.txt").write_text('set(units\n  "r4d_a|"\n  "r4d_b|-DX=1"\n  "r4d_c|"\n)\n')
            (lib / "shared.h").write_text("int shared;\n")
            (lib / "mid.h").write_text('#include "shared.h"\n')
            (lib / "r4d_a.hip").write_text('#include "mid.h"\n')
            (lib / "r4d_b.hip").write_text("int b;\n")
            (lib / "r4d_c.cpp").write_text('#include "shared.h"\n')
            self.assertEqual(cc.units(tree), {"r4d_a": "", "r4d_b": "-DX=1", "r4d_c": ""})
            self.assertEqual(cc.affected_units(tree, ["libr4d/shared.h"]), ["r4d_a", "r4d_c"])
            self.assertEqual(cc.affected_units(tree, ["libr4d/r4d_b.hip"]), ["r4d_b"])
            self.assertEqual(cc.affected_units(tree, ["engines/other.cpp"]), [])

    def test_compiler_uses_recipe_sdk_not_path_clang(self):
        with tempfile.TemporaryDirectory() as tmp:
            sdk = Path(tmp) / "sdk"
            clang = sdk / "lib/llvm/bin/clang++"
            clang.parent.mkdir(parents=True)
            clang.touch()
            recipes = SimpleNamespace(platforms={"p": SimpleNamespace(sdk_root=str(sdk))})
            with patch.dict(os.environ, {"ROCM_PATH": ""}), patch("bigcherry.core.config.load", return_value=recipes):
                self.assertEqual(cc.compiler(ENGINE), clang)
            with patch.dict(os.environ, {"ROCM_PATH": str(sdk / "missing")}), patch("shutil.which", return_value="/usr/bin/clang++"):
                self.assertIsNone(cc.compiler(ENGINE))

    def test_require_compile_fails_a_run_that_compiled_nothing(self):
        args = dict(engine=ENGINE, tree="unused", touched=[], arch="gfx1100", compile="syntax", json=False, keep=False, jobs=1)
        skipped = cc.Report(skipped="no ROCm clang++ found")
        with patch.object(cc, "run", return_value=skipped), patch("builtins.print"):
            self.assertEqual(cc.main(SimpleNamespace(**args, require_compile=False)), 0)
            self.assertEqual(cc.main(SimpleNamespace(**args, require_compile=True)), 1)

    def test_parallel_compile_preserves_order_and_diagnostics(self):
        tree = Path("source")
        direct = {"r4d_a": "", "r4d_b": ""}
        composed = [("first.hip", ["-x", "hip"]), ("second.hip", ["-x", "hip"])]

        def error(argv, **_):
            if Path(argv[-1]).stem in {"r4d_a", "first"} and "--cuda-device-only" in argv:
                return "error: broken fixture"
            return None

        reports = []
        with (patch.object(cc, "compiler", return_value=Path("clang")),
              patch.object(cc, "units", return_value=direct),
              patch.object(cc, "affected_units", return_value=list(direct)),
              patch.object(cc, "composed_units", return_value=composed),
              patch.object(cc, "_dependencies", return_value={(tree / MOE).resolve()}),
              patch.object(cc, "compile_error", side_effect=error)):
            for jobs in (1, 2):
                report = cc.Report()
                cc.compile_gate(ENGINE, tree, [MOE], ["gfx1201", "gfx1030"], "syntax", report, jobs=jobs)
                reports.append(report)
        self.assertEqual(reports[0], reports[1])
        self.assertEqual(len(reports[1].checked), 12)
        self.assertEqual(len(reports[1].compile_failures), 3)
        self.assertTrue(all("device pass" in line for line in reports[1].compile_failures))

    def test_render_names_each_gate(self):
        report = cc.Report(gate1={"libr3d-bc/r4d_x.h.rw": ["block 3 expected 1 time(s) occurs 0 time(s)"]})
        self.assertIn("NATIVE_REWRITE_DRIFT: libr3d-bc/r4d_x.h.rw", cc.render(report))
        report = cc.Report(compile_failures=["gfx1201 r4d_u (host pass, syntax): error: redefinition of 'T'"])
        self.assertIn("COMPOSITION_COMPILE_FAILED", cc.render(report))
        self.assertIn("FAIL", cc.render(report).splitlines()[-1])


def _have_toolchain() -> bool:
    try:
        engines.load(paths.REPO_ROOT, ENGINE).vendor_root(paths.primary_root()).is_dir()
        from bigcherry.patch import pinned_source
        pinned_source.pinned_checkout(ENGINE)
    except Exception:
        return False
    return cc.compiler(ENGINE) is not None


@unittest.skipUnless(_have_toolchain(), "needs the pinned radiance checkout and the ROCm compiler")
class FixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.base = Path(cls.tmp.name) / "base"
        cls.ids = cc.production_ids(ENGINE, engines.load(paths.REPO_ROOT, ENGINE).promotion_source)
        cls.by_patch = cc.materialize_tree(ENGINE, cls.ids, cls.base)

    def variant(self, name: str, relative: str, text: str, *, before: str | None = None) -> Path:
        """A copy of the composed source with ``text`` added to a file: at its end, or before the line ``before``."""
        tree = Path(self.tmp.name) / name
        shutil.copytree(self.base, tree, symlinks=True)
        path = tree / relative
        source = path.read_text(encoding="utf-8")
        if before is None:
            source += "\n" + text
        else:
            self.assertEqual(source.count(before), 1, before)
            source = source.replace(before, text + "\n" + before, 1)
        path.write_text(source, encoding="utf-8")
        return tree

    def check(self, tree: Path, arches: list[str], touched: list[str]) -> cc.Report:
        report = cc.Report()
        report.gate1 = cc.gate1(ENGINE, tree)
        if not report.gate1:
            cc.compile_gate(ENGINE, tree, touched, arches, "syntax", report)
        return report

    def test_the_production_composition_passes_both_gates(self):
        report = self.check(self.base, ["gfx1100", "gfx1201"], [IQR, MOE])
        self.assertTrue(report.ok, cc.render(report))
        for arch in ("gfx1100", "gfx1201"):
            self.assertTrue([c for c in report.checked if c.startswith(arch + " ")], report.checked)

    def test_every_gfx11_plugin_composition_configures_and_reads_the_files_it_serves(self):
        """A header of upstream's libgeneric, libr3d and libr4d each reaches the gfx11 pass through the plugin that compiles it."""
        report = self.check(self.base, ["gfx1100"], sorted({f for files in self.by_patch.values() for f in files}))
        self.assertTrue(report.ok, cc.render(report))
        plugins = {c.split()[1].split("/")[0] for c in report.checked}
        self.assertLessEqual({"libr3d-bc", "libr4d-bc"}, plugins, report.checked)

    def test_gfx12_compiling_while_no_affected_gfx11_unit_is_selected_fails(self):
        with patch.object(cc, "not_built", return_value={}):
            report = self.check(self.base, ["gfx1100", "gfx1201"], [IQR])
        self.assertFalse(report.ok, cc.render(report))
        self.assertTrue([c for c in report.checked if c.startswith("gfx1201 ")])
        self.assertFalse([c for c in report.checked if c.startswith("gfx1100 ")], report.checked)
        self.assertTrue(all(f.startswith("gfx1100 coverage:") for f in report.compile_failures), report.compile_failures)
        self.assertIn("r4d_gemm_iqr", " ".join(report.compile_failures))

    def test_a_name_both_the_patch_and_libr3d_bc_define_fails_only_on_gfx11(self):
        """libr3d-bc includes bc_moe_native.h (and through it r3_moe_settings.h) in the MoE unit: a patch adding the same name to the
        shared source compiles on gfx12 and defines it twice on gfx11."""
        tree = self.variant("collide", MOE, "static int r3_moe_settings = 0;")
        gfx12 = self.check(tree, ["gfx1201"], [MOE])
        self.assertTrue(gfx12.ok, cc.render(gfx12))
        gfx11 = self.check(tree, ["gfx1100"], [MOE])
        self.assertFalse(gfx11.ok)
        self.assertIn("'r3_moe_settings'", " ".join(gfx11.compile_failures))

    def test_a_duplicate_type_fails_the_compile_gate(self):
        tree = self.variant("dup", IQR, "namespace { struct ComposeFixtureT { int a; }; struct ComposeFixtureT { int b; }; }")
        report = self.check(tree, ["gfx1201"], [IQR])
        self.assertFalse(report.ok)
        self.assertIn("redefinition of 'ComposeFixtureT'", " ".join(report.compile_failures))

    def test_a_repeated_template_default_fails_the_compile_gate(self):
        tree = self.variant("dflt", IQR, "template <class T, int N = 1> struct ComposeFx; template <class T, int N = 1> struct ComposeFx {};")
        report = self.check(tree, ["gfx1201"], [IQR])
        self.assertFalse(report.ok)
        self.assertIn("default argument", " ".join(report.compile_failures))

    def test_a_device_only_clash_passes_the_host_pass_and_fails_the_device_pass(self):
        tree = self.variant("devonly", IQR, "#if defined(__HIP_DEVICE_COMPILE__)\n__device__ int compose_clash() { return 0; }\n"
                                            "__device__ int compose_clash() { return 1; }\n#endif")
        report = self.check(tree, ["gfx1201"], [IQR])
        self.assertFalse(report.ok)
        failed = " ".join(report.compile_failures)
        self.assertIn("device pass", failed)
        self.assertNotIn("host pass", failed)

    def test_a_patch_that_removes_a_native_rewrite_anchor_fails_gate_1(self):
        tree = Path(self.tmp.name) / "anchor"
        shutil.copytree(self.base, tree, symlinks=True)
        header = tree / HEADER
        text = header.read_text(encoding="utf-8")
        marker = "bf[j] = ld_b(s_a[H % 2u], j, ks);"   # a required block of libr3d-bc's header rewrite
        self.assertIn(marker, text)
        header.write_text(text.replace(marker, marker.replace("bf[j]", "bf2[j]"), 1), encoding="utf-8")
        report = self.check(tree, ["gfx1201"], [HEADER])
        self.assertTrue(report.gate1, "gate 1 did not notice the missing anchor")
        self.assertIn("NATIVE_REWRITE_DRIFT", cc.render(report))


if __name__ == "__main__":
    unittest.main()
