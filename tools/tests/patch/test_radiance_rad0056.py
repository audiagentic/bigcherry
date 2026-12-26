"""Packed bf16_i8 KV: replay on the pinned source, the rows it registers, and the card-free runtime fixture."""
from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _vtp_promotion_support import (
    CANDIDATE_COMMIT,
    PATCHES,
    assert_promoted_recipe,
    load_patch_files,
)
from bigcherry.patch import patchset
from bigcherry.patcher import apply_all
from test_vtp14_n1_rank_code_selection import radiance_checkout

PACKAGE = "rad0056_b16i8_kv"
ABI44 = "rad0048_abi44_kv_contract"
FIXTURE = "bc_b16_kv_runtime_test"

SHAPE_FIXTURE = r"""#include "rad_builder.h"
#include "r4d_plugin.h"

int main() {
    const struct { const char* name; uint32_t dtype; int row; } formats[] = {
        {"fp8_e4m3", RAD_F8E4M3, 512}, {"i8", RAD_I8, 516},
        {"bf16_i8", RAD_U8, 784},
    };
    const struct { RadShapeFn shape; int operand; } bindings[] = {
        {r4d_shape_attn_paged, 1}, {r4d_shape_kv_store, 3},
        {r4d_shape_qk_norm_rope_gate_kv_store, 11},
    };
    for (auto f : formats) {
        const RadParam p[] = {
            RAD_INT("M", 2), RAD_INT("q_len", 2), RAD_INT("head_dim", 256),
            RAD_INT("gqa", 12), RAD_INT("n_head", 24), RAD_INT("n_head_kv", 2),
            RAD_INT("block_size", 4), RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", f.name),
        };
        for (auto b : bindings) {
            RadOpdDesc out{};
            if (b.shape(p, (int)(sizeof(p) / sizeof(p[0])), b.operand, &out) != RAD_OK ||
                out.dtype != f.dtype || out.rank != 4 || out.shape[1] != 2 ||
                out.shape[2] != 4 || out.shape[3] != f.row) return 1;
        }
    }
}
"""



def candidate_modules() -> list[str]:
    closure = patchset.expand_composition("radiance", (PACKAGE,), directory=PATCHES)
    resolved = patchset.resolve_exact("radiance", closure.expanded, directory=PATCHES)
    return [patch.patch_id for patch in resolved.modules]


class B16I8KvTests(unittest.TestCase):
    def test_promoted_package_requires_the_abi_contract(self):
        self.assertEqual(candidate_modules()[-2:], [ABI44, PACKAGE])
        assert_promoted_recipe(self, ABI44, PACKAGE)

    def test_owned_files_are_read_as_they_stand_and_upstream_is_fenced(self):
        files = {fp.path: fp for fp in load_patch_files(PACKAGE) if fp.create or "_h256_gqa6.hip" in fp.path}
        for name in ("prefill", "decode"):
            upstream = files[f"libr4d/r4d_attn_{name}_h256_gqa6.hip"]
            self.assertEqual(len(upstream.edits), 2)
            self.assertTrue(upstream.edits[0].text.startswith("#if 0"))
            self.assertIn(f"bc_b16_{name}_impl.h", upstream.edits[1].text)
        for path, patch in files.items():
            if patch.create:
                self.assertEqual(patch.edits[0].text, (PATCHES / PACKAGE / Path(path).name).read_text(), path)

    def test_the_rows_of_the_libr4d_table_are_these(self):
        """A shipped library gains or loses a row only on purpose (KSR11): the patch's rows are listed here by name."""
        cxx = shutil.which("c++")
        if cxx is None:
            self.skipTest("a host C++ compiler is required")
        text = subprocess.check_output(
            [cxx, "-E", "-P", "-x", "c++", "-DBC_KV_ROWS", str(Path(__file__).resolve().parents[3] / "engines/radiance/patches" / PACKAGE / "bc_kv_rows.h")],
            text=True)
        names = ["".join(re.findall(r'"([^"]*)"', literals))
                 for literals in re.findall(r'\{\s*((?:"[^"]*"\s*)+),', text)]
        gqa8 = [f"attn_{stage}_h256_gqa8_bs4_b16i8" for stage in ("prefill", "decode", "decode_ghq")]
        gqa12 = [f"attn_{stage}_h256_gqa12_b16i8" for stage in ("prefill", "decode", "decode_gq")]
        self.assertEqual(sorted(names), sorted(gqa8 + gqa12 + [
            "attn_prefill_h256_gqa6_b16i8", "attn_decode_h256_gqa6_b16i8",
            "kv_store_b16i8", "qk_norm_rope_gate_kv_store_b16i8",
            "kv_store_page16_b16i8", "qk_norm_rope_gate_kv_store_page16_b16i8",
            "attn_decode_h128_gqa4_fp8kv",
        ]))

    def test_replay_rows_shapes_and_runtime_fixture(self):
        checkout = radiance_checkout()
        if checkout is None:
            self.skipTest("set RADIANCE_SRC to a checkout with the pinned commit")
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as temp:
            root = Path(temp) / "radiance"
            root.mkdir()
            archive = subprocess.check_output(
                ["git", "-C", str(checkout), "archive", "--format=tar", CANDIDATE_COMMIT],
            )
            with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                tar.extractall(root, filter="data")
            for module in candidate_modules()[:-1]:
                prefix = apply_all(load_patch_files(module), root)
                self.assertTrue(prefix and all(result.ok for result in prefix), (module, prefix))

            files = load_patch_files(PACKAGE)
            first = apply_all(files, root)
            self.assertTrue(first and all(result.ok for result in first), first)
            self.assertTrue(all(edit.status == "applied" for result in first for edit in result.results), first)
            snapshot = {patch.path: (root / patch.path).read_bytes() for patch in files}
            second = apply_all(files, root)
            self.assertTrue(all(edit.status == "already-applied" for result in second for edit in result.results), second)
            self.assertEqual(snapshot, {patch.path: (root / patch.path).read_bytes() for patch in files})

            cxx = shutil.which("c++")
            if cxx is None:
                self.skipTest("a host C++ compiler is required")
            args = [cxx, "-std=c++17", "-I", str(root / "abi"), "-I", str(root / "kernelcommon"), str(root / "libr4d/r4d_rows.cpp")]
            subprocess.run([*args, "-fsyntax-only"], check=True)
            expanded = subprocess.check_output([*args, "-E", "-P"], text=True)

            def constraints(name):
                start = expanded.index(f"{name}[]")
                return expanded[start:expanded.index("};", start)]

            # The retired E4M3-value rows are gone; the only E4M3 cache row left is the DFlash2 drafter's.
            owned = (root / "libr4d/bc_kv_rows.h").read_text()
            self.assertNotRegex(owned, r"b16f8|bf16_fp8|_gqa(6|12)(_bs4)?_fp8")
            for row in ("Prefill", "Decode", "Gate", "Store", "FusedStore"):
                match = constraints(f"cB16{row}B16I8")
                self.assertIn('("block_size"), RAD_C_EQ, (long long)(4)', match)
                self.assertIn('("kv_dtype"), RAD_C_IN, 0, ("bf16_i8")', match)
                if row in ("Prefill", "Decode", "Gate"):
                    self.assertIn('("gqa"), RAD_C_EQ, (long long)(12)', match)
            for stage in ("prefill", "decode", "decode_gq"):
                symbol = f"r4d_rad_attn_{stage}_h256_gqa12_b16i8"
                self.assertGreaterEqual(len(re.findall(rf"\b{symbol}\b", expanded)), 2, symbol)
            for stage in ("prefill", "decode"):
                row = f"attn_{stage}_h256_gqa6_b16i8"
                match = constraints(f"c_{row}")
                self.assertIn('("block_size"), RAD_C_EQ, (long long)(16)', match)
                self.assertIn('("gqa"), RAD_C_EQ, (long long)(6)', match)
                self.assertGreaterEqual(len(re.findall(rf"\br4d_rad_attn_{stage}_h256_gqa6_page16_b16i8\b", expanded)), 2, row)
            # KSR11: rows no layout selects are gone, rows, constraints and chain entries alike.
            self.assertNotRegex(owned, r"_gqa6_bs4_b16i8|attn_decode_ghq_h256_gqa12")
            for stage in ("prefill", "decode", "decode_ghq"):
                row = f"attn_{stage}_h256_gqa8_bs4_b16i8"
                match = constraints(f"c_{row}")
                for key, value in (("gqa", 8), ("head_dim", 256), ("block_size", 4), ("window", 0)):
                    self.assertIn(f'("{key}"), RAD_C_EQ, (long long)({value})', match)
                if stage != "prefill":
                    self.assertIn('("q_len"), RAD_C_LE, (long long)(8)', match)
                self.assertGreaterEqual(len(re.findall(rf"\br4d_rad_{row}\b", expanded)), 2, row)
            drafter = constraints("cDflashH128Gqa4Fp8")
            self.assertIn('("head_dim"), RAD_C_EQ, (long long)(128)', drafter)
            self.assertIn('("kv_dtype"), RAD_C_IN, 0, ("fp8_e4m3")', drafter)

            shape_fixture = root / "shape_fixture.cpp"
            shape_fixture.write_text(SHAPE_FIXTURE, encoding="utf-8")
            executable = root / "shape_fixture"
            subprocess.run(
                [cxx, "-std=c++17", "-DNDEBUG", "-ffunction-sections", "-fdata-sections",
                 "-Wl,--gc-sections", "-I", str(root / "abi"), "-I", str(root / "kernelcommon"), "-I", str(root / "libr4d"),
                 str(root / "libr4d/r4d_shapes.cpp"), str(shape_fixture), "-o", str(executable)],
                check=True,
            )
            subprocess.run([executable], check=True)

            if not all(shutil.which(tool) for tool in ("cmake", "ctest", "ninja")):
                self.skipTest("the host fixture requires CMake, CTest, and Ninja")
            build = root.parent / "host"
            subprocess.run(
                ["cmake", "-S", str(root), "-B", str(build), "-G", "Ninja",
                 "-DRAD_WITH_HIP=OFF", "-DRAD_WITH_FFMPEG=OFF",
                 "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_C_FLAGS_RELEASE=-O0 -DNDEBUG",
                 "-DCMAKE_CXX_FLAGS_RELEASE=-O0 -DNDEBUG"],
                check=True,
            )
            subprocess.run(
                ["cmake", "--build", str(build), "--target", FIXTURE, "--parallel",
                 os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", "4")],
                check=True,
            )
            subprocess.run(
                ["ctest", "--test-dir", str(build), "--output-on-failure", "--no-tests=error",
                 "-R", f"^{FIXTURE}$"],
                check=True,
            )


if __name__ == "__main__":
    unittest.main()
