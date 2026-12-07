"""RCS29 S08b: the E4M3 to f16 conversion of the gfx11 attention kernels is an explicit specialisation (shim/bc_attn_fp8_f16.h) over libr4d's unchanged r4d_dt16.h.

Pinned here: the specialisation exists for DT16<1> only (the f16 trait) and a change of trait, operands or count fails; libr3d-bc's copy of the
conversion header equals libr3's until libr3 goes (S14), with its exhaustive host test (all 256 codes, every packed pair, the NaN codes with exact bits)
run here; the configure guards and the wrapper order; the guard regexes match the pinned libr4d sources."""
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from bigcherry.core import paths

try:
    from . import libr4d_rows as lr
except ImportError:
    import libr4d_rows as lr

ENGINE = paths.REPO_ROOT / "engines" / "radiance"
BC, R3, SHIM = ENGINE / "components" / "libr3d-bc", ENGINE / "components" / "libr3", ENGINE / "shim"
PRELUDE = SHIM / "bc_attn_fp8_f16.h"
HAVE_SRC = lr.R4D.is_file()


def specialisation_ok(text):
    """The prelude specialises fp8x8_to_16x4w for DT16<1> only (the f16 trait) and calls the direct conversion in it."""
    m = re.search(r"template<>\s*__device__ __forceinline__ void fp8x8_to_16x4w<DT16<1>>\(uint2 raw, uint32_t\* w4\)\s*\{\s*r3_e4m3x8_to_f16x4w\(raw\.x, raw\.y, w4\);\s*\}", text)
    return bool(m) and text.count("template<>") == 1


# Callers of fp8x8_to_16x4w in the pinned libr4d: a new caller unit would instantiate the primary without the prelude (or be new code to prove).
ALLOWED_CALLERS = {"r4d_dt16.h", "bc_b16_prefill_impl.h", "bc_b16_decode_impl.h"}


class Specialisation(unittest.TestCase):
    def test_direct_conversion_for_f16_only(self):
        text = PRELUDE.read_text(encoding="utf-8")
        self.assertTrue(specialisation_ok(text))
        self.assertFalse(specialisation_ok(text.replace("DT16<1>", "DT16<0>")), "the bf16 instantiation must stay upstream's")
        self.assertFalse(specialisation_ok(text.replace("r3_e4m3x8_to_f16x4w(raw.x, raw.y, w4);", "r3_e4m3x8_to_f16x4w(raw.y, raw.x, w4);")), "operand order")
        self.assertFalse(specialisation_ok(text + "\ntemplate<> __device__ __forceinline__ void fp8x8_to_16x4w<DT16<0>>(uint2 raw, uint32_t* w4) {}\n"))

    def test_prelude_includes_the_unchanged_header_only(self):
        text = PRELUDE.read_text(encoding="utf-8")
        self.assertEqual([l for l in text.splitlines() if l.startswith("#")], ["#pragma once", '#include "r4d-src/r4d_dt16.h"', '#include "bcg_e4m3_f16.h"'])
        self.assertNotIn("#define", text)

    def test_wrapper_order_and_include_dir(self):
        cm = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        line = next(l for l in cm.splitlines() if l.startswith("file(GENERATE OUTPUT ${attn_wrapper}"))
        order = [line.index(x) for x in ("bc_attn_native.h", "bc_attn_fp8_f16.h", "r4d_attn_paged_h256_gqa6.hip")]
        self.assertEqual(order, sorted(order))
        self.assertRegex(cm, r"INCLUDES\s+\$\{r3d\} \$\{r4d\} \$\{CMAKE_CURRENT_BINARY_DIR\}")

    def test_configure_guards_exist(self):
        cm = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        for needle in ("r4d_attn_prefill_h256_gqa6.hip r4d_attn_decode_h256_gqa6.hip", "no longer includes r4d_dt16.h", "no longer defines template fp8x8_to_16x4w", "no longer calls fp8x8_to_16x4w<D>"):
            self.assertIn(needle, cm)

    @unittest.skipUnless(HAVE_SRC, "libr4d source not at hand (set BC_RADIANCE_SRC or check out vendor/radiance)")
    def test_guard_patterns_and_callers_match_the_pinned_sources(self):
        r4d = lr.SRC / "libr4d"
        for u in ("r4d_attn_prefill_h256_gqa6.hip", "r4d_attn_decode_h256_gqa6.hip"):
            self.assertRegex((r4d / u).read_text(encoding="utf-8"), r'#include "r4d_dt16.h"', u)
        self.assertRegex((r4d / "r4d_dt16.h").read_text(encoding="utf-8"), r"(?m)^__device__ __forceinline__ void fp8x8_to_16x4w\(uint2 raw, uint32_t\* w4\)")
        cm = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn('REGEX "^__device__ __forceinline__ void fp8x8_to_16x4w\\\\(uint2 raw, uint32_t\\\\* w4\\\\)"', cm)
        callers = {p.name for p in r4d.iterdir() if p.suffix in (".h", ".hip", ".cpp") and "fp8x8_to_16x4w" in p.read_text(encoding="utf-8", errors="replace")}
        self.assertEqual(callers, ALLOWED_CALLERS, "a new unit calls fp8x8_to_16x4w: it needs the prelude and its own proof")
        for h in ("bc_b16_prefill_impl.h", "bc_b16_decode_impl.h"):
            self.assertIn("fp8x8_to_16x4w<", (r4d / h).read_text(encoding="utf-8"), h)

    @unittest.skipUnless(HAVE_SRC, "libr4d source not at hand (set BC_RADIANCE_SRC or check out vendor/radiance)")
    def test_preprocessed_unit_has_one_specialisation_before_the_callers(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            td = Path(td)
            (td / "r4d-src").symlink_to(lr.SRC / "libr4d")
            body = '#include "bc_attn_native.h"\n#include "bc_attn_fp8_f16.h"\n#include "r4d-src/r4d_attn_paged_h256_gqa6.hip"\n'
            out = lr.cpp_stubbed(td, body, [td, SHIM, BC, lr.SRC / "libr4d", lr.SRC / "abi", lr.SRC / "kernelcommon", ENGINE / "patches" / "rad0051_b16_kv_kernels"])
            spec = [m.start() for m in re.finditer(r"fp8x8_to_16x4w<DT16<1>>\(uint2 raw", out)]
            self.assertEqual(len(spec), 1, "exactly one specialisation in the unit")
            self.assertEqual(out.count("void fp8x8_to_16x4w(uint2 raw, uint32_t* w4)"), 1, "one primary template")
            calls = [m.start() for m in re.finditer(r"fp8x8_to_16x4w<D>\(", out)]
            self.assertTrue(calls, "the impl headers' calls are in the unit")
            self.assertLess(spec[0], min(calls), "the specialisation is declared before the first call")


class ConversionHeader(unittest.TestCase):
    def test_copy_equals_libr3s_until_it_goes(self):
        self.assertEqual((BC / "bcg_e4m3_f16.h").read_bytes(), (R3 / "r3_e4m3_f16.h").read_bytes())
        mine = (BC / "bcg_e4m3_f16_test.cpp").read_text(encoding="utf-8")
        theirs = (R3 / "r3_e4m3_f16_test.cpp").read_text(encoding="utf-8")
        self.assertEqual(mine, theirs.replace('#include "r3_e4m3_f16.h"', '#include "bcg_e4m3_f16.h"'))

    def test_nan_code_statement_in_the_header(self):
        head = (BC / "bcg_e4m3_f16.h").read_text(encoding="utf-8")
        self.assertIn("0x7e00 | (s << 15)", head)

    def test_exhaustive_host_test_passes(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            exe = Path(td) / "t"
            r = subprocess.run(["c++", "-std=c++17", "-O1", "-I", str(BC), str(BC / "bcg_e4m3_f16_test.cpp"), "-o", str(exe)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            r = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout[-800:] + r.stderr[-400:])


if __name__ == "__main__":
    unittest.main()
