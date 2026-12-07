"""RCS29 S08b: the E4M3 to f16 conversion of the gfx11 attention kernels is a dispatcher (shim/bc_attn_fp8_f16.h) over libr4d's unchanged r4d_dt16.h.

Pinned here: the dispatcher selects the direct conversion for DT16<1> and the upstream body otherwise (and a swap fails); libr3d-bc's copy of the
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


def dispatcher_ok(text):
    """The dispatcher body: the direct conversion under `if constexpr (is_same<D, DT16<1>>)`, the renamed upstream template in the else branch."""
    m = re.search(r"if constexpr \(std::is_same<D, DT16<1>>::value\)\s*(\S[^;]*;)\s*else\s*([^;]*;)", text)
    return bool(m) and m.group(1).startswith("r3_e4m3x8_to_f16x4w(") and m.group(2).startswith("bcg_upstream_fp8x8_to_16x4w<D>(")


class Dispatcher(unittest.TestCase):
    def test_direct_conversion_for_f16_and_upstream_otherwise(self):
        text = PRELUDE.read_text(encoding="utf-8")
        self.assertTrue(dispatcher_ok(text))
        swapped = text.replace("r3_e4m3x8_to_f16x4w(raw.x, raw.y, w4);", "@@A@@").replace("bcg_upstream_fp8x8_to_16x4w<D>(raw, w4);", "r3_e4m3x8_to_f16x4w(raw.x, raw.y, w4);").replace("@@A@@", "bcg_upstream_fp8x8_to_16x4w<D>(raw, w4);")
        self.assertFalse(dispatcher_ok(swapped), "a swap of the two branches must fail")
        self.assertFalse(dispatcher_ok(text.replace("DT16<1>", "DT16<0>")), "the other instantiation must fail")

    def test_upstream_template_is_renamed_only_around_its_header(self):
        text = PRELUDE.read_text(encoding="utf-8")
        code = [l for l in text.splitlines() if l.startswith("#")]
        want = ["#pragma once", "#include <type_traits>", "#define fp8x8_to_16x4w bcg_upstream_fp8x8_to_16x4w", '#include "r4d-src/r4d_dt16.h"', "#undef fp8x8_to_16x4w", '#include "bcg_e4m3_f16.h"']
        self.assertEqual(code, want)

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
    def test_guard_patterns_match_the_pinned_sources(self):
        r4d = lr.SRC / "libr4d"
        for u in ("r4d_attn_prefill_h256_gqa6.hip", "r4d_attn_decode_h256_gqa6.hip"):
            self.assertRegex((r4d / u).read_text(encoding="utf-8"), r'#include "r4d_dt16.h"', u)
        self.assertRegex((r4d / "r4d_dt16.h").read_text(encoding="utf-8"), r"(?m)^__device__ __forceinline__ void fp8x8_to_16x4w\(uint2 raw, uint32_t\* w4\)")
        for h in ("bc_b16_prefill_impl.h", "bc_b16_decode_impl.h"):
            self.assertIn("fp8x8_to_16x4w<", (r4d / h).read_text(encoding="utf-8"), h)
        # the CMake patterns are the ones written above
        cm = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn('REGEX "^__device__ __forceinline__ void fp8x8_to_16x4w\\\\(uint2 raw, uint32_t\\\\* w4\\\\)"', cm)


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
