"""Compile the shared W4 row selector without a device and check the emitted schedules.

The plugins disable contraction globally. The kernel must retain the helper's fused
arithmetic under either setting, including for unequal expert classes.
"""
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from bigcherry.core import paths

HEADER = paths.REPO_ROOT / "engines/radiance/components/kernel-shared/w4/moe_w4_gemv_rows.h"
HIPCC = shutil.which("hipcc")
INSTANCE = """#include "moe_w4_gemv_rows.h"
using namespace r3_moe_gpu;
auto gate_up(unsigned n, unsigned k) { return select_rows_gemv<true>(n, n, k, k); }
auto down(unsigned n, unsigned k) { return select_rows_gemv<false>(n, n, k, k); }
"""
GEOMETRY = """
constexpr bool check_schedule(unsigned k) {
    for (unsigned wave : {32u, 64u}) {
        const unsigned groups = k / 32;
        if (rows_gemv_rounds(k, wave) != groups / wave + (groups % wave != 0)) return false;
    }
    return true;
}
static_assert(check_schedule(2560) && check_schedule(640));
static_assert(select_rows_gemv<true>(1280, 1280, 2560, 2560) == lane_moe_rows_w4_gemv<true, 2560>);
static_assert(select_rows_gemv<false>(2560, 2560, 640, 640) == lane_moe_rows_w4_gemv<false, 640>);
static_assert(select_rows_gemv<true>(1280, 1024, 2560, 2560) == lane_moe_rows_w4_gemv<true, 0>);
static_assert(select_rows_gemv<false>(2560, 2560, 640, 512) == lane_moe_rows_w4_gemv<false, 0>);
constexpr unsigned limit = kRowsGemvMaxK, over = limit + kRowsGemvGroup;
static_assert(select_rows_gemv<false>(256, 256, limit, limit) == lane_moe_rows_w4_gemv<false, limit>);
static_assert(select_rows_gemv<true>(256, 256, over, over) == lane_moe_rows_w4_gemv<true, 0>);
static_assert(select_rows_gemv<true>(256, 256, 192, 192) == lane_moe_rows_w4_gemv<true, 0>);
"""


def assembly(arch, contract, src):
    out = src.with_suffix(".s")
    subprocess.run(
        [HIPCC, "-O3", "-std=c++17", f"-ffp-contract={contract}", f"--offload-arch={arch}",
         "--cuda-device-only", "-S", "-I", str(HEADER.parent), "-o", str(out), str(src)],
        check=True,
    )
    return re.sub(r"__hip_cuid_[0-9a-f]+", "__hip_cuid", "\n".join(
        line for line in out.read_text().splitlines() if not line.lstrip().startswith((";", "."))
    ))


class GemvContract(unittest.TestCase):
    @unittest.skipUnless(HIPCC, "hipcc is not installed")
    def test_derived_rounds_and_general_dispatch(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "geometry.hip"
            src.write_text(INSTANCE + GEOMETRY, encoding="utf-8")
            subprocess.run(
                [HIPCC, "-std=c++17", "--offload-arch=gfx1030", "--cuda-host-only",
                 "-fsyntax-only", "-I", str(HEADER.parent), str(src)],
                check=True,
            )

    @unittest.skipUnless(HIPCC, "hipcc is not installed")
    def test_flag_does_not_change_the_kernel(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "k.hip"
            src.write_text(INSTANCE, encoding="utf-8")
            for arch in ("gfx1030", "gfx1100", "gfx1201"):
                with self.subTest(arch=arch):
                    code = assembly(arch, "off", src)
                    self.assertEqual(code, assembly(arch, "fast", src))
                    # Check the actual selected code for both projections and both
                    # general kernels. On gfx12 one barrier is a signal/wait pair.
                    for token, k in ((1, 2560), (0, 640), (1, 0), (0, 0)):
                        symbol = f"lane_moe_rows_w4_gemvILb{token}ELj{k}E"
                        body = code.split(symbol, 1)[1].split("s_endpgm", 1)[0]
                        barriers = re.findall(r"\bs_barrier(?:_wait)?\b", body)
                        self.assertEqual(len(barriers), 1 if k else 2)
                        if k:
                            # gfx11 can pair a dot with another op as v_dual_dot2acc.
                            dots = re.findall(r"\bv_(?:dual_)?dot2(?:acc|c)?_f32_f16\b", body)
                            self.assertEqual(len(dots), 16 * ((k // 32 + 31) // 32))

    def test_the_pragma_is_in_the_kernel(self):
        text = HEADER.read_text(encoding="utf-8")
        self.assertRegex(text, r"(?s)void lane_moe_rows_w4_gemv\(.*?#pragma clang fp contract\(fast\)")


if __name__ == "__main__":
    unittest.main()
