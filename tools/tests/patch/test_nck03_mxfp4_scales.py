"""Check the upstream gfx1100 MXFP4 scale handling against the pinned kernel."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _vtp_promotion_support import CANDIDATE_COMMIT
from test_vtp14_n1_rank_code_selection import radiance_checkout


class ScaleTests(unittest.TestCase):
    def test_pinned_source(self):
        source = radiance_checkout()
        if not source or not shutil.which("c++"):
            self.skipTest("requires pinned RADIANCE_SRC and C++")

        def read(path):
            return subprocess.check_output(
                ["git", "-C", str(source), "show", f"{CANDIDATE_COMMIT}:{path}"], text=True
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = read("libr3d/r3d_moe_gemm_mxfp4a8.hip")
            # Exercise the actual expressions without linking the HIP runtime.
            exponent = src.split("return __uint_as_float(", 1)[1].split(");", 1)[0]
            index = src.split("r3d_moe::fold_scales(", 1)[1].split("as_ld,", 1)[1].split(", lane)", 1)[0]
            gemv = src.split("const float sa = s_as[", 1)[1].split("]", 1)[0]
            prefill = src.rsplit("const int col = ", 1)[1].split(";", 1)[0]
            self.assertEqual(src.count("(int)(a_group / 32)"), 3)
            code = f"""
#include <cmath>
#include <cstdint>
#include <cstring>
int main() {{
    for (uint32_t e = 0; e <= 255; ++e) {{
        uint32_t bits = {exponent};
        float f;
        std::memcpy(&f, &bits, sizeof(f));
        if (e == 255 ? !std::isnan(f) : f != std::ldexp(1.0f, int(e)-127)) return 1;
    }}
    for (int group = 32; group <= 128; group *= 4)
        for (int k = 0; k < 4096; k += 32) {{
            const int b = k / 128, g32 = k / 32 % 4;
            const int ag32n = group / 32, g = k / 32;
            const int kc = k - k % 128, sa_g = g32;
            if (({gemv}) != k / group || ({prefill}) != k / group) return 3;
            if (({index}) != k / group) return 2;
        }}
}}
"""
            exe = root / "check"
            subprocess.run(
                ["c++", "-x", "c++", "-", "-o", exe], input=code, text=True, check=True
            )
            subprocess.run([exe], check=True)
