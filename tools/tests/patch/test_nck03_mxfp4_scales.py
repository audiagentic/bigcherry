"""Check the opt-in gfx1100 MXFP4 scale fix against the pinned kernel."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _vtp_promotion_support import (
    CANDIDATE_COMMIT,
    apply_all,
    load_patch_files,
    recipe,
    seed_pinned_paths,
)
from test_vtp14_n1_rank_code_selection import radiance_checkout

NAME = "rad0123_nck03_mxfp4_scales"


class ScaleTests(unittest.TestCase):
    def test_opt_in(self):
        data = recipe()
        self.assertEqual(data["experiment"]["nck03-mxfp4"]["patches"], [NAME])
        self.assertNotIn(NAME, data["patch-set"]["serving-core"]["patches"])

    def test_pinned_kernel(self):
        source = radiance_checkout()
        if not source or not shutil.which("c++"):
            self.skipTest("requires pinned RADIANCE_SRC and C++")
        files = load_patch_files(NAME)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed_pinned_paths(source, root, files, CANDIDATE_COMMIT)
            for expected in ("applied", "already-applied"):
                result = apply_all(files, root)
                self.assertTrue(
                    all(
                        f.ok and all(e.status == expected for e in f.results)
                        for f in result
                    ),
                    result,
                )
            src = (root / "libr3d/r3d_moe_gemm_mxfp4a8.hip").read_text()
            # Exercise the actual expressions without linking the HIP runtime.
            exponent = src.split("return __uint_as_float(", 1)[1].split(");", 1)[0]
            index = src.split("const int scale_col = ", 1)[1].split(";", 1)[0]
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
            const bool per32 = group == 32;
            if (({index}) != k / group) return 2;
        }}
}}
"""
            exe = root / "check"
            subprocess.run(
                ["c++", "-x", "c++", "-", "-o", exe], input=code, text=True, check=True
            )
            subprocess.run([exe], check=True)
