"""The owned W4 Gemv row is the helper's private kernel moved unchanged, so it must compile to the same code whether the including library builds with -ffp-contract=off (every plugin, by
rad_hipify) or with the toolchain default (the helper). Compiles the kernel for each card the row serves, both ways, and compares the assembly (the module's CUID label aside)."""
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from bigcherry.core import paths

HEADER = paths.REPO_ROOT / "engines" / "radiance" / "components" / "moe-remote" / "moe_w4_gemv_rows.h"
INSTANCE = """#include "moe_w4_gemv_rows.h"
template __global__ void r3_moe_gpu::lane_moe_rows_w4_gemv<%s>(const uint8_t*, const float*, const int32_t*, const int32_t*, uint32_t, void* const*, void* const*, void* const*, void* const*,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint16_t*, uint32_t, uint32_t);
"""


def assembly(hipcc, arch, contract, token, work):
    src = work / "k.hip"
    src.write_text(INSTANCE % token, encoding="utf-8")
    out = work / f"k_{arch}_{contract}_{token}.s"
    subprocess.run([hipcc, "-O3", f"-ffp-contract={contract}", f"--offload-arch={arch}", "--cuda-device-only", "-S", "-I", str(HEADER.parent), "-o", str(out), str(src)],
                   check=True, capture_output=True, text=True)
    return re.sub(r"__hip_cuid_[0-9a-f]+", "__hip_cuid", "\n".join(l for l in out.read_text().splitlines() if not l.lstrip().startswith((";", "."))))


class GemvContract(unittest.TestCase):
    def test_flag_does_not_change_the_kernel(self):
        hipcc = shutil.which("hipcc")
        if not hipcc:
            self.skipTest("hipcc is not installed")
        with tempfile.TemporaryDirectory(dir=paths.work_root() if hasattr(paths, "work_root") else None) as td:
            work = Path(td)
            for arch in ("gfx1030", "gfx1100", "gfx1201"):
                for token in ("true", "false"):
                    with self.subTest(arch=arch, token=token):
                        self.assertEqual(assembly(hipcc, arch, "off", token, work), assembly(hipcc, arch, "fast", token, work))

    def test_the_pragma_is_in_the_kernel(self):
        text = HEADER.read_text(encoding="utf-8")
        self.assertRegex(text, r"(?s)void lane_moe_rows_w4_gemv\(.*?#pragma clang fp contract\(fast\)")


if __name__ == "__main__":
    unittest.main()
