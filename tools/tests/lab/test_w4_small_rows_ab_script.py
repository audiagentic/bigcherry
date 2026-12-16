"""w4_small_rows_ab.sh: the harness command line it builds (a stub compiler writes a program that echoes its arguments)."""
from __future__ import annotations

import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[3] / "tools" / "lab" / "radiance" / "w4_small_rows_ab.sh"


class ScriptTests(unittest.TestCase):
    def run_script(self, arch, kernels=None, extra=()):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "bin").mkdir()
            stub = tmp / "bin" / "hipcc"
            stub.write_text('#!/usr/bin/env bash\nwhile [ $# -gt 0 ]; do [ "$1" = "-o" ] && out=$2; shift; done\n'
                            'printf \'#!/usr/bin/env bash\\necho "ARGS: $*"\\n\' > "$out"; chmod +x "$out"\n')
            stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
            env = dict(os.environ, PATH=f"{tmp / 'bin'}:{os.environ['PATH']}", RADIANCE_SRC=str(tmp))
            env.pop("STOCK_LIB", None)
            if kernels:
                env["STOCK_DIR"] = str(kernels)
            out = subprocess.run(["bash", str(SCRIPT), arch, str(tmp / "out"), *extra], env=env, capture_output=True, text=True, check=True)
            return [l for l in out.stdout.splitlines() if l.startswith("ARGS:")][0]

    def kernels(self, tmp, libs):
        for name, text in libs.items():
            (Path(tmp) / name).write_bytes(text)

    def test_arch_comes_first_and_no_stock_arm_without_a_directory(self):
        self.assertEqual(self.run_script("gfx1100"), "ARGS: --arch gfx1100")

    def test_extra_arguments_follow(self):
        self.assertEqual(self.run_script("gfx1100", extra=("--", "--ms", "1,2")), "ARGS: --arch gfx1100 --ms 1,2")

    def test_the_stock_row_is_picked_by_code_object_and_row_name(self):
        with tempfile.TemporaryDirectory() as k:
            self.kernels(k, {
                "libother.so": b"amdgcn-amd-amdhsa--gfx1100\0moe_gemm_w4a8\0",           # a different form: only after the _bc row
                "libbc.so": b"amdgcn-amd-amdhsa--gfx1100\0moe_gemm_w4a8_bc\0",
                "libold.so": b"amdgcn-amd-amdhsa--gfx1201\0moe_gemm_w4a8\0",
            })
            self.assertEqual(self.run_script("gfx1100", k), f"ARGS: --arch gfx1100 --stock-lib {k}/libbc.so --stock-row moe_gemm_w4a8_bc")
            self.assertEqual(self.run_script("gfx1201", k), f"ARGS: --arch gfx1201 --stock-lib {k}/libold.so --stock-row moe_gemm_w4a8")
            self.assertEqual(self.run_script("gfx1030", k), "ARGS: --arch gfx1030")


if __name__ == "__main__":
    unittest.main()
