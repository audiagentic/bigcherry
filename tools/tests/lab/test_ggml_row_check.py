"""ggml-row-check (RUM22 S1): the card-free parts. Builds the checker when a C++ compiler, ROCm headers and a radiance ABI header
directory are present (skipped otherwise) and runs its own selftest, which holds the checkers against hand-computed dequant values,
a known-good float evaluation and deliberately corrupted outputs, and the whole pipeline against a host stand-in with and without a
flipped output bit. Also: the runner parses, and the lab files carry a disposition row."""
import glob
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
LAB = REPO / "tools" / "lab" / "radiance"


def _abi_dir():
    env = os.environ.get("RADIANCE_ABI_INCLUDE")
    if env and (Path(env) / "rad_abi.h").is_file():
        return Path(env)
    root = os.environ.get("BC_WORK_ROOT")
    if root:
        found = sorted(glob.glob(f"{root}/builds/*/*/runtime-prefix/include/radiance/rad_abi.h"), key=os.path.getmtime)
        if found:
            return Path(found[-1]).parent
    return None


def _rocm_include():
    for cand in (os.environ.get("ROCM_PATH"), *sorted(glob.glob("/opt/rocm*"), reverse=True)):
        if cand and (Path(cand) / "include" / "hip" / "hip_runtime.h").is_file():
            return Path(cand)
    return None


class GgmlRowCheckTests(unittest.TestCase):
    def test_runner_parses(self):
        r = subprocess.run(["bash", "-n", str(LAB / "ggml-row-check.sh")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_lab_files_have_disposition_rows(self):
        text = (REPO / "docs" / "reference" / "tooling" / "TOOL_DISPOSITION.md").read_text(encoding="utf-8")
        for name in ("ggml-row-check.cpp", "ggml-row-check.sh"):
            self.assertRegex(text, rf"\|\s*`tools/lab/radiance/{re.escape(name)}`\s*\|\s*\*\*[A-Z-]+\*\*")

    def test_families_name_the_owned_test(self):
        text = (LAB / "unit_families.toml").read_text(encoding="utf-8")
        for fam in ("ggml_iq2_moe", "router_scored"):
            self.assertIn(f"[family.{fam}]", text)
        self.assertIn("ggml-row-check", text)

    def test_checker_builds_and_its_selftest_passes(self):
        cxx = shutil.which("g++-14") or shutil.which("g++")
        abi, rocm = _abi_dir(), _rocm_include()
        if not (cxx and abi and rocm):
            self.skipTest("needs a C++ compiler, ROCm headers and a radiance ABI include directory (RADIANCE_ABI_INCLUDE or BC_WORK_ROOT builds)")
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT")) as tmp:   # /tmp is noexec
            exe = Path(tmp) / "ggml-row-check"
            b = subprocess.run([cxx, "-O2", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-D__HIP_PLATFORM_AMD__", f"-I{abi}", f"-I{rocm}/include",
                                str(LAB / "ggml-row-check.cpp"), f"-L{rocm}/lib", f"-Wl,-rpath,{rocm}/lib", "-lamdhip64", "-ldl", "-lpthread",
                                "-o", str(exe)], capture_output=True, text=True)
            self.assertEqual(b.returncode, 0, b.stderr[-2000:])
            env = {**os.environ, "ROCR_VISIBLE_DEVICES": "99", "HIP_VISIBLE_DEVICES": "99"}
            r = subprocess.run([str(exe), "--selftest"], capture_output=True, text=True, env=env, timeout=600)
            self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-1000:])
            self.assertIn("0 failed", r.stdout)
            def run(*args):
                return subprocess.run([str(exe), *args], capture_output=True, text=True, env=env, timeout=600)
            # a plugin that is not there is refused, not crashed on
            self.assertEqual(run("--lib", str(Path(tmp) / "missing.so"), "--rows-only").returncode, 2)
            # a valid plugin without the rows exits 3, naming them
            stub = Path(tmp) / "stub.cpp"
            stub.write_text('#include "rad_abi.h"\nextern "C" unsigned rad_plugin_abi_version() { return RAD_ABI_VERSION; }\n'
                            'extern "C" int rad_kernel_count() { return 0; }\nextern "C" const RadKernelInfo* rad_kernel_at(int) { return nullptr; }\n')
            so = Path(tmp) / "stub.so"
            c = subprocess.run([cxx, "-shared", "-fPIC", "-std=c++20", f"-I{abi}", str(stub), "-o", str(so)], capture_output=True, text=True)
            self.assertEqual(c.returncode, 0, c.stderr[-1500:])
            r3 = run("--lib", str(so), "--rows-only")
            self.assertEqual(r3.returncode, 3, r3.stdout)
            self.assertIn("MISSING", r3.stdout)
            # no vacuous pass and no hang: invalid configurations are refused with status 2
            good = ["--fake", "--moe-shapes", "g:16:256:token,d:16:256:sorted", "--n-expert", "8", "--top-k", "2", "--decode-band-rows", "288",
                    "--tokens", "1,3", "--router-n-expert", "16", "--router-top-k", "2", "--route-scale", "1.5", "--router-rows", "1,4",
                    "--ref-rows", "8", "--ref-cols", "8"]
            ok = run(*good)
            self.assertEqual(ok.returncode, 0, ok.stdout[-2000:])
            self.assertIn("RESULT PASS", ok.stdout)
            def swap(opt, val):
                a = list(good); a[a.index(opt) + 1] = val; return a
            for bad in (swap("--tokens", ""), swap("--top-k", "9"), swap("--moe-shapes", "g:16:250:token"), swap("--ref-rows", "0"),
                        swap("--router-rows", ""), swap("--router-top-k", "99"), [*good, "--mode", "bogus"],
                        [*good, "--hash-out", str(Path(tmp) / "no" / "such" / "dir" / "h.txt")]):
                self.assertEqual(run(*bad).returncode, 2, bad)
            # one flipped bit in one output element is a FAIL (status 1), not a pass
            flipped = run(*good, "--fake-fault", "3")
            self.assertEqual(flipped.returncode, 1, flipped.stdout[-1500:])


if __name__ == "__main__":
    unittest.main()
