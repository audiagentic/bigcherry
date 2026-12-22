"""RCS29 S08b: the E4M3 to f16 conversion of the gfx11 attention kernels is an explicit specialisation (shim/bc_attn_fp8_f16.h) over libr4d's unchanged r4d_dt16.h.

Pinned here: the specialisation exists for DT16<1> only (the f16 trait) and a change of trait, operands or count fails; libr3d-bc's copy of the
conversion header equals libr3's until libr3 goes (S14), with its exhaustive host test (all 256 codes, every packed pair, the NaN codes with exact bits)
run here; the configure guards and the wrapper order; the guard regexes match the pinned libr4d sources."""
import os
import re
import shlex
import shutil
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
BC, SHIM = ENGINE / "components" / "libr3d-bc", ENGINE / "shim"
PRELUDE = SHIM / "bc_attn_fp8_f16.h"
HAVE_SRC = lr.R4D.is_file()


def specialisation_ok(text):
    """The prelude specialises fp8x8_to_16x4w for DT16<1> only (the f16 trait) and calls the direct conversion in it."""
    m = re.search(r"template<>\s*__device__ __forceinline__ void fp8x8_to_16x4w<DT16<1>>\(uint2 raw, uint32_t\* w4\)\s*\{\s*r3_e4m3x8_to_f16x4w\(raw\.x, raw\.y, w4\);\s*\}", text)
    return bool(m) and text.count("template<>") == 1


# Callers of fp8x8_to_16x4w in the pinned libr4d: a new caller unit would instantiate the primary without the prelude (or be new code to prove).
ALLOWED_CALLERS = {"r4d_dt16.h", "bc_b16_prefill_impl.h", "bc_b16_decode_impl.h", "shim/bc_attn_fp8_f16.h"}

# rad0056 keeps upstream's templates in the composed source but compiles them out: that text calls nothing.
FENCED = re.compile(r"^#if 0 /\* BC_B16_UPSTREAM_TEMPLATE_BEGIN .*?^#endif /\* BC_B16_UPSTREAM_TEMPLATE_END [^\n]*$", re.M | re.S)


def compiled_text(text):
    return FENCED.sub("", text)


class Specialisation(unittest.TestCase):
    def test_direct_conversion_for_f16_only(self):
        text = PRELUDE.read_text(encoding="utf-8")
        self.assertTrue(specialisation_ok(text))
        self.assertFalse(specialisation_ok(text.replace("DT16<1>", "DT16<0>")), "the bf16 instantiation must stay upstream's")
        self.assertFalse(specialisation_ok(text.replace("r3_e4m3x8_to_f16x4w(raw.x, raw.y, w4);", "r3_e4m3x8_to_f16x4w(raw.y, raw.x, w4);")), "operand order")
        self.assertFalse(specialisation_ok(text + "\ntemplate<> __device__ __forceinline__ void fp8x8_to_16x4w<DT16<0>>(uint2 raw, uint32_t* w4) {}\n"))

    def test_fenced_upstream_templates_are_not_callers(self):
        fenced = "#if 0 /* BC_B16_UPSTREAM_TEMPLATE_BEGIN (rad0056 x) */\n#if A\nfp8x8_to_16x4w<D>(r, w);\n#endif\n#endif /* BC_B16_UPSTREAM_TEMPLATE_END (rad0056 x) */\nint y;\n"
        self.assertNotIn("fp8x8_to_16x4w", compiled_text(fenced))
        self.assertIn("int y;", compiled_text(fenced))
        self.assertIn("fp8x8_to_16x4w", compiled_text("fp8x8_to_16x4w<D>(r, w);\n"))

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

    @staticmethod
    def callers():
        """Every file the plugin could compile that mentions fp8x8_to_16x4w: the pinned source tree (libr4d, kernelcommon, libquant, abi; recursive, every
        source or include extension), the managed patch directories that supply patch-provided headers, and the owned component and shim directories."""
        roots = [lr.SRC / d for d in ("libr4d", "kernelcommon", "libquant", "abi")] + [ENGINE / "patches", BC, SHIM]
        exts = {".h", ".hpp", ".hh", ".hip", ".cpp", ".cc", ".cxx", ".cu", ".cuh", ".inc", ".inl", ".c"}
        found = set()
        for root in roots:
            for p in root.rglob("*"):
                if p.is_file() and p.suffix in exts and "fp8x8_to_16x4w" in compiled_text(p.read_text(encoding="utf-8", errors="replace")):
                    found.add(p.relative_to(root.parent if root in (BC, SHIM) else root).as_posix() if root in (BC, SHIM) else p.name)
        return found

    @unittest.skipUnless(HAVE_SRC, "libr4d source not at hand (set BC_RADIANCE_SRC or check out vendor/radiance)")
    def test_guard_patterns_and_callers_match_the_pinned_sources(self):
        r4d = lr.SRC / "libr4d"
        for u in ("r4d_attn_prefill_h256_gqa6.hip", "r4d_attn_decode_h256_gqa6.hip"):
            self.assertRegex((r4d / u).read_text(encoding="utf-8"), r'#include "r4d_dt16.h"', u)
        self.assertRegex((r4d / "r4d_dt16.h").read_text(encoding="utf-8"), r"(?m)^__device__ __forceinline__ void fp8x8_to_16x4w\(uint2 raw, uint32_t\* w4\)")
        self.assertEqual(self.callers(), ALLOWED_CALLERS, "a file that the plugin can compile calls or names fp8x8_to_16x4w: it needs the prelude and its own proof")
        for h in ("bc_b16_prefill_impl.h", "bc_b16_decode_impl.h"):
            self.assertIn("fp8x8_to_16x4w<", (r4d / h).read_text(encoding="utf-8"), h)

    @staticmethod
    def preprocess_wrapper(build, wrapper_rel="units/attn.hip", mutate=None):
        """The generated wrapper preprocessed with the include directories and defines of its real compile command (ninja -t commands of a configured build)."""
        cmds = subprocess.run(["ninja", "-C", str(build), "-t", "commands"], capture_output=True, text=True).stdout.splitlines()
        cmd = next(c for c in cmds if wrapper_rel in c and "clang" in c)
        toks = shlex.split(cmd)
        incs = [Path(t[2:]) for t in toks if t.startswith("-I")]
        defs = [t[2:] for t in toks if t.startswith("-D")]
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            wrapper = Path(build) / wrapper_rel
            text = wrapper.read_text(encoding="utf-8")
            if mutate:
                text = mutate(text)
            tmp_wrapper = Path(build) / "units" / "_order_check.hip"
            tmp_wrapper.write_text(text, encoding="utf-8")
            try:
                return lr.cpp_stubbed(td, "", incs, defs, source=tmp_wrapper)
            finally:
                tmp_wrapper.unlink()

    @staticmethod
    def order_ok(out):
        spec = [m.start() for m in re.finditer(r"fp8x8_to_16x4w<DT16<1>>\(uint2 [A-Za-z_0-9]+", out)]
        prim = len(re.findall(r"void fp8x8_to_16x4w\(uint2 [A-Za-z_0-9]+, uint32_t\* [A-Za-z_0-9]+\)", out))
        calls = [m.start() for m in re.finditer(r"fp8x8_to_16x4w<D>\(", out)]
        return len(spec) == 1 and prim == 1 and bool(calls) and spec[0] < min(calls)

    @unittest.skipUnless(os.environ.get("BC_LIBR3D_BC_BUILD") and (Path(os.environ.get("BC_LIBR3D_BC_BUILD", "")) / "units" / "attn.hip").is_file(),
                         "no configured libr3d-bc build: set BC_LIBR3D_BC_BUILD to the build directory (the generated units/attn.hip and its compile command are preprocessed)")
    def test_generated_wrapper_has_one_specialisation_before_the_callers(self):
        build = os.environ["BC_LIBR3D_BC_BUILD"]
        self.assertTrue(self.order_ok(self.preprocess_wrapper(build)))
        # the prelude moved after the unit: the specialisation would come after the calls
        moved = lambda t: t.replace('#include "bc_attn_fp8_f16.h"\n', "").replace('#include "../r4d-src/r4d_attn_paged_h256_gqa6.hip"', '#include "../r4d-src/r4d_attn_paged_h256_gqa6.hip"\n#include "bc_attn_fp8_f16.h"')
        self.assertFalse(self.order_ok(self.preprocess_wrapper(build, mutate=moved)), "a prelude after the unit must fail the order check")
        dropped = lambda t: t.replace('#include "bc_attn_fp8_f16.h"\n', "")
        self.assertFalse(self.order_ok(self.preprocess_wrapper(build, mutate=dropped)), "no specialisation must fail")


def guard_script():
    """The configure-time guard block of CMakeLists.txt, runnable with cmake -P against a directory standing in for ${r4d}."""
    cm = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
    a = cm.index("# The E4M3 conversion specialisation")
    b = cm.index("set(attn_wrapper")
    return cm[a:b]


@unittest.skipUnless(shutil.which("cmake") and HAVE_SRC, "needs cmake and the pinned libr4d source")
class ConfigureGuards(unittest.TestCase):
    FILES = ["r4d_attn_prefill_h256_gqa6.hip", "r4d_attn_decode_h256_gqa6.hip", "r4d_dt16.h", "bc_b16_prefill_impl.h", "bc_b16_decode_impl.h"]

    def run_guard(self, edit=None):
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            td = Path(td)
            r4d = td / "r4d"
            r4d.mkdir()
            for f in self.FILES:
                (r4d / f).write_text((lr.SRC / "libr4d" / f).read_text(encoding="utf-8"), encoding="utf-8")
            if edit:
                name, fn = edit
                (r4d / name).write_text(fn((r4d / name).read_text(encoding="utf-8")), encoding="utf-8")
            (td / "g.cmake").write_text(f"set(r4d {r4d})\n" + guard_script(), encoding="utf-8")
            return subprocess.run(["cmake", "-P", str(td / "g.cmake")], capture_output=True, text=True)

    def test_pinned_sources_pass(self):
        r = self.run_guard()
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_mutated_sources_fail(self):
        cases = {
            "unit stops including r4d_dt16.h": ("r4d_attn_decode_h256_gqa6.hip", lambda t: t.replace('#include "r4d_dt16.h"', "")),
            "template removed": ("r4d_dt16.h", lambda t: t.replace("void fp8x8_to_16x4w(", "void fp8x8_to_16x4w_gone(")),
            "extra parameter": ("r4d_dt16.h", lambda t: t.replace("void fp8x8_to_16x4w(uint2 raw, uint32_t* w4)", "void fp8x8_to_16x4w(uint2 raw, uint32_t* w4, int extra)")),
            "different first parameter type": ("r4d_dt16.h", lambda t: t.replace("void fp8x8_to_16x4w(uint2 raw,", "void fp8x8_to_16x4w(uint4 raw,")),
            "calls removed from the decode impl": ("bc_b16_decode_impl.h", lambda t: t.replace("fp8x8_to_16x4w<", "fp8x8_gone<")),
        }
        for what, edit in cases.items():
            self.assertNotEqual(self.run_guard(edit).returncode, 0, what)

    def test_harmless_parameter_rename_passes(self):
        r = self.run_guard(("r4d_dt16.h", lambda t: t.replace("void fp8x8_to_16x4w(uint2 raw, uint32_t* w4)", "void fp8x8_to_16x4w(uint2 codes, uint32_t* out)")))
        self.assertEqual(r.returncode, 0, r.stderr)


class ConversionHeader(unittest.TestCase):

    def test_nan_code_statement_in_the_header(self):
        head = (BC / "bcg_e4m3_f16.h").read_text(encoding="utf-8")
        self.assertIn("0x7e00 | (s << 15)", head)

    def test_exhaustive_host_test_passes(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            exe = Path(td) / "t"
            r = subprocess.run([lr.host_cxx(), "-std=c++17", "-O1", "-I", str(BC), str(BC / "bcg_e4m3_f16_test.cpp"), "-o", str(exe)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            r = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout[-800:] + r.stderr[-400:])


if __name__ == "__main__":
    unittest.main()
