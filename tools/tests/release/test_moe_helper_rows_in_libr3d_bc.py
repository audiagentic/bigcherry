"""RCS29 S13: what the gfx1100 MoE helper asks of its card library is served by libr3d-bc (recorded from served starts: moe_gemm_w4a8, had_quant_act_fp8,
gated_had_quant_fp8, moe_gather_bf16, the down-tile pin and the helper configuration).

Pinned here: the two newly owned rows against libr4d's descriptors (fixtures/libr4d_moe_helper_rows.json; refresh after a pin bump with
`PYTHONPATH=tools python tools/tests/release/test_moe_helper_rows_in_libr3d_bc.py --refresh <radiance source tree>`); the gfx11 helper text copied from libr3
and the grouped MoE unit's rewrite (against libr3's while it exists); and, in a built plugin, the rows' answers and the pin exports.
"""
import ctypes
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from bigcherry.core import paths

try:
    from . import libr4d_rows as lr
except ImportError:  # run as a script (--refresh)
    sys.path.insert(0, str(Path(__file__).parent))
    import libr4d_rows as lr

RAD = paths.REPO_ROOT / "engines" / "radiance"
BC, R3 = RAD / "components" / "libr3d-bc", RAD / "components" / "libr3"
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_moe_helper_rows.json"
ROWS = ["moe_gemm_w4a8", "gated_had_quant_fp8"]
ROW_MAP = {f"{n}_bc": n for n in ROWS}
PINS = ("r4d_moe_gemm_pin_prefill", "r4d_moe_gemm_pin_down_tile")
HAVE_SRC = lr.R4D.is_file()
SO = os.environ.get("BC_LIBR3D_BC_SO")
REF = os.environ.get("BC_REFERENCE_SO")


def extract():
    src = lr.R4D.read_text(encoding="utf-8")
    return {"rows": lr.pp_extract_r4d(lr.SRC, ROWS), **lr.lists(src, ROWS)}


def functions(path):
    """{name: text} of the `__device__ __forceinline__` functions of a header, signature through the closing brace at column 0 or end of line."""
    text = path.read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"^(?:template <[^>]*>\n)?__device__ __forceinline__[^\n;{]*?\b(r3_\w+)\(", text, re.M):
        i = text.index("{", m.end())
        depth = 0
        while True:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
            if depth == 0:
                break
        out[m.group(1)] = text[m.start():i]
    return out


class HelperRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.path = BC / "moe_helper_rows.cpp"

    def test_row_table_matches_libr4d_descriptors_in_every_field(self):
        lr.pp_compare(self, lr.owned_rows(self.path), self.fx["rows"], ROW_MAP)

    def test_row_mutations_are_caught(self):
        text = self.path.read_text(encoding="utf-8")
        for what, (old, new) in {"operation name": ('"moe_gemm_q", "moe"', '"moe_gemm_x", "moe"'), "constraint value": ('RAD_CEQ("group", 128)', 'RAD_CEQ("group", 64)'),
                                 "constraint dtype": ("w5nl64a8h w6nl64a8h", "w5nl64a8h"), "scratch callback": ("r4d_rad_moe_gemm_w4a8_scratch", "nullptr"),
                                 "layout callback": ("r4d_rad_layout_moe_w4,", "r4d_rad_layout_moe_w4_mod4,"), "operand shape": ("r4d_shape_gated_quant_fp8", "nullptr")}.items():
            self.assertIn(old, text, what)
            with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
                p = Path(td) / "m.cpp"
                p.write_text(text.replace(old, new, 1), encoding="utf-8")
                with self.assertRaises(AssertionError, msg=what):
                    lr.pp_compare(self, lr.owned_rows(p), self.fx["rows"], ROW_MAP)

    def test_flags_follow_libr4d(self):
        for n in ROWS:
            self.assertFalse(any(n.startswith(p) for p in self.fx["stateful_prefixes"]), n)
        self.assertEqual(self.fx["chained"], ["moe_gemm_w4a8"])
        self.assertIn("return k == &kRows[0] ? 2 : 0;", self.path.read_text(encoding="utf-8"))

    @unittest.skipUnless(HAVE_SRC, "libr4d source not at hand (set BC_RADIANCE_SRC or check out vendor/radiance)")
    def test_fixture_matches_pinned_source(self):
        want, have = self.fx, extract()
        if want != have:
            self.fail(lr.drift_failure(want, have, "PYTHONPATH=tools python tools/tests/release/test_moe_helper_rows_in_libr3d_bc.py --refresh <radiance source tree>"))


class CopiedFromLibr3(unittest.TestCase):
    """While libr3 is in the tree the copies must be its text; RCS29 S14 removes libr3 and with it these three comparisons."""

    @unittest.skipUnless((R3 / "r3_compat.h").is_file(), "libr3 removed")
    def test_helper_functions_are_libr3s_text(self):
        mine, theirs = functions(RAD / "shim" / "bc_moe_native.h"), (R3 / "r3_compat.h").read_text(encoding="utf-8")
        mine.pop("r3_wmma_bf16_native")  # the shim's own wrapper over bcg_mma16_bf16
        self.assertEqual(len(mine), 9)
        for name, text in mine.items():
            self.assertEqual(theirs.count(text), 1, name)  # r3_row16_e4m3_to_bf16 has a second overload there, which the form does not call

    @unittest.skipUnless((R3 / "native").is_dir(), "libr3 removed")
    def test_rewrite_and_settings_are_libr3s(self):
        code = lambda p: p.read_text(encoding="utf-8")[p.read_text(encoding="utf-8").index("@@ find"):]
        self.assertEqual(code(BC / "native" / "r4d_moe.hip.rw"), code(R3 / "native" / "r4d_moe.hip.rw"))
        self.assertEqual((BC / "r3_moe_settings.h").read_bytes(), (R3 / "r3_moe_settings.h").read_bytes())


class BuiltPlugin(unittest.TestCase):
    def test_rows_flags_and_pin_exports(self):
        if not (SO and Path(SO).is_file()):
            self.assertFalse(os.environ.get("BC_REQUIRE_BUILT") == "1", "BC_REQUIRE_BUILT is set but BC_LIBR3D_BC_SO names no built plugin")
            self.skipTest("set BC_LIBR3D_BC_SO to a built libr3d-bc.so")
        lib = ctypes.CDLL(SO)
        for pin in PINS:
            self.assertTrue(hasattr(lib, pin), pin)

        class Row(ctypes.Structure):
            _fields_ = [("name", ctypes.c_char_p)]

        lib.rad_kernel_at.restype = ctypes.POINTER(Row)
        index = {lib.rad_kernel_at(i)[0].name.decode(): i for i in range(lib.rad_kernel_count())}
        self.assertEqual(len(index), lib.rad_kernel_count(), "row names are unique")
        for name, chain in (("moe_gemm_w4a8_bc", 2), ("gated_had_quant_fp8_bc", 0)):
            i = index[name]
            self.assertEqual((lib.rad_kernel_concurrent(i), lib.rad_kernel_chain(i), lib.rad_kernel_collective(i)), (1, chain, 0), name)

# Calls a built plugin's W4 row with a made-up one-step operand set and records what it would dispatch: the driver defines hipLaunchKernel and
# hipGetLastError itself (the plugin's imports resolve to the executable first), so no device is touched.
DRIVER = r'''
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "rad_abi.h"
#include "r4d_args.h"
#include "bc_helper_config.h"

static std::vector<int> g_modes;
struct Dim3 { unsigned x, y, z; };
extern "C" int hipLaunchKernel(const void*, Dim3, Dim3, void** args, size_t, void*) {
    int n = 0;
    while (args[n]) ++n;                    // r4d_emit ends the argument array with a null
    const int at = n == 19 ? 17 : n == 17 ? 15 : -1;   // moe_gemm_q_kernel / moe_down_dec_kernel: the mode word
    unsigned mode = 0;
    if (at >= 0) std::memcpy(&mode, args[at], sizeof(mode));
    g_modes.push_back(at >= 0 ? (int)mode : -n);
    return 0;
}
extern "C" int hipGetLastError() { return 0; }

static RadTensor tensor(uint32_t dtype, std::vector<long long> shape) {
    static char storage[1 << 12];
    RadTensor t{};
    t.data = storage;
    t.dtype = (decltype(t.dtype))dtype;
    t.rank = (decltype(t.rank))shape.size();
    long long stride = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) { t.shape[i] = shape[i]; t.stride[i] = stride; stride *= shape[i]; }
    return t;
}

int main(int argc, char** argv) {   // plugin row native fp16 ahalf sorted
    void* so = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!so) { std::fprintf(stderr, "%s\n", dlerror()); return 2; }
    auto configure = reinterpret_cast<int (*)(const BcR4dHelperConfig*)>(dlsym(so, "bc_r4d_configure_helper"));
    auto count = reinterpret_cast<int (*)()>(dlsym(so, "rad_kernel_count"));
    auto at = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(so, "rad_kernel_at"));
    if (!configure || !count || !at) return 2;
    const BcR4dHelperConfig cfg{sizeof(BcR4dHelperConfig), (uint32_t)atoi(argv[3]), (uint32_t)atoi(argv[4]), (uint32_t)atoi(argv[5]), 0u, 0u};
    if (configure(&cfg) != 0) return 2;
    const RadKernelInfo* row = nullptr;
    for (int i = 0; i < count(); ++i) if (!std::strcmp(at(i)->name, argv[2])) row = at(i);
    if (!row) return 2;
    const bool sorted = atoi(argv[6]) != 0;
    const long long N = 128, K = 256, E = 8, T = 8, top_k = 2, M = sorted ? T : T / top_k;
    const RadTensor t[] = {
        tensor(RAD_F8E4M3, {M, K}), tensor(RAD_F32, {M, K / 128}),
        tensor(R4D_DT_MOEW4, {E / 2, N, K}), tensor(RAD_F8E4M3, {E / 2, N, K / 64}),
        tensor(RAD_I32, {T}), tensor(RAD_I32, {E + 1}),
        tensor(R4D_DT_MOEW4, {E / 2, N, K}), tensor(RAD_F8E4M3, {E / 2, N, K / 64}),
        tensor(RAD_BF16, {T, N}),
    };
    std::vector<RadParam> p;
    auto num = [&p](const char* k, long long v) { RadParam x{}; x.key = k; x.kind = RAD_P_INT; x.ival = v; p.push_back(x); };
    auto str = [&p](const char* k, const char* v) { RadParam x{}; x.key = k; x.kind = RAD_P_STR; x.sval = v; p.push_back(x); };
    num("N", N); num("K", K); num("n_expert", E); num("top_k", top_k); num("group", 128);
    str("dtype", "w4nl64a8h"); str("a_order", sorted ? "sorted" : "token");
    RadArgs a{};
    a.t = t; a.n_t = 9; a.p = p.data(); a.n_p = (int)p.size(); a.world_size = 1;
    const int rc = row->launch(&a, reinterpret_cast<RadStream>(1));
    std::printf("%d", rc);
    for (int m : g_modes) std::printf(" %d", m);
    std::printf("\n");
    return 0;
}
'''

# (native, fp16, ahalf) -> the form libr3's rewrite selects (mode bits 4..7): original, bf16 native, f16 native, f16 native with halves staged.
FORMS = {(0, 1, 1): 0, (1, 0, 1): 1, (1, 1, 0): 2, (1, 1, 1): 3}


class InstalledSettingsSelectTheForm(unittest.TestCase):
    def test_each_setting_changes_the_dispatched_form_as_in_libr3(self):
        if not (SO and Path(SO).is_file() and REF and Path(REF).is_file() and HAVE_SRC):
            self.assertFalse(os.environ.get("BC_REQUIRE_BUILT") == "1", "BC_REQUIRE_BUILT is set but a built plugin, the reference or the libr4d source is missing")
            self.skipTest("set BC_LIBR3D_BC_SO, BC_REFERENCE_SO (a built libr3.so) and BC_RADIANCE_SRC")
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            src, exe = Path(td) / "drv.cpp", Path(td) / "drv"
            src.write_text(DRIVER, encoding="utf-8")
            inc = [x for d in lr.r4d_include_dirs(lr.SRC) for x in ("-I", str(d))]
            build = subprocess.run([lr.host_cxx(), "-std=c++17", "-O1", "-rdynamic", *inc, str(src), "-ldl", "-o", str(exe)], capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr[-2000:])

            def run(so, row, setting, sorted_input):
                r = subprocess.run([str(exe), so, row, *map(str, setting), str(sorted_input)], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, f"{row} {setting}: {r.stderr[-800:]}")
                return [int(v) for v in r.stdout.split()]

            for sorted_input in (0, 1):
                for setting, form in FORMS.items():
                    mine = run(SO, "moe_gemm_w4a8_bc", setting, sorted_input)
                    self.assertEqual(mine, run(REF, "moe_gemm_w4a8", setting, sorted_input), (setting, sorted_input))
                    rc, modes = mine[0], mine[1:]
                    self.assertEqual((rc, len(modes)), (0, 1), (setting, sorted_input, mine))
                    self.assertEqual((modes[0] >> 4) & 15, form, (setting, sorted_input, mine))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--refresh":
        lr.R4D = Path(sys.argv[2]) / "libr4d" / "r4d_rows.cpp"
        lr.SRC = Path(sys.argv[2])
        FIXTURE.write_text(json.dumps(extract(), indent=1) + "\n", encoding="utf-8")
    else:
        unittest.main()
