"""RCS29 S13: what the gfx1100 MoE helper asks of its card library is served by libr3d-bc (recorded from served starts: moe_gemm_w4a8, had_quant_act_fp8,
gated_had_quant_fp8, moe_gather_bf16, the down-tile pin and the helper configuration).

Pinned here: the two newly owned rows against libr4d's descriptors (fixtures/libr4d_moe_helper_rows.json; refresh after a pin bump with
`PYTHONPATH=tools python tools/tests/release/test_moe_helper_rows_in_libr3d_bc.py --refresh <radiance source tree>`); the gfx11 helper text copied from libr3
and the grouped MoE unit's rewrite (against libr3's while it exists); and, in a built plugin, the rows' answers and the pin exports.
"""
import ctypes
import hashlib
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


TEXT = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_moe_native_text.json"


def code_lines(path):
    """A header's code: every line that is not blank or a whole-line comment, trailing comments kept."""
    return [x.rstrip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip() and not x.lstrip().startswith("//")]


def native_text():
    """What libr3d-bc took from libr3, as it stands here: the whole helper header (typedefs, constants, the WMMA forwarder and every function), the shim definitions the
    forwarder lands on, and digests of the unit rewrite's blocks and of the settings header."""
    shim = (RAD / "shim" / "bc_gfx11_compat.h").read_text(encoding="utf-8")
    rw = (BC / "native" / "r4d_moe.hip.rw").read_text(encoding="utf-8")
    return {"header": code_lines(RAD / "shim" / "bc_moe_native.h"),
            "forwarder_target": [re.search(r"^typedef \S+\s+bcg_v16bf [^\n]*;", shim, re.M).group(0),
                                 re.search(r"^__device__ __forceinline__ bcg_v8f bcg_mma16_bf16\(.*?^\}", shim, re.M | re.S).group(0)],
            "rewrite_sha256": hashlib.sha256(rw[rw.index("@@ find"):].encode()).hexdigest(),
            "settings_sha256": hashlib.sha256((BC / "r3_moe_settings.h").read_bytes()).hexdigest()}


class TakenFromLibr3(unittest.TestCase):
    """The text is pinned by a checked-in fixture, so the guard outlives libr3 (RCS29 S14). Re-pin only for a deliberate change: `... --repin`."""

    def test_header_forwarder_rewrite_and_settings_are_as_pinned(self):
        self.assertEqual(native_text(), json.loads(TEXT.read_text(encoding="utf-8")))

    @unittest.skipUnless((R3 / "r3_compat.h").is_file(), "libr3 removed: the fixture is the source of record")
    def test_the_pinned_text_is_libr3s_while_libr3_is_in_the_tree(self):
        mine, theirs = functions(RAD / "shim" / "bc_moe_native.h"), (R3 / "r3_compat.h").read_text(encoding="utf-8")
        mine.pop("r3_wmma_bf16_native")  # the shim's forwarder, compared below
        self.assertEqual(len(mine), 9)
        for name, text in mine.items():
            self.assertEqual(theirs.count(text), 1, name)  # r3_row16_e4m3_to_bf16 has a second overload there, which the form does not call
        header = (RAD / "shim" / "bc_moe_native.h").read_text(encoding="utf-8")
        for pattern in (r"^typedef unsigned r3_u4u [^\n]*;", r"^constexpr float r3_fp8_f16_unscale = [^\n]*;"):
            line = re.search(pattern, header, re.M).group(0)
            self.assertEqual(theirs.count("\n" + line + "\n"), 1, line)
        # r3_v16bf and the forwarder: the shim's type and WMMA are libr3's under another name
        self.assertRegex(theirs, r"typedef __bf16\s+r3_v16bf __attribute__\(\(ext_vector_type\(16\)\)\);")
        self.assertRegex((R3 / "r3_mma16.h").read_text(encoding="utf-8"),
                         r"r3_mma16_bf16\(r3_v16bf a, r3_v16bf b, r3_v8f acc\) \{\s*return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32\(a, b, acc\);")
        self.assertRegex(theirs, r"r3_wmma_bf16_native\(r3_v16bf a, r3_v16bf b, r3_v8f acc\) \{\s*return r3_mma16_bf16\(a, b, acc\);")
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

# Asks a built plugin to launch its grouped MoE rows with made-up operands and records every dispatch: the driver defines hipLaunchKernel, hipGetLastError and
# __hipRegisterFunction itself (the plugin's imports resolve to the executable first), so no device is touched and kernels are named by their registration.
DRIVER = r'''
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <iostream>
#include "rad_abi.h"
#include "r4d_args.h"
#include "bc_helper_config.h"

static std::map<const void*, std::string>& names() { static std::map<const void*, std::string> m; return m; }
static std::string g_log;
struct Dim3 { unsigned x, y, z; };
extern "C" void __hipRegisterFunction(void**, const void* host, char*, const char* name) { names()[host] = name; }
extern "C" int hipLaunchKernel(const void* f, Dim3 g, Dim3 b, void** args, size_t shm, void*) {
    int n = 0;
    while (args[n]) ++n;                    // r4d_emit ends the argument array with a null
    const int at = n == 19 ? 17 : n == 17 ? 15 : -1;   // moe_gemm_q_kernel / moe_down_dec_kernel: the mode word
    long long mode = -1;
    if (at >= 0) { unsigned v = 0; std::memcpy(&v, args[at], sizeof(v)); mode = v; }
    std::ostringstream o;
    o << " " << (names().count(f) ? names()[f] : std::string("?")) << "|" << g.x << "," << g.y << "," << g.z << "|" << b.x << "," << b.y << "," << b.z
      << "|" << shm << "|" << n << "|" << mode;
    g_log += o.str();
    return 0;
}
extern "C" int hipGetLastError() { return 0; }

alignas(256) static char storage[1 << 16];
static RadTensor tensor(uint32_t dtype, std::vector<long long> shape) {
    RadTensor t{};
    t.data = storage;
    t.dtype = (decltype(t.dtype))dtype;
    t.rank = (decltype(t.rank))shape.size();
    long long stride = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) { t.shape[i] = shape[i]; t.stride[i] = stride; stride *= shape[i]; }
    return t;
}

// argv: plugin native fp16 ahalf probe pin_prefill pin_down_tile; "x" = do not install the setting / never call the pin. stdin: one case a line.
int main(int argc, char** argv) {
    void* so = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!so) { std::fprintf(stderr, "%s\n", dlerror()); return 2; }
    auto count = reinterpret_cast<int (*)()>(dlsym(so, "rad_kernel_count"));
    auto at = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(so, "rad_kernel_at"));
    if (!count || !at) return 2;
    if (std::strcmp(argv[2], "x")) {
        auto configure = reinterpret_cast<int (*)(const BcR4dHelperConfig*)>(dlsym(so, "bc_r4d_configure_helper"));
        const BcR4dHelperConfig cfg{sizeof(BcR4dHelperConfig), (uint32_t)atoi(argv[2]), (uint32_t)atoi(argv[3]), (uint32_t)atoi(argv[4]), (uint32_t)atoi(argv[5]), 0u};
        if (!configure || configure(&cfg) != 0) return 2;
    }
    const char* pins[] = {"r4d_moe_gemm_pin_prefill", "r4d_moe_gemm_pin_down_tile"};
    for (int i = 0; i < 2; ++i)
        if (std::strcmp(argv[6 + i], "x")) {
            auto pin = reinterpret_cast<void (*)(int)>(dlsym(so, pins[i]));
            if (!pin) return 2;
            pin(atoi(argv[6 + i]));
        }
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string row_name, dtype;
        long long sorted, T, N, K, E, top_k, chain, mapped;
        in >> row_name >> dtype >> sorted >> T >> N >> K >> E >> top_k >> chain >> mapped;
        const RadKernelInfo* row = nullptr;
        for (int i = 0; i < count(); ++i) if (row_name == at(i)->name) row = at(i);
        if (!row) { std::fprintf(stderr, "no row %s\n", row_name.c_str()); return 2; }
        const int ncls = row_name.find("mod4") != std::string::npos ? 4 : 2;
        const bool i8 = dtype.find("a8i8") != std::string::npos;
        const long long M = sorted ? T : T / top_k;
        const bool nl = dtype.find("w4nl") != std::string::npos;
        const long long per = dtype.find("nl32") != std::string::npos ? 32 : nl ? 64 : 128;
        std::vector<RadTensor> t;
        auto weight = [&](int q) {
            const long long entries = (E + ncls - 1 - q) / ncls;
            t.push_back(tensor(R4D_DT_MOEW4, {entries, N, K}));
            t.push_back(tensor(nl ? RAD_F8E4M3 : RAD_BF16, {entries, N, K / per}));
        };
        t.push_back(tensor(i8 ? RAD_I8 : RAD_F8E4M3, {M, K}));
        t.push_back(tensor(RAD_F32, {M, K / 128}));
        weight(0);
        t.push_back(tensor(RAD_I32, {T}));
        t.push_back(tensor(RAD_I32, {E + 1}));
        for (int q = 1; q < ncls; ++q) weight(q);
        t.push_back(tensor(RAD_BF16, {T, N}));
        std::vector<RadParam> p;
        auto num = [&p](const char* k, long long v) { RadParam x{}; x.key = k; x.kind = RAD_P_INT; x.ival = v; p.push_back(x); };
        auto str = [&p](const char* k, const char* v) { RadParam x{}; x.key = k; x.kind = RAD_P_STR; x.sval = v; p.push_back(x); };
        num("M", M); num("N", N); num("K", K); num("n_expert", E); num("top_k", top_k); num("group", 128); num("chain", chain);
        str("dtype", dtype.c_str()); str("a_order", sorted ? "sorted" : "token");
        RadArgs a{};
        a.t = t.data(); a.n_t = (int)t.size(); a.p = p.data(); a.n_p = (int)p.size(); a.world_size = 1; a.wgp_count = 48; a.kv_used_max_h = -1;
        const long long scratch = row->scratch ? (long long)row->scratch(&a) : 0;
        if (mapped && scratch > 0) { a.scratch = storage; a.scratch_bytes = scratch; }
        g_log.clear();
        const int rc = row->launch(&a, reinterpret_cast<RadStream>(1));
        std::printf("%d %lld%s\n", rc, scratch, g_log.c_str());
    }
    return 0;
}
'''

# (native, fp16, ahalf, probe) -> the form libr3's rewrite selects (mode bits 4..7): 0 upstream, 1 native bf16, 2..7 native f16 (2 + 2 * probe + halves staged).
FORMS = {(0, 1, 1, 0): 0, (1, 0, 1, 0): 1, **{(1, 1, h, probe): 2 + 2 * probe + h for probe in (0, 1, 2) for h in (0, 1)}}
RECEIPTS = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_moe_launch_receipts.json"
# The int8-activation rows libr3d-bc served before this unit took libr3's rewrite: their dispatches must not have changed.
SERVED = (("moe_gemm_w4a8i8_bc", "w4a8i8"), ("moe_gemm_w4a8i8_bc", "w4a8i8h"), ("moe_gemm_w4a8i8_bc", "w4nl64a8i8h"), ("moe_gemm_w4a8i8_bc", "w4nl32a8i8h"),
          ("moe_gemm_w4a8i8_mod4_bc", "w4a8i8h"), ("moe_gemm_w4a8i8_mod4_bc", "w4nl64a8i8h"))
SHAPES = ((128, 256), (512, 2048), (2048, 512), (4096, 1024))


def cases(rows, rows_of_t=(2, 8, 40, 384, 2048, 20480), experts=(8, 256)):
    return [f"{row} {dtype} {srt} {t} {n} {k} {e} 2 {chain} {mapped}" for row, dtype in rows for t in rows_of_t for n, k in SHAPES for e in experts
            for srt in (0, 1) for chain in (0, 1) for mapped in (0, 1)]


def build_driver(td):
    src, exe = Path(td) / "drv.cpp", Path(td) / "drv"
    src.write_text(DRIVER, encoding="utf-8")
    inc = [x for d in lr.r4d_include_dirs(lr.SRC) for x in ("-I", str(d))]
    build = subprocess.run([lr.host_cxx(), "-std=c++17", "-O1", "-rdynamic", *inc, str(src), "-ldl", "-o", str(exe)], capture_output=True, text=True)
    assert build.returncode == 0, build.stderr[-2000:]
    return exe


def drive(exe, so, lines, setting=("x", "x", "x", "x"), pins=("x", "x")):
    r = subprocess.run([str(exe), so, *map(str, setting), *map(str, pins)], input="\n".join(lines) + "\n", capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    out = r.stdout.splitlines()
    assert len(out) == len(lines), (len(out), len(lines))
    return out


def receipts(exe, so):
    """{case: receipt} of the served rows, kernel names factored out into a list."""
    lines = cases(SERVED)
    names, out = [], {}
    for case, got in zip(lines, drive(exe, so, lines, setting=(1, 1, 1, 0))):
        words = got.split()
        for i in range(2, len(words)):
            name, rest = words[i].split("|", 1)
            if name not in names:
                names.append(name)
            words[i] = f"{names.index(name)}|{rest}"
        out[case] = " ".join(words)
    return {"kernels": names, "cases": out}


class _Dispatch(unittest.TestCase):
    NEEDS_REF = True

    @classmethod
    def setUpClass(cls):
        have = SO and Path(SO).is_file() and HAVE_SRC and (not cls.NEEDS_REF or (REF and Path(REF).is_file()))
        if not have:
            if os.environ.get("BC_REQUIRE_BUILT") == "1":
                raise AssertionError("BC_REQUIRE_BUILT is set but a built plugin, the reference or the libr4d source is missing")
            raise unittest.SkipTest("set BC_LIBR3D_BC_SO, BC_REFERENCE_SO (a built libr3.so) and BC_RADIANCE_SRC")
        cls.td = tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None)
        cls.exe = build_driver(cls.td.name)

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()


class InstalledSettingsSelectTheForm(_Dispatch):
    def test_each_setting_changes_the_dispatched_form_as_in_libr3(self):
        lines = [f"moe_gemm_w4a8_bc w4nl64a8h {srt} 8 128 256 8 2 0 1" for srt in (0, 1)]
        for setting, form in FORMS.items():
            mine = drive(self.exe, SO, lines, setting=setting)
            self.assertEqual(mine, drive(self.exe, REF, [x.replace("_bc ", " ") for x in lines], setting=setting), setting)
            for got in mine:
                words = got.split()
                self.assertEqual((words[0], len(words)), ("0", 3), (setting, got))
                self.assertEqual((int(words[2].split("|")[-1]) >> 4) & 15, form, (setting, got))


class PinsActAsInLibr3(_Dispatch):
    def test_each_pin_value_and_never_called(self):
        lines = cases((("moe_gemm_w4a8_bc", "w4nl64a8h"), ("moe_gemm_w4a8_bc", "w4a8h")))
        theirs = [x.replace("_bc ", " ") for x in lines]
        seen = {}
        for pins in [("x", "x")] + [(f, "x") for f in range(4)] + [("x", t) for t in range(3)]:
            mine = drive(self.exe, SO, lines, setting=(1, 1, 1, 0), pins=pins)
            self.assertEqual(mine, drive(self.exe, REF, theirs, setting=(1, 1, 1, 0), pins=pins), pins)
            seen[pins] = mine
        base = seen[("x", "x")]
        self.assertEqual(seen[(0, "x")], base)
        self.assertEqual(seen[("x", 0)], base)
        for pins in ((1, "x"), (2, "x"), (3, "x"), ("x", 1), ("x", 2)):
            self.assertNotEqual(seen[pins], base, f"{pins}: the cases do not show this pin's effect")


class ServedInt8DispatchesUnchanged(_Dispatch):
    """fixtures/libr4d_moe_launch_receipts.json was recorded from libr3d-bc as built before the unit took libr3's rewrite (kernel, grid, block, dynamic shared memory,
    argument count, mode word, scratch bytes of every dispatch). Re-record only for a deliberate change: `... --record <libr3d-bc.so>`."""
    NEEDS_REF = False

    def test_same_kernels_grids_and_modes(self):
        want = json.loads(RECEIPTS.read_text(encoding="utf-8"))
        have = receipts(self.exe, SO)
        self.assertEqual(sorted(have["cases"]), sorted(want["cases"]))
        full = lambda d, case: [d["kernels"][int(w.split("|")[0])] + w[w.index("|"):] if "|" in w else w for w in d["cases"][case].split()]
        bad = [c for c in want["cases"] if full(have, c) != full(want, c)]
        self.assertEqual(bad, [], f"{len(bad)} cases differ, first: {bad[:1]}")
        issued = [c for c, v in want["cases"].items() if "|" in v]
        self.assertGreater(len(issued), len(want["cases"]) // 2)
        self.assertTrue(any("down_dec" in k for k in want["kernels"]) and any("moe_gemm_q" in k for k in want["kernels"]), want["kernels"][:3])


if __name__ == "__main__":
    if sys.argv[1:] == ["--repin"]:
        TEXT.write_text(json.dumps(native_text(), indent=1) + "\n", encoding="utf-8")
    elif len(sys.argv) == 3 and sys.argv[1] == "--record":
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            RECEIPTS.write_text(json.dumps(receipts(build_driver(td), sys.argv[2]), indent=0) + "\n", encoding="utf-8")
    elif len(sys.argv) == 3 and sys.argv[1] == "--refresh":
        lr.R4D = Path(sys.argv[2]) / "libr4d" / "r4d_rows.cpp"
        lr.SRC = Path(sys.argv[2])
        FIXTURE.write_text(json.dumps(extract(), indent=1) + "\n", encoding="utf-8")
    else:
        unittest.main()
