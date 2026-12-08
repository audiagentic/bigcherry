"""RCS29 S13: the five rows the graph audit found a shipped configuration selecting that libr3d-bc did not register (27B TP3 q4bc / q6 / q6bc).

Pinned here: the owned table against libr4d's descriptors (fixtures/libr4d_wfmt_rows.json; refresh after a pin bump with
`PYTHONPATH=tools python tools/tests/release/test_wfmt_rows_in_libr3d_bc.py --refresh <radiance source tree>`), with the one gfx11 difference libr3 has (RAD47: the
decode row ends at 16 rows); the helper text and unit rewrites copied from libr3 (while libr3 is in the tree); and, in a built plugin, the rows' flags.
"""
import copy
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
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_wfmt_rows.json"
ROWS = ["gemm_mxfp4a8_decode", "gemm_mxfp4a8_gemv", "gemm_mxfp4a8_tiled", "quant_act_fp8", "rmsnorm_had_quant_i8g", "had_quant_act_fp8"]
ROW_MAP = {f"{n}_bc": n for n in ROWS}
UNITS = ["r4d_gemm_mxfp4a8_decode", "r4d_gemm_mxfp4a8_gemv", "r4d_gemm_mxfp4a8_tiled"]
CHAINED = ["quant_act_fp8", "rmsnorm_had_quant_i8g"]
HAVE_SRC = lr.R4D.is_file()
SO = os.environ.get("BC_LIBR3D_BC_SO")
REF = os.environ.get("BC_REFERENCE_SO")
TABLES = ("tGemmMxfp4Decode", "tGemmMxfp4Tiled")


def tunables(path):
    """Owned header: read as written. libr4d's table: preprocessed, so NELEM and the like are expanded."""
    path = Path(path)
    text = lr.preprocess(path, lr.r4d_include_dirs(lr.SRC)) if path.name == lr.R4D.name else lr._strip_comments(path.read_text(encoding="utf-8"))
    return {a: lr.pp_tunables(text, a) for a in TABLES}


def extract():
    src = lr.R4D.read_text(encoding="utf-8")
    return {"rows": lr.pp_extract_r4d(lr.SRC, ROWS), "tunables": tunables(lr.R4D), **lr.lists(src, ROWS)}


class WfmtRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.path = BC / "wfmt_rows.cpp"

    def want(self):
        """libr4d's descriptors with libr3's one gfx11 selection change applied to them."""
        rows = copy.deepcopy(self.fx["rows"])
        m = [c for c in rows["gemm_mxfp4a8_decode"]["constraints"] if c[0].strip('"') == "M"]
        self.assertEqual([c[2] for c in m], ["128"], "libr4d's decode row bound changed: revisit RAD47")
        m[0][2] = "16"
        return rows

    def test_row_table_matches_libr4d_descriptors_in_every_field(self):
        lr.pp_compare(self, lr.owned_rows(self.path), self.want(), ROW_MAP)

    def test_row_mutations_are_caught(self):
        text = self.path.read_text(encoding="utf-8")
        for what, (old, new) in {"the RAD47 bound": ('RAD_CLE("M", 16)', 'RAD_CLE("M", 128)'), "constraint value": ('RAD_CDIV("n", 4)', 'RAD_CDIV("n", 2)'),
                                 "dtype": ('RAD_CIN("dtype", "mxfp4a8")', 'RAD_CIN("dtype", "w4a8")'), "scratch callback": ("r4d_rad_gemm_mxfp4a8_tiled_scratch", "nullptr"),
                                 "operand shape": ("r4d_shape_quant_act_fp8", "nullptr")}.items():
            self.assertIn(old, text, what)
            with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
                p = Path(td) / "m.cpp"
                p.write_text(text.replace(old, new, 1), encoding="utf-8")
                with self.assertRaises(AssertionError, msg=what):
                    lr.pp_compare(self, lr.owned_rows(p), self.want(), ROW_MAP)

    def test_tunable_tables_match_libr4d(self):
        got = tunables(BC / "mxfp4_tunables.h")
        for a in TABLES:
            self.assertEqual(got[a], self.fx["tunables"][a], a)
        text = (BC / "mxfp4_tunables.h").read_text(encoding="utf-8")
        old, new = "kMxTn[] = { 0, 2, 4 }", "kMxTn[] = { 0, 4 }"
        self.assertIn(old, text)
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            p = Path(td) / "m.h"
            p.write_text(text.replace(old, new, 1), encoding="utf-8")
            self.assertNotEqual(tunables(p), self.fx["tunables"])

    def test_flags_follow_libr4d(self):
        for n in ROWS:
            self.assertFalse(any(n.startswith(p) for p in self.fx["stateful_prefixes"]), n)
        self.assertEqual(self.fx["chained"], CHAINED)
        self.assertIn("return k == &kRows[3] || k == &kRows[4] ? 2 : 0;", self.path.read_text(encoding="utf-8"))

    @unittest.skipUnless(HAVE_SRC, "libr4d source not at hand (set BC_RADIANCE_SRC or check out vendor/radiance)")
    def test_fixture_matches_pinned_source(self):
        want, have = self.fx, extract()
        if want != have:
            self.fail(lr.drift_failure(want, have, "PYTHONPATH=tools python tools/tests/release/test_wfmt_rows_in_libr3d_bc.py --refresh <radiance source tree>"))


DRIVER = r'''
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include "rad_abi.h"
#include "r4d_args.h"

int main(int argc, char** argv) {
    void* so = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!so) { std::fprintf(stderr, "%s\n", dlerror()); return 2; }
#define REF(name) auto ref_##name = reinterpret_cast<decltype(&name)>(dlsym(so, #name)); if (!ref_##name || ref_##name == &name) return 2;
    REF(r4d_cfg_mxfp4_decode) REF(r4d_cfg_mxfp4_tiled)
    const char* keys[] = {"ks", "bk", "nt", "tn"};
    int cases = 0, bad = 0;
    for (int supplied = -2; supplied < 4; ++supplied) {  // -2: nothing supplied, -1: every key, else one key
        std::vector<RadParam> p;
        for (int i = 0; i < 4; ++i)
            if (supplied == -1 || supplied == i) { RadParam x{}; x.key = keys[i]; x.kind = RAD_P_INT; x.ival = 3 + 2 * i; p.push_back(x); }
        RadArgs a{};
        a.p = p.data(); a.n_p = (int)p.size();
        R4dMxDecCfg d{}, rd{}; R4dMxTileCfg t{}, rt{};
        r4d_cfg_mxfp4_decode(&a, &d); ref_r4d_cfg_mxfp4_decode(&a, &rd);
        r4d_cfg_mxfp4_tiled(&a, &t); ref_r4d_cfg_mxfp4_tiled(&a, &rt);
        ++cases;
        if (std::memcmp(&d, &rd, sizeof(d)) || std::memcmp(&t, &rt, sizeof(t))) ++bad;
    }
    std::printf("cases %d bad %d\n", cases, bad);
    return 0;
}
'''


class LaunchConfig(unittest.TestCase):
    """The owned r4d_cfg_mxfp4_decode / _tiled (r4d_cfg.cpp), compiled for the host, answer what libr3's built ones answer: defaults, each key supplied, all supplied."""

    def test_owned_readers_equal_libr3s(self):
        if not (REF and Path(REF).is_file() and HAVE_SRC):
            self.assertFalse(os.environ.get("BC_REQUIRE_BUILT") == "1", "BC_REQUIRE_BUILT is set but the libr4d source or BC_REFERENCE_SO is not at hand")
            self.skipTest("needs the libr4d source and BC_REFERENCE_SO (a built libr3.so)")
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            drv, exe = Path(td) / "drv.cpp", Path(td) / "drv"
            drv.write_text(DRIVER, encoding="utf-8")
            inc = [f for d in [*lr.r4d_include_dirs(lr.SRC), BC] for f in ("-I", str(d))]
            build = subprocess.run([lr.host_cxx(), "-std=c++17", "-O1", *inc, str(drv), str(BC / "r4d_cfg.cpp"), "-ldl", "-o", str(exe)], capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr[-1500:])
            run = subprocess.run([str(exe), REF], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr[-800:])
        self.assertEqual(run.stdout.split(), ["cases", "6", "bad", "0"])


TEXT = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_wfmt_native_text.json"


def native_text():
    """What libr3d-bc took from libr3 for these units, as it stands here: the helper header's code and a digest of each unit rewrite."""
    header = (RAD / "shim" / "bc_mxfp4_native.h").read_text(encoding="utf-8")
    return {"header": [x.rstrip() for x in header.splitlines() if x.strip() and not x.lstrip().startswith("//")],
            "rewrites": {u: hashlib.sha256((BC / "native" / f"{u}.hip.rw").read_bytes()).hexdigest() for u in UNITS}}


class TakenFromLibr3(unittest.TestCase):
    """The text is pinned by a checked-in fixture, so the guard outlives libr3 (RCS29 S14). Re-pin only for a deliberate change: `... --repin`."""

    def test_header_and_rewrites_are_as_pinned(self):
        self.assertEqual(native_text(), json.loads(TEXT.read_text(encoding="utf-8")))

    @unittest.skipUnless((R3 / "r3_compat.h").is_file(), "libr3 removed: the fixture is the source of record")
    def test_the_pinned_text_is_libr3s_while_libr3_is_in_the_tree(self):
        mine, theirs = (RAD / "shim" / "bc_mxfp4_native.h").read_text(encoding="utf-8"), (R3 / "r3_compat.h").read_text(encoding="utf-8")
        body = mine[mine.index('#include "bc_moe_native.h"\n\n') + len('#include "bc_moe_native.h"\n\n'):mine.index("\n\n#endif")]
        chunks = [c.strip("\n") for c in re.split(r"\n\n(?=//|template|__device__|constexpr)", body)]
        self.assertGreaterEqual(len(chunks), 9)
        for c in chunks:
            self.assertIn(c, theirs, c[:120])
        for u in UNITS:
            ours, libr3s = (BC / "native" / f"{u}.hip.rw").read_text(encoding="utf-8"), (R3 / "native" / f"{u}.hip.rw").read_text(encoding="utf-8")
            self.assertEqual(ours[ours.index("\n") + 1:], libr3s, u)  # one line of header added in front


RECEIPT_DRIVER = r'''
#include <dlfcn.h>
#include <cstdio>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "rad_abi.h"
#include "r4d_args.h"

static std::map<const void*, std::string>& names() { static std::map<const void*, std::string> m; return m; }
static std::string g_log;
struct Dim3 { unsigned x, y, z; };
extern "C" void __hipRegisterFunction(void**, const void* host, char*, const char* name) { names()[host] = name; }
extern "C" int hipLaunchKernel(const void* f, Dim3 g, Dim3 b, void**, size_t shm, void*) {
    std::ostringstream o;
    o << " " << (names().count(f) ? names()[f] : std::string("?")) << "|" << g.x << "," << g.y << "," << g.z << "|" << b.x << "," << b.y << "," << b.z << "|" << shm;
    g_log += o.str();
    return 0;
}
extern "C" int hipGetLastError() { return 0; }
// `<<<>>>` launches only if the runtime accepts the call configuration, which it refuses on a host with no card; the decode row also allocates its split counter.
static Dim3 g_grid, g_block;
static size_t g_shm;
static void* g_stream;
extern "C" int __hipPushCallConfiguration(Dim3 g, Dim3 b, size_t shm, void* stream) { g_grid = g; g_block = b; g_shm = shm; g_stream = stream; return 0; }
extern "C" int __hipPopCallConfiguration(Dim3* g, Dim3* b, size_t* shm, void** stream) { *g = g_grid; *b = g_block; *shm = g_shm; *stream = g_stream; return 0; }
alignas(256) static char heap[1 << 16];
extern "C" int hipMalloc(void** p, size_t) { *p = heap; return 0; }
extern "C" int hipMemset(void*, int, size_t) { return 0; }
extern "C" int hipGetDevice(int* d) { *d = 0; return 0; }
extern "C" int hipDeviceSynchronize() { return 0; }
extern "C" int hipFree(void*) { return 0; }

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

// argv: plugin. stdin: "row M N K" a line.
int main(int, char** argv) {
    void* so = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!so) { std::fprintf(stderr, "%s\n", dlerror()); return 2; }
    auto count = reinterpret_cast<int (*)()>(dlsym(so, "rad_kernel_count"));
    auto at = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(so, "rad_kernel_at"));
    if (!count || !at) return 2;
    std::string row_name;
    long long M, N, K;
    while (std::cin >> row_name >> M >> N >> K) {
        const RadKernelInfo* row = nullptr;
        for (int i = 0; i < count(); ++i) if (row_name == at(i)->name) row = at(i);
        if (!row) { std::fprintf(stderr, "no row %s\n", row_name.c_str()); return 2; }
        // gemm_nt_q operands: A, A scale, B, B scale, Y, A sums, B reference
        const RadTensor t[] = {tensor(RAD_F8E4M3, {M, K}), tensor(RAD_F32, {M, K / 128}), tensor(RAD_I8, {N, K / 2}), tensor(RAD_I8, {N}),
                               tensor(RAD_BF16, {M, N}), tensor(RAD_F32, {M}), tensor(RAD_I8, {N})};
        std::vector<RadParam> p;
        auto num = [&p](const char* k, long long v) { RadParam x{}; x.key = k; x.kind = RAD_P_INT; x.ival = v; p.push_back(x); };
        num("M", M); num("N", N); num("K", K); num("group", 32);
        { RadParam x{}; x.key = "dtype"; x.kind = RAD_P_STR; x.sval = "mxfp4a8"; p.push_back(x); }
        RadArgs a{};
        a.t = t; a.n_t = 7; a.p = p.data(); a.n_p = (int)p.size(); a.world_size = 1; a.wgp_count = 48; a.kv_used_max_h = -1;
        const long long scratch = row->scratch ? (long long)row->scratch(&a) : 0;
        if (scratch > 0) { a.scratch = storage; a.scratch_bytes = scratch; }
        g_log.clear();
        const int rc = row->launch(&a, reinterpret_cast<RadStream>(1));
        std::printf("%d %lld%s\n", rc, scratch, g_log.c_str());
    }
    return 0;
}
'''
MXFP4_ROWS = ("gemm_mxfp4a8_gemv", "gemm_mxfp4a8_decode", "gemm_mxfp4a8_tiled")
GEOMETRIES = ((1024, 5120), (13312, 5120), (256, 5120), (5120, 1024), (5120, 25600), (5120, 6656))   # (N, K) of the graphs that select them


class LaunchReceipts(unittest.TestCase):
    """Device-free: each MXFP4 row of the built plugin dispatches what libr3's built row dispatches (scratch bytes, kernel, grid, block, shared memory), across the
    row bands' edges (M 8/9 and 16/17)."""

    def test_same_dispatches_as_libr3(self):
        if not (SO and Path(SO).is_file() and REF and Path(REF).is_file() and HAVE_SRC):
            self.assertFalse(os.environ.get("BC_REQUIRE_BUILT") == "1", "BC_REQUIRE_BUILT is set but a built plugin, the reference or the libr4d source is missing")
            self.skipTest("set BC_LIBR3D_BC_SO, BC_REFERENCE_SO (a built libr3.so) and BC_RADIANCE_SRC")
        cases = [(row, m, n, k) for row in MXFP4_ROWS for m in (1, 7, 8, 9, 15, 16, 17, 32, 64, 65, 2048) for n, k in GEOMETRIES]
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            src, exe = Path(td) / "drv.cpp", Path(td) / "drv"
            src.write_text(RECEIPT_DRIVER, encoding="utf-8")
            inc = [x for d in lr.r4d_include_dirs(lr.SRC) for x in ("-I", str(d))]
            build = subprocess.run([lr.host_cxx(), "-std=c++17", "-O1", "-rdynamic", *inc, str(src), "-ldl", "-o", str(exe)], capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr[-2000:])
            out = {}
            for so, suffix in ((SO, "_bc"), (REF, "")):
                r = subprocess.run([str(exe), so], env={**os.environ, "HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1"}, input="".join(f"{row}{suffix} {m} {n} {k}\n" for row, m, n, k in cases), capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr[-800:])
                out[suffix] = r.stdout.splitlines()
        self.assertEqual(len(out["_bc"]), len(cases))
        for case, mine, theirs in zip(cases, out["_bc"], out[""]):
            self.assertEqual(mine, theirs, case)
        issued = {c[0] for c, got in zip(cases, out["_bc"]) if got.startswith("0 ") and "|" in got}
        self.assertEqual(issued, set(MXFP4_ROWS), "a row never dispatched: the cases do not reach it")


class BuiltPlugin(unittest.TestCase):
    def test_rows_flags(self):
        if not (SO and Path(SO).is_file()):
            self.assertFalse(os.environ.get("BC_REQUIRE_BUILT") == "1", "BC_REQUIRE_BUILT is set but BC_LIBR3D_BC_SO names no built plugin")
            self.skipTest("set BC_LIBR3D_BC_SO to a built libr3d-bc.so")
        lib = ctypes.CDLL(SO)

        class Row(ctypes.Structure):
            _fields_ = [("name", ctypes.c_char_p)]

        lib.rad_kernel_at.restype = ctypes.POINTER(Row)
        index = {lib.rad_kernel_at(i)[0].name.decode(): i for i in range(lib.rad_kernel_count())}
        self.assertEqual(len(index), lib.rad_kernel_count(), "row names are unique")
        for n in ROWS:
            i = index[f"{n}_bc"]
            self.assertEqual((lib.rad_kernel_concurrent(i), lib.rad_kernel_chain(i), lib.rad_kernel_collective(i)), (1, 2 if n in CHAINED else 0, 0), n)


if __name__ == "__main__":
    if sys.argv[1:] == ["--repin"]:
        TEXT.write_text(json.dumps(native_text(), indent=1) + "\n", encoding="utf-8")
    elif sys.argv[1:2] == ["--refresh"]:
        lr.R4D = Path(sys.argv[2]) / "libr4d" / lr.R4D.name
        lr.SRC = Path(sys.argv[2])
        FIXTURE.write_text(json.dumps(extract(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    else:
        unittest.main()
