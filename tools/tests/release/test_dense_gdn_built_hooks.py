"""RCS29 S09: behaviour of the built libr3d-bc.so, not source text: the geometry-legality callback (r4d_tune_valid_gemm) of the three rows that use it
(answers pinned from libr3's in fixtures/libr4d_dense_gdn_tune_valid.json before libr3 left the tree), the prefetch workgroup-count hook and the gdn geometry hook.

Needs BC_LIBR3D_BC_SO (skipped without it; BC_REQUIRE_BUILT=1 turns the skip into a failure). libr3d-bc keeps its hooks local (version script), so they
are reached by their offset in the symbol table from an exported anchor (rad_plugin_info)."""
import ctypes
import itertools
import json
import os
import subprocess
import unittest
from pathlib import Path

from bigcherry.core import paths

from tools.tests.release.test_libr3d_bc_had_quant_rows import Row

SO = os.environ.get("BC_LIBR3D_BC_SO")
REQUIRE = os.environ.get("BC_REQUIRE_BUILT") == "1"
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_dense_gdn_rows.json"
TUNE_PINNED = FIXTURE.with_name("libr4d_dense_gdn_tune_valid.json")
TUNE_ROWS = ("gemm_bf16_nt_m16", "gemm_bf16_nt_m64", "gemm_w2a8_nt")
RAD_P_INT, RAD_P_STR = 1, 2


class Param(ctypes.Structure):
    _fields_ = [("key", ctypes.c_char_p), ("kind", ctypes.c_int), ("ival", ctypes.c_longlong), ("ihi", ctypes.c_longlong), ("sval", ctypes.c_char_p), ("dval", ctypes.c_double)]


class Args(ctypes.Structure):
    _fields_ = [("t", ctypes.c_void_p), ("n_t", ctypes.c_int), ("p", ctypes.POINTER(Param)), ("n_p", ctypes.c_int), ("rest", ctypes.c_char * 1024)]


def ints(**kv):
    return [Param(k.encode(), RAD_P_INT, v, 0, None, 0.0) for k, v in kv.items()]


def with_dtype(params, dtype):
    return params + ([] if dtype is None else [Param(b"dtype", RAD_P_STR, 0, 0, dtype.encode(), 0.0)])


def arr(params):
    return (Param * max(1, len(params)))(*params), len(params)


def tune_valid(row):
    fn = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(Param), ctypes.c_int, ctypes.POINTER(Param), ctypes.c_int)
    assert row.tune_valid, "no tune_valid callback"
    return fn(row.tune_valid)


def nm_offsets(path):
    out = subprocess.run(["nm", str(path)], capture_output=True, text=True, check=True).stdout
    return {line.split()[-1]: int(line.split()[0], 16) for line in out.splitlines() if len(line.split()) == 3 and line.split()[1] in "tTwW"}


def hook(lib, path, name, restype, argtypes):
    """A function of the library by name: dlsym when exported, else its symbol-table offset from the exported anchor."""
    try:
        fn = getattr(lib, name)
    except AttributeError:
        offs = nm_offsets(path)
        base = ctypes.cast(lib.rad_plugin_info, ctypes.c_void_p).value - offs["rad_plugin_info"]
        fn = ctypes.CFUNCTYPE(restype, *argtypes)(base + offs[name])
        return fn
    fn.restype, fn.argtypes = restype, argtypes
    return fn


def need(path, why):
    if path and Path(path).is_file():
        return lambda x: x
    return (lambda x: x) if REQUIRE else unittest.skip(why)


def tune_answers(rows):
    """{row: one '0'/'1' per grid point} of the tune_valid callbacks."""
    wv_sk = [(wv, sk) for wv in (1, 2, 4) for sk in (0, 1, 2, 4, 5, 8, 10, 16, 20, 32)]
    wv_sk += [(1, -1), (4, 8), (4, 9), (2, 16), (2, 17), (1, 32), (1, 33)]       # around wv * sk * 32 = 1024
    ks = [None, 0, -5, 16, 32, 64, 96, 128, 256, 384, 512, 1000, 2048, 4096, 5120]
    out = {}
    for row in TUNE_ROWS:
        fn, bits = tune_valid(rows[row + "_bc"]), []
        for (wv, sk), k, dt in itertools.product(wv_sk, ks, [None, "bf16", "bf16x12", "w2a8", "other"]):
            choice, nc = arr(ints(wv=wv, sk=sk))
            p, n = arr(with_dtype([] if k is None else ints(K=k), dt))
            bits.append(str(fn(p, n, choice, nc)))
        empty, ne = arr([])                                          # a choice without wv or sk, and without any int
        p, n = arr(ints(K=256))
        bits.append(str(fn(p, n, empty, ne)))
        out[row] = "".join(bits)
    return out


@need(SO, "no built plugin: set BC_LIBR3D_BC_SO")
class BuiltHooks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert SO and Path(SO).is_file(), "BC_REQUIRE_BUILT is set but the built plugin is missing"
        cls.new = ctypes.CDLL(SO)
        cls.new.rad_kernel_count.restype = ctypes.c_int
        cls.new.rad_kernel_at.restype = ctypes.POINTER(Row)
        cls.new.rad_kernel_at.argtypes = [ctypes.c_int]
        cls.new_rows = {cls.new.rad_kernel_at(i)[0].name.decode(): cls.new.rad_kernel_at(i)[0] for i in range(cls.new.rad_kernel_count())}
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_tune_valid_callbacks_answer_as_pinned_across_the_boundaries(self):
        got = tune_answers(self.new_rows)
        self.assertEqual(got, json.loads(TUNE_PINNED.read_text(encoding="utf-8")))
        self.assertEqual(set("".join(got.values())), {"0", "1"})     # the grid crosses the legal / illegal boundary

    def test_prefetch_workgroup_count_hook(self):
        fn = hook(self.new, SO, "r4d_cfg_prefetch_nb", ctypes.c_int, [ctypes.POINTER(Args)])
        values = [t for t in self.fx["tunables"]["tPrefetch"] if t["key"] == "nb"][0]["values"]
        for nb in values:
            params, n = arr(ints(nb=nb))
            args = Args(None, 0, params, n)
            self.assertEqual(fn(ctypes.byref(args)), nb, f"nb {nb}")
        self.assertEqual(fn(ctypes.byref(Args(None, 0, None, 0))), 64)

    def test_gdn_geometry_hook(self):
        fn = hook(self.new, SO, "r4d_gdn_dims", None, [ctypes.POINTER(ctypes.c_int)] * 3)
        out = [ctypes.c_int(-1) for _ in range(3)]
        fn(*(ctypes.byref(x) for x in out))
        self.assertEqual([x.value for x in out], [128, 128, 64])
        fn(None, ctypes.byref(out[1]), None)                         # null outputs are tolerated, as in libr4d


if __name__ == "__main__":
    unittest.main()
