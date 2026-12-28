"""Check the GDN geometry and prefetch workgroup hooks.

Needs BC_LIBR3D_BC_SO (skipped without it; BC_REQUIRE_BUILT=1 turns the skip into a failure). libr3d-bc keeps its hooks local (version script), so they
are reached by their offset in the symbol table from an exported anchor (rad_plugin_info)."""
import ctypes
import json
import os
import subprocess
import unittest
from pathlib import Path

from bigcherry.core import paths

SO = os.environ.get("BC_LIBR3D_BC_SO")
REQUIRE = os.environ.get("BC_REQUIRE_BUILT") == "1"
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_dense_gdn_rows.json"
RAD_P_INT = 1


class Param(ctypes.Structure):
    _fields_ = [("key", ctypes.c_char_p), ("kind", ctypes.c_int), ("ival", ctypes.c_longlong), ("ihi", ctypes.c_longlong), ("sval", ctypes.c_char_p), ("dval", ctypes.c_double)]


class Args(ctypes.Structure):
    _fields_ = [("t", ctypes.c_void_p), ("n_t", ctypes.c_int), ("p", ctypes.POINTER(Param)), ("n_p", ctypes.c_int), ("rest", ctypes.c_char * 1024)]


def ints(**kv):
    return [Param(k.encode(), RAD_P_INT, v, 0, None, 0.0) for k, v in kv.items()]


def arr(params):
    return (Param * max(1, len(params)))(*params), len(params)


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


@need(SO, "no built plugin: set BC_LIBR3D_BC_SO")
class BuiltHooks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert SO and Path(SO).is_file(), "BC_REQUIRE_BUILT is set but the built plugin is missing"
        cls.new = ctypes.CDLL(SO)
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))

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
