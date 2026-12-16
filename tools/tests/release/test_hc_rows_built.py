"""RCS29 S12, on the built plugin: libr3d-bc serves hc_read only for bf16 mixing matrices (hc_read_bf16_bc); every E4M3 hc_read and hc_write_read band is stock libr3d's, so the
mixing weights keep one stored form. A resolver over the plugin's own rows (highest priority wins, equal priority goes to the earlier row) checks that, and the pinned unit's
extern "C" list is the one the CMake rename list covers."""
import ctypes
import itertools
import json
import os
import re
import subprocess
import unittest
from pathlib import Path

from tools.tests.release import libr4d_rows as lr
from tools.tests.release.built_rows import Row, holds, load_rows

SO = os.environ.get("BC_LIBR3D_BC_SO")
REQUIRE = os.environ.get("BC_REQUIRE_BUILT") == "1"
BC_BUILD = Path(os.environ["BC_LIBR3D_BC_BUILD"]) if os.environ.get("BC_LIBR3D_BC_BUILD") else (Path(SO).parents[2] if SO else None)
HAVE_SRC = (lr.SRC / "libr4d" / "r4d_hc_bf16.hip").is_file()
EXTERNS = ("r4d_hc_rcp_check", "r4d_rad_hc_cast_add", "r4d_rad_hc_cast_route", "r4d_rad_hc_cast_tgate_add", "r4d_rad_hc_token_gate_add",
           "r4d_rad_hc_token_gate_eval", "r4d_rad_hc_token_gate_pid",
           "r4d_hc_read_pin_decode", "r4d_hc_read_pin_prefill", "r4d_rad_hc_enter", "r4d_rad_hc_project", "r4d_rad_hc_read", "r4d_rad_hc_read_scratch",
           "r4d_rad_hc_write", "r4d_rad_hc_write_read", "r4d_rad_mtp_enter", "r4d_rad_mtp_enter_scratch")


def _need(cond, why):
    if cond:
        return
    if REQUIRE:
        raise AssertionError("BC_REQUIRE_BUILT is set but " + why)
    raise unittest.SkipTest(why)


def nm_defined(obj):
    """{symbol: type letter} of the symbols an object defines with external linkage (T, W, V, D, B, R and the weak object/function forms)."""
    out = subprocess.run(["nm", "--defined-only", str(obj)], capture_output=True, text=True, check=True).stdout
    syms = {}
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[1] in "TWVDBRuvwi":
            syms[parts[2]] = parts[1]
    return syms


class SymbolIsolation(unittest.TestCase):
    @unittest.skipUnless(HAVE_SRC, "libr4d source not at hand")
    def test_the_pinned_unit_has_no_other_extern_c_entry(self):
        text = (lr.SRC / "libr4d" / "r4d_hc_bf16.hip").read_text(encoding="utf-8")
        self.assertEqual(sorted(set(re.findall(r'extern "C"\s+[A-Za-z0-9_ *]+?\b([A-Za-z0-9_]+)\(', text))), sorted(EXTERNS))


class Resolver:
    """The plugin's own rule: among the rows of one op whose constraints hold, the highest priority, the earlier row on a tie."""
    def __init__(self, rows):
        self.rows = rows

    def pick(self, op, params):
        best = None
        for i, (name, rop, cs, prio) in enumerate(self.rows):
            if rop == op and all(holds(c, params) for c in cs) and (best is None or prio > best[1]):
                best = (name, prio)
        return best[0] if best else None


def rows_with_priority(path):
    lib = ctypes.CDLL(path)
    lib.rad_kernel_count.restype = ctypes.c_int
    lib.rad_kernel_at.restype = ctypes.POINTER(Row)
    lib.rad_kernel_at.argtypes = [ctypes.c_int]
    out = []
    for i in range(lib.rad_kernel_count()):
        r = lib.rad_kernel_at(i)[0]
        if r.domain != 0:
            continue
        cs = [(r.constraints[j].key.decode(), r.constraints[j].op, r.constraints[j].ival, (r.constraints[j].sval or b"").decode()) for j in range(r.n_constraints)]
        out.append((r.name.decode(), r.op.decode(), cs, r.priority))
    return out


class Selection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _need(SO and Path(SO).is_file(), "BC_LIBR3D_BC_SO is not set")
        cls.bc = rows_with_priority(SO)
        cls.res = Resolver(cls.bc)

    def test_named_cases(self):
        """The plugin serves hc_read only for bf16 mixing matrices; every E4M3 hc_read band is stock libr3d's."""
        base = {"n": "2048", "hc": "4", "lowrank": "256", "group": "128", "inject": "1", "M": "8", "dtype": "bf16", "mix": "e4m3"}
        self.assertIsNone(self.res.pick("hc_read", base))
        self.assertIsNone(self.res.pick("hc_read", {**base, "inject": "0"}))
        self.assertEqual(self.res.pick("hc_read", {**base, "mix": "bf16"}), "hc_read_bf16_bc")
        self.assertIsNone(self.res.pick("hc_write_read", base))


if __name__ == "__main__":
    unittest.main()
