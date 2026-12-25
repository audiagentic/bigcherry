"""RCS29 S12, on the built plugin: the two copies of libr4d's hc unit stay apart, and the hc_read rows select as designed.

1. Symbol isolation. libr3d-bc builds r4d_hc_bf16 twice: hc_read.hip (the register-capped copy behind hc_read_e4m3_bc) and units/hc_pristine.hip (plain, behind hc_rows.cpp, every extern "C"
   entry renamed with the suffix _p). From the two objects' symbol tables: the external functions of the capped object are exactly the pinned unit's extern "C" list, those of the plain one
   exactly that list with _p; no strong symbol is defined by both; a weak (COMDAT) symbol defined by both may only be a r4d_emit instantiation, which takes the kernel as a runtime
   argument and so cannot bind a launcher to the wrong copy (any other shared weak symbol, e.g. a kernel's host stub, would coalesce the copies and fails here). Kernels sit in an anonymous
   namespace: no kernel symbol is external in either object.
2. Selection. A resolver over the plugin's own hc_read rows (highest priority wins, equal priority goes to the earlier row) with libr3's hc_read_e4m3 as the reference: the tuned geometry
   (n 2048, hc 4, inject 1) takes the capped row, inject 0 and every other geometry libr3's descriptor accepts takes hc_read_e4m3_general_bc, and a geometry libr3 rejects matches no
   hc_read_e4m3 row. The general row carries libr3's complete constraint set and priority."""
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
           "r4d_hc_read_pin_decode", "r4d_hc_read_pin_prefill", "r4d_rad_hc_enter", "r4d_rad_hc_project", "r4d_rad_hc_project_mean", "r4d_rad_hc_read", "r4d_rad_hc_read_scratch",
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
    @classmethod
    def setUpClass(cls):
        _need(BC_BUILD is not None, "BC_LIBR3D_BC_SO is not set")
        cls.capped = BC_BUILD / "CMakeFiles" / "libr3d-bc.dir" / "hc_read.hip.o"
        cls.plain = BC_BUILD / "CMakeFiles" / "libr3d-bc.dir" / "units" / "hc_pristine.hip.o"
        _need(cls.capped.is_file() and cls.plain.is_file(), "the build tree's hc objects are not at hand (set BC_LIBR3D_BC_BUILD)")
        cls.a, cls.b = nm_defined(cls.capped), nm_defined(cls.plain)

    def test_external_entry_points_are_the_pinned_list_and_its_suffixed_twin(self):
        strong = lambda d: {s for s, t in d.items() if t == "T"}
        self.assertEqual(strong(self.a), set(EXTERNS))
        self.assertEqual(strong(self.b), {n + "_p" for n in EXTERNS})

    def test_no_strong_symbol_is_defined_by_both(self):
        both = [s for s in set(self.a) & set(self.b) if self.a[s] not in "WVwv" or self.b[s] not in "WVwv"]
        self.assertEqual(both, [])

    def test_a_weak_symbol_defined_by_both_is_only_a_kernel_independent_launcher_template(self):
        shared = sorted(s for s in set(self.a) & set(self.b) if self.a[s] in "WVwv" and self.b[s] in "WVwv")
        demangled = subprocess.run(["c++filt"], input="\n".join(shared), capture_output=True, text=True).stdout.splitlines()
        stray = [d for d in demangled if not (d.startswith("int r4d_emit<") or d.startswith("DW.ref.") or d.startswith("typeinfo") or d.startswith("vtable"))]
        self.assertEqual(stray, [], "a weak symbol both copies define would be coalesced at link time")

    def test_no_kernel_symbol_is_external(self):
        for d in (self.a, self.b):
            self.assertEqual([s for s in d if "kernel" in s and "hc_" in s and "r4d_emit" not in s], [])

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

    def row(self, name):
        return next(r for r in self.bc if r[0] == name)

    def test_precedence_over_the_geometry_grid(self):
        general_cs = self.row("hc_read_e4m3_general_bc")[2]   # libr3's descriptor, pinned in libr3d_bc_row_answers.json
        tuned = {"n": 2048, "hc": 4, "inject": 1}
        seen = set()
        for n, hc, lowrank, group, inject, M in itertools.product((2048, 2560, 512, 7552, 7680, 1000), (1, 2, 3, 4, 5), (64, 256, 512, 576, 100), (0, 128, 256), (0, 1, 2), (1, 64, 4096)):
            params = {"n": str(n), "hc": str(hc), "lowrank": str(lowrank), "group": str(group), "inject": str(inject), "M": str(M), "dtype": "bf16", "mix": "e4m3"}
            general_ok = all(holds(c, params) for c in general_cs)
            got = self.res.pick("hc_read", params)
            if not general_ok:
                self.assertNotIn(got, ("hc_read_e4m3_bc", "hc_read_e4m3_general_bc"), params)
                continue
            want = "hc_read_e4m3_bc" if (n, hc, inject) == (2048, 4, 1) and group <= 128 else "hc_read_e4m3_general_bc"
            self.assertEqual(got, want, params)
            seen.add(want)
        self.assertEqual(seen, {"hc_read_e4m3_bc", "hc_read_e4m3_general_bc"})

    def test_named_cases(self):
        base = {"n": "2048", "hc": "4", "lowrank": "256", "group": "128", "inject": "1", "M": "8", "dtype": "bf16", "mix": "e4m3"}
        self.assertEqual(self.res.pick("hc_read", base), "hc_read_e4m3_bc")
        self.assertEqual(self.res.pick("hc_read", {**base, "inject": "0"}), "hc_read_e4m3_general_bc")
        self.assertEqual(self.res.pick("hc_read", {**base, "n": "2560"}), "hc_read_e4m3_general_bc")
        self.assertIsNone(self.res.pick("hc_read", {**base, "n": "100"}))
        self.assertEqual(self.res.pick("hc_read", {**base, "mix": "bf16"}), "hc_read_bf16_bc")

    def test_the_resolver_itself_discriminates(self):
        """Mutations of the rule must change an answer, or the grid above would pass for any resolver."""
        base = {"n": "2048", "hc": "4", "lowrank": "256", "group": "128", "inject": "1", "M": "8", "dtype": "bf16", "mix": "e4m3"}
        # order decides a tie: with the rows reversed the general row (later in the plugin) comes first and takes the tuned shape
        self.assertEqual(Resolver(list(reversed(self.bc))).pick("hc_read", base), "hc_read_e4m3_general_bc")
        self.assertNotEqual(Resolver([r for r in self.bc if r[0] != "hc_read_e4m3_bc"]).pick("hc_read", base), "hc_read_e4m3_bc")
        self.assertIsNone(Resolver([r for r in self.bc if r[0] not in ("hc_read_e4m3_bc", "hc_read_e4m3_general_bc")]).pick("hc_read", base))

    def test_every_shipped_qwen4_hc_band_is_served_here(self):
        """The Qwen4 graph's hc_read and hc_write_read bands (layouts/radiance/graphs.json) must each resolve to a row of this plugin. A band that falls to stock libr3d stores the
        mixing weights in libr3d's own layout while the others store libr4d's, and declare refuses the weight as wanted in two stored forms (RUM32 D3-2 deleted
        hc_write_read_e4m3_bc and broke Qwen4 this way)."""
        fx = json.loads((Path(__file__).resolve().parents[3] / "layouts" / "radiance" / "graphs.json").read_text(encoding="utf-8"))["qwen4-tp2-xtx-iq4r"]
        bands = [b for b in fx if b["op"] in ("hc_read", "hc_write_read")]
        self.assertTrue({b["op"] for b in bands} == {"hc_read", "hc_write_read"}, bands)
        for b in bands:
            params = {k: v for k, v in (kv.split("=") for kv in b["geometry"].split())}
            for m in (b["lo"], b["hi"]):
                got = self.res.pick(b["op"], {**params, "M": str(m)})
                self.assertIsNotNone(got, (b, m))
                self.assertTrue(got.endswith("_bc"), (b, m, got))


if __name__ == "__main__":
    unittest.main()
