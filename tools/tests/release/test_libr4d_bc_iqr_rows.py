"""RCS23: the overlay's rows against the base's (offline: the declarations; with built libraries: the loaded row tables).

The loaded-library part needs libr4d-bc.so and the base library: point BC_OVERLAY_TEST_DIR at a directory holding libr4d-bc.so
and libr4d.so (the unit harness's stage directory, or an installed radiance_home/kernels), else it is skipped.
"""
import ctypes
import os
import re
import tomllib
import unittest
from pathlib import Path

from bigcherry.core import paths

COMPONENT = paths.REPO_ROOT / "engines" / "radiance" / "components" / "libr4d-bc"


class Info(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("op", ctypes.c_char_p), ("family", ctypes.c_char_p), ("computes", ctypes.c_char_p),
                ("shape", ctypes.c_char_p), ("dtypes", ctypes.c_char_p), ("domain", ctypes.c_int), ("priority", ctypes.c_int),
                ("constraints", ctypes.c_void_p), ("n_constraints", ctypes.c_int),
                ("tunables", ctypes.c_void_p), ("n_tunables", ctypes.c_int), ("tune_valid", ctypes.c_void_p),
                ("init", ctypes.c_void_p), ("fini", ctypes.c_void_p), ("launch", ctypes.c_void_p), ("scratch", ctypes.c_void_p),
                ("layout", ctypes.c_void_p), ("relayout", ctypes.c_void_p), ("opd_shape", ctypes.c_void_p),
                ("unrelayout", ctypes.c_void_p), ("replaces", ctypes.c_void_p), ("capabilities", ctypes.c_uint64)]

HOOKS = ("tunables", "tune_valid", "init", "fini", "launch", "scratch", "layout", "relayout", "opd_shape", "unrelayout", "replaces")


class Constraint(ctypes.Structure):
    _fields_ = [("key", ctypes.c_char_p), ("op", ctypes.c_int), ("ival", ctypes.c_longlong), ("sval", ctypes.c_char_p)]


def rows(path: Path):
    lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL)
    lib.rad_kernel_count.restype = ctypes.c_int
    lib.rad_kernel_at.restype = ctypes.POINTER(Info)
    lib.rad_kernel_at.argtypes = [ctypes.c_int]
    out = []
    # an optional answer a library does not export is 0 (the core's default)
    answer = {}
    for fn in ("rad_kernel_concurrent", "rad_kernel_chain"):
        if hasattr(lib, fn):
            getattr(lib, fn).argtypes = [ctypes.c_int]
            answer[fn] = getattr(lib, fn)
    for i in range(lib.rad_kernel_count()):
        r = lib.rad_kernel_at(i).contents
        cons = ctypes.cast(r.constraints, ctypes.POINTER(Constraint)) if r.constraints else None
        out.append({"name": r.name.decode(), "op": r.op.decode(), "priority": r.priority,
                    "constraints": sorted((cons[k].key.decode(), cons[k].op, cons[k].ival, (cons[k].sval or b"").decode())
                                          for k in range(r.n_constraints)) if cons else [], "order": i,
                    "domain": r.domain, "n_tunables": r.n_tunables, "capabilities": r.capabilities,
                    "hooks": {h: bool(getattr(r, h)) for h in HOOKS},
                    "concurrent": answer["rad_kernel_concurrent"](i) if "rad_kernel_concurrent" in answer else 0,
                    "chain": answer["rad_kernel_chain"](i) if "rad_kernel_chain" in answer else 0})
    return out


def choose(hierarchy, op):
    """The registry's rule for rows that already match: the first plugin with a row for the op, its highest priority, ties to the
    row declared first (core/plugin/select.cpp)."""
    for plugin in hierarchy:
        candidates = [r for r in plugin if r["op"] == op]
        if candidates:
            return max(candidates, key=lambda r: (r["priority"], -r["order"]))
    return None


class DeclarationTests(unittest.TestCase):
    def test_origins_overlay_rows_are_the_rows_the_plugin_declares(self):
        origins = tomllib.loads((COMPONENT / "origins.toml").read_text())["unit"]
        source = (COMPONENT.parent / "kernel-shared" / "iqr" / "iqr_rows.cpp").read_text()
        declared = re.findall(r'\{\s*"(bc_[a-z0-9_]+)",\s*"([a-z0-9_]+)"', source)
        extra = (COMPONENT / "extra_rows.cpp").read_text()
        declared += re.findall(r'\{\s*"(gemm_iq8r_tiled_bc)",\s*"([a-z0-9_]+)"', extra)
        self.assertEqual(sorted(n for n, _ in declared), sorted(r for u in origins for r in u["overlay-rows"]))
        for unit in origins:
            self.assertTrue(all(name.startswith("bc_") or name.endswith("_bc") for name in unit["overlay-rows"]))
            self.assertTrue(all(not name.startswith("bc_") for name in unit["base-rows"]))


@unittest.skipUnless(os.environ.get("BC_OVERLAY_TEST_DIR"), "needs built libr4d-bc.so and the base library (BC_OVERLAY_TEST_DIR)")
class LoadedRowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = Path(os.environ["BC_OVERLAY_TEST_DIR"])
        try:
            # Compare with the complete libr4d row table, not an override subset.
            if not (d / "libr4d.so").is_file():
                raise unittest.SkipTest("needs libr4d.so beside libr4d-bc.so for its complete base row table")
            cls.base = rows(d / "libr4d.so")
            cls.overlay = rows(d / "libr4d-bc.so")
        except OSError as exc:
            raise unittest.SkipTest(f"libraries do not load here: {exc}")
        cls.origins = tomllib.loads((COMPONENT / "origins.toml").read_text())["unit"]

    def test_the_overlay_row_wins_and_the_base_alone_still_serves_the_op(self):
        for unit in self.origins:
            for base_name, overlay_name in zip(unit["base-rows"], unit["overlay-rows"]):
                base_row = next(r for r in self.base if r["name"] == base_name)
                if overlay_name == "gemm_iq8r_tiled_bc":
                    tile = next(r for r in self.overlay if r["name"] == overlay_name)
                    # Equal priority and matching constraints. Plugin order decides.
                    fields = set(base_row) - {"order", "name"}
                    self.assertEqual({k: tile[k] for k in fields}, {k: base_row[k] for k in fields})
                    self.assertIs(choose([[tile], [base_row]], tile["op"]), tile)
                    continue
                with_overlay = choose([self.overlay, self.base], base_row["op"])
                self.assertTrue(with_overlay["name"].startswith("bc_"), f"{base_name}: the overlay's rows win the op {base_row['op']}")
                self.assertTrue(any(r["name"] == overlay_name for r in self.overlay))
                # Without the overlay the base's rows serve the op (several share it: the weight layout hooks tell them apart, so
                # which of them a given weight reaches is not decidable from the tables); no overlay row can be chosen.
                alone = choose([self.base], base_row["op"])
                self.assertFalse(alone["name"].startswith("bc_"))
                self.assertTrue(any(r["name"] == base_name and r["op"] == base_row["op"] for r in self.base))

    def test_the_overlay_shadows_nothing_it_does_not_declare(self):
        declared_ops = {next(b for b in self.base if b["name"] == name)["op"] for u in self.origins if u["name"] == "r4d_gemm_iqr" for name in u["base-rows"]}
        iqr = [r for r in self.overlay if r["name"].startswith("bc_")]   # the library's other row (the FP8 quantiser) is not an IQR row
        self.assertEqual({r["op"] for r in iqr}, declared_ops)
        for r in iqr:
            twin = [b for b in self.base if b["op"] == r["op"] and b["constraints"] == r["constraints"]]
            self.assertTrue(twin, f"{r['name']}: no base row of op {r['op']} with the same constraints (a narrower or wider match shadows)")
            self.assertGreater(r["priority"], max(t["priority"] for t in twin))


# The previous overlay plugin (the release's file before the fold) is the reference for the IQR rows: BC_PREVIOUS_OVERLAY_SO names it, and
# BC_OVERLAY_TEST_DIR names the directory with the new libr4d-bc.so. A qualification run sets BC_REQUIRE_BUILT=1, which turns a missing
# input into a failure instead of a skip.
def _need(var: str) -> str:
    value = os.environ.get(var)
    if not value:
        if os.environ.get("BC_REQUIRE_BUILT"):
            raise AssertionError(f"{var} is required when BC_REQUIRE_BUILT is set")
        raise unittest.SkipTest(f"needs {var}")
    return value


class PreviousOverlayTests(unittest.TestCase):
    def test_the_iqr_rows_match_the_previous_overlay_field_for_field(self):
        old = rows(Path(_need("BC_PREVIOUS_OVERLAY_SO")))
        new = [r for r in rows(Path(_need("BC_OVERLAY_TEST_DIR")) / "libr4d-bc.so") if r["name"].startswith("bc_")]
        old = [r for r in old if r["name"] in {"bc_gemm_iqr_nt_m64", "bc_gemm_iqr_tiled"}]
        self.assertEqual(len(old), 2)
        strip = lambda r: {k: v for k, v in r.items() if k != "order"}   # order: the quantiser row now comes first
        self.assertEqual([strip(r) for r in old], [strip(r) for r in new])
        self.assertEqual([r["name"] for r in old], [r["name"] for r in new])
        self.assertEqual([r["priority"] for r in new], [90, 70])
        for r in new:   # scratch, layout, relayout, unrelayout, shape and fuse pointers: present exactly where they were
            self.assertEqual(r["hooks"], next(o for o in old if o["name"] == r["name"])["hooks"])


if __name__ == "__main__":
    unittest.main()
