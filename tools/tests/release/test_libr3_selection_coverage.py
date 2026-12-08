"""RCS29 S13 completeness: nothing a shipped configuration selects from libr3 may be lost when libr3 goes.

fixtures/shipped_graph_selections.json lists every op band a configuration's graph selects from libr3 (shipped_graph_selections.py). For each band:
  - its row must not be `dropped` in the disposition table (a selected row is never dropped), and
  - either a libr3d-bc row covers the band (same op, every constraint holds at the band's geometry and at both ends of its M span), or the row is `planned` /
    `host-pending` (a slice still owes it). A row the table calls `moved` must therefore be covered: a same-named twin whose constraints leave the band out (hc_read_e4m3_bc
    needs inject 1; Qwen4's last hc_read has inject 0) does not make the row moved.
The covering check reads the built plugin's constraint tables (BC_LIBR3D_BC_SO; BC_REQUIRE_BUILT=1 makes a missing plugin a failure) and was calibrated against the engine's own
selections (every libr3 / libr3d-bc band of a stacked Qwen4 graph agreed). A constraint on a key the geometry lacks holds only for an EQ (the engine writes that value in).

It does NOT model priority or library order: it says a row CAN serve the band, not that the engine picks it. Which row is picked is checked by the S13 rehearsal's
selected-row diff of served graphs with libr3 removed."""
import ctypes
import json
import os
import re
import unittest
from pathlib import Path

from bigcherry.core import paths
from tools.tests.release import libr3_row_disposition as disp
from tools.tests.release import shipped_graph_selections as sel

SO = os.environ.get("BC_LIBR3D_BC_SO")
REQUIRE = os.environ.get("BC_REQUIRE_BUILT") == "1"
RAD_C_EQ, RAD_C_LE, RAD_C_GE, RAD_C_DIV, RAD_C_IN = range(5)
DOMAIN_DEVICE = 0
HELPERS = Path(__file__).parent / "fixtures" / "shipped_helper_selections.json"
HELPER_CONFIGS = {"flashnext-2xtx", "flashnext-2xtx-combine", "flashnext-2xtx-rdna2-head", "flashnext-2xtx-rdna2-tail", "flashnext-2xtx-rdna2-tail-combine", "flashnext-4gpu",
                  "flashnext-4gpu-bf16i8"}
RECORDED_HELPERS = {"flashnext-2xtx", "flashnext-4gpu"}


class Constraint(ctypes.Structure):
    _fields_ = [("key", ctypes.c_char_p), ("op", ctypes.c_int), ("ival", ctypes.c_longlong), ("sval", ctypes.c_char_p)]


class Row(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("op", ctypes.c_char_p), ("family", ctypes.c_char_p), ("computes", ctypes.c_char_p), ("shape", ctypes.c_char_p),
                ("dtypes", ctypes.c_char_p), ("domain", ctypes.c_int), ("priority", ctypes.c_int), ("constraints", ctypes.POINTER(Constraint)), ("n_constraints", ctypes.c_int)]


def holds(c, params):
    key, op, ival, sval = c
    if key not in params:
        return op == RAD_C_EQ
    value = params[key]
    if op == RAD_C_IN:
        return value in sval.split()
    try:
        x = int(value)
    except ValueError:
        return False
    return [x == ival, x <= ival, x >= ival, ival != 0 and x % ival == 0][op]


def geometry_params(text):
    return dict(p.split("=", 1) for p in text.split() if "=" in p)


def shipped_configs():
    """{config stem: its kernel list and whether it starts a gfx1100 helper}, read from engines/radiance/configs."""
    out = {}
    for path in sorted((paths.REPO_ROOT / "engines" / "radiance" / "configs").glob("*.yaml")):
        text = path.read_text(encoding="utf-8")
        m = re.search(r"^  kernels: (\S+)", text, re.M)
        helpers = re.search(r"^  helpers:\n((?:    - .*\n)+)", text, re.M)   # not `ranks:`, which lists the engine's own cards in the same form
        out[path.stem] = {"kernels": m.group(1).split(",") if m else [], "gfx1100_helper": bool(helpers) and 'arch: "gfx1100"' in helpers.group(1)}
    return out


def span_ends(band, constraints):
    """The two ends of a band's span to check. An element count only takes values the shape allows, so the ends of a `numel` band are the first and last multiple of the
    row's divisor inside it ('numel <= 8192' starts at 64 for a row that needs numel % 64 == 0, not at 1); a band with no such multiple keeps its ends and fails."""
    lo, hi = band["lo"], band["hi"]
    if band["var"] == "numel":
        for key, op, ival, _ in constraints:
            if key == "numel" and op == RAD_C_DIV and ival and -(-lo // ival) * ival <= hi:
                lo, hi = -(-lo // ival) * ival, hi // ival * ival
    return {lo, hi}


def covering_rows(rows, band):
    out = []
    for name, op, constraints in rows:
        if op != band["op"]:
            continue
        for m in span_ends(band, constraints):
            params = dict(geometry_params(band["geometry"]), **{band["var"]: str(m)})
            if not all(holds(c, params) for c in constraints):
                break
        else:
            out.append(name)
    return out


def load_rows(path):
    lib = ctypes.CDLL(path)
    lib.rad_kernel_count.restype = ctypes.c_int
    lib.rad_kernel_at.restype = ctypes.POINTER(Row)
    lib.rad_kernel_at.argtypes = [ctypes.c_int]
    rows = []
    for i in range(lib.rad_kernel_count()):
        r = lib.rad_kernel_at(i)[0]
        if r.domain != DOMAIN_DEVICE:
            continue
        cs = [(r.constraints[j].key.decode(), r.constraints[j].op, r.constraints[j].ival, (r.constraints[j].sval or b"").decode()) for j in range(r.n_constraints)]
        rows.append((r.name.decode(), r.op.decode(), cs))
    return rows


class SelectionCoverage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = json.loads(sel.FIXTURE.read_text(encoding="utf-8"))
        cls.table = disp.load()["rows"]

    def test_fixture_has_every_checked_configuration_and_well_formed_bands(self):
        inventory = {stem for stem, cfg in shipped_configs().items() if {"libr3", "libr3d-bc"} & set(cfg["kernels"])}
        self.assertEqual(set(self.fx), inventory, "every configuration that loads libr3 (or its successor) has a graph here, and no other")
        self.assertEqual(set(disp.load()["configs_checked"]), inventory)

    def test_the_helper_recordings_and_the_helper_configurations_are_exactly_these(self):
        """A gfx1100 helper loads its card library from archs.yaml, not from the kernel list. Two of the configurations were recorded; the others run the same helper
        binary on the same expert format. A new configuration with such a helper must be added here (and recorded if it differs)."""
        helpers = {stem for stem, cfg in shipped_configs().items() if cfg["gfx1100_helper"]}
        self.assertEqual(helpers, HELPER_CONFIGS)
        self.assertEqual(set(json.loads(HELPERS.read_text(encoding="utf-8"))), RECORDED_HELPERS)
        self.assertTrue(RECORDED_HELPERS <= HELPER_CONFIGS)
        for config, bands in self.fx.items():
            self.assertTrue(bands, config)
            for b in bands:
                self.assertEqual(set(b), {"op", "geometry", "span", "var", "lo", "hi", "kernel"})
                self.assertTrue(0 < b["lo"] <= b["hi"], b)

    def test_a_selected_row_is_known_and_never_dropped(self):
        for config, bands in self.fx.items():
            for b in bands:
                self.assertIn(b["kernel"], self.table, f"{config}: libr3 selects {b['kernel']}, which the disposition table does not list")
                self.assertNotEqual(self.table[b["kernel"]][0], "dropped", f"{config}: {b['kernel']} is selected ({b['op']} {b['span']}) but dropped")

    def test_helper_selections_are_never_dropped(self):
        helpers = json.loads(HELPERS.read_text(encoding="utf-8"))
        self.assertTrue(helpers)
        for config, names in helpers.items():
            self.assertTrue(names, config)
            for n in names:
                self.assertEqual(self.table[n][0], "moved", f"{config}: the helper asks libr3 for {n}")

    def test_numel_band_ends_follow_the_divisor(self):
        band = {"var": "numel", "lo": 1, "hi": 8192}
        self.assertEqual(span_ends(band, [("numel", RAD_C_DIV, 64, "")]), {64, 8192})
        self.assertEqual(span_ends(dict(band, hi=32), [("numel", RAD_C_DIV, 64, "")]), {1, 32})
        self.assertEqual(span_ends(dict(band, var="M"), [("M", RAD_C_DIV, 64, "")]), {1, 8192})

    def test_span_parser(self):
        self.assertEqual(sel.span_bounds("M <= 8"), ("M", 1, 8))
        self.assertEqual(sel.span_bounds("q_len in (8, 12]"), ("q_len", 9, 12))
        self.assertIsNone(sel.span_bounds("any shape"))

    def test_constraint_forms(self):
        self.assertTrue(holds(("inject", RAD_C_EQ, 1, ""), {"inject": "1"}))
        self.assertFalse(holds(("inject", RAD_C_EQ, 1, ""), {"inject": "0"}))
        self.assertTrue(holds(("chunk", RAD_C_EQ, 64, ""), {}))             # the engine writes an EQ value in
        self.assertFalse(holds(("K", RAD_C_DIV, 128, ""), {}))
        self.assertTrue(holds(("K", RAD_C_DIV, 128, ""), {"K": "2048"}))
        self.assertFalse(holds(("K", RAD_C_DIV, 128, ""), {"K": "2000"}))
        self.assertTrue(holds(("dtype", RAD_C_IN, 0, "bf16 f16"), {"dtype": "f16"}))
        self.assertFalse(holds(("dtype", RAD_C_IN, 0, "bf16 f16"), {"dtype": "w2a8"}))
        self.assertTrue(holds(("M", RAD_C_LE, 16, ""), {"M": "16"}))
        self.assertFalse(holds(("M", RAD_C_GE, 17, ""), {"M": "16"}))


class BuiltCoverage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (SO and Path(SO).is_file()):
            if REQUIRE:
                raise AssertionError("BC_REQUIRE_BUILT is set but BC_LIBR3D_BC_SO is not a built libr3d-bc.so")
            raise unittest.SkipTest("no built plugin: set BC_LIBR3D_BC_SO")
        cls.rows = load_rows(SO)
        cls.fx = json.loads(sel.FIXTURE.read_text(encoding="utf-8"))
        cls.table = disp.load()["rows"]

    def test_every_selected_band_is_covered_or_still_owed(self):
        bad = []
        for config, bands in self.fx.items():
            for b in bands:
                state = self.table[b["kernel"]][0]
                if covering_rows(self.rows, b):
                    continue
                if state not in ("planned", "host-pending"):
                    bad.append(f"{config}: {b['op']} {b['geometry']} {b['span']} -> libr3's {b['kernel']} (table: {state}) has no covering libr3d-bc row")
        self.assertEqual(bad, [], "\n".join(bad))

    def test_every_helper_selection_is_registered(self):
        names = {r[0] for r in self.rows}
        for config, wanted in json.loads(HELPERS.read_text(encoding="utf-8")).items():
            for n in wanted:
                self.assertTrue(n in names or f"{n}_bc" in names, f"{config}: the helper asks for {n}")

    def test_a_moved_row_is_covered_wherever_a_graph_selects_it(self):
        """The reverse reading of the same data: `moved` is only true if no selected band of that row is left uncovered."""
        for config, bands in self.fx.items():
            for b in bands:
                if self.table[b["kernel"]][0] == "moved":
                    self.assertTrue(covering_rows(self.rows, b), f"{config}: {b['kernel']} is 'moved' but its band {b['op']} {b['geometry']} {b['span']} is uncovered")


if __name__ == "__main__":
    unittest.main()
