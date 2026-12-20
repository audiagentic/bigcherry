"""RCS29 S12: libr4d's gated-residual rows (hc_read_bf16, hc_write_read_e4m3 and hc_read_e4m3; the other three of the family are gone, RUM32 D3-2). hc_write_read_e4m3 stays because stock libr3d's row stores the hc mixing weights in its own 'halo' layout while hc_read_e4m3 stores them in libr4d's: a graph with both would want each weight in two forms are served by libr3d-bc from a plain-shim copy of
libr4d's unit r4d_hc_bf16 (units/hc_pristine.hip), whose assembly equals libr3's build of the unit kernel for kernel.

Pinned here: the owned row table against libr4d's descriptors after macro expansion, every field (fixtures/libr4d_hc_rows.json, extracted from the pinned libr4d source; refresh after a
pin bump with `PYTHONPATH=tools python tools/tests/release/test_hc_rows_in_libr3d_bc.py --refresh <radiance source tree>`), with the second copy's launch and scratch names (suffix _p)
read as libr4d's; libr4d's concurrent (0 for all three) and chain answers; and the wrapper: compat header only, no cap, no conversion override, every extern "C" entry renamed."""
import json
import os
import re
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

ENGINE = paths.REPO_ROOT / "engines" / "radiance"
BC = ENGINE / "components" / "libr3d-bc"
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_hc_rows.json"
ROWS = ["hc_read_bf16", "hc_write_read_e4m3", "hc_read_e4m3"]
ROW_MAP = {("hc_read_e4m3_general_bc" if n == "hc_read_e4m3" else n + "_bc"): n for n in ROWS}
HAVE_SRC = lr.R4D.is_file()


def extract():
    src = lr.R4D.read_text(encoding="utf-8")
    rows = lr.pp_extract_r4d(lr.SRC, ROWS)
    enum = (lr.SRC / "libr4d" / "r4d_plugin.h").read_text(encoding="utf-8")
    prio = {i: int(re.search(rf"\b{i}\s*=\s*(\d+)", enum).group(1)) for i in sorted({r["priority"] for r in rows.values()})}
    return {"rows": rows, "priority_values": prio, **lr.lists(src, ROWS)}


def unsuffixed(rows):
    """The owned table with the second copy's launch and scratch names (suffix _p) read as libr4d's own."""
    out = {}
    for name, d in rows.items():
        d = dict(d)
        for f in ("launch", "scratch"):
            if isinstance(d.get(f), str) and d[f].endswith("_p"):
                d[f] = d[f][:-2]
        out[name] = d
    return out


class HcRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.path = BC / "hc_rows.cpp"

    def test_row_table_matches_libr4d_descriptors_in_every_field(self):
        owned = unsuffixed(lr.owned_rows(self.path))
        self.assertEqual(len(owned), 3)
        lr.pp_compare(self, owned, self.fx["rows"], ROW_MAP)

    def test_every_field_class_is_checked(self):
        text = self.path.read_text(encoding="utf-8")
        mutations = {
            "operation name": ('"hc_read", "norm"', '"hc_read_x", "norm"'),
            "family": ('"hc_read", "norm"', '"hc_read", "gemm"'),
            "priority": ("R4D_PRIO_ONLY, k_hc_read_bf16", "R4D_PRIO_ATTN_DECODE, k_hc_read_bf16"),
            "exec domain": ("RAD_DOMAIN_DEVICE", "RAD_DOMAIN_HOST"),
            "constraint value": ('RAD_CGE("hc", 2), RAD_CLE("hc", 4)', 'RAD_CGE("hc", 2), RAD_CLE("hc", 8)'),
            "constraint kind": ('RAD_CDIV("lowrank", 64)', 'RAD_CEQ("lowrank", 64)'),
            "constraint dtype": ('RAD_CIN("mix", "e4m3")', 'RAD_CIN("mix", "bf16")'),
            "declared count": ("(int)(sizeof(k_hc_read_bf16) / sizeof(k_hc_read_bf16[0]))", "1"),
            "launch callback": ("r4d_rad_hc_read_p, r4d_rad_hc_read_scratch_p, nullptr,", "r4d_rad_hc_write_p, r4d_rad_hc_read_scratch_p, nullptr,"),
            "scratch callback": ("r4d_rad_hc_read_p, r4d_rad_hc_read_scratch_p, nullptr,", "r4d_rad_hc_read_p, nullptr, nullptr,"),
            "layout hook": ("r4d_rad_layout_hc_e4m3, r4d_rad_relayout_hc_e4m3, r4d_shape_hc_read", "nullptr, r4d_rad_relayout_hc_e4m3, r4d_shape_hc_read"),
            "operand shape": ("r4d_shape_hc_read, r4d_rad_unrelayout_hc_e4m3", "nullptr, r4d_rad_unrelayout_hc_e4m3"),
            "unrelayout hook": ("r4d_rad_unrelayout_hc_e4m3, nullptr, 0}", "nullptr, nullptr, 0}"),
            "capabilities": ("r4d_rad_unrelayout_hc_e4m3, nullptr, 0}", "r4d_rad_unrelayout_hc_e4m3, nullptr, 1}"),
        }
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            for what, (old, new) in mutations.items():
                self.assertIn(old, text, what)
                p = Path(td) / "m.cpp"
                p.write_text(text.replace(old, new, 1), encoding="utf-8")
                with self.assertRaises(AssertionError, msg=what):
                    lr.pp_compare(self, unsuffixed(lr.owned_rows(p)), self.fx["rows"], ROW_MAP)

    def test_priority_identifiers_carry_the_fixture_values(self):
        owned = {d["priority"] for d in lr.owned_rows(self.path).values()}
        self.assertTrue(owned <= set(self.fx["priority_values"]), owned - set(self.fx["priority_values"]))

    def _need_source(self):
        """The pinned libr4d source, or a skip with a reason; a failure under BC_REQUIRE_BUILT=1 (the lane's component-test step)."""
        if HAVE_SRC:
            return
        self.assertFalse(os.environ.get("BC_REQUIRE_BUILT") == "1", "BC_REQUIRE_BUILT is set but the libr4d source is not at hand")
        self.skipTest("libr4d source not at hand (set BC_RADIANCE_SRC or check out vendor/radiance)")

    def test_fixture_matches_pinned_source(self):
        self._need_source()
        want, have = self.fx, extract()
        if want != have:
            self.fail(lr.drift_failure(want, have, "PYTHONPATH=tools python tools/tests/release/test_hc_rows_in_libr3d_bc.py --refresh <radiance source tree>"))

    def test_the_rename_list_is_every_extern_c_entry_of_the_unit(self):
        """The wrapper renames every extern "C" function the pinned unit defines; a new one after a pin bump would clash with hc_read.hip's copy at link time."""
        self._need_source()
        text = (lr.SRC / "libr4d" / "r4d_hc_bf16.hip").read_text(encoding="utf-8")
        defined = set(re.findall(r'extern "C"\s+[A-Za-z0-9_ *]+?\b([A-Za-z0-9_]+)\(', text))
        cm = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        renamed = set(re.search(r"set\(hc_p_names ([^)]*)\)", cm).group(1).split())
        self.assertEqual(sorted(defined), sorted(renamed))

    def test_concurrent_and_chain_answers_follow_libr4d(self):
        for n in ROWS:
            self.assertTrue(any(n.startswith(p) for p in self.fx["stateful_prefixes"]), f"libr4d answers concurrent 1 for {n}: it needs an owns term in registry.cpp")
        text = self.path.read_text(encoding="utf-8")
        owned = re.findall(r'"([a-z0-9_]+)_bc",\n', text.split("kChainedRows[] = {")[1].split("};")[0])
        # chained by libr4d from 2.7.0 and not measured on gfx11: left unchained, as the qualified build answered (libr3d_bc_row_answers.json)
        unmeasured = {"hc_read_bf16", "hc_write_read_e4m3"}
        self.assertLessEqual(unmeasured, set(self.fx["chained"]))
        self.assertEqual(sorted(owned), sorted(("hc_read_e4m3_general" if n == "hc_read_e4m3" else n) for n in self.fx["chained"] if n not in unmeasured))
        reg = (BC / "registry.cpp").read_text(encoding="utf-8")
        self.assertNotIn("bc_hc_owns", reg.split("rad_kernel_concurrent")[1].split("rad_kernel_collective")[0])
        self.assertIn("bc_hc_chain(k)", reg.split("rad_kernel_chain")[1])

    def test_the_second_copy_of_the_unit_is_plain(self):
        """units/hc_pristine.hip is the compat header and the unit, with every extern "C" entry renamed _p: no register cap, no conversion override. (hc_read.hip is the capped copy.)"""
        cm = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertEqual(cm.count("units/hc_pristine.hip"), 1)
        self.assertIn('"#include \\"bc_gfx11_compat.h\\"\\n"', cm)
        self.assertIn('string(APPEND hc_p_content "#include <r4d-src/r4d_hc_bf16.hip>\\n")', cm)
        self.assertIn('string(APPEND hc_p_content "#define ${n} ${n}_p\\n")', cm)
        block = cm.split("set(hc_pristine_wrapper")[1].split("set(fused_quant_wrapper")[0]
        for forbidden in ("waves_per_eu", "bc_e4m3", "cvt_pk_f32_fp8"):
            self.assertNotIn(forbidden, block)
        self.assertIn("hc_rows.cpp", cm)
        self.assertIn("${hc_pristine_wrapper}", cm)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--refresh":
        lr.SRC = Path(sys.argv[2])
        lr.R4D = lr.SRC / "libr4d" / "r4d_rows.cpp"
        FIXTURE.write_text(json.dumps(extract(), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {FIXTURE}")
    else:
        unittest.main()
