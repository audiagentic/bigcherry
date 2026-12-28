"""HC keeps the BF16 descriptor and uses upstream gfx1100 callbacks for all three rows."""
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

from bigcherry.core import paths
from bigcherry.core.component_coupling import component_build_text

try:
    from . import libr4d_rows as lr
except ImportError:  # run as a script (--refresh)
    sys.path.insert(0, str(Path(__file__).parent))
    import libr4d_rows as lr

ENGINE = paths.REPO_ROOT / "engines" / "radiance"
BC = ENGINE / "components" / "libr3d-bc"
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_hc_rows.json"
ROWS = ["hc_read_bf16", "hc_write_read_e4m3", "hc_read_e4m3"]
# BF16 retains the descriptor with libr3d callbacks. The E4M3 rows are checked separately.
ROW_MAP = {"hc_read_bf16_bc": "hc_read_bf16"}
E4M3 = {"hc_read_e4m3_bc": ("r3d_rad_hc_read", "r3d_shape_hc_read"), "hc_write_read_e4m3_bc": ("r3d_rad_hc_write_read", "r3d_shape_hc_write_read")}
HAVE_SRC = lr.R4D.is_file()


def extract():
    src = lr.R4D.read_text(encoding="utf-8")
    rows = lr.pp_extract_r4d(lr.SRC, ROWS)
    enum = (lr.SRC / "libr4d" / "r4d_plugin.h").read_text(encoding="utf-8")
    prio = {i: int(re.search(rf"\b{i}\s*=\s*(\d+)", enum).group(1)) for i in sorted({r["priority"] for r in rows.values()})}
    return {"rows": rows, "priority_values": prio, **lr.lists(src, ROWS)}


def libr4d_only(rows):
    return {k: v for k, v in rows.items() if k in ROW_MAP}




class HcRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.path = BC / "residual/hc_rows.cpp"

    def expected_bf16(self):
        row = dict(self.fx["rows"]["hc_read_bf16"])
        row.update(launch="r3d_rad_hc_read", scratch="r3d_rad_hc_read_scratch", opd_shape="r3d_shape_hc_read")
        return {"hc_read_bf16": row}

    def test_row_table_matches_libr4d_descriptors_in_every_field(self):
        owned = lr.owned_rows(self.path)
        self.assertEqual(sorted(owned), sorted([*ROW_MAP, *E4M3]))
        lr.pp_compare(self, libr4d_only(owned), self.expected_bf16(), ROW_MAP)

    def test_every_field_class_is_checked(self):
        text = self.path.read_text(encoding="utf-8")
        mutations = {
            "operation name": ('"hc_read", "norm"', '"hc_read_x", "norm"'),
            "family": ('"hc_read", "norm"', '"hc_read", "gemm"'),
            "priority": ("R4D_PRIO_ONLY, k_hc_read_bf16", "R4D_PRIO_ATTN_DECODE, k_hc_read_bf16"),
            "exec domain": ("RAD_DOMAIN_DEVICE", "RAD_DOMAIN_HOST"),
            "constraint value": ('RAD_CGE("hc", 2), RAD_CLE("hc", 4)', 'RAD_CGE("hc", 2), RAD_CLE("hc", 8)'),
            "constraint kind": ('RAD_CGE("lowrank", 1)', 'RAD_CEQ("lowrank", 1)'),
            "constraint dtype": ('RAD_CIN("mix", "bf16")', 'RAD_CIN("mix", "f32")'),
            "declared count": ("(int)(sizeof(k_hc_read_bf16) / sizeof(k_hc_read_bf16[0]))", "1"),
            "launch callback": ("r3d_rad_hc_read, r3d_rad_hc_read_scratch, nullptr,", "r4d_rad_hc_write_p, r3d_rad_hc_read_scratch, nullptr,"),
            "scratch callback": ("r3d_rad_hc_read, r3d_rad_hc_read_scratch, nullptr,", "r3d_rad_hc_read, nullptr, nullptr,"),
            "operand shape": ("nullptr, nullptr, r3d_shape_hc_read,", "nullptr, nullptr, nullptr,"),
            "capabilities": ("r3d_shape_hc_read, nullptr, nullptr, 0}", "r3d_shape_hc_read, nullptr, nullptr, 1}"),
        }
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            for what, (old, new) in mutations.items():
                self.assertIn(old, text, what)
                p = Path(td) / "m.cpp"
                p.write_text(text.replace(old, new, 1), encoding="utf-8")
                with self.assertRaises(AssertionError, msg=what):
                    lr.pp_compare(self, libr4d_only(lr.owned_rows(p)), self.expected_bf16(), ROW_MAP)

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

    def test_the_e4m3_rows_are_libr3ds(self):
        """libr3d's launch, scratch, weight hooks, shapes and constraints (its cHcReadE4m3), concurrent 1 and chain 1."""
        text = self.path.read_text(encoding="utf-8")
        for name, (launch, shape) in E4M3.items():
            row = text.split(f'{{"{name}"')[1].split("},\n")[0]
            self.assertIn(f"{launch}, r3d_rad_hc_read_scratch, halo_rad_layout_hc_e4m3, halo_rad_relayout_hc_e4m3, {shape}, halo_rad_unrelayout_hc_e4m3", row)
        ours = text.split("k_hc_read_e4m3[] = {")[1].split("};")[0]
        want = lambda s, p: re.sub(r"\s+", "", s).replace(p, "C_")
        upstream = lr.SRC / "libr3d" / "r3d_rows.cpp"
        if upstream.is_file():
            theirs = upstream.read_text(encoding="utf-8").split("cHcReadE4m3[] = {")[1].split("};")[0]
            self.assertEqual(want(ours.split("\n", 1)[1], "RAD_C"), want(theirs, "C_"))
        reg = (BC / "registry.cpp").read_text(encoding="utf-8")
        self.assertIn("bc_hc_chain(k)", reg.split("rad_kernel_concurrent")[1].split("rad_kernel_collective")[0])
        self.assertIn("bc_hc_chain(k)", reg.split("rad_kernel_chain")[1])
        self.assertIn('for (const char* n : kChainedRows) if (std::strcmp(k->name, n) == 0) return 1;', text)

    def test_only_libr3d_supplies_the_launcher(self):
        cm = component_build_text(BC)
        self.assertNotIn("hc_pristine", cm)
        self.assertEqual(cm.count("r3dh_hc_read.hip"), 1)
        block = (BC / "residual/units.cmake").read_text(encoding="utf-8")
        for forbidden in ("waves_per_eu", "bc_e4m3", "cvt_pk_f32_fp8"):
            self.assertNotIn(forbidden, block)
        parent = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertEqual(parent.count("include(residual/units.cmake)"), 1)
        for name in ("hc_rows", "hc_layout", "hc_shapes", "hc_read_unit"):
            self.assertEqual(parent.count('"${' + name + '}"'), 1, name)
        self.assertIn("${CMAKE_CURRENT_LIST_DIR}/hc_rows.cpp", block)
        self.assertIn("${r4d}/r4d_shapes.cpp", block)
        self.assertIn("${r4d}/r4d_fp8_layout.cpp", block)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--refresh":
        lr.SRC = Path(sys.argv[2])
        lr.R4D = lr.SRC / "libr4d" / "r4d_rows.cpp"
        FIXTURE.write_text(json.dumps(extract(), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {FIXTURE}")
    else:
        unittest.main()
