"""RCS29 S10: libr4d's fused gate / norm quantiser rows (gated_quant_fp8, gate_had_quant_i8g, gated_had_quant_*, rmsnorm_had_quant_iq8r) are served by libr3d-bc from
libr4d's unit r4d_fused_quant.

Pinned here: the owned row table against libr4d's descriptors after macro expansion, every field (fixtures/libr4d_fused_quant_rows.json, extracted from the pinned
libr4d source; refresh after a pin bump with `PYTHONPATH=tools python tools/tests/release/test_fused_quant_rows_in_libr3d_bc.py --refresh <radiance source tree>`);
libr4d's concurrent and chain answers; and that the unit carries only the store-counter rewrite (the textual rule of rewrites.txt)."""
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
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_fused_quant_rows.json"
ROWS = ["gate_had_quant_i8g", "gated_had_quant_iq8r", "gated_quant_fp8", "rmsnorm_had_quant_iq8r"]
ROW_MAP = {n + "_bc": n for n in ROWS}
HAVE_SRC = lr.R4D.is_file()


def extract():
    src = lr.R4D.read_text(encoding="utf-8")
    rows = lr.pp_extract_r4d(lr.SRC, ROWS)
    enum = (lr.SRC / "libr4d" / "r4d_plugin.h").read_text(encoding="utf-8")
    prio = {i: int(re.search(rf"\b{i}\s*=\s*(\d+)", enum).group(1)) for i in sorted({r["priority"] for r in rows.values()})}
    return {"rows": rows, "priority_values": prio, **lr.lists(src, ROWS)}


class FusedQuantRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.path = BC / "dense/fused_quant_rows.cpp"

    def rows_as_registered(self):
        rows = json.loads(json.dumps(self.fx["rows"]))
        r = rows["gated_had_quant_iq8r"]
        r["constraints"].insert(0, ["M", "RAD_C_GE", "17", "0"])
        r["n_constraints"] = str(int(r["n_constraints"]) + 1)
        return rows

    def test_row_table_matches_libr4d_descriptors_in_every_field(self):
        owned = lr.owned_rows(self.path)
        self.assertEqual(len(owned), len(ROWS))
        lr.pp_compare(self, owned, self.rows_as_registered(), ROW_MAP)

    def test_every_field_class_is_checked(self):
        text = self.path.read_text(encoding="utf-8")
        mutations = {
            "operation name": ('"gated_quant_fp8", "quant"', '"gate_quant_fp8_x", "quant"'),
            "family": ('"gated_quant_fp8", "quant"', '"gated_quant_fp8", "gemm"'),
            "priority": ("R4D_PRIO_ONLY, k_gated_quant_fp8", "R4D_PRIO_ATTN_DECODE, k_gated_quant_fp8"),
            "exec domain": ("RAD_DOMAIN_DEVICE", "RAD_DOMAIN_HOST"),
            "constraint count": ('RAD_CEQ("group", R4D_I8_GROUP), RAD_CIN("dtype", "bf16"),\n};\n\nconst RadConstraint k_gated_had_quant_iq8r', 'RAD_CIN("dtype", "bf16"),\n};\n\nconst RadConstraint k_gated_had_quant_iq8r'),
            "constraint value": ('RAD_CDIV("n", 4), RAD_CEQ("group", R4D_I8_GROUP), RAD_CIN("dtype", "bf16"),\n};\n\nconst RadConstraint k_rmsnorm_had', 'RAD_CDIV("n", 8), RAD_CEQ("group", R4D_I8_GROUP), RAD_CIN("dtype", "bf16"),\n};\n\nconst RadConstraint k_rmsnorm_had'),
            "constraint group width": ('RAD_CEQ("group", R4D_I8_GROUP_WIDE), RAD_CIN("dtype", "bf16"),\n};\n\nconst RadConstraint k_gated_quant_fp8', 'RAD_CEQ("group", R4D_I8_GROUP), RAD_CIN("dtype", "bf16"),\n};\n\nconst RadConstraint k_gated_quant_fp8'),
            "constraint kind": ('RAD_CDIV("n", 4)', 'RAD_CEQ("n", 4)'),
            "constraint dtype": ('RAD_CIN("dtype", "bf16"),\n};\n\nconst RadConstraint k_gated_had_quant_iq8r', 'RAD_CIN("dtype", "f16"),\n};\n\nconst RadConstraint k_gated_had_quant_iq8r'),
            "declared count": ("(int)(sizeof(k_gated_quant_fp8) / sizeof(k_gated_quant_fp8[0]))", "1"),
            "string inner whitespace": ("bf16 in, int8 out with an f32 scale per (row, 256 columns) and an optional bf16 out", "bf16 in, int8 out with an f32  scale per (row, 256 columns) and an optional bf16 out"),
            "launch callback": ("r4d_rad_gated_quant_fp8, nullptr,", "r4d_rad_gate_quant_fp8, nullptr,"),
            "scratch callback": ("r4d_rad_gated_quant_fp8, nullptr,", "r4d_rad_gated_quant_fp8, r4d_rad_gate_quant_fp8,"),
            "operand shape": ("r4d_shape_gated_quant_fp8, nullptr, r4d_fuse_gated_quant_fp8", "r4d_shape_gate_quant_fp8, nullptr, r4d_fuse_gated_quant_fp8"),
            "fusion hook": ("nullptr, r4d_fuse_gated_quant_fp8, 0}", "nullptr, r4d_fuse_gate_quant_fp8, 0}"),
            "fusion hook dropped": ("nullptr, r4d_fuse_gated_quant_fp8, 0}", "nullptr, nullptr, 0}"),
            "capabilities": ("r4d_shape_rmsnorm_had_quant_i8g, nullptr, nullptr, 0}", "r4d_shape_rmsnorm_had_quant_i8g, nullptr, nullptr, 1}"),
        }
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            for what, (old, new) in mutations.items():
                self.assertIn(old, text, what)
                p = Path(td) / "m.cpp"
                p.write_text(text.replace(old, new, 1), encoding="utf-8")
                with self.assertRaises(AssertionError, msg=what):
                    lr.pp_compare(self, lr.owned_rows(p), self.rows_as_registered(), ROW_MAP)

    def test_priority_identifiers_carry_the_fixture_values(self):
        owned = {d["priority"] for d in lr.owned_rows(self.path).values()}
        self.assertTrue(owned <= set(self.fx["priority_values"]), owned - set(self.fx["priority_values"]))

    def _need_source(self):
        """The pinned libr4d source, or a skip with a reason; a failure under BC_REQUIRE_BUILT=1 (the lane's component-test step), where a missing source must not pass silently."""
        if HAVE_SRC:
            return
        self.assertFalse(os.environ.get("BC_REQUIRE_BUILT") == "1", "BC_REQUIRE_BUILT is set but the libr4d source is not at hand")
        self.skipTest("libr4d source not at hand (set BC_RADIANCE_SRC or check out vendor/radiance)")

    def test_pinned_unit_has_only_the_gfx12_waits_the_rule_rewrites(self):
        """Pin-bump guard for the textual rule of rewrites.txt: the unit holds FIVE s_wait_storecnt (any spacing or operands), all in the rule's exact spelling (the rule rewrites every occurrence), and no other gfx12-only s_wait_*cnt form
        (loadcnt, dscnt, kmcnt, samplecnt, bvhcnt). A site in another spelling, or another counter, would not be covered by the rule and would fail the gfx11 assembly."""
        self._need_source()
        text = (lr.SRC / "libr4d" / "r4d_fused_quant.hip").read_text(encoding="utf-8")
        self.assertEqual(len(re.findall(r"s_wait_storecnt\b", text)), 5)
        self.assertEqual(re.findall(r"s_wait_(?!storecnt\b)[a-z]*cnt\b", text), [])
        self.assertEqual(text.count('asm volatile("s_wait_storecnt 0x0" ::: "memory")'), 5)

    def test_fixture_matches_pinned_source(self):
        self._need_source()
        want, have = self.fx, extract()
        if want != have:
            self.fail(lr.drift_failure(want, have, "PYTHONPATH=tools python tools/tests/release/test_fused_quant_rows_in_libr3d_bc.py --refresh <radiance source tree>"))

    def test_concurrent_and_chain_answers_follow_libr4d(self):
        for n in ROWS:
            self.assertFalse(any(n.startswith(p) for p in self.fx["stateful_prefixes"]), f"libr4d answers concurrent 0 for {n}")
        text = self.path.read_text(encoding="utf-8")
        owned = re.findall(r'"([a-z0-9_]+)_bc",\n', text.split("kChainedRows[] = {")[1].split("};")[0])
        self.assertEqual(owned, self.fx["chained"])
        reg = (BC / "registry.cpp").read_text(encoding="utf-8")
        self.assertIn("bc_fused_quant_owns(k)", reg.split("rad_kernel_concurrent")[1].split("rad_kernel_collective")[0])
        self.assertIn("bc_fused_quant_chain(k)", reg.split("rad_kernel_chain")[1])

    def test_the_unit_carries_exactly_the_store_counter_rewrite(self):
        """r4d_fused_quant is built as ${r4d_rw}/r4d_fused_quant.hip with no block of its own: the all-reduce quantiser kernels' gfx12 s_wait_storecnt becomes the gfx11
        s_waitcnt_vscnt through the one textual rule of rewrites.txt (it moved there from a block when the all-reduce units
        were moved, RCS29 collectives). Nothing else of the unit is edited."""
        cm = component_build_text(BC)
        self.assertEqual(cm.count("${r4d_rw}/r4d_fused_quant.hip"), 1)
        self.assertIn("${CMAKE_CURRENT_LIST_DIR}/fused_quant_rows.cpp", cm)
        self.assertFalse((BC / "native" / "r4d_fused_quant.hip.rw").exists())
        rule = 'asm volatile("s_wait_storecnt 0x0" ::: "memory") ==> asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory")'
        body = [l for l in (BC / "rewrites.txt").read_text(encoding="utf-8").splitlines() if l and not l.startswith("#")]
        self.assertEqual(body, [rule])


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--refresh":
        lr.SRC = Path(sys.argv[2])
        lr.R4D = lr.SRC / "libr4d" / "r4d_rows.cpp"
        FIXTURE.write_text(json.dumps(extract(), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {FIXTURE}")
    else:
        unittest.main()
