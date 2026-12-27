"""RCS29 S11: libr4d's bf16 routed-experts rows router_gemm_topk_scatter_bf16, moe_gemm_bf16 and moe_gather_bf16 are served by libr3d-bc from libr4d's
unit r4d_moe.

Pinned here: the owned row table against libr4d's descriptors after macro expansion, every field (fixtures/libr4d_moe_bf16_rows.json, extracted from the pinned
libr4d source; refresh after a pin bump with `PYTHONPATH=tools python tools/tests/release/test_moe_bf16_rows_in_libr3d_bc.py --refresh <radiance source tree>`);
libr4d's concurrent and chain answers; and that the unit carries no rewrite of its own beyond the one residue block."""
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
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_moe_bf16_rows.json"
ROWS = ["router_gemm_topk_scatter_bf16", "moe_gemm_bf16", "moe_gather_bf16"]
ROW_MAP = {n + "_bc": n for n in ROWS}
HAVE_SRC = lr.R4D.is_file()


def extract():
    src = lr.R4D.read_text(encoding="utf-8")
    rows = lr.pp_extract_r4d(lr.SRC, ROWS)
    enum = (lr.SRC / "libr4d" / "r4d_plugin.h").read_text(encoding="utf-8")
    prio = {i: int(re.search(rf"\b{i}\s*=\s*(\d+)", enum).group(1)) for i in sorted({r["priority"] for r in rows.values()})}
    return {"rows": rows, "priority_values": prio, **lr.lists(src, ROWS)}


class MoeBf16Rows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.path = BC / "moe/moe_bf16_rows.cpp"

    def test_row_table_matches_libr4d_descriptors_in_every_field(self):
        owned = lr.owned_rows(self.path)
        self.assertEqual(len(owned), 3)
        lr.pp_compare(self, owned, self.fx["rows"], ROW_MAP)

    def test_every_field_class_is_checked(self):
        text = self.path.read_text(encoding="utf-8")
        mutations = {
            "operation name": ('"moe_gather", "moe"', '"moe_gather_x", "moe"'),
            "family": ('"moe_gather", "moe"', '"moe_gather", "attn"'),
            "priority": ("R4D_PRIO_ONLY, k_moe_gather_bf16", "R4D_PRIO_ATTN_DECODE, k_moe_gather_bf16"),
            "exec domain": ("RAD_DOMAIN_DEVICE", "RAD_DOMAIN_HOST"),
            "constraint count": ('RAD_CGE("M", 1), RAD_CGE("n", 1), RAD_CGE("top_k", 1),', 'RAD_CGE("M", 1), RAD_CGE("top_k", 1),'),
            "constraint value": ('RAD_CLE("n_expert", 65536)', 'RAD_CLE("n_expert", 65535)'),
            "constraint kind": ('RAD_CDIV("N", 64)', 'RAD_CEQ("N", 64)'),
            "constraint dtype": ('RAD_CIN("dtype", "bf16"),\n};\n\nconst RadConstraint k_moe_gather', 'RAD_CIN("dtype", "f16"),\n};\n\nconst RadConstraint k_moe_gather'),
            "declared count": ("(int)(sizeof(k_moe_gather_bf16) / sizeof(k_moe_gather_bf16[0]))", "1"),
            "string inner whitespace": ("bf16 in and out", "bf16  in and out"),
            "launch callback": ("r4d_rad_moe_gather, r4d_rad_moe_gather_scratch,", "r4d_rad_moe_gemm_bf16, r4d_rad_moe_gather_scratch,"),
            "scratch callback": ("r4d_rad_moe_gemm_bf16, r4d_rad_moe_gemm_bf16_scratch,", "r4d_rad_moe_gemm_bf16, nullptr,"),
            "init callback": ("r4d_rad_router_gemm_topk_scatter_init,", "nullptr,"),
            "fini callback": ("r4d_rad_router_gemm_topk_scatter_fini,", "nullptr,"),
            "operand shape": ("r4d_shape_moe_gather, nullptr, nullptr, 0}", "r4d_shape_router_gemm_topk_scatter, nullptr, nullptr, 0}"),
            "capabilities": ("r4d_shape_moe_gather, nullptr, nullptr, 0}", "r4d_shape_moe_gather, nullptr, nullptr, 1}"),
        }
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            for what, (old, new) in mutations.items():
                self.assertIn(old, text, what)
                p = Path(td) / "m.cpp"
                p.write_text(text.replace(old, new, 1), encoding="utf-8")
                with self.assertRaises(AssertionError, msg=what):
                    lr.pp_compare(self, lr.owned_rows(p), self.fx["rows"], ROW_MAP)

    def test_priority_identifiers_carry_the_fixture_values(self):
        owned = {d["priority"] for d in lr.owned_rows(self.path).values()}
        self.assertTrue(owned <= set(self.fx["priority_values"]), owned - set(self.fx["priority_values"]))

    @unittest.skipUnless(HAVE_SRC, "libr4d source not at hand (set BC_RADIANCE_SRC or check out vendor/radiance)")
    def test_fixture_matches_pinned_source(self):
        want, have = self.fx, extract()
        if want != have:
            self.fail(lr.drift_failure(want, have, "PYTHONPATH=tools python tools/tests/release/test_moe_bf16_rows_in_libr3d_bc.py --refresh <radiance source tree>"))

    def test_concurrent_and_chain_answers_follow_libr4d(self):
        for n in ROWS:
            self.assertFalse(any(n.startswith(p) for p in self.fx["stateful_prefixes"]), f"libr4d answers concurrent 0 for {n}")
        text = self.path.read_text(encoding="utf-8")
        owned = re.findall(r'"([a-z0-9_]+)_bc",\n', text.split("kChainedRows[] = {")[1].split("};")[0])
        self.assertEqual(owned, self.fx["chained"])
        reg = (BC / "registry.cpp").read_text(encoding="utf-8")
        self.assertIn("bc_moe_bf16_owns(k)", reg.split("rad_kernel_concurrent")[1].split("rad_kernel_collective")[0])
        self.assertIn("bc_moe_bf16_chain(k)", reg.split("rad_kernel_chain")[1])

    def test_the_unit_is_built_with_the_one_residue_block_only(self):
        """The four rows run kernels of r4d_moe, which libr3d-bc builds as units/moe.hip with the single native/r4d_moe.hip.rw block (the activation extent, RUM42): the rows
        add no rewrite and no wrapper of their own."""
        parent = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertEqual(parent.count("include(moe/units.cmake)"), 1)
        for source in ("moe_bf16_rows", "moe_helper_rows", "moe_iqr_rows", "moe_w4i8_rows", "wfmt_rows", "moe_i8_tile_layout"):
            self.assertEqual(parent.count('"${' + source + '}"'), 1, source)
        cm = component_build_text(BC)
        self.assertEqual(cm.count("units/moe.hip"), 1)
        self.assertIn("moe_bf16_rows.cpp", cm)
        self.assertEqual(sorted(p.name for p in (BC / "native").glob("*moe*")), ["r4d_moe.hip.rw"])


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--refresh":
        lr.SRC = Path(sys.argv[2])
        lr.R4D = lr.SRC / "libr4d" / "r4d_rows.cpp"
        FIXTURE.write_text(json.dumps(extract(), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {FIXTURE}")
    else:
        unittest.main()
