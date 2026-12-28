"""RCS29 S08e part 2: the int8 activation quantiser rows are served by libr3d-bc from libr4d's unit r4d_quant_act_fp8.

Pinned here: the owned row table against libr4d's descriptors after macro expansion, every field (fixtures/libr4d_quant_vit_rows.json, extracted from the pinned
libr4d source; refresh after a pin bump with `PYTHONPATH=tools python tools/tests/release/test_quant_vit_rows_in_libr3d_bc.py --refresh <radiance source tree>`);
libr4d's concurrent and chain answers; and the private gfx1100 E4M3 conversion rules."""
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
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_quant_vit_rows.json"
ROWS = ["quant_act_i8g", "had_quant_act_i8g"]
ROW_MAP = {n + "_bc": n for n in ROWS}
HAVE_SRC = lr.R4D.is_file()


def extract():
    src = lr.R4D.read_text(encoding="utf-8")
    rows = lr.pp_extract_r4d(lr.SRC, ROWS)
    enum = (lr.SRC / "libr4d" / "r4d_plugin.h").read_text(encoding="utf-8")
    prio = {i: int(re.search(rf"\b{i}\s*=\s*(\d+)", enum).group(1)) for i in sorted({r["priority"] for r in rows.values()})}
    return {"rows": rows, "priority_values": prio, **lr.lists(src, ROWS)}


class QuantVitRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.path = BC / "vision/quant_vit_rows.cpp"

    def rows_as_registered(self):
        rows = json.loads(json.dumps(self.fx["rows"]))
        r = rows["had_quant_act_i8g"]
        r["constraints"].insert(0, ["M", "RAD_C_GE", "129", "0"])
        r["n_constraints"] = str(int(r["n_constraints"]) + 1)
        return rows

    def test_row_table_matches_libr4d_descriptors_in_every_field(self):
        owned = lr.owned_rows(self.path)
        self.assertEqual(len(owned), len(ROWS))
        lr.pp_compare(self, owned, self.rows_as_registered(), ROW_MAP)

    def test_every_field_class_is_checked(self):
        text = self.path.read_text(encoding="utf-8")
        mutations = {
            "operation name": ('"quant_act_i8g", "quant"', '"quant_act_i8g_x", "quant"'),
            "family": ('"quant_act_i8g", "quant"', '"quant_act_i8g", "gemm"'),
            "priority": ("R4D_PRIO_ONLY, k_quant_act_i8g", "R4D_PRIO_ATTN_DECODE, k_quant_act_i8g"),
            "exec domain": ("RAD_DOMAIN_DEVICE", "RAD_DOMAIN_HOST"),
            "constraint count": ('RAD_CDIV("n", 4), ', ""),
            "constraint value": ('RAD_CDIV("n", 4)', 'RAD_CDIV("n", 8)'),
            "constraint group": ('RAD_CEQ("group", R4D_I8_GROUP)', 'RAD_CEQ("group", R4D_I8_GROUP_WIDE)'),
            "constraint dtype": ('RAD_CIN("dtype", "bf16")', 'RAD_CIN("dtype", "f16")'),
            "declared count": ("(int)(sizeof(k_quant_act_i8g) / sizeof(k_quant_act_i8g[0]))", "2"),
            "string inner whitespace": ("per-(row, 128-column)", "per-(row,  128-column)"),
            "launch callback": ("r4d_rad_quant_act_i8g,", "r4d_rad_had_quant_act_i8g,"),
            "scratch callback": ("r4d_rad_quant_act_i8g, nullptr,", "r4d_rad_quant_act_i8g, r4d_rad_quant_act_i8g,"),
            "capabilities": ("nullptr, nullptr, 0},\n    {\"had_quant_act_i8g_bc\"", "nullptr, nullptr, 1},\n    {\"had_quant_act_i8g_bc\""),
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

    @unittest.skipUnless(HAVE_SRC, "libr4d source not at hand (set BC_RADIANCE_SRC or check out vendor/radiance)")
    def test_fixture_matches_pinned_source(self):
        want, have = self.fx, extract()
        if want != have:
            self.fail(lr.drift_failure(want, have, "PYTHONPATH=tools python tools/tests/release/test_quant_vit_rows_in_libr3d_bc.py --refresh <radiance source tree>"))

    def test_concurrent_and_chain_answers_follow_libr4d(self):
        for n in ROWS:
            self.assertFalse(any(n.startswith(p) for p in self.fx["stateful_prefixes"]), f"libr4d answers concurrent 0 for {n}")
        text = self.path.read_text(encoding="utf-8")
        owned = re.findall(r'"([a-z0-9_]+)_bc",\n', text.split("kChainedRows[] = {")[1].split("};")[0])
        self.assertEqual(owned, self.fx["chained"])
        reg = (BC / "registry.cpp").read_text(encoding="utf-8")
        self.assertIn("bc_quant_vit_owns(k)", reg.split("rad_kernel_concurrent")[1].split("rad_kernel_collective")[0])
        self.assertIn("bc_quant_vit_chain(k)", reg.split("rad_kernel_chain")[1])

    def test_only_the_e4m3_producer_has_a_native_rule(self):
        parent = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertEqual(parent.count("include(vision/units.cmake)"), 1)
        self.assertEqual(parent.count('"${quant_vit_rows}"'), 1)
        cm = component_build_text(BC)
        unit = "r4d_quant_act_fp8"
        self.assertIn("had_quant_act_fp8.hip", cm)
        self.assertIn(f"#include <r4d-src/{unit}.hip>", (BC / "had_quant_act_fp8.hip").read_text(encoding="utf-8"))
        self.assertEqual(sorted(p.name for p in (BC / "native").glob(f"*{unit}*")), [unit + ".hip.rw"], unit)
        self.assertIn("quant_vit_rows.cpp", cm)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--refresh":
        lr.SRC = Path(sys.argv[2])
        lr.R4D = lr.SRC / "libr4d" / "r4d_rows.cpp"
        FIXTURE.write_text(json.dumps(extract(), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {FIXTURE}")
    else:
        unittest.main()
