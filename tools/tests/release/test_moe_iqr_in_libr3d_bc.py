"""RCS29 S07: the routed-experts IQR rows are served by libr3d-bc from libr4d's unit unchanged; its run-map helpers come from upstream libr3d.

The owned row table (moe_iqr_rows.cpp) mirrors libr4d's two ROW_DEV_NOTUNE rows. The descriptors of those rows (priority, constraints, launch,
scratch and layout callbacks, and libr4d's concurrent / chain rules) are kept in fixtures/libr4d_moe_iqr_rows.json, extracted from the pinned
libr4d source; the table is compared with the fixture on every run, and the fixture with the source whenever the source is at hand
(BC_RADIANCE_SRC, or vendor/radiance), so neither side can drift alone. After a pin bump that fails the fixture check, refresh the fixture
from the new pin and review the diff against moe_iqr_rows.cpp:
    PYTHONPATH=tools python tools/tests/release/test_moe_iqr_in_libr3d_bc.py --refresh <radiance source tree>
"""
import difflib
import json
import os
import re
import shutil
import subprocess
import unittest

from bigcherry.core import paths

BC = paths.REPO_ROOT / "engines" / "radiance" / "components" / "libr3d-bc"
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_moe_iqr_rows.json"
_SRC = os.environ.get("BC_RADIANCE_SRC") or str(paths.REPO_ROOT / "vendor" / "radiance")
R4D = __import__("pathlib").Path(_SRC) / "libr4d" / "r4d_rows.cpp"
HELPERS = ("r4d_moe_blockmap_cap", "r4d_moe_blockmap_bytes", "r4d_moe_blockmap_emit", "r4d_moe_in_decode_band")
ROWS = {"moe_gemm_iqr_bc": "moe_gemm_iqr", "moe_gemm_iqr_mod4_bc": "moe_gemm_iqr_mod4"}


def squash(text):
    return re.sub(r"\s+", "", text)


def r4d_constraints(src, array):
    """The constraint list of libr4d's `static const RadConstraint <array>[] = { ... };`, macro names unprefixed."""
    m = re.search(r"static const RadConstraint " + array + r"\[\] = \{(.*?)\n\};", src, re.S)
    assert m, array
    return squash(m.group(1)).replace("C_", "")


def bc_constraints(src):
    m = re.search(r"const RadConstraint kMoeIqr\[\] = \{(.*?)\n\};", src, re.S)
    assert m
    return squash(m.group(1)).replace("RAD_C", "")


def r4d_row_tail(src, name):
    """(prio, constraints array, launch, scratch, layout, relayout, unrelayout) of libr4d's row `name`."""
    m = re.search(r'ROW_DEV_NOTUNE\("' + name + r'",.*?(R4D_PRIO_\w+),\s*(\w+),\s*(\w+),\s*(\w+),\s*(\w+),\s*(\w+),\s*nullptr,\s*(\w+)\)', src, re.S)
    assert m, name
    return m.groups()


def bc_row_tail(src, name):
    m = re.search(r'\{"' + name + r'",.*?(R4D_PRIO_\w+),\s*(\w+),\s*\(int\).*?nullptr,\s*0,\s*nullptr,\s*nullptr,\s*nullptr,\s*(\w+),\s*(\w+),\s*(\w+),\s*(\w+),\s*nullptr,\s*(\w+),', src, re.S)
    assert m, name
    prio, arr, launch, scratch, layout, relayout, unrelayout = m.groups()
    return prio, arr, launch, scratch, layout, relayout, unrelayout


class MoeIqrRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = (BC / "moe_iqr_rows.cpp").read_text(encoding="utf-8")

    @staticmethod
    def extract(src):
        """What the owned table must reproduce, read from libr4d's r4d_rows.cpp text."""
        stateful = re.search(r"kStateful\[\] = \{(.*?)\};", src, re.S).group(1)
        chained = re.search(r"kChained\[\] = \{(.*?)\};", src, re.S).group(1)
        return {
            "constraints": r4d_constraints(src, "cMoeGemmIqr"),
            "rows": {n: list(r4d_row_tail(src, n)) for n in ROWS.values()},
            "stateful_prefixes": re.findall(r'"([a-z0-9_]+)"', re.sub(r"//.*|/\*.*?\*/", "", stateful, flags=re.S)),
            "chained": [n for n in ROWS.values() if f'"{n}"' in chained],
        }

    def table_matches(self, rows_src, fx):
        self.assertEqual(bc_constraints(rows_src), fx["constraints"])
        for bc_name, r4d_name in ROWS.items():
            prio, arr, launch, scratch, layout, relayout, unrelayout = bc_row_tail(rows_src, bc_name)
            r_prio, r_arr, r_launch, r_scratch, r_layout, r_relayout, r_unrelayout = fx["rows"][r4d_name]
            self.assertEqual((prio, launch, scratch, layout, relayout, unrelayout),
                             (r_prio, r_launch, r_scratch, r_layout, r_relayout, r_unrelayout), bc_name)
            self.assertEqual((r_arr, arr), ("cMoeGemmIqr", "kMoeIqr"))

    def test_row_table_matches_libr4d_descriptors(self):
        self.table_matches(self.rows, json.loads(FIXTURE.read_text(encoding="utf-8")))

    def test_changed_constraint_is_caught(self):
        broken = self.rows.replace('RAD_CDIV("N", 16)', 'RAD_CDIV("N", 32)')
        self.assertNotEqual(broken, self.rows)
        with self.assertRaises(AssertionError):
            self.table_matches(broken, json.loads(FIXTURE.read_text(encoding="utf-8")))

    @unittest.skipUnless(R4D.is_file(), "libr4d source not at hand (set BC_RADIANCE_SRC or check out vendor/radiance)")
    def test_fixture_matches_pinned_source(self):
        want, have = json.loads(FIXTURE.read_text(encoding="utf-8")), self.extract(R4D.read_text(encoding="utf-8"))
        if want != have:
            diff = "\n".join(difflib.unified_diff(json.dumps(want, indent=1).splitlines(), json.dumps(have, indent=1).splitlines(),
                                                 "fixture", "pinned libr4d", lineterm=""))
            self.fail("libr4d's moe_iqr row descriptors changed: refresh the fixture from the new pin (PYTHONPATH=tools python "
                      f"tools/tests/release/test_moe_iqr_in_libr3d_bc.py --refresh <radiance source tree>) and update moe_iqr_rows.cpp to match.\n{diff}")

    def test_concurrent_and_chain_answers_follow_libr4d(self):
        fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
        for r4d_name in ROWS.values():
            self.assertFalse(any(r4d_name.startswith(p) for p in fx["stateful_prefixes"]), f"libr4d answers concurrent 0 for {r4d_name}")
            self.assertIn(r4d_name, fx["chained"], f"libr4d chains {r4d_name}")
        reg = (BC / "registry.cpp").read_text(encoding="utf-8")
        self.assertIn("bc_moe_iqr_owns(k)", reg)  # concurrent 1
        self.assertIn("bc_moe_iqr_owns(k) ? 2", reg)  # chain 2

    def test_unit_and_helper_sources(self):
        cm = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        for f in ("r4d_moe_iqr.hip", "moe_helpers.hip", "r3dh_moe_gemv.hip", "r4d_iqr_layout.cpp"):
            self.assertIn(f, cm)
        helpers = (BC / "moe_helpers.hip").read_text(encoding="utf-8")
        self.assertIn('#include "r3dh_moe_gemm_q.hip"', helpers)
        for fn in HELPERS:
            self.assertIn(fn, helpers)
        self.assertFalse(list((BC / "native").glob("r4d_moe*")), "no rewrite residue for the MoE unit in this slice")

    def test_helpers_defined_in_built_library(self):
        so = os.environ.get("BC_LIBR3D_BC_SO")
        if not so or not os.path.isfile(so) or not shutil.which("nm"):
            self.skipTest("set BC_LIBR3D_BC_SO to a built libr3d-bc.so to check the helper symbols")
        out = subprocess.run(["nm", "-C", so], capture_output=True, text=True, check=True).stdout
        for fn in HELPERS:
            kinds = {line.split()[1] for line in out.splitlines() if re.search(r"\b" + fn + r"\(", line) and len(line.split()) > 2}
            self.assertTrue(kinds & set("tT"), f"{fn} is not defined in {so} (kinds: {sorted(kinds)})")
            self.assertNotIn("U", kinds, f"{fn} is undefined in {so}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 3 and sys.argv[1] == "--refresh":
        src = __import__("pathlib").Path(sys.argv[2]) / "libr4d" / "r4d_rows.cpp"
        FIXTURE.write_text(json.dumps(MoeIqrRows.extract(src.read_text(encoding="utf-8")), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {FIXTURE}")
    else:
        unittest.main()
