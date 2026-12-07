"""RCS29 S07: the routed-experts IQR rows are served by libr3d-bc from libr4d's unit unchanged; the unit's run-map helpers are libr4d's own (r4d_moe.hip).

The owned row table (moe_iqr_rows.cpp) mirrors libr4d's two ROW_DEV_NOTUNE rows. The descriptors of those rows (priority, constraints, launch,
scratch and layout callbacks, and libr4d's concurrent / chain rules) are kept in fixtures/libr4d_moe_iqr_rows.json, extracted from the pinned
libr4d source; the table is compared with the fixture on every run, and the fixture with the source whenever the source is at hand
(BC_RADIANCE_SRC, or vendor/radiance), so neither side can drift alone. After a pin bump that fails the fixture check, refresh the fixture
from the new pin and review the diff against moe_iqr_rows.cpp:
    PYTHONPATH=tools python tools/tests/release/test_moe_iqr_in_libr3d_bc.py --refresh <radiance source tree>
"""
import json
import os
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

from bigcherry.core import paths

try:
    from . import libr4d_rows as lr
except ImportError:  # run as a script (--refresh)
    sys.path.insert(0, str(Path(__file__).parent))
    import libr4d_rows as lr

BC = paths.REPO_ROOT / "engines" / "radiance" / "components" / "libr3d-bc"
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_moe_iqr_rows.json"
HELPERS = ("r4d_moe_blockmap_cap", "r4d_moe_blockmap_bytes", "r4d_moe_blockmap_emit", "r4d_moe_in_decode_band")
ROWS = {"moe_gemm_iqr_bc": "moe_gemm_iqr", "moe_gemm_iqr_mod4_bc": "moe_gemm_iqr_mod4"}


def extract():
    return lr.extract(lr.R4D.read_text(encoding="utf-8"), ROWS.values())


class MoeIqrRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = (BC / "moe_iqr_rows.cpp").read_text(encoding="utf-8")
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_row_table_matches_libr4d_descriptors(self):
        lr.compare(self, self.rows, self.fx, ROWS)

    def test_every_field_class_is_checked(self):
        for what, (old, new) in lr.MUTATIONS.items():
            if old not in self.rows:
                continue
            broken = self.rows.replace(old, new, 1)
            with self.assertRaises(AssertionError, msg=what):
                lr.compare(self, broken, self.fx, ROWS)

    def test_mutation_set_reaches_every_class(self):
        reached = {w for w, (old, _) in lr.MUTATIONS.items() if old in self.rows}
        self.assertEqual(reached, set(lr.MUTATIONS), "every field class has a negative case that applies to this table")

    @unittest.skipUnless(lr.R4D.is_file(), "libr4d source not at hand (set BC_RADIANCE_SRC or check out vendor/radiance)")
    def test_fixture_matches_pinned_source(self):
        want, have = self.fx, extract()
        if want != have:
            self.fail(lr.drift_failure(want, have, "PYTHONPATH=tools python tools/tests/release/test_moe_iqr_in_libr3d_bc.py --refresh <radiance source tree>"))

    def test_concurrent_and_chain_answers_follow_libr4d(self):
        for r4d_name in ROWS.values():
            self.assertFalse(any(r4d_name.startswith(p) for p in self.fx["stateful_prefixes"]), f"libr4d answers concurrent 0 for {r4d_name}")
            self.assertIn(r4d_name, self.fx["chained"], f"libr4d chains {r4d_name}")
        reg = (BC / "registry.cpp").read_text(encoding="utf-8")
        self.assertIn("bc_moe_iqr_owns(k)", reg)  # concurrent 1
        self.assertIn("bc_moe_iqr_owns(k) || bc_moe_w4i8_owns(k) ? 2", reg)  # chain 2

    def test_unit_and_helper_sources(self):
        cm = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        for f in ("r4d_moe_iqr.hip", "r4d_moe.hip", "r4d_iqr_layout.cpp"):
            self.assertIn(f, cm)
        self.assertFalse((BC / "moe_helpers.hip").exists(), "the run-map helpers come from libr4d's own r4d_moe.hip now")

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
    if len(sys.argv) == 3 and sys.argv[1] == "--refresh":
        lr.SRC = Path(sys.argv[2])
        lr.R4D = lr.SRC / "libr4d" / "r4d_rows.cpp"
        FIXTURE.write_text(json.dumps(extract(), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {FIXTURE}")
    else:
        unittest.main()
