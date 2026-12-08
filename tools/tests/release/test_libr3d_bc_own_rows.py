"""RCS29: which shipped configurations reach each row libr3d-bc OWNS (a kernel or launcher of its own, not a libr4d unit compiled as it is) is
derived from the served graphs, never written by hand in a comment. A row with its own code has no upstream answer to lean on: had_quant_act_fp8_bc
was described as selected by no shipped graph, was selected by Flash-Next, and wrote scales sqrt(128) too small.

fixtures/libr3d_bc_own_rows.json records, per own row, the configurations with a band in fixtures/shipped_graph_selections.json that the row's
constraints cover, and the helper recordings that ask for the row it replaces. This test derives both again from the built plugin and compares.
Regenerate with: python tools/tests/release/test_libr3d_bc_own_rows.py --refresh <libr3d-bc.so>

"Covers" is the constraint check of test_libr3_selection_coverage (no priority model), so a listed configuration CAN select the row: read the list as
the configurations whose output a change to the row may move. A configuration that already lists libr3d-bc shows here only if its graph was
captured without it."""
import json
import os
import re
import sys
import unittest
from pathlib import Path

if __package__ in (None, ""):
    sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[3])]

from bigcherry.core import paths
from tools.tests.release import shipped_graph_selections as sel
from tools.tests.release import test_libr3_selection_coverage as cov

FIXTURE = Path(__file__).parent / "fixtures" / "libr3d_bc_own_rows.json"
COMP = paths.REPO_ROOT / "engines" / "radiance" / "components" / "libr3d-bc"
# Every row with code of this component's own. The rows of registry.cpp, and the general E4M3 hc_read of hc_rows.cpp (a second build of the own unit).
OWN = ("gemm_nt_q_iq8r_halo_tiled_bc", "hc_read_e4m3_bc", "hc_read_e4m3_general_bc", "logits_gemm_i8_bc")
SO = os.environ.get("BC_LIBR3D_BC_SO")


def derive(so):
    rows = cov.load_rows(so)
    graphs = json.loads(sel.FIXTURE.read_text(encoding="utf-8"))
    helpers = json.loads(cov.HELPERS.read_text(encoding="utf-8"))
    out = {}
    for own in OWN:
        mine = [r for r in rows if r[0] == own]
        assert mine, f"{own} is not registered"
        hit = {c: sorted({b["kernel"] for b in bands if cov.covering_rows(mine, b)}) for c, bands in graphs.items()}
        out[own] = {"graphs": {c: k for c, k in sorted(hit.items()) if k},
                    "helpers": sorted(c for c, names in helpers.items() if own.removesuffix("_bc") in names)}
    return out


class OwnRowReach(unittest.TestCase):
    def test_the_own_rows_are_these(self):
        """registry.cpp's rows are the own ones: a new one must be added to OWN (and gets its reach derived)."""
        registry = (COMP / "registry.cpp").read_text(encoding="utf-8")
        count = int(re.search(r"constexpr int kOwnRows = (\d+);", registry).group(1))
        self.assertEqual(count, len([n for n in OWN if n != "hc_read_e4m3_general_bc"]))
        self.assertEqual(set(json.loads(FIXTURE.read_text(encoding="utf-8"))), set(OWN))

    def test_no_comment_claims_a_row_is_unselected(self):
        for path in sorted(COMP.glob("*")):
            if path.suffix in (".cpp", ".hip", ".h", ".txt", ".md", ".toml"):
                self.assertNotRegex(path.read_text(encoding="utf-8"), r"(?i)no shipped (graph|config\w*) (select|reach|use)s", path.name)

    def test_recorded_reach_is_what_the_graphs_say(self):
        if not (SO and Path(SO).is_file()):
            if cov.REQUIRE:
                self.fail("BC_REQUIRE_BUILT is set but BC_LIBR3D_BC_SO is not a built libr3d-bc.so")
            self.skipTest("no built plugin: set BC_LIBR3D_BC_SO")
        self.assertEqual(derive(SO), json.loads(FIXTURE.read_text(encoding="utf-8")), "a graph fixture or a row's constraints moved: refresh, and read what changed")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--refresh"]:
        FIXTURE.write_text(json.dumps(derive(sys.argv[2]), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    else:
        unittest.main()
