"""RCS29: which shipped configurations reach each row libr3d-bc OWNS (a kernel or launcher of its own, not a libr4d unit compiled as it is) is
derived from the served graphs, never written by hand in a comment. A row with its own code has no upstream answer to lean on: had_quant_act_fp8_bc
was described as selected by no shipped graph, was selected by Flash-Next, and wrote scales sqrt(128) too small.

fixtures/libr3d_bc_own_rows.json records, per own row, the configurations with a band in fixtures/shipped_graph_selections.json that the row's
constraints cover, and the helper recordings that ask for the row it replaces. This test derives both again from the built plugin and compares.
Regenerate with: python tools/tests/release/test_libr3d_bc_own_rows.py --refresh <libr3d-bc.so>

"Covers" is the constraint check of test_libr3_selection_coverage (no priority model), so a listed configuration CAN select the row: read the list as
the configurations whose output a change to the row may move. A configuration that already lists libr3d-bc shows here only if its graph was
captured without it."""
import tempfile
import subprocess
import json
import os
import re
import sys
import unittest
from pathlib import Path

if __package__ in (None, ""):
    sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[3])]

from bigcherry.core import paths
from tools.tests.release import own_rows_output_compare as compare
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


class OwnRowOutputExpectations(unittest.TestCase):
    """The card-free half of own_rows_output_compare.py (the compare itself needs a card)."""

    def test_reference_free_still_judges_case_counts_and_m(self):
        want = {"r": {"against": "x", "min_pairs": 2, "need_M": [65]}}
        got = {"pairs": 2, "unpaired": 0, "against": set(), "differ": 0, "other_input": 0, "other_shape": 0, "M": {65}, "rel_l2": 0.0, "max_over_peak": 0.0}
        self.assertEqual(compare.judge(want, {"r": got}, reference=False), [])
        for change in ({"pairs": 1}, {"M": {64}}):
            self.assertEqual(len(compare.judge(want, {"r": dict(got, **change)}, reference=False)), 1, change)
        self.assertEqual(len(compare.judge(want, {}, reference=False)), 1)

    def test_a_missing_libr3_is_an_error_without_the_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            done = subprocess.run([sys.executable, compare.__file__, "--build", tmp, "--home", tmp, "--out", tmp], capture_output=True, text=True, timeout=60)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("--reference-free", done.stderr)

    def test_a_run_that_checked_nothing_is_seen(self):
        self.assertEqual(compare.checked_cases("0 checked, 0 passed, 0 failed\nNothing was checked\n"), 0)
        self.assertEqual(compare.checked_cases("12 checked, 12 passed, 0 failed\n"), 12)
        self.assertEqual(compare.checked_cases("crashed before the summary\n"), 0)

    def test_every_own_row_has_an_expected_result_and_a_tolerance_says_why(self):
        rows = json.loads(compare.EXPECTED.read_text(encoding="utf-8"))["rows"]
        self.assertEqual(set(rows), set(OWN))
        self.assertEqual({n for n, r in rows.items() if "tolerance" in r}, {"logits_gemm_i8_bc"}, "a new accepted difference is a decision: change this with it")
        self.assertTrue(rows["logits_gemm_i8_bc"]["why"])

    def test_a_change_in_recorded_bytes_inputs_or_cases_fails(self):
        recorded = {"c": {"r": {"case_M=1 aa": "x", "case_M=2 bb": "y"}}}
        self.assertEqual(compare.against_record(recorded, recorded), [])
        for found in ({"c": {"r": {"case_M=1 aa": "x", "case_M=2 bb": "z"}}},      # other output bytes
                      {"c": {"r": {"case_M=1 aa": "x", "case_M=2 cc": "y"}}},      # other input bytes
                      {"c": {"r": {"case_M=1 aa": "x"}}},                          # a case gone
                      {"c": {"r": dict(recorded["c"]["r"]), "s": {"k": "v"}}},     # a row not recorded
                      {}):
            self.assertEqual(len(compare.against_record(recorded, found)), 1, found)

    def test_the_record_covers_every_checked_row_with_enough_cases(self):
        spec = json.loads(compare.EXPECTED.read_text(encoding="utf-8"))
        recorded = json.loads(compare.RECORD.read_text(encoding="utf-8"))
        for row, want in {**spec["rows"], **spec["boundary_rows"]}.items():
            cases = sum(len(rows.get(row, {})) for rows in recorded.values())
            self.assertGreaterEqual(cases, 1, row)

    def test_judge(self):
        exact = {"r": {"against": "x", "min_pairs": 2}}
        ok = {"pairs": 2, "unpaired": 0, "against": {"x"}, "differ": 0, "other_input": 0, "other_shape": 0, "M": {65}, "rel_l2": 0.0, "max_over_peak": 0.0}
        self.assertEqual(compare.judge(exact, {"r": ok}), [])
        self.assertEqual(len(compare.judge({"r": dict(exact["r"], need_M=[64])}, {"r": ok})), 1)
        for change in ({"differ": 1}, {"pairs": 1}, {"unpaired": 1}, {"against": {"y"}}, {"other_input": 1}, {"other_shape": 1}):
            self.assertEqual(len(compare.judge(exact, {"r": {**ok, **change}})), 1, change)
        self.assertEqual(len(compare.judge(exact, {})), 1)
        bounded = {"r": dict(exact["r"], tolerance={"rel_l2": 1e-6, "max_over_peak": 1e-6})}
        self.assertEqual(compare.judge(bounded, {"r": {**ok, "differ": 2, "rel_l2": 5e-7}}), [])
        self.assertEqual(len(compare.judge(bounded, {"r": {**ok, "differ": 2, "max_over_peak": 2e-6}})), 1)

    def test_distance_and_case_pairing(self):
        self.assertEqual(compare.distance([1.0, 2.0], [1.0, 2.0]), (0.0, 0.0))
        self.assertEqual(compare.distance([1.0, float("inf")], [1.0, 2.0]), (float("inf"), float("inf")))
        self.assertAlmostEqual(compare.distance([0.0, 2.0], [0.0, 2.5])[1], 0.25)
        self.assertEqual(compare.values(b"\x80\x3f", "16"), [1.0])
        log = "DUMP op_M=1_opd4#0 libr3/a 16 abc 11\nnoise\nDUMP op_M=1_opd4#1 libr3/a 16 def 22\n"
        self.assertEqual(set(compare.parse(log)), {("op_M=1_opd4", "abc"), ("op_M=1_opd4", "def")})

    def test_a_changed_tool_source_is_refused(self):
        with self.assertRaises(SystemExit):
            compare.patched("int main() {}")
        out = compare.patched("\n".join((compare.SEED, compare.SNAPSHOT, compare.COMPARE)))
        self.assertIn("KB_DUMP", out)
        self.assertIn('(bench && !record_only) || std::getenv("KB_DUMP")) {', out)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--refresh"]:
        FIXTURE.write_text(json.dumps(derive(sys.argv[2]), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    else:
        unittest.main()
