"""Unit harness: the card-free parts (resource diff, hash comparison, replay estimator, selftest edit, stub generator)."""
import importlib.util
import re
import sys
import os
import unittest
import tempfile
from unittest.mock import patch
from pathlib import Path

PATH = Path(__file__).resolve().parents[2] / "lab" / "radiance" / "unit_harness.py"
spec = importlib.util.spec_from_file_location("unit_harness", PATH)
uh = importlib.util.module_from_spec(spec)
sys.modules["unit_harness"] = uh
spec.loader.exec_module(uh)

REC = dict.fromkeys(uh.RESOURCE_KEYS, 0)


class HarnessTests(unittest.TestCase):
    def test_overlay_base_limits_units_only_through_selftest(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp)
            manifest = tree / "libr4d" / "CMakeLists.txt"
            manifest.parent.mkdir()
            original = b'set(R4D_UNITS "r4d_keyed|" "r4d_moe|")\n'
            trimmed = b'set(R4D_UNITS "r4d_keyed|")\n'

            def build(*args):
                manifest.write_bytes(trimmed)
                return tree / "plugin"

            def selftest(*args):
                self.assertEqual(manifest.read_bytes(), trimmed)
                if fail:
                    raise uh.HarnessError("selftest failed")
                return tree / "selftest"

            for fail in (False, True):
                manifest.write_bytes(original)
                with patch.object(uh, "build_plugin", build), patch.object(uh, "selftest_binary", selftest):
                    args = ("gfx1201", tree, {"base-units": ["r4d_keyed"]}, tree, tree / "ref")
                    if fail:
                        with self.assertRaisesRegex(uh.HarnessError, "selftest failed"):
                            uh.build_overlay_base(*args)
                    else:
                        self.assertEqual(uh.build_overlay_base(*args), (tree / "plugin", tree / "selftest"))
                self.assertEqual(manifest.read_bytes(), original)

    def test_gdn_recurrent_link_has_its_dimension_provider(self):
        family = uh.families()["gdn_state"]
        self.assertIn("r4d_keyed", family["support_units"])
        self.assertIn("r4d_gdn_chunk_scan_k128_v128_c64_bf16", family["support_units"])

    def test_resource_diff(self):
        ref = {"a_iqr": [{**REC, "vgpr_count": 100}], "b_iqr": [dict(REC)], "c_other": [dict(REC), {**REC, "vgpr_count": 5}]}
        cand = {"a_iqr": [{**REC, "vgpr_count": 101}], "new_iqr": [dict(REC)], "c_other": [dict(REC), {**REC, "vgpr_count": 5}]}
        import re
        diff = uh.diff_records(ref, cand, re.compile("iqr"))
        self.assertEqual(diff["added"], ["new_iqr"])
        self.assertEqual(diff["removed"], ["b_iqr"])
        self.assertEqual(diff["changed"], {"a_iqr": {"vgpr_count": [[100], [101]]}})
        self.assertEqual(diff["unchanged"], 1)

    def test_resource_diff_with_unequal_code_object_multiplicity(self):
        ref = {"shared": [{**REC, "vgpr_count": i} for i in range(5)]}
        cand = {"shared": [{**REC, "vgpr_count": i} for i in range(2)]}
        delta = uh.diff_records(ref, cand, re.compile("shared"))
        self.assertEqual(len(delta["changed"]["shared"]["ref"]), 5)
        self.assertEqual(len(delta["changed"]["shared"]["cand"]), 2)
        summary = uh.resource_summary(delta, cand)
        self.assertIn("resource-record multiplicity 5->2", summary)
        self.assertIn("vgpr_count [1]->[2]", uh.resource_delta_summary(
            {"vgpr_count": [[1], [2]]}))

    def test_hash_comparison(self):
        got = uh.compare_hashes({"x": "1", "y": "2", "z": "3"}, {"x": "1", "y": "9", "w": "4"})
        self.assertEqual((got["compared"], got["differ"], got["missing_in_candidate"], got["only_in_candidate"]),
                         (2, ["y"], ["z"], ["w"]))

    def test_vocab_partitions_from_a_container_listing(self):
        # 2 ranks over a 512-id vocabulary: shares of 256; class 4 holds 512 rows (a run a rank), padding is id -1
        tables = {100: [*range(200), *[-1] * 56, *range(256, 456), *[-1] * 56],
                  200: [*range(200, 256), *[-1] * 200, *range(456, 512), *[-1] * 200]}
        listing = ("      output.k4.ids      i32   512x1   2.00 KiB  @100   checkpoint\n"
                   "      output.k4.weight   trellis:codes=u4[1x1] 512x5120  1 MiB  @999\n"
                   "      output.k7.ids      i32   512x1   2.00 KiB  @200   checkpoint\n"
                   "      output.vrow        i32   512x1   2.00 KiB  @300   checkpoint\n")
        parts = uh.vocab_partitions(listing, lambda offset, count: tables[offset], 2)
        self.assertEqual(parts[1], {"off": 256, "share": 256, "classes": [(4, 256, 200), (7, 256, 56)]})
        self.assertEqual(uh.vocab_parts_text("m", parts), "m-r0=0:256:4/256/200,7/256/56;m-r1=256:256:4/256/200,7/256/56")
        self.assertEqual(uh.vocab_shares(248320, 3), [(0, 82816), (82816, 82816), (165632, 82688)])
        for broken, why in (({100: [*tables[100][:199], -1, 199, *tables[100][201:]]}, "suffix"),
                            ({100: [300, *tables[100][1:]]}, "outside"),
                            ({100: [1, *tables[100][1:]]}, "repeated"),
                            ({100: [*tables[100][:199], -1, *tables[100][200:]]}, "ids for a share")):
            with self.subTest(why), self.assertRaisesRegex(uh.HarnessError, why):
                uh.vocab_partitions(listing, lambda offset, count: {**tables, **broken}[offset], 2)
        with self.assertRaisesRegex(uh.HarnessError, "no vocabulary-weighted head"):
            uh.vocab_partitions("output.weight bf16", lambda offset, count: [], 2)

    def test_estimator_ignores_slow_mode_windows(self):
        self.assertFalse(uh.converged([300.0, 301.0, 300.5], 0.015))      # too few windows
        self.assertTrue(uh.converged([300.0, 150.0, 151.0, 300.0], 0.015))
        self.assertFalse(uh.converged([300.0, 150.0, 190.0, 300.0], 0.015))
        self.assertEqual(uh.estimate([300.0, 150.0, 151.0]), 150.0)

    def test_classify(self):
        self.assertEqual([uh.classify(r, 0.04) for r in (0.5, 1.0, 1.1)], ["win", "same", "regress"])

    @unittest.skipUnless(os.environ.get("BC_RADIANCE_SRC"), "set BC_RADIANCE_SRC to the pinned radiance source to check the edit anchors against its selftest")
    def test_every_edit_anchor_matches_the_pinned_selftest(self):
        text = (Path(os.environ["BC_RADIANCE_SRC"]) / "libr4d" / "r4d_selftest.cpp").read_text(encoding="utf-8")
        edited = uh.inject_selftest(text)   # raises HarnessError naming the first anchor that drifted
        self.assertIn("UNITHASH", edited)

    def test_selftest_edit_needs_both_anchors_once(self):
        text = (uh.DEVICE_ANCHOR + uh.SYM_ANCHOR + uh.HASH_ANCHOR + uh.IQR_EXACT_ANCHOR + uh.CASES_ANCHOR + uh.IQ8R_SHAPES_ANCHOR + uh.IQ8R_HASH_ANCHOR + uh.HEAD_CASES_ANCHOR + uh.HEAD_HASH_ANCHOR + uh.I8A8_CASES_ANCHOR + uh.I8A8_HASH_ANCHOR + uh.MOE_LARGE_PASSES
                + uh.MOE_FUNCTION + ") {\n" + uh.MOE_HASH_ANCHOR + "}\nstatic void other() {}\n"
                + uh.VOCAB_PART_INCLUDE_ANCHOR + uh.VOCAB_PART_FUNC_ANCHOR
                + "static void vocab_perf(int x) {\n" + uh.PERFVOCAB_ROWS_ANCHOR + uh.PERFVOCAB_TIMED_ANCHOR
                + "}\nstatic void after_perfvocab() {}\n"
                + uh.FIND_ANCHOR + uh.EMBED_ANCHOR + uh.EMBED_CASES_ANCHOR + uh.VOCAB_ANCHOR + uh.VOCAB_CASES_ANCHOR
                + uh.OWNED_GEMM_ANCHOR + uh.OWNED_GATED_ANCHOR + uh.GATED_HASH_ANCHOR + uh.GATED_CASES_ANCHOR + uh.PIN_ANCHOR
                + uh.RUN_STRUCT_ANCHOR + uh.RUN_FUNCTION + ") {\n" + uh.RUN_NAME_ANCHOR + uh.RUN_TABLE_ANCHOR
                + uh.RUN_WINDOW_ANCHOR + "}\nstatic void after_iqr() {}\n" + uh.RUN_FORMS_ANCHOR
                + uh.V4_PLANES_SIG + uh.V4_PLANES_RUN_ANCHOR + "}\nstatic void after_v4() {}\n"
                + uh.GATED_SIG + uh.GATED_NAME_ANCHOR + uh.GATED_PLANES_ANCHOR
                + uh.W2A8_FUNC_ANCHOR + uh.W2A8_CASES_ANCHOR
                + "static void run_case() {\n" + uh.DET_GENERIC_ANCHOR + "}\n"
                + "static void sample_argmax_case() {\n" + uh.DET_SAMPLE_ANCHOR + "}\n"
                + "static void attn_numeric_case() {\n" + uh.DET_ATTN_NUMERIC_ANCHOR + "}\n"
                + "static void attn_split_case() {\n" + uh.DET_ATTN_SPLIT_ANCHOR + "}\n"
                + uh.DET_GATHER_ANCHOR + uh.DET_SCATTER_ANCHOR)
        with patch.object(uh, "inject_hammer", side_effect=lambda t: t):
            edited = uh.inject_selftest(text)
        self.assertIn(uh.VOCAB_PART_FUNC + uh.VOCAB_PART_FUNC_ANCHOR, edited)
        self.assertNotIn(uh.PERFVOCAB_ROWS_ANCHOR, edited)
        self.assertIn(uh.PERFVOCAB_TIMED, edited)
        self.assertIn(uh.VOCAB_CASES_ANCHOR + uh.VOCAB_PART_CALL, edited)
        self.assertIn("#include <thread>", edited)
        # the IQR case's run length: 256 by default (existing forms and names unchanged), 512 for the IQR-V4 gate_up forms
        self.assertIn(uh.RUN_STRUCT_NEW, edited)
        self.assertIn(uh.RUN_NAME + uh.RUN_NAME_ANCHOR, edited)
        self.assertIn(uh.RUN_TABLE_NEW, edited)
        self.assertIn(uh.RUN_WINDOW_NEW, edited)
        self.assertNotIn(uh.RUN_TABLE_ANCHOR, edited)
        self.assertIn("{ 6, 6, 0, 16, 1, false, true, true, 512 }", edited)
        self.assertIn("{ 6, 7, 0, 16, 1, false, true, true, 512 }", edited)
        # the gated row and the --perfiqr planes: a run argument (env UH_IQR_RUN by default) and the gate_up run512 cases
        self.assertIn(uh.V4_PLANES_SIG_NEW, edited)
        self.assertIn(uh.V4_PLANES_RUN_NEW, edited)
        self.assertIn(uh.GATED_SIG_NEW, edited)
        self.assertIn(uh.GATED_NAME_ANCHOR + uh.GATED_NAME_RUN, edited)
        self.assertIn(uh.GATED_PLANES_NEW, edited)
        self.assertIn(uh.GATED_CASES_BLOCK + uh.RUN_GATED_CASES, edited)
        self.assertEqual(13312 % 512, 0)
        # the draft head's numeric case is defined ahead of the function it precedes, and called after its execution-only case
        self.assertIn(uh.W2A8_FUNC + uh.W2A8_FUNC_ANCHOR, edited)
        self.assertIn(uh.W2A8_CASES_ANCHOR + uh.W2A8_CASES_BLOCK, edited)
        self.assertIn("UNITHASH gemm_w2a8_nt N=%lld K=%lld M=%lld", edited)
        # the owned-form selection sits after each row's own selection, the gated hash before its verdict
        self.assertIn(uh.OWNED_GEMM_ANCHOR.splitlines(keepends=True)[0] + uh.OWNED_GEMM_SKIP, edited)
        self.assertIn(uh.OWNED_GATED_ANCHOR.splitlines(keepends=True)[0] + uh.OWNED_GATED_SKIP, edited)
        self.assertIn(uh.IQR_SLICE_CHECK, edited)
        with self.assertRaises(uh.HarnessError):
            uh.inject_selftest(text + uh.IQR_EXACT_ANCHOR)
        self.assertIn(uh.GATED_HASH_PRINT + uh.GATED_HASH_ANCHOR, edited)
        self.assertIn(uh.GATED_CASES_ANCHOR + uh.GATED_CASES_BLOCK, edited)
        self.assertIn(uh.PIN_NEW, edited)                               # the base plugin's int8 row is pinned too
        self.assertIn("uh_extra[uh_i]", edited)
        self.assertIn("sub=%d top_k", edited)                       # the MoE case's per-form output hash                      # the IQ8R case's extra shapes and output hash
        self.assertIn("UNITHASH", edited)
        self.assertIn("UH_HASH_CASES", edited)
        self.assertIn("UNITHASH sample_argmax_f32 M=5", edited)
        self.assertIn("UNITHASH %s call=%d", edited)
        self.assertIn("UNITHASH gather_rows_u8 M=5", edited)
        self.assertIn("UNITHASH scatter_rows_u8 M=5", edited)
        self.assertIn("UNITHASH %s M=%lld ctx=%lld bs=%lld", edited)
        self.assertIn("UNITHASH %s mode=%d", edited)
        self.assertIn("UH_TOLERATE_ABSENT", edited)
        self.assertIn("UH_ROW_PREFIX", edited)
        self.assertIn("UH_TIME_ITERS", edited)
        with self.assertRaises(uh.HarnessError):
            uh.inject_selftest(text + uh.CASES_ANCHOR)
        with self.assertRaises(uh.HarnessError):
            uh.inject_selftest(text.replace(uh.IQ8R_HASH_ANCHOR, ""))
        with self.assertRaises(uh.HarnessError):
            uh.inject_selftest("nothing")
        with self.assertRaises(uh.HarnessError):   # the run-length edits are made inside iqr_gemm_case only
            uh.inject_selftest(text.replace(uh.RUN_WINDOW_ANCHOR, ""))
        with self.assertRaises(uh.HarnessError):
            uh.inject_selftest(text + uh.RUN_FORMS_ANCHOR)
        with self.assertRaises(uh.HarnessError):
            uh.inject_selftest(text.replace(uh.W2A8_CASES_ANCHOR, ""))   # the draft head's case anchor is required
        with self.assertRaises(uh.HarnessError):
            uh.inject_selftest(text + uh.W2A8_FUNC_ANCHOR)              # and must be unambiguous

    def test_xtx_slice_rounding_scope(self):
        import shutil
        import subprocess

        compiler = shutil.which("c++")
        if not compiler:
            self.skipTest("requires a host C++ compiler")
        source = """
#include <cassert>
#include <cstdlib>
#include <cstdint>
#include <cstring>
struct Form { int kind=3, B=4; bool rot=true, two=false, rowf=false; };
struct Row { const char* name="bc_gemm_iqr_nt_m64"; };
bool slices(int M, Form f={}, Row row={}, int offset=0) {
    const Row* r = &row;
    alignas(16) char buf[16];
    void* d_y = buf + offset;
    const bool tiles = false;
""" + uh.IQR_SLICE_CHECK + """
    if (M > 16 && !f.rowf) assert(exact == !uh_slices);
    return uh_slices;
}
int main() {
    setenv("UH_EXPECT_BDF", "gpu", 1);
    setenv("UH_EXPECT_ARCH", "gfx1100", 1);
    assert(!slices(16) && slices(17) && slices(64) && !slices(65));
    assert(!slices(32, {3, 4, false}) && !slices(32, {3, 4, true, true}));
    assert(!slices(32, {3, 4, true, false, true}));
    assert(!slices(32, {6, 4}) && !slices(32, {3, 5}));
    assert(!slices(32, {}, {"gemm_iqr_nt_m64"}) && !slices(32, {}, {}, 2));
    setenv("UH_EXPECT_ARCH", "gfx1201", 1);
    assert(!slices(32));
    setenv("UH_EXPECT_ARCH", "gfx1100", 1);
    unsetenv("UH_EXPECT_BDF");
    assert(!slices(32));
}
"""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            exe = Path(tmp) / "scope"
            subprocess.run([compiler, "-std=c++17", "-x", "c++", "-", "-o", exe],
                           input=source, text=True, check=True)
            subprocess.run([exe], check=True)

    def test_families_are_well_formed(self):
        for name, fam in uh.families().items():
            self.assertTrue(fam["units"], name)
            self.assertIn("hash", fam)
            self.assertIn("rows", fam)
        tiled = uh.overlays()["iqr_gemm"]
        self.assertEqual((tiled["replay-iters"], tiled["replay-max-windows"]), (255, 32))
        owned = uh.overlays()["iqr_gemm_m64"]
        for overlay in (tiled, owned):
            self.assertEqual(overlay["env"], {"UH_IQR_OWNED": "1"})
        self.assertEqual(tiled["replay-bits"], [5])
        owned_cases = set(uh.hash_cases(owned["hash"]).split(","))
        self.assertTrue({"13312:5120:64", "3072:3072:6", "4096:3072:6"} <= owned_cases)
        self.assertNotIn("4096:2560:16", owned_cases)  # already in libr4d kIqrShapes
        draft = uh.families()["draft_u2"]
        self.assertEqual(draft["case"], "gemm_w2a8_nt")
        self.assertNotIn("expected_skips", draft)                    # no skip is part of this case's contract
        u2 = uh.hash_cases(draft["hash"]).split(",")
        # the 27B drafter head's TP3 shards of the 248,320-token vocabulary at K 5120, M 1..4 and 16, grouped by shard
        self.assertEqual(u2[:5], ["82816:5120:1", "82816:5120:2", "82816:5120:3", "82816:5120:4", "82816:5120:16"])
        self.assertIn("82688:5120:16", u2)
        self.assertEqual(2 * 82816 + 82688, 248320)
        cases = uh.hash_cases(uh.families()["iqr"]["hash"]).split(",")
        self.assertIn("5376:2560:129", cases)
        self.assertEqual(len(cases), len(set(cases)))
        iq8r = uh.hash_cases(uh.families()["iq8r"]["hash"]).split(",")
        self.assertEqual(len(iq8r), len(set(iq8r)))
        for case in iq8r:                                            # the IQ8R rows' shape rules: K by 256, N by 16 / 128
            n, k, m = (int(x) for x in case.split(":"))
            self.assertEqual(k % 256, 0, case)
            self.assertEqual(n % (16 if m <= 64 else 128), 0, case)

    def test_outcome_requires_positive_complete_converged_evidence(self):
        point = {"row": "row", "N": 16, "K": 64, "M": 1, "B": 4,"mode":"cold"}
        base = {"hash": uh.compare_hashes({"a": "1"}, {"a": "1"}), "selftest_failures": {"ref": 0, "cand": 0},
                "required_replay": [point], "replay": [{**point, "converged": True, "verdict": "same"}]}
        self.assertEqual(uh.configured_measurement_outcome(base)[0], "checks_passed")
        for changes in (
            {"hash": uh.compare_hashes({}, {})},
            {"replay": []},
            {"replay": [{**point, "converged": False, "verdict": "win"}]},
            {"selftest_failures": {"ref": 1, "cand": 0}},
        ):
            self.assertEqual(uh.configured_measurement_outcome({**base, **changes})[0], "inconclusive")
        self.assertEqual(uh.configured_measurement_outcome({**base, "hash": uh.compare_hashes({"a": "1"}, {"a": "2"})})[0], "rejected")
        self.assertEqual(uh.configured_measurement_outcome({**base, "replay": [{**point, "converged": True, "verdict": "regress"}]})[0], "rejected")

    def test_a_family_without_replay_passes_only_on_identical_code(self):
        base = {"hash": uh.compare_hashes({"a": "1"}, {"a": "1"}), "selftest_failures": {"ref": 0, "cand": 0},
                "replay_configured": False, "required_replay": [], "replay": []}
        self.assertEqual(uh.configured_measurement_outcome({**base, "code_changed": []})[0], "checks_passed")
        self.assertEqual(uh.configured_measurement_outcome({**base, "code_changed": ["k"]})[0], "inconclusive")

    def test_only_named_skips_are_expected(self):
        _, fails = uh.parse_hashes("  skip  x -- no run map past 512 experts, so no aligned launch\n  skip  y -- other\n")
        expected = [re.compile("no run map past 512 experts")]
        left = [l for l in fails if not (re.match(r"^\s*skip\b", l) and any(p.search(l) for p in expected))]
        self.assertEqual(left, ["  skip  y -- other"])

    def test_identical_family_code_needs_no_replay(self):
        same = {"hash": uh.compare_hashes({"a": "1"}, {"a": "1"}), "selftest_failures": {"ref": 0, "cand": 0},
                "code_changed": [], "required_replay": [], "replay": []}
        self.assertEqual(uh.configured_measurement_outcome(same)[0], "checks_passed")
        # unknown code identity (an older build record) or changed code still needs the configured replay
        self.assertEqual(uh.configured_measurement_outcome({**same, "code_changed": None})[0], "inconclusive")
        self.assertEqual(uh.configured_measurement_outcome({**same, "code_changed": ["k"]})[0], "inconclusive")

    def test_code_changed_names_new_and_different_family_kernels(self):
        ref = {"fam_a": ["1"], "fam_b": ["2"], "other": ["3"]}
        cand = {"fam_a": ["1"], "fam_b": ["9"], "fam_c": ["4"], "other": ["8"]}
        self.assertEqual(uh.code_changed(ref, cand, re.compile("fam_")), ["fam_b", "fam_c"])
        self.assertEqual(uh.code_changed(ref, ref, re.compile("fam_")), [])

    def test_all_overlay_rounds_must_match(self):
        line = "UNITHASH case 0123456789abcdef\n"
        self.assertFalse(uh.consistent_round_hashes([line, line])[1])
        self.assertTrue(uh.consistent_round_hashes([line, ""])[1])
        self.assertTrue(uh.consistent_round_hashes([line, line + "FAIL test\n"])[1])

    def test_duplicate_and_malformed_hash_records(self):
        line="UNITHASH case 0123456789abcdef\n"
        self.assertEqual(uh.parse_hashes(line)[1],[])
        self.assertTrue(uh.parse_hashes(line+line)[1])
        self.assertTrue(uh.parse_hashes(line+"UNITHASH malformed\n")[1])
        self.assertTrue(uh.parse_hashes(line+"  skip  required row\n")[1])
        self.assertTrue(uh.parse_hashes(line+"0 failure(s), 1 skipped\n")[1])

    def test_overlay_timing_and_layout_every_round(self):
        text="UNITHASH a 0123456789abcdef\nUNITTIME a 100\nUNITLAYOUT plain_bf16 rc=-2\n"
        good={"ref":[text,text],"cand":[text,text]}
        timing,gaps=uh.overlay_timing(good,expect_timing=True)
        self.assertEqual(gaps,[])
        self.assertEqual(timing[0]["ratio"],1)
        self.assertEqual(uh.overlay_layout(good)[1],[])
        for bad in ("",text+"UNITTIME a 100\n",text.replace("100","0"),text+"UNITTIME extra 12\n"):
            self.assertTrue(uh.overlay_timing({"ref":[text,text],"cand":[text,bad]},expect_timing=True)[1])
        self.assertTrue(uh.overlay_layout({"ref":[text,text],"cand":[text,text.replace("-2","0")]})[1])

    def test_cold_and_warm_replay_share_exact_shape_policy(self):
        spec=uh.families()["iqr"]["replay"]
        points=uh.replay_points(spec,[6],[65])
        self.assertEqual(len(points),2*len(spec["shapes"]))
        self.assertEqual(set(p["mode"] for p in points),{"cold","warm"})
        self.assertIn("--cold",uh.replay_command(spec,points[0],15,"cold"))
        self.assertNotIn("--cold",uh.replay_command(spec,points[1],15,"warm"))
        with self.assertRaises(uh.HarnessError):
            uh.replay_command({"command":["--perfiqr"]},points[0],15,"cold")

    def test_explicit_tree_is_copied_before_any_build_edit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            source=root/"source"
            source.mkdir()
            (source/"CMakeLists.txt").write_text("original")
            scratch=root/"build"
            got=uh.compose([],source,scratch)
            (got/"CMakeLists.txt").write_text("private")
            self.assertEqual((source/"CMakeLists.txt").read_text(),"original")
            with self.assertRaises(uh.HarnessError):
                uh.compose([],source,scratch)
            with self.assertRaises(uh.HarnessError):
                uh.compose(["patch"],source,root/"other")

    def test_artifact_identity_detects_replaced_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            state={}
            for key in ("plugin","reference_plugin","selftest"):
                path=root/key
                path.write_text(key)
                state[key]=str(path)
            with self.assertRaises(uh.HarnessError):
                uh.require_artifacts(state)
            state["artifact_sha256"]=uh.artifact_identity(state)
            uh.require_artifacts(state)
            (root/"plugin").write_text("replaced")
            with self.assertRaises(uh.HarnessError):
                uh.require_artifacts(state)

    def test_selftest_requires_physical_identity_and_lease(self):
        import os
        with patch("bigcherry.hardware.lease.held_by_this_process",return_value=False):
            with self.assertRaises(uh.HarnessError):
                uh.device_index("gfx1100","0000:03:00.0")
        with patch("bigcherry.hardware.lease.held_by_this_process",return_value=True), patch.dict(os.environ,{"HIP_VISIBLE_DEVICES":"0"}):
            with self.assertRaises(uh.HarnessError):
                uh.device_index("gfx1100","0000:03:00.0")
        env=uh.selftest_env("gfx1100",("1","0000:03:00.0"))
        self.assertEqual(env["UH_EXPECT_BDF"],"0000:03:00.0")
        self.assertEqual(env["HIP_VISIBLE_DEVICES"],"1")
        with self.assertRaises(uh.HarnessError):
            uh.selftest_env("gfx1100",("1","0000:03:00.0"),{"UH_EXPECT_BDF":"wrong"})


    def test_determinism_matrix_matches_every_case_in_every_process(self):
        a = ("UNITHASH gemm M=1 N=32 K=64 0123456789abcdef\n"
             "UNITHASH gemm M=16 N=32 K=64 deadbeef01234567\n")
        b = a.replace("deadbeef01234567", "feedbeef01234567")
        good = uh.determinism_matrix([a, a, a])
        self.assertTrue(good["identical"])
        self.assertEqual([c["row_count"] for c in good["cases"]], [1, 16])
        self.assertEqual(len(good["cases"]), 2)
        changed = uh.determinism_matrix([a, b, a])
        self.assertFalse(changed["identical"])
        self.assertEqual([c["case"] for c in changed["cases"] if c["status"] == "different"],
                         ["gemm M=16 N=32 K=64"])
        missing = uh.determinism_matrix([a, a.splitlines()[0] + "\n"])
        self.assertFalse(missing["identical"])
        self.assertEqual(missing["cases"][1]["status"], "missing")
        self.assertFalse(uh.determinism_matrix(["", ""])["identical"])
        with self.assertRaises(uh.HarnessError):
            uh.determinism_matrix([a])

    def test_determinism_fails_on_bad_output_oracle_duplicate_or_skip(self):
        line = "UNITHASH x M=3 0123456789abcdef\n"
        for broken in (line + "FAIL bad oracle\n", line + line,
                       line + "skip required case\n", line + "UNITHASH malformed\n"):
            with self.subTest(broken=broken):
                self.assertFalse(uh.determinism_matrix([line, broken])["identical"])
        permitted = uh.determinism_matrix([line + "skip known contract\n",
                                           line + "skip known contract\n"], ["known contract"])
        self.assertTrue(permitted["identical"])

    def test_cross_arch_differences_only_informational(self):
        a = uh.determinism_matrix(["UNITHASH k M=1 0123456789abcdef\n"] * 2)
        b = uh.determinism_matrix(["UNITHASH k M=1 fedcba9876543210\n"] * 2)
        self.assertTrue(a["identical"])
        self.assertTrue(b["identical"])
        self.assertEqual(uh.cross_arch_determinism(a, b)["different"], ["k M=1"])

    def test_determinism_stage_repeats_separate_processes_and_persists(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            state = {"family": "iq8r", "arch": "gfx1100"}
            for key in ("plugin", "reference_plugin", "selftest"):
                path = out / key
                path.write_bytes(key.encode())
                state[key] = str(path)
            state["artifact_sha256"] = uh.artifact_identity(state)
            (out / "build.json").write_text(json.dumps(state))
            invocations = []
            def fake_run(binary, plugin, args, env, timeout):
                invocations.append((binary, plugin, args, env["UH_EXPECT_BDF"]))
                return "UNITHASH gemm M=1 N=64 K=64 0123456789abcdef\n"
            with patch.object(uh, "device_index", return_value="2"), patch.object(
                    uh, "run_selftest", side_effect=fake_run):
                result = uh.stage_determinism(out, bdf="0000:03:00.0", repeats=3)
            self.assertEqual(result["completed_repeats"], 3)
            self.assertTrue(result["matrix"]["identical"])
            self.assertEqual(len(invocations), 3)
            self.assertTrue(all(args == ["--case", "gemm_iq8r_tiled"] for _, _, args, _ in invocations))
            self.assertEqual([v[3] for v in invocations], ["0000:03:00.0"] * 3)
            self.assertTrue((out / "determinism-run-03.log").is_file())
            self.assertEqual(json.loads((out / "determinism.json").read_text())["status"], "complete")
            with self.assertRaisesRegex(uh.HarnessError, "already exists"):
                uh.stage_determinism(out, bdf="0000:03:00.0", repeats=2)
            with self.assertRaisesRegex(uh.HarnessError, "between 2 and 100"):
                uh.stage_determinism(out, bdf="0000:03:00.0", repeats=1)


    def test_determinism_matrix_matches_every_case_in_every_process(self):
        a = ("UNITHASH gemm M=1 N=32 K=64 0123456789abcdef\n"
             "UNITHASH gemm M=16 N=32 K=64 deadbeef01234567\n")
        b = a.replace("deadbeef01234567", "feedbeef01234567")
        good = uh.determinism_matrix([a, a, a])
        self.assertTrue(good["identical"])
        self.assertEqual([c["row_count"] for c in good["cases"]], [1, 16])
        self.assertEqual(len(good["cases"]), 2)
        changed = uh.determinism_matrix([a, b, a])
        self.assertFalse(changed["identical"])
        self.assertEqual([c["case"] for c in changed["cases"] if c["status"] == "different"],
                         ["gemm M=16 N=32 K=64"])
        missing = uh.determinism_matrix([a, a.splitlines()[0] + "\n"])
        self.assertFalse(missing["identical"])
        self.assertEqual(missing["cases"][1]["status"], "missing")
        self.assertFalse(uh.determinism_matrix(["", ""])["identical"])
        with self.assertRaises(uh.HarnessError):
            uh.determinism_matrix([a])

    def test_determinism_fails_on_bad_output_oracle_duplicate_or_skip(self):
        line = "UNITHASH x M=3 0123456789abcdef\n"
        for broken in (line + "FAIL bad oracle\n", line + line,
                       line + "skip required case\n", line + "UNITHASH malformed\n"):
            with self.subTest(broken=broken):
                self.assertFalse(uh.determinism_matrix([line, broken])["identical"])
        permitted = uh.determinism_matrix([line + "skip known contract\n",
                                           line + "skip known contract\n"], ["known contract"])
        self.assertTrue(permitted["identical"])

    def test_cross_arch_differences_only_informational(self):
        a = uh.determinism_matrix(["UNITHASH k M=1 0123456789abcdef\n"] * 2)
        b = uh.determinism_matrix(["UNITHASH k M=1 fedcba9876543210\n"] * 2)
        self.assertTrue(a["identical"])
        self.assertTrue(b["identical"])
        self.assertEqual(uh.cross_arch_determinism(a, b)["different"], ["k M=1"])

    def test_determinism_stage_repeats_separate_processes_and_persists(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            state = {"family": "iq8r", "arch": "gfx1100"}
            for key in ("plugin", "reference_plugin", "selftest"):
                path = out / key
                path.write_bytes(key.encode())
                state[key] = str(path)
            state["artifact_sha256"] = uh.artifact_identity(state)
            (out / "build.json").write_text(json.dumps(state))
            invocations = []
            def fake_run(binary, plugin, args, env, timeout):
                invocations.append((binary, plugin, args, env["UH_EXPECT_BDF"]))
                return "UNITHASH gemm M=1 N=64 K=64 0123456789abcdef\n"
            with patch.object(uh, "device_index", return_value="2"), patch.object(
                    uh, "run_selftest", side_effect=fake_run):
                result = uh.stage_determinism(out, bdf="0000:03:00.0", repeats=3)
            self.assertEqual(result["completed_repeats"], 3)
            self.assertTrue(result["matrix"]["identical"])
            self.assertEqual(len(invocations), 3)
            self.assertTrue(all(args == ["--case", "gemm_iq8r_tiled"] for _, _, args, _ in invocations))
            self.assertEqual([v[3] for v in invocations], ["0000:03:00.0"] * 3)
            self.assertTrue((out / "determinism-run-03.log").is_file())
            self.assertEqual(json.loads((out / "determinism.json").read_text())["status"], "complete")
            with self.assertRaisesRegex(uh.HarnessError, "already exists"):
                uh.stage_determinism(out, bdf="0000:03:00.0", repeats=2)
            with self.assertRaisesRegex(uh.HarnessError, "between 2 and 100"):
                uh.stage_determinism(out, bdf="0000:03:00.0", repeats=1)


if __name__ == "__main__":
    unittest.main()
