"""Unit harness: the card-free parts (resource diff, hash comparison, replay estimator, selftest edit, stub generator)."""
import importlib.util
import re
import sys
import unittest
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

PATH = Path(__file__).resolve().parents[2] / "lab" / "radiance" / "unit_harness.py"
spec = importlib.util.spec_from_file_location("unit_harness", PATH)
uh = importlib.util.module_from_spec(spec)
sys.modules["unit_harness"] = uh
spec.loader.exec_module(uh)

REC = dict.fromkeys(uh.RESOURCE_KEYS, 0)


class HarnessTests(unittest.TestCase):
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

    def test_all_family_specs_parse_and_plan_without_a_card(self):
        specs = uh.families()  # Exercise every real family, not a hand-picked matrix.
        self.assertTrue(specs)
        inventory = {u: "configured" for fam in specs.values()
                     for u in [*fam["units"], *fam.get("support_units", [])]}
        for name, fam in specs.items():
            with self.subTest(family=name):
                self.assertTrue(fam["units"])
                self.assertTrue(fam["case"])
                self.assertTrue(fam["rows"])
                re.compile(fam["kernels"])
                cases = uh.hash_cases(fam["hash"])
                self.assertTrue(all(
                    len(entry.split(":")) in (3, 8) and
                    all(v.isdecimal() for v in entry.split(":"))
                    for entry in cases.split(",") if entry))
                planned = uh.resolve_group_plan(
                    inventory, set(), specs, {}, [], list(fam["units"]))
                self.assertIn(name, [r["name"] for r in planned["runs"]])
                self.assertFalse(planned["uncovered_units"])
                if "replay" in fam:
                    points = uh.replay_points(fam["replay"])
                    self.assertTrue(points)
                    uh.replay_command(fam["replay"], points[0], 15, points[0]["mode"])
        for bad in (["M=1..640,ctx=128..20000"], ["1:2:3:4:5"], ["recurrent_decode"], [42]):
            with self.subTest(bad=bad), self.assertRaises(uh.HarnessError):
                uh.hash_cases({"cases": bad})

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

    def test_overlay_selftest_alias_uses_explicit_origin_row(self):
        from bigcherry.patch import compose_check
        components = PATH.parents[3] / "engines/radiance/components"
        spec = uh.overlays()["iqr_gemm_m64"]
        inventory = {"r4d_gemm_iqr": "gemm", "r4d_gemm_iqr_p1": "gemm"}
        with patch.object(compose_check, "affected_units", return_value=list(inventory)):
            for arch in ("gfx1100", "gfx1201"):
                result = uh.overlay_origins(Path("."), components, arch, inventory,
                                            {"m64": spec})["m64"]
                self.assertEqual(result["selftest_case"], "gemm_iqr")
                self.assertIn("gemm_iqr_nt_m64", result["base_rows"])
                self.assertEqual(set(result["units"]), set(inventory))
                plan = uh.resolve_group_plan(inventory, set(inventory), {}, {"m64": result},
                                             [], list(inventory))
                self.assertEqual(set(plan["runs"][0]["other_rows_need_evidence"]),
                                 set(result["base_rows"]))
                _, rows = uh.resolve_rows(["bc_gemm_iqr_nt_m64"], {}, {"m64": result})
                self.assertEqual(rows[0]["status"], "uncovered")
            with self.assertRaises(uh.HarnessError):
                uh.overlay_origins(Path("."), components, "gfx1100", inventory,
                                   {"m64": {**spec, "origin-row": "not_a_row"}})

    def test_vocab_partition_overlay_entry(self):
        env = uh.overlays()["iqr_vocab_parts"]["env"]
        entries = env["UH_VOCAB_PARTS"].split(";")
        self.assertEqual(len(entries), 7)
        for entry in entries:
            label, spec = entry.split("=")
            _, share, classes = spec.split(":")
            rows = [tuple(map(int, c.split("/"))) for c in classes.split(",")]
            self.assertEqual(sum(r[2] for r in rows), int(share), label)
            self.assertTrue(all(r[1] % 256 == 0 and r[2] <= r[1] for r in rows), label)

    def test_estimator_ignores_slow_mode_windows(self):
        self.assertFalse(uh.converged([300.0, 301.0, 300.5], 0.015))      # too few windows
        self.assertTrue(uh.converged([300.0, 150.0, 151.0, 300.0], 0.015))
        self.assertFalse(uh.converged([300.0, 150.0, 190.0, 300.0], 0.015))
        self.assertEqual(uh.estimate([300.0, 150.0, 151.0]), 150.0)

    def test_classify(self):
        self.assertEqual([uh.classify(r, 0.04) for r in (0.5, 1.0, 1.1)], ["win", "same", "regress"])

    def test_selftest_edit_needs_both_anchors_once(self):
        text = (uh.DEVICE_ANCHOR + uh.SYM_ANCHOR + uh.HASH_ANCHOR + uh.CASES_ANCHOR + uh.IQ8R_SHAPES_ANCHOR + uh.IQ8R_HASH_ANCHOR + uh.HEAD_CASES_ANCHOR + uh.HEAD_HASH_ANCHOR + uh.I8A8_CASES_ANCHOR + uh.I8A8_HASH_ANCHOR + uh.MOE_LARGE_PASSES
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
        self.assertIn(uh.GATED_HASH_PRINT + uh.GATED_HASH_ANCHOR.splitlines(keepends=True)[1], edited)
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

    def test_families_are_well_formed(self):
        for name, fam in uh.families().items():
            self.assertTrue(fam["units"], name)
            self.assertIn("hash", fam)
            self.assertIn("rows", fam)
        owned = uh.overlays()["iqr_gemm_m64"]
        self.assertTrue({"r4d_fused_quant", "r4d_quant_act_fp8"} <= set(owned["base-units"]))   # the gated chain's quantiser
        self.assertIn("13312:5120:64", uh.hash_cases(owned["hash"]).split(","))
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

    def test_group_manifest_is_complete_and_unique(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r3_groups.tsv"
            path.write_text("group\tunit\nnew_group\tr4d_one\n")
            actual = uh.read_group_manifest(path)
            expected = {"r4d_one": "new_group", "r4d_two": "other"}
            uh.verify_group_manifest(actual, expected, {"r4d_two"})
            with self.assertRaises(uh.HarnessError):
                uh.verify_group_manifest(actual, expected, set())
            with self.assertRaises(uh.HarnessError):
                uh.verify_group_manifest(actual, {"r4d_one": "wrong"}, set())
            path.write_text("group\tunit\nnew_group\tr4d_one\nother\tr4d_one\n")
            with self.assertRaises(uh.HarnessError):
                uh.read_group_manifest(path)

    def test_group_routes_do_not_count_support_or_substitute_base(self):
        inventory = {"r4d_a": "new", "r4d_b": "new", "r4d_c": "new", "r4d_d": "other"}
        families = {"custom": {"units": ["r4d_a"], "support_units": ["r4d_b"], "case": "row_a"}}
        origins = {"custom_overlay": {"units": ["r4d_c"], "base_rows": ["row_c", "row_d"],
                                      "overlay_rows": ["new_c", "new_d"], "selftest_case": "row_c"}}
        plan = uh.resolve_group_plan(inventory, {"r4d_c"}, families, origins, ["new"], [])
        self.assertEqual(plan["uncovered_units"], ["r4d_b"])
        self.assertEqual(plan["runs"][1]["other_rows_need_evidence"], ["row_d"])
        plan = uh.resolve_group_plan(inventory, set(), families, origins, ["new"], [])
        self.assertEqual(plan["uncovered_units"], ["r4d_b", "r4d_c"])
        plan = uh.resolve_group_plan(inventory, {"r4d_a", "r4d_c"}, families, origins, ["new"], [])
        self.assertEqual(plan["uncovered_units"], ["r4d_a", "r4d_b"])
        with self.assertRaises(uh.HarnessError):
            uh.resolve_group_plan(inventory, set(), families, origins, ["typo"], [])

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

    def test_compiler_dependency_scope(self):
        log = ("CMakeFiles/libr3.dir/units/r4d_a.hip.o: #deps 3, deps mtime 1 (VALID)\n"
               "    units/r4d_a.hip\n    r4d-src/r4d_a.hip\n    r4d-src/r4d_shared.h\n\n"
               "CMakeFiles/libr3.dir/units/r4d_b.hip.o: #deps 2, deps mtime 1 (VALID)\n"
               "    r4d-src/r4d_b.hip\n    ../../src/abi/rad_abi.h\n\n"
               "CMakeFiles/other.dir/x.cpp.o: #deps 1, deps mtime 1 (VALID)\n    r4d-src/r4d_shared.h\n\n")
        inventory = {"r4d_a": "g", "r4d_b": "g", "r4d_c": "g"}
        done = SimpleNamespace(returncode=0, stdout=log, stderr="")
        with patch.object(uh.subprocess, "run", return_value=done):
            one = uh.compiler_selection(Path("/b"), inventory, ["libr4d/r4d_shared.h"])
            abi = uh.compiler_selection(Path("/b"), inventory, ["abi/rad_abi.h"])
            build = uh.compiler_selection(Path("/b"), inventory, ["libr4d/CMakeLists.txt"])
        self.assertEqual((one["scope"], one["units"]), ("compiler_dependencies", ["r4d_a"]))
        self.assertEqual(abi["units"], ["r4d_b"])
        self.assertEqual((build["scope"], build["units"], build["unrecorded"]),
                         ("full_inventory_conservative", ["r4d_a", "r4d_b", "r4d_c"], ["libr4d/CMakeLists.txt"]))
        stale = SimpleNamespace(returncode=0, stdout=log.replace("(VALID)", "(STALE)", 1), stderr="")
        with patch.object(uh.subprocess, "run", return_value=stale), self.assertRaises(uh.HarnessError):
            uh.compiler_selection(Path("/b"), inventory, ["libr4d/r4d_shared.h"])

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

    def test_canonical_groups_use_cmake_classifier(self):
        import shutil
        if not shutil.which("cmake"):
            self.skipTest("cmake not installed")
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp)
            (tree / "libr4d").mkdir()
            cmake = tree / "libr4d/CMakeLists.txt"
            cmake.write_text('  "r4d_dflash_example|flags"\n  "r4d_ar_Nrank|flags"\n  "r4d_new_unit|"\n')
            with patch.object(uh, "work_root", return_value=tree):
                component = uh.ROOT / "engines/radiance/components/libr3"
                self.assertEqual(uh.canonical_groups(tree, component),
                                 {"r4d_dflash_example": "speculation", "r4d_ar_Nrank": "collectives", "r4d_new_unit": "core"})
                cmake.write_text(cmake.read_text() + '  "r4d_new_unit|"\n')
                with self.assertRaises(uh.HarnessError):
                    uh.canonical_groups(tree, component)

    def test_duplicate_and_malformed_hash_records(self):
        line="UNITHASH case 0123456789abcdef\n"
        self.assertEqual(uh.parse_hashes(line)[1],[])
        self.assertTrue(uh.parse_hashes(line+line)[1])
        self.assertTrue(uh.parse_hashes(line+"UNITHASH malformed\n")[1])
        self.assertTrue(uh.parse_hashes(line+"  skip  required row\n")[1])
        self.assertTrue(uh.parse_hashes(line+"0 failure(s), 1 skipped\n")[1])

    def test_affected_paths_widen_for_headers_removed_or_external(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree=Path(tmp)
            (tree/"libr4d").mkdir()
            for n in ("r4d_a","r4d_b"):
                (tree/"libr4d"/(n+".hip")).write_text("")
            inventory={"r4d_a":"g","r4d_b":"g"}
            with patch("bigcherry.patch.compose_check.affected_units",return_value=["r4d_a"]):
                self.assertEqual(uh.affected_selection(tree,inventory,["libr4d/r4d_a.hip"])["units"],["r4d_a"])
                for path in ("libr4d/common.h","libr4d/removed.hip","abi/rad_abi.h"):
                    result=uh.affected_selection(tree,inventory,[path])
                    self.assertEqual(result["units"],sorted(inventory))
                    self.assertEqual(result["scope"],"full_inventory_conservative")
                with self.assertRaises(uh.HarnessError):
                    uh.affected_selection(tree,inventory,["../outside"])

    def test_exact_row_selection_does_not_grant_other_overlay_rows(self):
        fam={"f":{"units":["r4d_a"],"case":"base","replay":{"rows":["other"]}}}
        ov={"o":{"units":["r4d_a"],"base_rows":["base","other"],"overlay_rows":["bc_base","bc_other"],"selftest_case":"base"}}
        units,rows=uh.resolve_rows(["bc_base","bc_other","missing","base","other"],fam,ov)
        self.assertEqual(units,["r4d_a"])
        self.assertEqual([r["status"] for r in rows],["configured_route","uncovered","uncovered","configured_route","uncovered"])
        with self.assertRaises(uh.HarnessError):
            uh.resolve_rows(["base","base"],fam,ov)

    def test_model_graph_scope_uses_declared_rows_and_checks_order(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"graph.json"
            graph={"model":{"rank":0,"world":2},"counts":{"ops":2},
                   "plugins":[{"name":"libbciqr"}],"order":[0,0],"misses":[],
                   "ops":[{"op":"gemm","count":2,"geometry":"M=1","bands":[
                       {"span":"1","device":{"kernel":"bc_gemm_iqr_tiled","plugin":"libbciqr","geometry":"M=1"}}]}]}
            path.write_text(json.dumps(graph))
            scope=uh.model_graph_scope(path)
            self.assertEqual(scope["declared"][0]["row"],"bc_gemm_iqr_tiled")
            self.assertIn("other ranks require their own graph",scope["gaps"])
            graph["order"]=[0]
            path.write_text(json.dumps(graph))
            with self.assertRaises(uh.HarnessError):
                uh.model_graph_scope(path)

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
