"""Card-free KAB01 tests with the rad-kbench 1.16 Speed/Correctness Markdown format."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import math
import subprocess
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "lab" / "radiance"))
import kbench_ab  # noqa: E402


def report(rows, speed_override=None):
    """Each row: (op, kernel, geometry, device_us, verdict, rel_l2, tolerance, operands)."""
    lines = ["# radiance kernel libraries", "",
             "- fixture: `fixture.rkb`, 2 case(s) recorded test from `model.rad`",
             "", "## Correctness", "",
             "| op | kernel | library | domain | geometry | tuned | n | verdict | rel_l2 | tol |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for op, kernel, geom, us, verdict, rel, tol, operands in rows:
        lines.append(f"| {chr(96)}{op}{chr(96)} | {chr(96)}{kernel}{chr(96)} | libr3 | device "
                     f"| {chr(96)}{geom}{chr(96)} | - | 1 | {verdict} | {rel} | {tol} |")
    lines += ["", "## Speed", "",
              "| op | kernel | library | geometry | device us | host us | min | p90 | n | ±% | MHz | operands | notes |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for op, kernel, geom, us, verdict, rel, tol, operands in rows:
        lines.append(f"| {chr(96)}{op}{chr(96)} | {chr(96)}{kernel}{chr(96)} | libr3 "
                     f"| {chr(96)}{geom}{chr(96)} | {us} | - | {us} | {us} | 6 | 1.0 | 1500 | {operands} | - |")
    return "\n".join(lines) + "\n" if speed_override is None else speed_override


def case(n=4, time=10.0, op="gemm_nt", verdict="ok", kernel="gemm_bf16", size=4,
         rel="1e-4", tol="1e-3", operands="16 KiB"):
    return (op, kernel, f"n={n} dtype=bf16 M={size}", str(time), verdict, rel, tol, operands)


def write_case_plan(directory, ops, count=1):
    plan = {}
    for op in ops:
        sample = directory / (op + ".expected.md")
        sample.write_text(report([case(op=op)] +
            ([case(n=8, time=20, op=op)] if count == 2 else [])))
        plan[op] = [kbench_ab.key_object(k) for k in kbench_ab.parse_report(sample)]
    path = directory / "case-plan.json"
    path.write_text(json.dumps(dict(a=plan, b=plan)))
    return path


class KbenchABTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def parse(self, rows, name="a.md"):
        file = self.dir / name
        file.write_text(report(rows), encoding="utf-8")
        return kbench_ab.parse_report(file)

    def test_identical_sides_ratio_one(self):
        a = self.parse([case(), case(n=8, time=25)], "a.md")
        b = self.parse([case(), case(n=8, time=25)], "b.md")
        result = kbench_ab.compare(a, b)
        self.assertEqual([r["ratio_b_over_a"] for r in result["cases"]], [1., 1.])
        self.assertEqual(result["summaries"]["gemm_nt"]["ratio_b_over_a"], 1.)
        self.assertFalse(result["only_a"])
        self.assertFalse(result["only_b"])
        self.assertEqual(result["cases"][0]["a_margin"], 0.0009)

    def test_one_sided_rows_and_shape_step_never_mixed(self):
        a = self.parse([case(), case(n=8)], "a.md")
        b = self.parse([case(), case(n=4, size=8)], "b.md")
        result = kbench_ab.compare(a, b)
        self.assertEqual(len(result["cases"]), 1)
        self.assertEqual(len(result["only_a"]), 1)
        self.assertEqual(len(result["only_b"]), 1)
        self.assertEqual(result["only_b"][0]["step"], 8)
        self.assertEqual(result["only_a"][0]["geometry"]["n"], "8")

    def test_divergence_can_never_win_or_contribute_to_summary(self):
        a = self.parse([case()], "a.md")
        b = self.parse([case(time=1, verdict="**FAIL**", rel="0.1")], "b.md")
        result = kbench_ab.compare(a, b)
        self.assertEqual(result["cases"][0]["status"], "invalid")
        self.assertEqual(result["cases"][0]["b_margin"], -0.099)
        self.assertIsNone(result["summaries"]["gemm_nt"]["ratio_b_over_a"])
        self.assertEqual(result["summaries"]["gemm_nt"]["invalid"], 1)

    def test_noise_check_uses_measured_spread_not_constant(self):
        a = self.parse([case(time=10)], "a.md")
        b = self.parse([case(time=9.5)], "b.md")
        again = self.parse([case(time=11)], "again.md")
        result = kbench_ab.compare(a, b, again)
        self.assertEqual(result["cases"][0]["status"], "indistinguishable")
        self.assertAlmostEqual(result["cases"][0]["noise_log_spread"], math.log(1.1))
        self.assertEqual(kbench_ab.compare(a, b)["cases"][0]["status"], "B faster")
        missing_noise = self.parse([case(n=8)], "other.md")
        self.assertEqual(kbench_ab.compare(a, b, missing_noise)["cases"][0]["status"], "noise-unavailable")

    def test_timing_only_is_unverified_not_correct(self):
        a = self.parse([case(verdict="timed", rel="-")], "a.md")
        b = self.parse([case(time=5, verdict="timed", rel="-")], "b.md")
        result = kbench_ab.compare(a, b)
        self.assertEqual(result["cases"][0]["status"], "unverified")
        self.assertIsNone(result["cases"][0]["a_margin"])
        self.assertEqual(result["summaries"]["gemm_nt"]["unverified"], 1)

    def test_malformed_empty_or_ambiguous_reports_rejected(self):
        path = self.dir / "bad.md"
        for bad in ("", "## Speed\n", report([case()]).replace("| 10.0 | - |", "| garbage | - |"),
                    report([case(), case()])):
            with self.subTest(bad=bad[:35]):
                path.write_text(bad, encoding="utf-8")
                with self.assertRaises(ValueError):
                    kbench_ab.parse_report(path)
        with self.assertRaises(ValueError):
            self.parse([case(time=0)], "zero.md")

    def test_graph_time_weighted_arithmetic(self):
        a = self.parse([case(n=4,time=10), case(n=8,time=20)], "a.md")
        b = self.parse([case(n=4,time=5), case(n=8,time=30)], "b.md")
        graph = self.dir / "graph.txt"
        graph.write_text("gemm_nt n=4 dtype=bf16 M=4\n"
                         "  weights blk.0.up\n"
                         "gemm_nt n=4 dtype=bf16 M=4\n"
                         "  weights blk.1.up\n"
                         "gemm_nt n=4 dtype=bf16 M=4\n"
                         "  weights blk.2.up\n"
                         "gemm_nt n=8 dtype=bf16 M=4\n"
                         "  weights blk.3.up\nselection table\n", encoding="utf-8")
        calls, missing = kbench_ab.graph_calls(graph, a, 4, 0, 3)
        self.assertFalse(missing)
        weighted = kbench_ab.compare(a, b, calls=calls)
        self.assertAlmostEqual(weighted["summaries"]["gemm_nt"]["ratio_b_over_a"], 45/50)
        self.assertEqual(weighted["summaries"]["gemm_nt"]["calls"], 4)
        equal = kbench_ab.compare(a, b)
        self.assertAlmostEqual(equal["summaries"]["gemm_nt"]["ratio_b_over_a"], 35/30)

    def test_cli_compare_outputs_markdown_and_json(self):
        a = self.dir / "a.md"
        b = self.dir / "b.md"
        a.write_text(report([case()]), encoding="utf-8")
        b.write_text(report([case(time=9)]), encoding="utf-8")
        out = self.dir / "joined"
        self.assertEqual(kbench_ab.main(["compare", str(a), str(b), "--out", str(out)]), 0)
        self.assertIn("Op-family summary", out.with_suffix(".md").read_text())
        self.assertEqual(json.loads(out.with_suffix(".json").read_text())["cases"][0]["ratio_b_over_a"], 0.9)


    def test_cli_rejects_reports_from_different_fixtures(self):
        a, b = self.dir / "a.md", self.dir / "b.md"
        a.write_text(report([case()]), encoding="utf-8")
        b.write_text(report([case()]).replace("fixture.rkb", "other.rkb"),
                     encoding="utf-8")
        out = self.dir / "unsafe"
        self.assertEqual(kbench_ab.main(["compare", str(a), str(b),
                                         "--out", str(out)]), 2)
        self.assertFalse(out.with_suffix(".md").exists())

    def runner_args(self, ops=None, repeat_a=False):
        fixture = self.dir / "fixture.rkb"
        fixture.write_text("synthetic fixture; no hardware used", encoding="utf-8")
        sides = {}
        for label in ("a", "b"):
            home = self.dir / ("home-" + label)
            (home / "bin").mkdir(parents=True, exist_ok=True)
            (home / "bin" / "rad-kbench").write_text("synthetic binary", encoding="utf-8")
            for lib in ("libr3", "libref"):
                lib_path = home / "kernels" / (lib + ".so")
                lib_path.parent.mkdir(parents=True, exist_ok=True)
                lib_path.write_text(lib + " body " + label, encoding="utf-8")
            sides[label] = dict(name=label, radiance_home=str(home),
                                kernels=["libr3", "libref"], env={"CUSTOM": label})
        sidefile = self.dir / "sides.json"
        sidefile.write_text(json.dumps(sides), encoding="utf-8")
        return argparse.Namespace(sides=sidefile, fixture=fixture, out=self.dir/"out",
                                  device="0", op=ops or ["gemm_nt", "add"],
                                  seed=23, max_cases=8, bench_warm_ms=100,
                                  bench_reps=7, bench_flush=64, repeat_a=repeat_a,
                                  timeout_s=7.25, resume=False,
                                  case_plan=write_case_plan(self.dir, ops or ["gemm_nt", "add"]))

    def report_success(self, cmd, **kwargs):
        self.assertEqual(kwargs["env"]["HIP_VISIBLE_DEVICES"], "0")
        self.assertEqual(kwargs["timeout"], 7.25)
        self.assertEqual(cmd.count("--op"), 1)
        self.assertIn("--timing-only", cmd)
        op = cmd[cmd.index("--op") + 1]
        Path(cmd[cmd.index("--report") + 1]).write_text(
            report([case(op=op)]), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    def test_run_split_per_op_progress_manifest_and_repeat_a(self):
        args = self.runner_args(repeat_a=True)
        with patch.object(kbench_ab.subprocess, "run", side_effect=self.report_success) as runner:
            self.assertEqual(kbench_ab.run_sides(args), 0)
        self.assertEqual(runner.call_count, 6)
        manifest = json.loads((args.out/"run.json").read_text())
        records = manifest["executions"]
        self.assertEqual([(r["name"], r["op"]) for r in records],
                         [("a","gemm_nt"),("a","add"),("b","gemm_nt"),("b","add"),
                          ("a.again","gemm_nt"),("a.again","add")])
        self.assertTrue(all(r["exit_code"] == 0 and r["status"] == "ok"
                            and r["wall_time_s"] >= 0 for r in records))
        self.assertTrue(all(r["env"]["CUSTOM"] == r["name"].split(".")[0]
                            for r in records))
        self.assertTrue(all(r["command"][-2] == "--report" for r in records))
        self.assertEqual(manifest["configuration"]["seed"], 23)
        self.assertEqual(manifest["configuration"]["bench_flush_mib"], 64)
        self.assertTrue((args.out/"a"/"gemm_nt.report.md").is_file())
        self.assertTrue((args.out/"a.again"/"add.report.md").is_file())
        progress = (args.out/"progress.log").read_text().splitlines()
        self.assertEqual(len(progress), 6)
        self.assertEqual([(r.split("\t")[0], r.split("\t")[1], r.split("\t")[3])
                          for r in progress],
                         [(r["name"], r["op"], "0") for r in records])
        self.assertTrue(all(float(line.split("\t")[2]) >= 0 for line in progress))

    def test_timeout_and_failure_recorded_and_following_ops_run(self):
        args = self.runner_args()
        counter = 0
        def fake(cmd, **kwargs):
            nonlocal counter
            counter += 1
            if counter == 1:
                raise subprocess.TimeoutExpired(cmd, kwargs["timeout"],
                                                output=b"partial", stderr=b"deadline")
            if counter == 2:
                return SimpleNamespace(returncode=9, stdout="", stderr="failed")
            return self.report_success(cmd, **kwargs)
        with patch.object(kbench_ab.subprocess, "run", side_effect=fake) as runner:
            self.assertEqual(kbench_ab.run_sides(args), 1)
        self.assertEqual(runner.call_count, 4)
        records = json.loads((args.out/"run.json").read_text())["executions"]
        self.assertEqual([r["status"] for r in records],
                         ["timed_out", "failed", "ok", "ok"])
        self.assertIsNone(records[0]["exit_code"])
        self.assertTrue(records[0]["timed_out"])
        self.assertEqual(records[1]["exit_code"], 9)
        self.assertEqual(records[0]["timeout_s"], 7.25)
        # Attempt logs live under the per-attempt destination, preserved.
        self.assertIn("deadline", Path(records[0]["stderr"]).read_text())
        self.assertIn("attempts/attempt-1", records[0]["stderr"])
        self.assertEqual([line.split("\t")[-1] for line in
                          (args.out/"progress.log").read_text().splitlines()],
                         ["timeout", "9", "0", "0"])

    def test_resume_skips_nonempty_and_reruns_empty_report(self):
        args = self.runner_args()
        with patch.object(kbench_ab.subprocess, "run", side_effect=self.report_success):
            self.assertEqual(kbench_ab.run_sides(args), 0)
        with self.assertRaises(ValueError):
            kbench_ab.run_sides(args)
        (args.out/"b"/"add.report.md").write_text("", encoding="utf-8")
        args.resume = True
        args.timeout_s = 11.0  # Caller may resize timeout between attempts.
        def fake(cmd, **kwargs):
            self.assertEqual(kwargs["timeout"], 11.0)
            self.assertEqual(cmd[cmd.index("--op")+1], "add")
            Path(cmd[cmd.index("--report")+1]).write_text(
                report([case(op="add")]), encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        with patch.object(kbench_ab.subprocess, "run", side_effect=fake) as runner:
            self.assertEqual(kbench_ab.run_sides(args), 0)
        self.assertEqual(runner.call_count, 1)
        manifest = json.loads((args.out/"run.json").read_text())
        self.assertEqual(len(manifest["executions"]), 5)
        self.assertEqual(len(manifest["skipped"]), 3)
        self.assertEqual(len((args.out/"progress.log").read_text().splitlines()), 5)
        args.seed = 24
        with self.assertRaisesRegex(ValueError, "differs"):
            kbench_ab.run_sides(args)

    def test_compare_merges_per_op_directories_and_lists_missing_ops(self):
        a, b = self.dir/"a", self.dir/"b"
        a.mkdir()
        b.mkdir()
        (a/"gemm_nt.report.md").write_text(report([case()]), encoding="utf-8")
        (a/"add.report.md").write_text(report([case(op="add")]), encoding="utf-8")
        (b/"gemm_nt.report.md").write_text(report([case(time=9)]), encoding="utf-8")
        prefix = self.dir/"comparison"
        self.assertEqual(kbench_ab.main(["compare", str(a), str(b),
                                         "--out", str(prefix)]), 0)
        result = json.loads(prefix.with_suffix(".json").read_text())
        self.assertEqual(result["missing_ops_a"], [])
        self.assertEqual(result["missing_ops_b"], ["add"])
        self.assertEqual(result["only_a"][0]["op"], "add")
        self.assertIn("Missing ops on B (1)", prefix.with_suffix(".md").read_text())
        # Directory and a single report can be compared together, too.
        self.assertEqual(kbench_ab.main(["compare", str(a),
                                         str(b/"gemm_nt.report.md"),
                                         "--out", str(self.dir/"mixed")]), 0)

    def test_compare_lists_op_missing_from_both_sides_using_manifest_or_arg(self):
        a, b = self.dir/"a", self.dir/"b"
        a.mkdir()
        b.mkdir()
        for folder in (a, b):
            (folder/"gemm_nt.report.md").write_text(
                report([case()]), encoding="utf-8")
        manifest = {"configuration": {
            "ops": ["gemm_nt", "add"], "sides": {
                "a": {"name": "a"}, "b": {"name": "b"}}}}
        (self.dir/"run.json").write_text(json.dumps(manifest), encoding="utf-8")
        prefix = self.dir/"bothmissing"
        self.assertEqual(kbench_ab.main([
            "compare", str(a), str(b), "--expected-op", "softmax",
            "--out", str(prefix)]), 0)
        result = json.loads(prefix.with_suffix(".json").read_text())
        self.assertEqual(result["missing_ops_a"], ["add", "softmax"])
        self.assertEqual(result["missing_ops_b"], ["add", "softmax"])

    def test_directory_fixture_check_on_every_report_and_op_filename(self):
        a, b = self.dir/"a", self.dir/"b"
        a.mkdir()
        b.mkdir()
        (a/"gemm_nt.report.md").write_text(report([case()]), encoding="utf-8")
        (a/"add.report.md").write_text(
            report([case(op="add")]).replace("fixture.rkb", "other.rkb"),
            encoding="utf-8")
        (b/"gemm_nt.report.md").write_text(report([case()]), encoding="utf-8")
        out = self.dir/"badfixture"
        self.assertEqual(kbench_ab.main(["compare", str(a), str(b),
                                         "--out", str(out)]), 2)
        self.assertFalse(out.with_suffix(".json").exists())
        (a/"add.report.md").write_text(report([case()]), encoding="utf-8")
        self.assertEqual(kbench_ab.main(["compare", str(a), str(b),
                                         "--out", str(out)]), 2)

    def test_probe_executes_one_side_one_op_max_cases_one_and_prints_rows(self):
        args = self.runner_args()
        def fake(cmd, **kwargs):
            self.assertEqual(cmd.count("--op"), 1)
            self.assertEqual(cmd[cmd.index("--op") + 1], "gemm_nt")
            self.assertEqual(cmd[cmd.index("--max-cases") + 1], "1")
            self.assertEqual(kwargs["timeout"], 7.25)
            Path(cmd[cmd.index("--report") + 1]).write_text(
                report([case(), case(n=8)]), encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        cli = ["probe", "--sides", str(args.sides), "--fixture", str(args.fixture),
               "--out", str(args.out), "--device", "0", "--timeout-s", "7.25",
               "--side", "a", "--op", "gemm_nt"]
        printed = StringIO()
        with patch.object(kbench_ab.subprocess, "run", side_effect=fake) as runner:
            with redirect_stdout(printed):
                self.assertEqual(kbench_ab.main(cli), 0)
        self.assertEqual(runner.call_count, 1)
        self.assertIn("2 Speed rows", printed.getvalue())
        self.assertIn(" s,", printed.getvalue())
        self.assertEqual(len(json.loads((args.out/"run.json").read_text())["executions"]), 1)
        self.assertEqual(len((args.out/"progress.log").read_text().splitlines()), 1)

    def test_checked_failure_without_speed_is_not_silently_dropped(self):
        first = case()
        failing = case(n=8, verdict="**FAIL**", rel="0.2")
        text = report([first, failing])
        # A checked failure is not timed by upstream; keep Correctness row.
        line = next(line for line in text.splitlines() if line.startswith("| ") and
                    "n=8 dtype=bf16" in line and "| 10.0 | - |" in line)
        path = self.dir / "checked.md"
        path.write_text(text.replace(line + "\n", ""), encoding="utf-8")
        cases = kbench_ab.parse_report(path)
        self.assertEqual(len(cases), 2)
        missing = [r for r in cases.values() if r["us"] is None]
        self.assertEqual(len(missing), 1)
        self.assertEqual(missing[0]["verdict"], "FAIL")



# ---------------------------------------------------------------------------
# H01: v2 side resolver (v1 compatibility unchanged) and digests.
# H02: logical cell mapping and cells.json schema.
#

def make_home(root, label, libraries=("libr4d", "libref")):
    home = root / ("home-" + label)
    (home / "bin").mkdir(parents=True)
    (home / "kernels").mkdir()
    (home / "bin" / "rad-kbench").write_text("synthetic rad-kbench " + label, encoding="utf-8")
    for lib in libraries:
        (home / "kernels" / (lib + ".so")).write_text(lib + " body " + label, encoding="utf-8")
    return home


def v1_home(root, label, libraries=("libr3",)):
    home = root / ("home-" + label)
    (home / "bin").mkdir(parents=True, exist_ok=True)
    (home / "bin" / "rad-kbench").write_text("synthetic binary " + label, encoding="utf-8")
    for lib in libraries:
        lib_path = home / "kernels" / (lib + ".so")
        lib_path.parent.mkdir(parents=True, exist_ok=True)
        lib_path.write_text(lib + " body " + label, encoding="utf-8")
    return home


def v2_side_library(label, home, libraries=("libr4d", "libref"), abi="gfx1100",
                    **extra):
    side = dict(kind="rad-kbench-library", name=label, home=str(home),
                libraries=list(libraries), abi=abi, sdk="rocm-test",
                compiler="clang-test", toolchain="host-fixture", source_digest="de" * 32)
    side.update(extra)
    return side


def v2_file(dir_, sides, name="sides-v2.json"):
    path = dir_ / name
    path.write_text(json.dumps(dict(version=2, sides=sides)), encoding="utf-8")
    return path


class KbenchABV2SidesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.home_a = make_home(self.dir, "a")
        self.home_b = make_home(self.dir, "b")

    def resolve(self, sides, name="s.json"):
        return kbench_ab.resolve_sides_v2(v2_file(self.dir, sides, name))

    def expect(self, sides, code, name="bad.json"):
        with self.assertRaisesRegex(kbench_ab.SidesError, code):
            self.resolve(sides, name)

    def good_b(self):
        return v2_side_library("cand", self.home_b)

    def test_library_side_identity_is_complete_and_stable(self):
        first = self.resolve({"a": v2_side_library("base", self.home_a),
                              "b": self.good_b()})
        second = self.resolve({"a": v2_side_library("base", self.home_a),
                               "b": self.good_b()}, "again.json")
        self.assertEqual(first, second)
        libs = first["a"]["libraries"]
        self.assertEqual([x["name"] for x in libs], ["libr4d", "libref"])
        self.assertEqual(libs[0]["sha256"],
                         kbench_ab.sha256_file(self.home_a / "kernels" / "libr4d.so"))
        self.assertEqual(first["a"]["binary_sha256"],
                         kbench_ab.sha256_file(self.home_a / "bin" / "rad-kbench"))
        # ABI and toolchain provenance are declared, not inferred.
        self.assertEqual(first["a"]["abi"], "gfx1100")
        self.assertEqual(first["a"]["toolchain"], "host-fixture")
        # Library order is part of the hierarchy identity.
        swapped = self.resolve({"a": v2_side_library("base", self.home_a,
                                                     libraries=["libref", "libr4d"]),
                                "b": self.good_b()}, "swapped.json")
        self.assertNotEqual(first["a"]["library_hierarchy_sha256"],
                            swapped["a"]["library_hierarchy_sha256"])
        self.assertNotEqual(first["a"]["side_sha256"], swapped["a"]["side_sha256"])
        # A binary outside its home is a different artifact: path-mismatch.
        outside = self.dir / "loose-rad-kbench"
        outside.write_text("not in any home", encoding="utf-8")
        self.expect({"a": v2_side_library("base", self.home_a,
                                          binary=str(outside)),
                     "b": self.good_b()}, "path-mismatch")
        # The default binary must be inside the home.
        self.assertEqual(first["a"]["binary"],
                         str((self.home_a / "bin" / "rad-kbench").resolve()))

    def test_missing_required_keys_are_named(self):
        for field in ("home", "libraries", "abi", "sdk", "compiler", "toolchain", "source_digest"):
            side = v2_side_library("base", self.home_a)
            del side[field]
            self.expect({"a": side, "b": self.good_b()}, "missing-field",
                        field + ".json")

    def test_cli_sides_validates_v2_and_keeps_v1_unchanged(self):
        path = v2_file(self.dir, {"a": v2_side_library("base", self.home_a),
                                  "b": self.good_b()})
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(kbench_ab.main(["sides", "--file", str(path)]), 0)
        identity = json.loads(out.getvalue())
        self.assertEqual(set(identity), {"a", "b"})
        self.assertEqual(identity["a"]["kind"], "rad-kbench-library")
        v1 = {"a": dict(name="base", radiance_home=str(self.home_a),
                        kernels=["libr4d", "libref"]),
              "b": dict(name="cand", radiance_home=str(self.home_b), kernels=["libr4d"])}
        v1path = self.dir / "v1.json"
        v1path.write_text(json.dumps(v1), encoding="utf-8")
        out1 = StringIO()
        with redirect_stdout(out1):
            self.assertEqual(kbench_ab.main(["sides", "--file", str(v1path)]), 0)
        self.assertEqual(json.loads(out1.getvalue())["a"]["kind"], "v1")
        self.assertEqual(kbench_ab.resolve_sides(v1path)["a"]["name"], "base")

    def test_mixed_types_invalid_and_duplicate_labels(self):
        self.expect({"a": [1], "b": self.good_b()}, "mixed-type")
        self.expect({"a": v2_side_library("base", self.home_a)}, "invalid-labels")
        self.expect({"a": v2_side_library("base", self.home_a),
                     "b": v2_side_library("base", self.home_b)}, "duplicate-label")
        self.expect({"a": None, "b": None}, "mixed-type", "null.json")
        # A side may not carry a command: arbitrary strings are refused as unknown keys.
        self.expect({"a": dict(v2_side_library("base", self.home_a),
                               command="rad-kbench --bogus"), "b": self.good_b()},
                    "unknown-key")
        # The env allowlist fires before the value-type check: 'OK' is outside
        # the radiance knob namespace, so any value for it is refused.
        self.expect({"a": dict(v2_side_library("base", self.home_a),
                               env={"OK": 3}), "b": self.good_b()}, "env-allowlist")
        self.expect({"a": dict(v2_side_library("base", self.home_a),
                               libraries=["libr4d", "libr4d"]), "b": self.good_b()},
                    "duplicate-library")
        self.expect({"a": dict(v2_side_library("base", self.home_a),
                               libraries=["libr4d", "nope"]), "b": self.good_b()},
                    "library-missing")

    def test_env_path_and_abi_mismatches_are_named(self):
        self.expect({"a": v2_side_library("base", self.home_a,
                                          env={"HIP_VISIBLE_DEVICES": "0"}),
                     "b": self.good_b()}, "env-mismatch")
        # The v2 env is an allowlist: LD_PRELOAD and unrelated variables are
        # refused even with well-typed values.
        self.expect({"a": v2_side_library("base", self.home_a,
                                          env={"LD_PRELOAD": "/evil/lib.so"}),
                     "b": self.good_b()}, "env-allowlist")
        self.expect({"a": v2_side_library("base", self.home_a,
                                          env={"PATH": "/usr/bin"}),
                     "b": self.good_b()}, "env-allowlist", "path.json")
        # The radiance knob namespace is allowed.
        identity = self.resolve(
            {"a": v2_side_library("base", self.home_a,
                                  env={"RAD_BENCH_LIB": "libr4d",
                                       "GPU_MAX_HW_QUEUES": "8"}),
             "b": self.good_b()}, "envok.json")
        self.assertEqual(identity["a"]["env"], {"RAD_BENCH_LIB": "libr4d",
                                                "GPU_MAX_HW_QUEUES": "8"})
        self.expect({"a": v2_side_library("base", self.home_a / "nope"),
                     "b": self.good_b()}, "path-missing")
        self.expect({"a": v2_side_library("base", self.home_a, binary=str(self.home_a / "x")),
                     "b": self.good_b()}, "path-missing")
        self.expect({"a": v2_side_library("base", self.home_a, abi="gfx1030"),
                     "b": self.good_b()}, "abi-mismatch")

    def owner_side(self, label, plan_overrides=None, receipt_overrides=None,
                   side_overrides=None, binary_bytes=None):
        """A host fixture produced through the build owner's own identity API.

        The receipt carries the owner's metadata shape: the PLANNED
        build_plan_id plus the EFFECTIVE build_id computed by
        builds.effective_build_id from effective_configure, and the binary
        hash. The side's build id is the effective one; home follows the
        owner's work_root/builds/<slice>/<plan-id> layout.
        """
        builds = kbench_ab.builds
        plan_kwargs = dict(source_slice_id="slice-" + label, phase="kbench",
                           platform="gfx1100", targets=["rad-kbench"])
        plan_kwargs.update(plan_overrides or {})
        plan = builds.BuildPlan(**plan_kwargs)
        work_root = self.dir / ("workroot-" + label)
        home = work_root / "builds" / plan.source_slice_id / plan.build_plan_id
        (home / "bin").mkdir(parents=True)
        (home / "kernels").mkdir()
        binary = home / "bin" / "rad-kbench"
        binary.write_bytes(binary_bytes or ("owner binary " + label).encode("utf-8"))
        for library in ("libr4d", "libref"):
            (home / "kernels" / (library + ".so")).write_bytes(library.encode())
        configure = {"CMAKE_BUILD_TYPE": "Release", "RAD_TARGET": "gfx1100"}
        build_id = builds.effective_build_id(configure)
        receipt = dict(source_slice_id=plan.source_slice_id,
                       build_plan_id=plan.build_plan_id,
                       effective_configure=configure,
                       build_id=build_id,
                       binary_hash=builds.binary_hash(binary), toolchain="host-fixture")
        receipt.update(receipt_overrides or {})
        receipt_path = self.dir / ("owner-receipt-" + label + ".json")
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
        side = dict(kind="build-id", name=label, build_id=build_id,
                    receipt=str(receipt_path), plan=plan_kwargs,
                    work_root=str(work_root), abi="gfx1100", toolchain="host-fixture",
                    sdk="rocm-test", compiler="clang-test", source_digest="de" * 32,
                    libraries=["libr4d", "libref"])
        side.update(side_overrides or {})
        return side, build_id, home

    def test_build_id_side_resolves_through_owner(self):
        builds = kbench_ab.builds
        side_a, build_id_a, home_a = self.owner_side("a")
        side_b, _, _ = self.owner_side("b")
        first = self.resolve({"a": side_a, "b": side_b}, "owner.json")
        self.assertEqual(first["a"]["build_id"], build_id_a)
        self.assertEqual(first["a"]["build_plan_id"], builds.BuildPlan(
            source_slice_id="slice-a", phase="kbench", platform="gfx1100",
            targets=("rad-kbench",)).build_plan_id)
        self.assertEqual(len(first["a"]["receipt_sha256"]), 64)
        self.assertEqual(first["a"]["abi"], "gfx1100")
        self.assertEqual(first["a"]["binary"], str(home_a / "bin" / "rad-kbench"))
        self.assertEqual(first["a"]["binary_sha256"],
                         kbench_ab.sha256_file(home_a / "bin" / "rad-kbench"))
        before = first["a"]["side_sha256"]
        self.assertEqual(len(first["a"]["libraries"]), 2)
        (home_a / "kernels/libr4d.so").write_bytes(b"changed library")
        after = self.resolve({"a": side_a, "b": side_b}, "owner-after.json")
        self.assertNotEqual(before, after["a"]["side_sha256"])
        # The side's build id must be the EFFECTIVE id, not a free label.
        self.expect({"a": dict(side_a, build_id="0f" * 32), "b": side_b},
                    "build-id-mismatch", "bad-effective.json")
        # Receipt whose effective_configure no longer recomputes to build_id.
        side_bad, _, _ = self.owner_side("c", receipt_overrides={
            "effective_configure": {"CMAKE_BUILD_TYPE": "Debug"}})
        self.expect({"a": side_bad, "b": side_b}, "owner-rejected",
                    "bad-configure.json")
        # Planned id mismatch: the receipt's build_plan_id differs from the
        # side's declared plan (the planned/effective distinction the owner
        # checks separately from the effective id).
        other_plan = builds.BuildPlan(source_slice_id="slice-d", phase="kbench",
                                      platform="gfx1100", targets=("wrong",))
        side_plan, _, _ = self.owner_side("d", receipt_overrides={
            "build_plan_id": other_plan.build_plan_id})
        self.expect({"a": side_plan, "b": side_b}, "owner-rejected",
                    "bad-plan.json")
        # The binary changed after the receipt was written.
        side_swap, _, home_swap = self.owner_side("e")
        (home_swap / "bin" / "rad-kbench").write_bytes(b"tampered after receipt")
        self.expect({"a": side_swap, "b": side_b}, "owner-rejected",
                    "bad-binary.json")
        # A declared toolchain expectation the receipt cannot satisfy.
        side_tc, _, _ = self.owner_side("f", side_overrides={"toolchain": "clang-19"})
        self.expect({"a": side_tc, "b": side_b}, "owner-rejected",
                    "bad-toolchain.json")
        # Cross-side ABI: a build side against a native-library side.
        self.expect({"a": dict(side_a, abi="gfx1030"), "b": self.good_b()},
                    "abi-mismatch", "owner-abi.json")
        # The owner receipt shape is checked, not assumed: a legacy synthetic
        # receipt (home/abi/libraries) is refused as incomplete.
        legacy = self.dir / "legacy-receipt.json"
        legacy.write_text(json.dumps(dict(build_id="x", home=str(self.home_a),
                                          abi="gfx1100", libraries=["libr4d"])),
                          encoding="utf-8")
        self.expect({"a": dict(side_a, receipt=str(legacy)), "b": side_b},
                    "receipt-incomplete", "legacy-receipt.json")

    def test_legacy_harness_side_and_bad_digest(self):
        binary = self.dir / "legacy-lane-bench"
        binary.write_text("legacy harness binary", encoding="utf-8")
        side = dict(kind="legacy-lane-harness", name="tail", binary=str(binary),
                    source_digest="ab" * 32, variant="w4h2", arch="gfx1030")
        # The legacy ISA declaration is its ABI for the cross-side check.
        identity = self.resolve({"a": v2_side_library("base", self.home_a,
                                                      abi="gfx1030"), "b": side},
                                "legacy.json")
        self.assertEqual(identity["b"]["variant"], "w4h2")
        self.assertEqual(identity["b"]["arch"], "gfx1030")
        self.assertEqual(identity["b"]["abi"], "gfx1030")
        self.assertEqual(identity["b"]["libraries"], [])
        bad = dict(side, source_digest="zz")
        with self.assertRaisesRegex(kbench_ab.SidesError, "bad-digest"):
            self.resolve({"a": v2_side_library("base", self.home_a,
                                               abi="gfx1030"), "b": bad},
                         "bad-digest.json")
        # A missing required key is a named SidesError before any indexing.
        no_variant = dict(side); del no_variant["variant"]
        self.expect({"a": v2_side_library("base", self.home_a,
                                          abi="gfx1030"), "b": no_variant},
                    "missing-field", "no-variant.json")
        # ISA mismatch between a native library and the legacy harness.
        self.expect({"a": v2_side_library("base", self.home_a), "b": side},
                    "abi-mismatch", "isa.json")


def make_cell(**overrides):
    cell = dict(op="moe_gemm_q", projection="gate_up", phase="decode", arch="gfx1100",
                role="helper", tokens=8, top_k=8, n_expert=128, dtype="w4nl64a8h",
                a_order="token", parts=2, comparator="same-format", operand_shape="M8K48N256",
                sides=dict(a=dict(domain="native", implementation="moe_gemm_w4a8",
                                  declared_dtype="w4nl64a8h", declared_a_order="token"),
                           b=dict(domain="legacy", implementation="lane_moe_gemv_w4h2",
                                  declared_dtype="w4nl64a8h", declared_a_order="token",
                                  layout_transform="legacy-token-placement")))
    cell.update(overrides)
    for side in cell["sides"].values():
        side.setdefault("operand_shape", cell["operand_shape"])
        side.setdefault("strides", "row-major")
        side.setdefault("activation_contract", "fixture-activation-v1")
    return cell


def make_down_cell():
    return make_cell(projection="down", a_order="sorted",
                     sides=dict(a=dict(domain="native", implementation="moe_gemm_w4a8_sorted",
                                       declared_dtype="w4nl64a8h", declared_a_order="sorted"),
                                b=dict(domain="legacy", implementation="lane_moe_gemv_w4h2_sorted",
                                       declared_dtype="w4nl64a8h", declared_a_order="sorted")))


def cells_file(dir_, cells, name="cells.json"):
    path = dir_ / name
    path.write_text(json.dumps(dict(version=1, cells=cells)), encoding="utf-8")
    return path


class KbenchABCellsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def expect(self, cells, code, name="x.json"):
        with self.assertRaisesRegex(kbench_ab.CellsError, code):
            kbench_ab.load_cells(cells_file(self.dir, cells, name))

    def test_valid_cells_get_stable_distinct_semantic_ids(self):
        first = kbench_ab.load_cells(cells_file(self.dir, [make_cell()]))
        second = kbench_ab.load_cells(cells_file(self.dir, [make_cell()], "c2.json"))
        self.assertEqual(first[0]["cell_id"], second[0]["cell_id"])
        self.assertEqual(len(first[0]["cell_id"]), 16)
        self.assertNotEqual(first[0]["cell_id"],
                            kbench_ab.load_cells(cells_file(self.dir, [make_down_cell()], "c3.json"))[0]["cell_id"])
        # The id is semantic: a different side implementation does not change it.
        renamed = make_cell(sides=dict(a=dict(first[0]["sides"]["a"],
                                              implementation="moe_gemm_w4a8_renamed"),
                                       b=first[0]["sides"]["b"]))
        self.assertEqual(kbench_ab.load_cells(cells_file(self.dir, [renamed], "c4.json"))[0]["cell_id"],
                         first[0]["cell_id"])

    def test_operand_geometry_is_logical_identity_and_allows_kernel_reuse(self):
        first = make_cell(operand_shape="M8K48N256")
        second = make_cell(operand_shape="M8K96N256")
        loaded = kbench_ab.load_cells(cells_file(self.dir, [first, second], "shapes.json"))
        self.assertEqual(len(loaded), 2)
        self.assertNotEqual(loaded[0]["cell_id"], loaded[1]["cell_id"])
        missing = make_cell()
        del missing["operand_shape"]
        self.expect([missing], "missing-field", "no-shape.json")
        for field in ("operand_shape", "strides", "activation_contract"):
            missing = make_cell()
            del missing["sides"]["a"][field]
            self.expect([missing], "missing-field", "missing-physical-" + field + ".json")

    def test_duplicate_cell_semantics_rejected(self):
        self.expect([make_cell(), make_cell()], "duplicate-cell")

    def test_duplicate_map_rules(self):
        # The same concrete implementation legitimately serves a different
        # geometry (kernel reuse across token shapes): allowed.
        loaded = kbench_ab.load_cells(cells_file(self.dir,
                                                 [make_cell(), make_cell(tokens=16)],
                                                 "reuse.json"))
        self.assertEqual(len(loaded), 2)
        self.assertNotEqual(loaded[0]["cell_id"], loaded[1]["cell_id"])
        # The same concrete case pooled into two logical cells (a different
        # comparator/boundary on the identical row) is refused by name.
        base_a = make_cell()["sides"]["a"]
        base_b = make_cell()["sides"]["b"]
        chain = make_cell(comparator="cross-format-chain", boundary_dtype="bf16",
                          sides=dict(a=dict(base_a, layout_transform="native-to-bf16"),
                                     b=dict(base_b)))
        self.expect([make_cell(), chain], "duplicate-map.*lane_moe_gemv_w4h2")

    def test_incompatible_physical_operands_rejected(self):
        base_a = make_cell()["sides"]["a"]
        base_b = make_cell()["sides"]["b"]
        # Both sides declare a physical shape: they must agree on the cell.
        self.expect([make_cell(sides=dict(a=dict(base_a, operand_shape="M8K48N256"),
                                          b=dict(base_b, operand_shape="M16K48N256")))],
                    "incompatible-operands")
        loaded = kbench_ab.load_cells(cells_file(self.dir, [make_cell(sides=dict(
            a=dict(base_a, operand_shape="M8K48N256",
                   activation_contract="bf16-act"),
            b=dict(base_b, operand_shape="M8K48N256",
                   activation_contract="bf16-act", strides="row-major")))],
            "phys.json"))
        self.assertEqual(loaded[0]["sides"]["a"]["operand_shape"], "M8K48N256")
        self.assertEqual(loaded[0]["sides"]["b"]["strides"], "row-major")
        self.assertEqual(loaded[0]["sides"]["b"].get("activation_contract"),
                         "bf16-act")
        self.assertEqual(loaded[0]["expected_refusals"], [])
        with_refusal = kbench_ab.load_cells(cells_file(self.dir, [dict(
            make_cell(), expected_refusals=["K128-out-of-range"])], "ref.json"))
        self.assertEqual(with_refusal[0]["expected_refusals"],
                         ["K128-out-of-range"])

    def test_wrong_dtype_and_a_order_rejected(self):
        base_b = make_cell()["sides"]["b"]
        self.expect([make_cell(sides=dict(
            a=dict(domain="native", implementation="moe_gemm_w4a8",
                   declared_dtype="w4a8", declared_a_order="token"), b=base_b))],
            "wrong-dtype")
        self.expect([make_cell(sides=dict(
            a=dict(domain="native", implementation="moe_gemm_w4a8",
                   declared_dtype="w4nl64a8h", declared_a_order="sorted"), b=base_b))],
            "wrong-a-order")
        chain = make_cell(comparator="cross-format-chain",
                          sides=dict(a=dict(domain="native", implementation="moe_gemm_w4a8i8",
                                            declared_dtype="w4nl64a8i8h", declared_a_order="token"),
                                     b=dict(domain="legacy", implementation="lane_moe_gemv_w4h2",
                                            declared_dtype="w4nl64a8h", declared_a_order="token")))
        self.expect([chain], "missing-boundary")
        # A side that differs from the cell domain (the i8 native dtype) must
        # name the token/sorted-or-dtype transform that binds it to the cell.
        self.expect([dict(chain, boundary_dtype="bf16")], "missing-transform")
        chain = dict(chain, boundary_dtype="bf16",
                     sides=dict(a=dict(chain["sides"]["a"],
                                       layout_transform="native-i8-to-bf16"),
                                b=chain["sides"]["b"]))
        loaded = kbench_ab.load_cells(cells_file(self.dir, [chain], "chain.json"))
        self.assertEqual(loaded[0]["boundary_dtype"], "bf16")
        self.assertEqual(loaded[0]["sides"]["a"]["layout_transform"], "native-i8-to-bf16")
        # A boundary change changes the logical identity.
        other = kbench_ab.load_cells(cells_file(self.dir,
                                                [dict(chain, boundary_dtype="fp16")],
                                                "chain2.json"))
        self.assertNotEqual(loaded[0]["cell_id"], other[0]["cell_id"])
        self.expect([make_cell(boundary_dtype="bf16")], "unknown-key")

    def test_unknown_keys_and_bad_values_named(self):
        self.expect([make_cell(extra=1)], "unknown-key")
        self.expect([make_cell(tokens=0)], "invalid-value")
        self.expect([make_cell(top_k=129)], "invalid-value")
        self.expect([make_cell(a_order="bogus")], "invalid-value")
        self.expect([make_cell(op="has space")], "unsafe-name")
        self.expect([dict(make_cell(), comparator="other")], "invalid-value")

    def test_coverage_names_missing_and_unplanned_cases(self):
        path = cells_file(self.dir, [make_cell(), make_down_cell()])
        cells = kbench_ab.load_cells(path)
        ids = sorted(c["cell_id"] for c in cells)
        reported = [ids[0], "0123456789abcdef"]
        errors = kbench_ab.coverage_errors(cells, reported)
        self.assertEqual(len(errors), 2)
        self.assertEqual({e.code for e in errors}, {"missing-case", "unplanned-case"})
        self.assertIn(ids[1], str(next(e for e in errors if e.code == "missing-case")))
        self.assertIn("0123456789abcdef", str(next(e for e in errors if e.code == "unplanned-case")))
        cases = self.dir / "reported.json"
        cases.write_text(json.dumps(reported), encoding="utf-8")
        err = StringIO()
        with redirect_stderr(err):
            self.assertEqual(kbench_ab.main(["cells", "--file", str(path),
                                             "--report-cases", str(cases)]), 1)
        self.assertIn("missing-case", err.getvalue())
        self.assertIn("unplanned-case", err.getvalue())
        cases.write_text(json.dumps(ids), encoding="utf-8")
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(kbench_ab.main(["cells", "--file", str(path),
                                             "--report-cases", str(cases)]), 0)
        self.assertIn(ids[0], out.getvalue())
        self.assertEqual(kbench_ab.coverage_errors(cells, ids), [])


# ---------------------------------------------------------------------------
# H03: paired blocks, convergence receipt, A/A-derived bound, fail-closed
# resume. Synthetic reports only; no card, no device.
#

def block_report(path, entries, n=6, ci="1.0", verdict="ok", rel="1e-4"):
    """Pinned-format single-fixture report; entries is [(op, device_us), ...]."""
    def cell(value):
        return chr(96) + str(value) + chr(96)
    lines = ["# radiance kernel libraries", "",
             "- fixture: `fixture.rkb`, " + str(len(entries)) +
             " case(s) recorded test from `model.rad`",
             "", "## Correctness", "",
             "| op | kernel | library | domain | geometry | tuned | n | verdict | rel_l2 | tol |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for op, _ in entries:
        lines.append(f"| {cell(op)} | {cell('gemm_bf16')} | libr3 | device | "
                     f"{cell('n=4 dtype=bf16 M=4')} | - | 1 | {verdict} | {rel} | 1e-3 |")
    lines += ["", "## Speed", "",
              "| op | kernel | library | geometry | device us | host us | min | p90 | n | ±% | MHz | operands | notes |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for op, us in entries:
        lines.append(f"| {cell(op)} | {cell('gemm_bf16')} | libr3 | "
                     f"{cell('n=4 dtype=bf16 M=4')} | {us} | - | {us} | {us} | "
                     f"{n} | {ci} | 1500 | 16 KiB | - |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class KbenchABH03Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def report(self, name, us, op="gemm_nt", n=6, ci="1.0",
               verdict="ok", rel="1e-4"):
        return block_report(self.dir / name, [(op, us)], n=n, ci=ci,
                            verdict=verdict, rel=rel)

    def aa_cmd(self, paths, out, quantile="0.5", confidence="0.9",
               drift_alpha="0.2", seed=0, iterations=300, max_x_log="1.0",
               side=None, device="0"):
        self.scope_file(paths[0])
        argv = ["aa", "--order", "AA", "--quantile", quantile,
                "--confidence", confidence, "--drift-alpha", drift_alpha,
                "--seed", str(seed), "--iterations", str(iterations),
                "--max-x-log", max_x_log,
                "--side", side or self.SIDE, "--device", device,
                "--scope", str(self.scope_file()),
                "--out", str(out)]
        for path in paths:
            argv += ["--a-report", str(path)]
        return kbench_ab.main(argv)

    def abba_cmd(self, cal, out, a_reports, b_reports, order="ABBA",
                 side=None, device="0"):
        argv = ["abba", "--calibration", str(cal), "--order", order,
                "--side", side or self.SIDE, "--device", device,
                "--scope", str(self.scope_file()),
                "--out", str(out)]
        for path in a_reports:
            argv += ["--a-report", str(path)]
        for path in b_reports:
            argv += ["--b-report", str(path)]
        return kbench_ab.main(argv)

    def scope_file(self, report_path=None):
        path = self.dir / "scope.json"
        if not path.exists():
            path.write_text(json.dumps(dict(fixture_sha256="cd" * 32,
                cache_policy="cold-rotation", thermal_policy="steady",
                power_policy="stock", device_bdf="0000:03:00.0",
                required_cases=[kbench_ab.key_object(k) for k in
                    kbench_ab.parse_report(report_path)])))
        return path

    SIDE = "ab" * 32

    def first_case(self, artifact):
        return list(json.loads(Path(artifact).read_text(encoding="utf-8"))["cases"].values())[0]

    def test_registered_scope_and_calibration_statistics_are_checked(self):
        paths = [self.report(f"scope{i}.md", "10") for i in range(8)]
        cal = self.dir / "scoped-cal.json"
        self.assertEqual(self.aa_cmd(paths, cal), 0)
        original = json.loads(cal.read_text())
        key = next(iter(original["cases"]))
        a = paths[:4]
        b = paths[4:]
        for field, value in (("fixture_sha256", "ef" * 32),
                             ("cache_policy", "warm"),
                             ("thermal_policy", "warming"),
                             ("power_policy", "efficient"),
                             ("device_bdf", "0000:04:00.0")):
            with self.subTest(scope=field):
                scope_path = self.scope_file()
                original_scope = scope_path.read_text()
                scope = json.loads(original_scope)
                scope[field] = value
                scope_path.write_text(json.dumps(scope))
                with redirect_stderr(StringIO()) as err:
                    self.assertEqual(self.abba_cmd(cal, self.dir / "v.json", a, b), 2)
                self.assertIn("scope differs", err.getvalue())
                scope_path.write_text(original_scope)
        partial = json.loads(self.scope_file().read_text())
        partial["required_cases"][0]["op"] = "missing-required-op"
        scope_path = self.scope_file()
        original_scope = scope_path.read_text()
        scope_path.write_text(json.dumps(partial))
        with redirect_stderr(StringIO()) as err:
            self.assertEqual(self.abba_cmd(cal, self.dir / "v.json", a, b), 2)
        self.assertIn("required cases", err.getvalue())
        scope_path.write_text(original_scope)
        for field, value in (("method", "unknown"), ("x_log_rank", 1),
                             ("coverage_achieved", .1), ("n", 3)):
            with self.subTest(statistic=field):
                mutated = json.loads(json.dumps(original))
                mutated["cases"][key][field] = value
                cal.write_text(json.dumps(mutated))
                with redirect_stderr(StringIO()):
                    self.assertEqual(self.abba_cmd(cal, self.dir / "v.json", a, b), 2)
        mutated = json.loads(json.dumps(original))
        mutated["familywise"].update(cells=2, per_cell_confidence=.95)
        cal.write_text(json.dumps(mutated))
        with redirect_stderr(StringIO()) as err:
            self.assertEqual(self.abba_cmd(cal, self.dir / "v.json", a, b), 2)
        self.assertIn("cell count", err.getvalue())

    def test_block_windows_pairing_and_rejects(self):
        self.assertEqual(kbench_ab.block_windows("BA", [20.0, 10.0]),
                         [[math.log(2.0)]])
        self.assertEqual(kbench_ab.block_windows("BAAB", [20.0, 10.0, 10.0, 20.0]),
                         [[math.log(2.0), math.log(2.0)]])
        self.assertEqual(kbench_ab.block_windows("ABBA", [10.0, 20.0, 20.0, 10.0]),
                         [[math.log(2.0), math.log(2.0)]])
        self.assertEqual(
            kbench_ab.block_windows("ABBA",
                                    [10.0, 20.0, 20.0, 10.0, 10.0, 30.0, 30.0, 10.0]),
            [[math.log(2.0), math.log(2.0)], [math.log(3.0), math.log(3.0)]])
        for bad in ("AABB", "ABBB", "A", ""):
            with self.assertRaises(ValueError):
                kbench_ab.block_windows(bad, [1.0, 1.0, 1.0, 1.0])
        with self.assertRaises(ValueError):
            kbench_ab.block_windows("ABBA", [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            kbench_ab.block_windows("AA", [1.0, 0.0])

    def test_convergence_receipt_records_raw_and_flags(self):
        path = self.report("r.md", "10.5")
        receipt = kbench_ab.convergence_receipt(path)
        self.assertTrue(receipt["all_converged"])
        c = receipt["cases"][0]
        self.assertEqual((c["n"], c["ci"], c["us"], c["converged"]), (6, 1.0, 10.5, True))
        self.assertEqual(receipt["report_sha256"], kbench_ab.sha256_file(path))
        self.assertEqual(kbench_ab.main(["receipt", "--report", str(path),
                                         "--out", str(self.dir / "rc.json")]), 0)
        self.assertEqual(json.loads((self.dir / "rc.json").read_text())["cases"][0]["us"],
                         10.5)
        for kwargs in (dict(ci="-"), dict(n=1)):
            bad = self.report("bad.md", "10.5", **kwargs)
            flagged = kbench_ab.convergence_receipt(bad)
            self.assertFalse(flagged["all_converged"])
            self.assertFalse(flagged["cases"][0]["converged"])

    def test_convergence_requires_the_pinned_timer_policy(self):
        # r14 probe: n=20, ci=99 (a capped native timer) used to report
        # all_converged=true. Under the pinned policy (kMinReps=6, kCiPct=1.0)
        # only the precision stop converges.
        capped = self.report("capped.md", "10.5", n=20, ci="99.0")
        receipt = kbench_ab.convergence_receipt(capped)
        self.assertFalse(receipt["all_converged"])
        c = receipt["cases"][0]
        self.assertFalse(c["converged"])
        self.assertIn("capped", c["reason"])
        short = self.report("short.md", "10.5", n=5, ci="0.5")
        flagged = kbench_ab.convergence_receipt(short)
        self.assertFalse(flagged["cases"][0]["converged"])
        self.assertIn("minimum reps", flagged["cases"][0]["reason"])
        with self.assertRaisesRegex(ValueError, "capped interval"):
            kbench_ab._parsed_block_reports([capped])
        # The FULL parsed case set is in the receipt: a correctness-only
        # failed row is present with a named reason, never invisible.
        first = case()
        failing = case(n=8, verdict="**FAIL**", rel="0.2")
        text = report([first, failing])
        line = next(line for line in text.splitlines() if line.startswith("| ") and
                    "n=8 dtype=bf16" in line and "| 10.0 | - |" in line)
        path = self.dir / "checked.md"
        path.write_text(text.replace(line + "\n", ""), encoding="utf-8")
        receipt = kbench_ab.convergence_receipt(path)
        self.assertEqual(len(receipt["cases"]), 2)
        self.assertFalse(receipt["all_converged"])
        failed = [c for c in receipt["cases"] if c["verdict"] == "FAIL"][0]
        self.assertFalse(failed["converged"])
        self.assertIn("no device time", failed["reason"])
        self.assertIsNone(failed["us"])
        checked = [c for c in receipt["cases"] if c["verdict"] == "ok"][0]
        self.assertTrue(checked["converged"])
        self.assertEqual(checked["margin"], 0.0009)

    def test_unchecked_rows_are_unverified_not_comparable(self):
        # Timing may converge while correctness is only 'timed': the
        # comparison is gated on an exact checked (ok) receipt per side, so
        # the case is unverified and the run inconclusive.
        aa_paths = [self.report(f"uc{i}.md", "10.0") for i in range(4)]
        cal = self.dir / "cal.json"
        self.assertEqual(self.aa_cmd(aa_paths, cal), 0)
        a_timed = [self.report(f"at{i}.md", "10.0", verdict="timed", rel="-")
                   for i in range(2)]
        b_ok = [self.report(f"bo{i}.md", "10.0") for i in range(2)]
        self.assertEqual(self.abba_cmd(cal, self.dir / "uv.json", a_timed, b_ok), 0)
        result = json.loads((self.dir / "uv.json").read_text(encoding="utf-8"))
        v = result["cases"][0]["verdict"]
        self.assertEqual(v["status"], "unverified")
        self.assertIn('["timed"]', v["reason"])
        self.assertEqual(result["cases"][0]["a_verdicts"], ["timed", "timed"])
        self.assertEqual(result["overall"], "inconclusive")

    def test_familywise_bonferroni_is_registered_and_applied(self):
        # Two required cells: the per-cell coverage is 1-(1-C)/2 = 0.95 for a
        # registered C=0.9, frozen into the calibration and consumed by abba.
        aa_paths = [block_report(self.dir / f"fc{i}.md",
                                 [("gemm_nt", "10.0"), ("add", "10.0")])
                    for i in range(10)]  # 5 AA blocks: rank 5 supports .95
        cal = self.dir / "cal.json"
        self.assertEqual(self.aa_cmd(aa_paths, cal, confidence="0.9"), 0)
        data = json.loads(cal.read_text(encoding="utf-8"))
        self.assertEqual(data["familywise"]["method"], "bonferroni")
        self.assertEqual(data["familywise"]["cells"], 2)
        self.assertAlmostEqual(data["familywise"]["per_cell_confidence"], 0.95)
        for receipt in data["cases"].values():
            self.assertAlmostEqual(receipt["confidence"], 0.95)
            self.assertEqual(receipt["status"], "ok")
        a_reports = [block_report(self.dir / f"fa{i}.md",
                                  [("gemm_nt", "10.0"), ("add", "10.0")])
                     for i in range(4)]
        b_reports = [block_report(self.dir / f"fb{i}.md",
                                  [("gemm_nt", "10.0"), ("add", "10.0")])
                     for i in range(4)]
        self.assertEqual(self.abba_cmd(cal, self.dir / "fc.json",
                                       a_reports, b_reports), 0)
        result = json.loads((self.dir / "fc.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(result["confidence"], 0.95)
        self.assertEqual(result["registered_confidence"], 0.9)
        self.assertEqual(result["overall"], "decided")
        self.assertEqual(len(result["cases"]), 2)
        # A calibration whose familywise policy does not recompute is refused.
        data["familywise"]["per_cell_confidence"] = 0.9
        bad_cal = self.dir / "cal-bad.json"
        bad_cal.write_text(json.dumps(data), encoding="utf-8")
        err = StringIO()
        with redirect_stderr(err):
            self.assertEqual(self.abba_cmd(bad_cal, self.dir / "fcb.json",
                                           a_reports, b_reports), 2)
        self.assertIn("does not recompute", err.getvalue())

    def test_aa_flat_bound_and_abba_verdicts(self):
        # AA pairs two reports per block: 8 reports = 4 blocks = n=4.
        aa_paths = [self.report(f"aa{i}.md", "10.0") for i in range(8)]
        cal = self.dir / "cal.json"
        self.assertEqual(self.aa_cmd(aa_paths, cal, quantile="0.5"), 0)
        flat = self.first_case(cal)
        self.assertEqual(flat["status"], "ok")
        self.assertEqual(flat["n"], 4)
        self.assertEqual(flat["x_log"], 0.0)
        self.assertEqual(flat["x_log_rank"], 4)  # n=4, q=.5, C=.9: only the max supports .9

        a_reports = [self.report(f"qa{i}.md", "10.0") for i in range(4)]
        self.assertEqual(self.abba_cmd(cal, self.dir / "eq.json", a_reports,
                                       [self.report(f"qb{i}.md", "10.0") for i in range(4)]),
                         0)
        result = json.loads((self.dir / "eq.json").read_text(encoding="utf-8"))
        # Equal A/B with a zero bound: U <= x_log licenses noninferiority.
        self.assertEqual(result["cases"][0]["verdict"]["status"], "noninferior")
        self.assertEqual(result["cases"][0]["verdict"]["n_blocks"], 2)
        self.assertEqual(result["overall"], "decided")
        self.assertEqual(result["calibration_sha256"], kbench_ab.sha256_file(cal))
        self.assertEqual(result["side"], self.SIDE)
        self.assertEqual(len(result["reports_a"]), 4)
        self.assertEqual(len(result["reports_b"]), 4)
        self.assertEqual(result["familywise"]["method"], "bonferroni")
        self.assertEqual(result["familywise"]["cells"], 1)
        self.assertEqual(self.abba_cmd(cal, self.dir / "slow.json", a_reports,
                                       [self.report(f"sb{i}.md", "10.5") for i in range(4)]),
                         0)
        self.assertEqual(self.first_verdict("slow.json"), "regression")
        self.assertEqual(self.abba_cmd(cal, self.dir / "fast.json", a_reports,
                                       [self.report(f"fb{i}.md", "9.0") for i in range(4)]),
                         0)
        self.assertEqual(self.first_verdict("fast.json"), "improvement")

    def first_verdict(self, name):
        return json.loads((self.dir / name).read_text(encoding="utf-8"))["cases"][0]["verdict"]["status"]

    def test_aa_drift_is_rejected_not_averaged(self):
        paths = []
        for i in range(5):
            paths.append(self.report(f"d{i}a.md", "10.0"))
            paths.append(self.report(f"d{i}b.md", 10.0 * (1 + 0.05 * i)))
        cal = self.dir / "drift.json"
        self.assertEqual(self.aa_cmd(paths, cal, quantile="0.5",
                                     drift_alpha="0.05", seed=3,
                                     iterations=300), 0)
        drifted = self.first_case(cal)
        self.assertEqual(drifted["status"], "drift")
        self.assertIsNone(drifted["x_log"])
        # A drifted calibration produces no verdict, inconclusive overall.
        self.assertEqual(self.abba_cmd(cal, self.dir / "drift-abba.json",
                                       [self.report(f"xa{i}.md", "10.0") for i in range(2)],
                                       [self.report(f"xb{i}.md", "10.0") for i in range(2)]),
                         0)
        self.assertEqual(json.loads((self.dir / "drift-abba.json").read_text(encoding="utf-8"))
                         ["overall"], "inconclusive")

    def test_aa_common_mode_drift_is_outside_the_trend_check(self):
        # r14 design note: the drift test is on the within-pair ratio dAA.
        # Doubling BOTH A windows of every block (a common-mode baseline
        # shift, e.g. thermal) leaves every dAA at zero: the receipt is ok
        # with x_log=0. Such a bound is NOT drift-safe; the caller must
        # register chronological baseline/thermal-strata evidence before
        # claiming one. This pins the documented scope of the check.
        times = []
        for i in range(4):
            level = 10.0 * (2 ** i)
            times.append(level)
            times.append(level)
        receipt = kbench_ab.aa_calibration("AA", times, 0.5, 0.9, 0.05, 0, 300, 1.0)
        self.assertEqual(receipt["status"], "ok")
        self.assertEqual(receipt["x_log"], 0.0)
        self.assertEqual(receipt["x_log_rank"], 4)

    def test_aa_bound_is_the_exact_order_statistic_contract(self):
        # Registered contract: n=10, q=0.5, per-cell C=0.5 supports exactly
        # rank 6 (coverage P(Bin(10,.5) <= 5) = 638/1024 = 0.623046875;
        # rank 5 covers only 386/1024 < 0.5), so a single tail outlier at
        # rank 10 is EXCLUDED by the rank, not by discarding the observed
        # tail.
        paths = []
        for i in range(9):
            paths.append(self.report(f"o{i}a.md", "10.0"))
            paths.append(self.report(f"o{i}b.md", "10.1"))
        paths.append(self.report("oout-a.md", "10.0"))
        paths.append(self.report("oout-b.md", "15.0"))
        cal = self.dir / "outlier.json"
        self.assertEqual(self.aa_cmd(paths, cal, quantile="0.5", confidence="0.5",
                                     drift_alpha="0.05", seed=7, iterations=500), 0)
        receipt = self.first_case(cal)
        self.assertEqual(receipt["status"], "ok")
        self.assertEqual(receipt["x_log_rank"], 6)
        self.assertAlmostEqual(receipt["coverage_achieved"], 0.623046875)
        self.assertAlmostEqual(receipt["x_log"], abs(math.log(10.1 / 10.0)))

    def test_aa_underpowered_refuses_to_freeze(self):
        paths = [self.report(f"u{i}.md", "10.0") for i in range(4)]  # 2 AA blocks
        cal = self.dir / "under.json"
        self.assertEqual(self.aa_cmd(paths, cal, quantile="0.9"), 0)
        receipt = self.first_case(cal)
        self.assertEqual(receipt["status"], "underpowered")
        self.assertIsNone(receipt["x_log"])
        self.assertIn("tail", receipt["reason"])
        one = kbench_ab.aa_calibration("AA", [10.0, 10.0], 0.5, 0.9, 0.2, 0, 100, 0.5)
        self.assertEqual(one["status"], "underpowered")

    def test_aa_review_probe_nine_zeros_one_unit_is_underpowered_not_zero(self):
        # r14 probe: q=.9, C=.9 on nine zero AA deviations and one unit
        # deviation returned a supposed upper bound of 0. The sample maximum
        # covers the .9 quantile with probability only 1-.9**10 = .6513, so
        # no rank supports 90%: the receipt must be underpowered, not 0.
        # The unit deviation sits mid-sequence so the permutation trend test
        # cannot pre-empt the rank check.
        times = []
        for i in range(10):
            times.append(10.0)
            times.append(10.0 * math.exp(1.0 if i == 4 else 0.0))
        receipt = kbench_ab.aa_calibration("AA", times, 0.9, 0.9, 0.2, 0, 100, 1.0)
        self.assertEqual(receipt["status"], "underpowered")
        self.assertIsNone(receipt["x_log"])
        self.assertAlmostEqual(receipt["coverage_achieved"], 1 - 0.9 ** 10)
        # At a registered C the sample CAN support, the same data yields the
        # rank, not the discarded-tail zero: C=.5 supports only the maximum.
        ok = kbench_ab.aa_calibration("AA", times, 0.9, 0.5, 0.05, 0, 200, 1.0)
        self.assertEqual(ok["status"], "ok")
        self.assertEqual(ok["x_log_rank"], 10)
        self.assertAlmostEqual(ok["x_log"], 1.0)

    def test_aa_resolution_ceiling_blocks_noise_above_approved(self):
        # 10 AA blocks, q=.5, C=.5 -> rank 6; the 6th smallest |dAA| (0.4)
        # exceeds the registered ceiling, so the bound is
        # resolution-unbounded. The deviations are scattered (zero slope) so
        # the permutation trend test cannot pre-empt the bound.
        times = []
        for v in (0.4, 0.0, 0.4, 0.0, 0.0, 0.4, 0.0, 0.4, 0.4, 0.0):
            times.append(10.0)
            times.append(10.0 * math.exp(v))
        receipt = kbench_ab.aa_calibration("AA", times, 0.5, 0.5, 0.2, 0, 200, 0.1)
        self.assertEqual(receipt["status"], "resolution-unbounded")
        self.assertIsNone(receipt["x_log"])
        self.assertIn("max-x-log", receipt["reason"])

    def test_bootstrap_mean_bounds_convention_and_widening(self):
        # r14 probe data, NON-constant: the old code returned lower=0.25,
        # upper=-0.05 for C=0.9. The coverage convention gives lower <= upper
        # and a higher confidence widens both sides.
        values = [-0.2, 0.0, 0.2, 0.4]
        low90, up90 = kbench_ab._bootstrap_mean_bounds(values, 0.9, 0, 10000)
        self.assertLessEqual(low90, up90)
        self.assertLess(low90, up90)  # non-constant data: a real interval
        low95, up95 = kbench_ab._bootstrap_mean_bounds(values, 0.95, 0, 10000)
        self.assertLessEqual(low95, low90)
        self.assertGreaterEqual(up95, up90)
        self.assertGreater(up95 - low95, up90 - low90)
        # Constant data: bounds collapse to the constant, lower == upper.
        lowc, upc = kbench_ab._bootstrap_mean_bounds([0.3] * 5, 0.9, 1, 500)
        self.assertEqual(lowc, upc)
        self.assertAlmostEqual(lowc, 0.3)
        # C < 0.5 is refused: the one-sided bounds would cross.
        with self.assertRaises(ValueError):
            kbench_ab._bootstrap_mean_bounds(values, 0.25, 0, 500)

    def test_verdict_straddling_margin_is_inconclusive(self):
        # AA bound x_log = 0.06; block means {0, 0.12, 0, 0.12} give bootstrap
        # means {0, .03, .06, .09, .12} ~ Bin(4, 1/2) scaled, so the C=0.9
        # interval is [0.03, 0.09]: L <= x_log < U -> inconclusive, NOT a
        # decision (lack of significance is not equivalence).
        aa = dict(status="ok", x_log=0.06, n=10, reason=None)
        zero_block = [10.0, 10.0 * math.exp(0.12), 10.0 * math.exp(-0.12), 10.0]
        high_block = [10.0, 10.0 * math.exp(0.18), 10.0 * math.exp(0.06), 10.0]
        times = zero_block + high_block + zero_block + high_block
        verdict = kbench_ab.paired_verdict(aa, "ABBA", times, 0.9, 0, 2000)
        self.assertEqual(verdict["status"], "inconclusive")
        self.assertTrue(verdict["straddles_margin"])
        # Same bound, interval entirely above it: regression.
        verdict = kbench_ab.paired_verdict(aa, "ABBA", high_block * 4, 0.9, 0, 2000)
        self.assertEqual(verdict["status"], "regression")
        # Interval entirely below -x_log: improvement.
        low_block = [10.0, 10.0 * math.exp(-0.18), 10.0 * math.exp(-0.06), 10.0]
        verdict = kbench_ab.paired_verdict(aa, "ABBA", low_block * 4, 0.9, 0, 2000)
        self.assertEqual(verdict["status"], "improvement")
        # A non-ok calibration never decides.
        verdict = kbench_ab.paired_verdict(dict(status="drift", x_log=None,
                                                reason="d"), "ABBA", times, 0.9, 0, 100)
        self.assertEqual(verdict["status"], "drift")

    def test_calibration_compatibility_fails_closed(self):
        aa_paths = [self.report(f"c{i}.md", "10.0") for i in range(4)]
        cal = self.dir / "cal.json"
        self.assertEqual(self.aa_cmd(aa_paths, cal), 0)
        a1 = self.report("ca1.md", "10.0"); a2 = self.report("ca2.md", "10.0")
        b1 = self.report("cb1.md", "10.0"); b2 = self.report("cb2.md", "10.0")

        def abba(a_reports, b_reports, out):
            return self.abba_cmd(cal, out, a_reports, b_reports)

        self.assertEqual(abba([a1, a2], [b1, b2], self.dir / "ok.json"), 0)
        renamed = self.report("other.md", "10.0")
        renamed.write_text(renamed.read_text(encoding="utf-8")
                           .replace("fixture.rkb", "fixture2.rkb"), encoding="utf-8")
        err = StringIO()
        with redirect_stderr(err):
            self.assertEqual(abba([renamed, a2], [b1, b2], self.dir / "fx.json"), 2)
        self.assertIn("different fixtures", err.getvalue())
        a_other = [self.report("coa1.md", "10.0", op="add"),
                   self.report("coa2.md", "10.0", op="add")]
        b_other = [self.report("cob1.md", "10.0", op="add"),
                   self.report("cob2.md", "10.0", op="add")]
        err = StringIO()
        with redirect_stderr(err):
            self.assertEqual(abba(a_other, b_other, self.dir / "cc.json"), 2)
        self.assertIn("required cases", err.getvalue())
        a_two = [block_report(self.dir / f"at{i}.md",
                              [("gemm_nt", "10.0"), ("add", "10.0")]) for i in range(2)]
        b_two = [block_report(self.dir / f"bt{i}.md",
                              [("gemm_nt", "10.0"), ("sub", "10.0")]) for i in range(2)]
        err = StringIO()
        with redirect_stderr(err):
            self.assertEqual(abba(a_two, b_two, self.dir / "cx.json"), 2)
        self.assertIn("share fixture and cases", err.getvalue())
        err = StringIO()
        with redirect_stderr(err):
            self.assertEqual(abba([a1, a2, a2], [b1, b2], self.dir / "n.json"), 2)
        self.assertIn("whole number of times per A", err.getvalue())
        # Scope: a calibration is bound to the registered artifact and device.
        err = StringIO()
        with redirect_stderr(err):
            self.assertEqual(self.abba_cmd(cal, self.dir / "side.json", [a1, a2],
                                           [b1, b2], side="cd" * 32), 2)
        self.assertIn("different artifact", err.getvalue())
        err = StringIO()
        with redirect_stderr(err):
            self.assertEqual(self.abba_cmd(cal, self.dir / "dev.json", [a1, a2],
                                           [b1, b2], device="1"), 2)
        self.assertIn("different device", err.getvalue())
        # A v1 calibration (inverted convention, no scope) is refused.
        v1 = json.loads(cal.read_text(encoding="utf-8"))
        v1["version"] = 1
        cal_v1 = self.dir / "cal-v1.json"
        cal_v1.write_text(json.dumps(v1), encoding="utf-8")
        err = StringIO()
        with redirect_stderr(err):
            self.assertEqual(self.abba_cmd(cal_v1, self.dir / "v1.json", [a1, a2],
                                           [b1, b2]), 2)
        self.assertIn("version 2", err.getvalue())

    def test_abba_rejects_unequal_block_counts_by_name(self):
        aa_paths = [self.report(f"ub{i}.md", "10.0") for i in range(4)]
        cal = self.dir / "cal.json"
        self.assertEqual(self.aa_cmd(aa_paths, cal), 0)
        a4 = [self.report(f"ua{i}.md", "10.0") for i in range(4)]
        b4 = [self.report(f"ub2{i}.md", "10.0") for i in range(4)]
        b6 = b4 + [self.report(f"ub3{i}.md", "1000.0") for i in range(2)]
        # r14 probe: four A and six B reports used to be accepted for ABBA,
        # silently discarding the last B block (whose 1000us would have
        # decided). Both mismatch directions must be refused by name.
        err = StringIO()
        with redirect_stderr(err):
            self.assertEqual(self.abba_cmd(cal, self.dir / "extra.json", a4, b6), 2)
        self.assertIn("block counts differ", err.getvalue())
        self.assertIn("2 A blocks vs 3 B blocks", err.getvalue())
        err = StringIO()
        with redirect_stderr(err):
            self.assertEqual(self.abba_cmd(cal, self.dir / "missing.json", a4, b4[:2]), 2)
        self.assertIn("block counts differ", err.getvalue())
        self.assertIn("2 A blocks vs 1 B blocks", err.getvalue())
        # The check is order-independent: both mismatch directions are refused
        # for every registered AB/BA/ABBA/BAAB order, not only ABBA.
        for order in ("AB", "BA", "ABBA", "BAAB"):
            na, nb = order.count("A"), order.count("B")
            a_reports = [self.report(f"o{order}a{i}.md", "10.0") for i in range(2 * na)]
            b_reports = [self.report(f"o{order}b{i}.md", "10.0") for i in range(3 * nb)]
            err = StringIO()
            with redirect_stderr(err):
                self.assertEqual(self.abba_cmd(
                    cal, self.dir / ("extra-" + order + ".json"), a_reports,
                    b_reports, order=order), 2)
            self.assertIn("block counts differ", err.getvalue())
            self.assertIn("2 A blocks vs 3 B blocks", err.getvalue())
            err = StringIO()
            with redirect_stderr(err):
                self.assertEqual(self.abba_cmd(
                    cal, self.dir / ("missing-" + order + ".json"), a_reports,
                    [self.report(f"o{order}c{i}.md", "10.0") for i in range(nb)],
                    order=order), 2)
            self.assertIn("block counts differ", err.getvalue())
            self.assertIn("2 A blocks vs 1 B blocks", err.getvalue())
        # Equal counts still run, and the ordered report digests are recorded.
        self.assertEqual(self.abba_cmd(cal, self.dir / "equal.json", a4, b6[:4]), 0)
        result = json.loads((self.dir / "equal.json").read_text(encoding="utf-8"))
        self.assertEqual(result["reports_a"],
                         [kbench_ab.sha256_file(p) for p in a4])
        self.assertEqual(result["reports_b"],
                         [kbench_ab.sha256_file(p) for p in b6[:4]])

    def runner_args(self, count=1):
        fixture = self.dir / "fixture.rkb"
        fixture.write_text("synthetic fixture; no hardware used", encoding="utf-8")
        sides = {}
        for label in ("a", "b"):
            home = v1_home(self.dir, label)
            sides[label] = dict(name=label, radiance_home=str(home), kernels=["libr3"])
        sidefile = self.dir / "sides.json"
        sidefile.write_text(json.dumps(sides), encoding="utf-8")
        return argparse.Namespace(sides=sidefile, fixture=fixture, out=self.dir / "out",
                                  device="0", op=["gemm_nt", "add"], seed=23,
                                  max_cases=8, bench_warm_ms=100, bench_reps=7,
                                  bench_flush=64, repeat_a=False, timeout_s=7.25,
                                  resume=False,
                                  case_plan=write_case_plan(self.dir, ["gemm_nt", "add"], count))

    def test_resume_reruns_failed_nonempty_and_validates_ok(self):
        args = self.runner_args()
        state = {"fail_a_add": True}
        def fake(cmd, **kwargs):
            op = cmd[cmd.index("--op") + 1]
            report_path = Path(cmd[cmd.index("--report") + 1])
            report_path.write_text(report([case(op=op)]), encoding="utf-8")
            # Per-attempt destination: out/<side>/attempts/attempt-N/<op>.report.md
            name = report_path.parent.parent.parent.name
            if name == "a" and op == "add" and state["fail_a_add"]:
                state["fail_a_add"] = False
                return SimpleNamespace(returncode=9, stdout="", stderr="boom")
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")
        with patch.object(kbench_ab.subprocess, "run", side_effect=fake) as runner:
            self.assertEqual(kbench_ab.run_sides(args), 1)
        self.assertEqual(runner.call_count, 4)
        manifest = json.loads((args.out / "run.json").read_text(encoding="utf-8"))
        self.assertEqual([r["status"] for r in manifest["executions"]],
                         ["ok", "failed", "ok", "ok"])
        self.assertIsNone(manifest["executions"][1]["report_sha256"])
        # The failed child left a nonempty report; resume must not reuse it.
        args.resume = True
        with patch.object(kbench_ab.subprocess, "run", side_effect=fake) as runner:
            self.assertEqual(kbench_ab.run_sides(args), 0)
        self.assertEqual(runner.call_count, 1)
        manifest = json.loads((args.out / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["executions"]), 5)
        self.assertEqual(len(manifest["skipped"]), 3)
        self.assertEqual(manifest["executions"][-1]["op"], "add")
        self.assertIsNotNone(manifest["executions"][-1]["report_sha256"])
        # A mutated ok report fails the hash check and is re-run.
        (args.out / "a" / "gemm_nt.report.md").write_text("corrupted", encoding="utf-8")
        with patch.object(kbench_ab.subprocess, "run", side_effect=fake) as runner:
            self.assertEqual(kbench_ab.run_sides(args), 0)
        self.assertEqual(runner.call_count, 1)
        manifest = json.loads((args.out / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["executions"]), 6)
        self.assertEqual(manifest["executions"][-1]["op"], "gemm_nt")

    def test_expected_plan_rejects_partial_attempt_and_unplanned_reuse(self):
        args = self.runner_args(count=2)
        def partial(cmd, **kwargs):
            op = cmd[cmd.index("--op") + 1]
            Path(cmd[cmd.index("--report") + 1]).write_text(report([case(op=op)]))
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        with patch.object(kbench_ab.subprocess, "run", side_effect=partial):
            self.assertEqual(kbench_ab.run_sides(args), 1)
        manifest = json.loads((args.out / "run.json").read_text())
        self.assertTrue(all("expected cases" in r["reason"] for r in manifest["executions"]))
        self.assertFalse((args.out / "a/gemm_nt.report.md").exists())
        args.resume = True
        with patch.object(kbench_ab.subprocess, "run", side_effect=self._fake_success()):
            self.assertEqual(kbench_ab.run_sides(args), 0)
        manifest = json.loads((args.out / "run.json").read_text())
        side = kbench_ab.resolve_sides(args.sides)["a"]
        canonical = args.out / "a/gemm_nt.report.md"
        manifest["configuration"]["expected_cases"] = None
        self.assertFalse(kbench_ab._receipt_reusable(manifest, side, "gemm_nt",
                         canonical, kbench_ab.sha256_file(args.fixture)))

    def test_orphan_attempt_is_preserved_and_cannot_be_blessed(self):
        args = self.runner_args()
        orphan = args.out / "a/attempts/attempt-1/gemm_nt.report.md"
        orphan.parent.mkdir(parents=True)
        orphan.write_text(report([case()]))
        before = orphan.read_bytes()
        with patch.object(kbench_ab.subprocess, "run", return_value=
                          SimpleNamespace(returncode=0, stdout="", stderr="")):
            self.assertEqual(kbench_ab.run_sides(args), 1)
        manifest = json.loads((args.out / "run.json").read_text())
        self.assertEqual(manifest["executions"][0]["attempt"], 2)
        self.assertEqual(orphan.read_bytes(), before)
        self.assertFalse((args.out / "a/gemm_nt.report.md").exists())

    def _fake_success(self):
        def fake(cmd, **kwargs):
            op = cmd[cmd.index("--op") + 1]
            Path(cmd[cmd.index("--report") + 1]).write_text(
                report([case(op=op), case(n=8, time=20, op=op)]), encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")
        return fake

    def test_resume_refuses_changed_library_bytes(self):
        # r14 probe: libr3.so changed from old bytes to new bytes and the
        # resume used to continue with ZERO executions. The ordered library
        # digests are in the configuration, so resume is refused by name.
        args = self.runner_args(count=2)
        with patch.object(kbench_ab.subprocess, "run",
                          side_effect=self._fake_success()):
            self.assertEqual(kbench_ab.run_sides(args), 0)
        lib = self.dir / "home-a" / "kernels" / "libr3.so"
        lib.write_text("swapped library bytes", encoding="utf-8")
        args.resume = True
        with patch.object(kbench_ab.subprocess, "run",
                          side_effect=self._fake_success()) as runner:
            with self.assertRaisesRegex(ValueError, "differs"):
                kbench_ab.run_sides(args)
        self.assertEqual(runner.call_count, 0)

    def test_stale_output_after_zero_exit_is_not_blessed(self):
        # A subprocess that exits 0 without writing a report at its fresh
        # per-attempt destination must not bless the previous canonical file
        # as a new successful, reusable result.
        args = self.runner_args(count=2)
        with patch.object(kbench_ab.subprocess, "run",
                          side_effect=self._fake_success()):
            self.assertEqual(kbench_ab.run_sides(args), 0)
        manifest = json.loads((args.out / "run.json").read_text(encoding="utf-8"))
        first = manifest["executions"][0]
        stale = Path(first["attempt_report"]).read_text(encoding="utf-8")
        canonical = args.out / "a" / "gemm_nt.report.md"
        canonical.write_text("corrupted", encoding="utf-8")  # force a re-run

        def silent(cmd, **kwargs):
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        args.resume = True
        with patch.object(kbench_ab.subprocess, "run", side_effect=silent) as runner:
            self.assertEqual(kbench_ab.run_sides(args), 1)
        self.assertEqual(runner.call_count, 1)
        # The stale canonical bytes are intact: nothing was blessed over them.
        self.assertEqual(canonical.read_text(encoding="utf-8"), "corrupted")
        manifest = json.loads((args.out / "run.json").read_text(encoding="utf-8"))
        last = manifest["executions"][-1]
        self.assertEqual(last["status"], "failed")
        self.assertIn("without a new report", last["reason"])
        self.assertEqual(last["attempt"], 2)
        self.assertIn("attempts/attempt-2", last["attempt_report"])
        # The first attempt's bytes are preserved, not overwritten.
        self.assertEqual(Path(first["attempt_report"]).read_text(encoding="utf-8"),
                         stale)
        self.assertEqual(len(manifest["skipped"]), 3)

    def test_receipt_reusable_guards_are_isolated(self):
        # r14: removing the status/exit check survived the failed-child test,
        # so each guard gets an isolated probe with otherwise-valid hashes.
        args = self.runner_args(count=2)
        with patch.object(kbench_ab.subprocess, "run",
                          side_effect=self._fake_success()):
            self.assertEqual(kbench_ab.run_sides(args), 0)
        manifest = json.loads((args.out / "run.json").read_text(encoding="utf-8"))
        side = kbench_ab.resolve_sides(args.sides)["a"]
        report = args.out / "a" / "gemm_nt.report.md"
        fx = kbench_ab.sha256_file(args.fixture)
        record = manifest["executions"][0]
        self.assertEqual(len(record["cases"]), 2)  # exact coverage was recorded
        self.assertTrue(kbench_ab._receipt_reusable(manifest, side, "gemm_nt",
                                                    report, fx))

        def variant(**changes):
            rec = dict(record, **changes)
            return kbench_ab._receipt_reusable(
                dict(manifest, executions=[rec]), side, "gemm_nt", report, fx)

        self.assertFalse(variant(status="failed"))
        self.assertFalse(variant(exit_code=1))
        self.assertFalse(variant(status="ok", exit_code=1))
        self.assertFalse(variant(binary_sha256="00" * 32))
        self.assertFalse(variant(libraries=[["libr3", "11" * 32]]))
        self.assertFalse(variant(fixture_sha256="22" * 32))
        # Partial coverage: the report now parses to fewer cases than the
        # invocation recorded (any-op reuse is gone).
        self.assertFalse(variant(cases=record["cases"][:-1]))
        self.assertFalse(variant(cases=None))
        self.assertFalse(variant(cases=[]))


# ---------------------------------------------------------------------------
# Blocker 4 of the H13 pilot preparation: cross-provider aa/abba through the
# validated logical-cell mapping. Two providers, one logical cell, DIFFERENT
# physical row/dtype keys, both artifacts bound by their v2 identity digests,
# and named refusals for unmatched/unchecked data. The reports are never
# normalised: the join is exact equality against the mapping's declared rows.
# Fake reports only; no card, no device.
#

X_A_GEOM = ("M=1 N0=1280 K0=2560 N1=1280 K1=2560 parts=2 "
            "n_expert=512 top_k=10 dtype=w4nl64a8i8h")
X_B_GEOM = ("M=1 N0=1280 K0=2560 N1=1280 K1=2560 parts=2 "
            "n_expert=512 top_k=10 dtype=w4nl64a8h")


def xreport(path, rows, fixture="synthetic.rkb"):
    """Pinned-format report. rows: [(kernel, geom, us, verdict, library), ...]."""
    cell = chr(96)
    lines = ["# radiance kernel libraries", "",
             f"- fixture: `{fixture}`, {len(rows)} case(s) recorded synthetic "
             f"from `synthetic.rad`",
             "", "## Correctness", "",
             "| op | kernel | library | domain | geometry | tuned | n | verdict | rel_l2 | tol |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for kernel, geom, us, verdict, lib in rows:
        lines.append(f"| {cell}moe_gemm_q{cell} | {cell}{kernel}{cell} | {lib} "
                     f"| device | {cell}{geom}{cell} | - | 1 | {verdict} | 0 | 0.001 |")
    lines += ["", "## Speed", "",
              "| op | kernel | library | geometry | device us | host us | min | p90 | n | ±% | MHz | operands | notes |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for kernel, geom, us, verdict, lib in rows:
        lines.append(f"| {cell}moe_gemm_q{cell} | {cell}{kernel}{cell} | {lib} | "
                     f"{cell}{geom}{cell} | {us} | - | {us} | {us} | 6 | 0.1 | "
                     f"1500 | 1 MiB | - |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def xrow(impl, dtype, step=1):
    return dict(op="moe_gemm_q", kernel_family=impl,
                geometry=dict(N0="1280", K0="2560", N1="1280", K1="2560",
                              parts="2", n_expert="512", top_k="10", dtype=dtype),
                step_key="M", step=step, operands="1 MiB")


def xside(impl, dtype, transform, domain, rowdecl):
    return dict(domain=domain, implementation=impl, declared_dtype=dtype,
                declared_a_order="token", layout_transform=transform,
                operand_shape="M1N0-1280N1-1280K2560E512TK10",
                strides="token-K2560-sorted-N1280-part640",
                activation_contract="canonical-bf16-boundary-g128",
                row=rowdecl)


def xcell1(transform_a="bf16-had-i8g-native-layout",
           transform_b="bf16-had-e4m3-legacy-layout"):
    cell = dict(op="moe_gemm_q", projection="gate_up", phase="decode",
                arch="gfx1100", role="helper", tokens=1, top_k=10, n_expert=512,
                dtype="w4nl64a8i8h", a_order="token", parts=2,
                comparator="cross-format-chain", boundary_dtype="bf16",
                operand_shape="M1N0-1280N1-1280K2560E512TK10",
                sides=dict(a=xside("moe_gemm_w4a8i8", "w4nl64a8i8h", transform_a,
                                   "native",
                                   xrow("moe_gemm_w4a8i8", "w4nl64a8i8h")),
                           b=xside("lane_moe_gemv_w4h2", "w4nl64a8h", transform_b,
                                   "legacy",
                                   xrow("lane_moe_gemv_w4h2", "w4nl64a8h"))))
    return cell


def xcell2():
    cell = xcell1()
    cell.update(tokens=2, operand_shape="M2N0-1280N1-1280K2560E512TK10")
    cell["sides"]["a"] = xside("moe_gemm_w4a8i8", "w4nl64a8i8h",
                               "bf16-had-i8g-native-layout", "native",
                               xrow("moe_gemm_w4a8i8", "w4nl64a8i8h", step=2))
    cell["sides"]["b"] = xside("lane_moe_gemv_w4h2", "w4nl64a8h",
                               "bf16-had-e4m3-legacy-layout", "legacy",
                               xrow("lane_moe_gemv_w4h2", "w4nl64a8h", step=2))
    return cell


class KbenchABCrossProviderTests(unittest.TestCase):
    A_ROWS = [("moe_gemm_w4a8i8", X_A_GEOM, "10.0", "ok", "libhalo")]
    B_ROWS = [("lane_moe_gemv_w4h2", X_B_GEOM, "10.0", "ok", "legacy-lane")]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.fixture = self.dir / "synthetic.rkb"
        self.fixture.write_text("FAKE fixture bytes", encoding="utf-8")
        self.side_a, self.side_b = "ab" * 32, "cd" * 32

    def cells_file(self, cells, name="cells.json"):
        path = self.dir / name
        path.write_text(json.dumps(dict(version=1, cells=cells)), encoding="utf-8")
        return path

    def scope_file(self, cells_path, name="scope.json"):
        loaded = kbench_ab.load_cells(cells_path)
        logical = sorted((kbench_ab.logical_case(c) for c in loaded),
                         key=lambda c: json.dumps(c, sort_keys=True))
        scope = dict(fixture_sha256=kbench_ab.sha256_file(self.fixture),
                     device_bdf="0000:03:00.0", cache_policy="fake-warm",
                     thermal_policy="fake-steady", power_policy="fake-stock",
                     required_cases=logical)
        path = self.dir / name
        path.write_text(json.dumps(scope), encoding="utf-8")
        return path

    def a_reports(self, count, rows=None, prefix="a"):
        return [xreport(self.dir / f"{prefix}{i:02}.md", rows or self.A_ROWS)
                for i in range(count)]

    def b_reports(self, count, rows=None, fixture="synthetic.rkb", prefix="b"):
        return [xreport(self.dir / f"{prefix}{i:02}.md", rows or self.B_ROWS,
                        fixture=fixture) for i in range(count)]

    def aa_cmd(self, paths, cells, out):
        argv = ["aa", "--order", "AA", "--quantile", "0.5", "--confidence", "0.9",
                "--drift-alpha", "0.2", "--seed", "0", "--iterations", "300",
                "--max-x-log", "1.0", "--cells", str(cells),
                "--out", str(out), "--side", self.side_a, "--device", "0",
                "--scope", str(self.scope_file(cells))]
        for path in paths:
            argv += ["--a-report", str(path)]
        return kbench_ab.main(argv)

    def abba_cmd(self, cal, out, a_paths, b_paths, cells, b_side=None):
        argv = ["abba", "--order", "ABBA", "--calibration", str(cal),
                "--cells", str(cells), "--b-side", str(b_side or self.side_b),
                "--out", str(out), "--side", self.side_a, "--device", "0",
                "--scope", str(self.scope_file(cells))]
        for path in a_paths:
            argv += ["--a-report", str(path)]
        for path in b_paths:
            argv += ["--b-report", str(path)]
        return kbench_ab.main(argv)

    def refuse(self, argv, frag):
        err = StringIO()
        with redirect_stderr(err):
            self.assertEqual(kbench_ab.main(argv), 2,
                             "expected refusal, got success: " + str(argv[:4]))
        self.assertIn(frag, err.getvalue())
        return err.getvalue()

    def test_cross_provider_join_preserves_physical_keys_and_binds_artifacts(self):
        # 8 flat A reports = 4 AA blocks; 4 A + 4 B = 2 ABBA blocks. The two
        # providers' rows differ in kernel and dtype: only the validated
        # mapping joins them, into one logical cell.
        cells = self.cells_file([xcell1()])
        cal = self.dir / "cal.json"
        self.assertEqual(self.aa_cmd(self.a_reports(8), cells, cal), 0)
        data = json.loads(cal.read_text(encoding="utf-8"))
        self.assertEqual(data["mode"], "cells")
        self.assertEqual(data["cells_sha256"], kbench_ab.sha256_file(cells))
        self.assertEqual(data["side"], self.side_a)
        case = next(iter(data["cases"].values()))
        self.assertEqual((case["status"], case["x_log"]), ("ok", 0.0))
        binding = next(iter(data["cell_bindings"].values()))
        self.assertEqual(binding["side"], "a")
        self.assertEqual(binding["binding"]["row"]["kernel_family"], "moe_gemm_w4a8i8")
        self.assertEqual(binding["binding"]["declared_dtype"], "w4nl64a8i8h")
        self.assertEqual(binding["binding"]["layout_transform"],
                         "bf16-had-i8g-native-layout")

        a_paths = self.a_reports(4, prefix="qa")
        b_paths = self.b_reports(4, prefix="qb")
        snapshot_a = a_paths[0].read_text(encoding="utf-8")
        snapshot_b = b_paths[0].read_text(encoding="utf-8")
        out = self.dir / "abba.json"
        self.assertEqual(self.abba_cmd(cal, out, a_paths, b_paths, cells), 0)
        result = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(result["mode"], "cells")
        self.assertEqual(result["side"], self.side_a)
        self.assertEqual(result["b_side"], self.side_b)
        self.assertEqual(result["cells_sha256"], kbench_ab.sha256_file(cells))
        self.assertEqual(len(result["reports_a"]), 4)
        self.assertEqual(len(result["reports_b"]), 4)
        c0 = result["cases"][0]
        # The logical key, not a normalised row name, is the case identity.
        self.assertEqual(c0["key"]["comparator"], "cross-format-chain")
        self.assertEqual(c0["key"]["boundary_dtype"], "bf16")
        self.assertTrue(c0["key"]["cell_id"])
        # Both providers' physical rows and chains are preserved as declared.
        self.assertEqual(c0["a_binding"]["row"]["kernel_family"], "moe_gemm_w4a8i8")
        self.assertEqual(c0["a_binding"]["row"]["geometry"]["dtype"], "w4nl64a8i8h")
        self.assertEqual(c0["b_binding"]["row"]["kernel_family"], "lane_moe_gemv_w4h2")
        self.assertEqual(c0["b_binding"]["row"]["geometry"]["dtype"], "w4nl64a8h")
        self.assertEqual(c0["b_binding"]["layout_transform"],
                         "bf16-had-e4m3-legacy-layout")
        self.assertEqual(c0["verdict"]["status"], "unverified")
        self.assertIn("missing-measurement-identity", c0["verdict"]["reason"])
        self.assertEqual(result["measurement_admission"], "unverified")
        self.assertEqual(data["measurement_admission"], "unverified")
        self.assertEqual(result["overall"], "inconclusive")
        # The original checked reports are intact: the analysis reads, never
        # rewrites, report names or dtypes.
        self.assertEqual(a_paths[0].read_text(encoding="utf-8"), snapshot_a)
        self.assertEqual(b_paths[0].read_text(encoding="utf-8"), snapshot_b)

    def test_unmatched_report_row_is_rejected(self):
        # A row-only diagnostic row the mapping never declared is unmatched
        # data: refused by name, never averaged or renamed into a join.
        cells = self.cells_file([xcell1()])
        cal = self.dir / "cal.json"
        self.assertEqual(self.aa_cmd(self.a_reports(8), cells, cal), 0)
        b_extra = self.b_reports(4, rows=self.B_ROWS + [
            ("lane_moe_gemv_rowonly", X_B_GEOM, "5.0", "ok", "legacy-lane")])
        argv = ["abba", "--order", "ABBA", "--calibration", str(cal),
                "--cells", str(cells), "--b-side", self.side_b,
                "--out", str(self.dir / "x.json"), "--side", self.side_a,
                "--device", "0", "--scope", str(self.scope_file(cells))]
        argv += [f for p in self.a_reports(4, prefix="qa") for f in ("--a-report", str(p))]
        argv += [f for p in b_extra for f in ("--b-report", str(p))]
        self.refuse(argv, "unmatched-row")

    def test_missing_declared_row_is_rejected(self):
        # Two logical cells; the provider B reports carry only cell 1's row.
        # The coverage gap names the cell and the absent row.
        cells = self.cells_file([xcell1(), xcell2()])
        a2 = [("moe_gemm_w4a8i8", X_A_GEOM, "10.0", "ok", "libhalo"),
              ("moe_gemm_w4a8i8", X_A_GEOM.replace("M=1", "M=2"), "10.0", "ok",
               "libhalo")]
        cal = self.dir / "cal.json"
        # 10 reports = 5 blocks: per-cell confidence 1-(1-.9)/2 = .95 needs
        # rank 5 (1-.5**5 = .96875).
        self.assertEqual(self.aa_cmd(self.a_reports(10, rows=a2), cells, cal), 0)
        a_paths = self.a_reports(4, rows=a2, prefix="qa")
        b_paths = self.b_reports(4, prefix="qb")  # only cell 1's B row
        self.refuse(self.abba_argv(cal, self.dir / "x.json", a_paths, b_paths,
                                   cells), "missing-row")

    def abba_argv(self, cal, out, a_paths, b_paths, cells, b_side=None):
        argv = ["abba", "--order", "ABBA", "--calibration", str(cal),
                "--cells", str(cells), "--b-side", str(b_side or self.side_b),
                "--out", str(out), "--side", self.side_a, "--device", "0",
                "--scope", str(self.scope_file(cells))]
        for path in a_paths:
            argv += ["--a-report", str(path)]
        for path in b_paths:
            argv += ["--b-report", str(path)]
        return argv

    def test_wrong_transform_after_freeze_is_rejected(self):
        # The transform is part of the frozen mapping. Renaming it after the
        # AA freeze re-points the calibration at a different chain: refused.
        cells = self.cells_file([xcell1()])
        cal = self.dir / "cal.json"
        self.assertEqual(self.aa_cmd(self.a_reports(8), cells, cal), 0)
        a_paths = self.a_reports(4, prefix="qa")
        b_paths = self.b_reports(4, prefix="qb")
        cells_t2 = self.cells_file(
            [xcell1(transform_a="bf16-had-i8g-native-layout-v2")], "cells-t2.json")
        self.refuse(self.abba_argv(cal, self.dir / "x.json", a_paths, b_paths,
                                   cells_t2), "calibration-mapping-differs")
        # A forged digest alone is not enough: the stale per-cell binding
        # (row/dtype/transform) is checked against the current mapping too.
        mutated = json.loads(cal.read_text(encoding="utf-8"))
        mutated["cells_sha256"] = kbench_ab.sha256_file(cells_t2)
        forged = self.dir / "cal-forged.json"
        forged.write_text(json.dumps(mutated), encoding="utf-8")
        self.refuse(self.abba_argv(forged, self.dir / "y.json", a_paths, b_paths,
                                   cells_t2), "calibration-binding-differs")

    def test_wrong_provider_is_rejected(self):
        cells = self.cells_file([xcell1()])
        cal = self.dir / "cal.json"
        self.assertEqual(self.aa_cmd(self.a_reports(8), cells, cal), 0)
        a_paths = self.a_reports(4, prefix="qa")
        b_paths = self.b_reports(4, prefix="qb")
        # The two sides of the comparison are the same artifact: that is the
        # same provider twice, not a cross-provider comparison.
        self.refuse(self.abba_argv(cal, self.dir / "x.json", a_paths, b_paths,
                                   cells, b_side=self.side_a),
                    "identical-artifacts")
        # The same physical row declared for BOTH providers: the join could
        # not say which side a report row came from.
        same = xcell1()
        same.update(comparator="same-format", boundary_dtype=None,
                    dtype="w4nl64a8h")
        same["sides"]["a"] = xside("moe_gemm_w4a8", "w4nl64a8h", None, "native",
                                   xrow("moe_gemm_w4a8", "w4nl64a8h"))
        same["sides"]["b"] = xside("moe_gemm_w4a8", "w4nl64a8h", None, "legacy",
                                   xrow("moe_gemm_w4a8", "w4nl64a8h"))
        same_cells = self.cells_file([same], "cells-same.json")
        self.refuse(self.abba_argv(cal, self.dir / "y.json", a_paths, b_paths,
                                   same_cells), "cross-provider-row")
        # Provider B's reports actually carry provider A's physical rows.
        wrong = self.b_reports(4, rows=self.A_ROWS, prefix="wb")
        self.refuse(self.abba_argv(cal, self.dir / "z.json", a_paths, wrong,
                                   cells), "unmatched-row")

    def test_wrong_fixture_is_rejected(self):
        cells = self.cells_file([xcell1()])
        cal = self.dir / "cal.json"
        self.assertEqual(self.aa_cmd(self.a_reports(8), cells, cal), 0)
        a_paths = self.a_reports(4, prefix="qa")
        # Same rows, different recorded fixture: a provenance refusal, named.
        b_paths = self.b_reports(4, fixture="other.rkb", prefix="qb")
        self.refuse(self.abba_argv(cal, self.dir / "x.json", a_paths, b_paths,
                                   cells), "must share the same recorded fixture")

    def test_unchecked_side_is_unverified_not_comparable(self):
        # Provider B checked only timing (verdict 'timed'): the logical cell
        # is unverified with a named reason and the run inconclusive -- never
        # a speed verdict.
        cells = self.cells_file([xcell1()])
        cal = self.dir / "cal.json"
        self.assertEqual(self.aa_cmd(self.a_reports(8), cells, cal), 0)
        a_paths = self.a_reports(4, prefix="qa")
        b_paths = self.b_reports(4, rows=[
            ("lane_moe_gemv_w4h2", X_B_GEOM, "10.0", "timed", "legacy-lane")],
            prefix="qb")
        out = self.dir / "uv.json"
        self.assertEqual(self.abba_cmd(cal, out, a_paths, b_paths, cells), 0)
        result = json.loads(out.read_text(encoding="utf-8"))
        v = result["cases"][0]["verdict"]
        self.assertEqual(v["status"], "unverified")
        self.assertIn('"timed"', v["reason"])
        self.assertEqual(result["cases"][0]["b_verdicts"], ["timed"] * 4)
        self.assertEqual(result["overall"], "inconclusive")

    def test_row_declaration_schema_refusals_are_named(self):
        def load(mutate, name="schema.json"):
            cells = [xcell1()]
            mutate(cells[0])
            return kbench_ab.load_cells(self.cells_file(cells, name))

        def expect(mutate, code):
            with self.assertRaisesRegex(kbench_ab.CellsError, code):
                load(mutate)

        expect(lambda c: c["sides"]["a"]["row"].update(op="other_op"),
               "row-op-mismatch")
        expect(lambda c: c["sides"]["a"]["row"].update(kernel_family="other_kernel"),
               "row-kernel-mismatch")
        expect(lambda c: c["sides"]["a"]["row"]["geometry"].update(dtype="bf16"),
               "row-dtype-mismatch")
        expect(lambda c: c["sides"]["a"]["row"].update(step_key="n"),
               "not a parser size key")
        expect(lambda c: c["sides"]["a"]["row"]["geometry"].update(M="8"),
               "step_key appears in geometry")
        # The same physical row pooled into two cells is refused by name:
        dup = [xcell1(), xcell2()]
        dup[1]["sides"]["a"]["row"] = json.loads(json.dumps(
            dup[0]["sides"]["a"]["row"]))
        with self.assertRaisesRegex(kbench_ab.CellsError, "duplicate-row"):
            kbench_ab.load_cells(self.cells_file(dup, "dup2.json"))
        # A row-less mapping still validates (the pilot-cell shape); the
        # analyzer, not the schema, requires the row declaration.
        norow = [xcell1()]
        for side in norow[0]["sides"].values():
            del side["row"]
        loaded = kbench_ab.load_cells(self.cells_file(norow, "norow.json"))
        self.assertNotIn("row", loaded[0]["sides"]["a"])
        cal = self.dir / "cal.json"
        self.assertEqual(self.aa_cmd(self.a_reports(8),
                                     self.cells_file([xcell1()], "c2.json"), cal), 0)
        self.refuse(self.abba_argv(cal, self.dir / "x.json",
                                   self.a_reports(4, prefix="qa"),
                                   self.b_reports(4, prefix="qb"),
                                     self.cells_file(norow, "norow2.json")),
                    "missing-row-declaration")

    def test_calibration_mode_mismatch_and_argument_pairing(self):
        cells = self.cells_file([xcell1()])
        cal = self.dir / "cal.json"
        self.assertEqual(self.aa_cmd(self.a_reports(8), cells, cal), 0)
        a_paths = self.a_reports(4, prefix="qa")
        b_paths = self.b_reports(4, prefix="qb")
        # An exact-keys calibration (no --cells) cannot be consumed by the
        # cross-provider join, and the reverse is refused too.
        exact_scope = dict(fixture_sha256=kbench_ab.sha256_file(self.fixture),
                           device_bdf="0000:03:00.0", cache_policy="fake-warm",
                           thermal_policy="fake-steady", power_policy="fake-stock",
                           required_cases=[kbench_ab.key_object(k)
                                           for k in kbench_ab.parse_report(a_paths[0])])
        exact = self.dir / "scope-exact.json"
        exact.write_text(json.dumps(exact_scope), encoding="utf-8")
        argv = ["aa", "--order", "AA", "--quantile", "0.5", "--confidence", "0.9",
                "--drift-alpha", "0.2", "--seed", "0", "--iterations", "300",
                "--max-x-log", "1.0", "--out", str(self.dir / "cal-exact.json"),
                "--side", self.side_a, "--device", "0", "--scope", str(exact)]
        argv += [f for p in self.a_reports(8, prefix="ra") for f in ("--a-report", str(p))]
        err = StringIO()
        with redirect_stderr(err):
            self.assertEqual(kbench_ab.main(argv), 0)
        self.refuse(self.abba_argv(self.dir / "cal-exact.json", self.dir / "x.json",
                                   a_paths, b_paths, cells),
                    "calibration-mode-mismatch")
        # --cells and --b-side travel together.
        no_bside = self.abba_argv(cal, self.dir / "y.json", a_paths, b_paths, cells)
        no_bside[no_bside.index("--b-side") + 1:no_bside.index("--b-side") + 2] = []
        no_bside.pop(no_bside.index("--b-side"))
        self.refuse(no_bside, "together")


    def test_row_only_ok_labels_cannot_admit_measurement(self):
        cells = self.cells_file([xcell1()])
        cal = self.dir / "cal.json"
        self.assertEqual(self.aa_cmd(self.a_reports(8), cells, cal), 0)
        # A seemingly huge win still cannot manufacture executed conversions.
        b = self.b_reports(4, rows=[
            ("lane_moe_gemv_w4h2", X_B_GEOM, "0.01", "ok", "legacy-lane")])
        with patch.object(kbench_ab, "paired_verdict",
                          side_effect=AssertionError("unadmitted measurement")):
            out = self.dir / "result.json"
            self.assertEqual(self.abba_cmd(cal, out, self.a_reports(4), b, cells), 0)
        result = json.loads(out.read_text())
        self.assertEqual(result["overall"], "inconclusive")
        self.assertIn("missing-measurement-identity",
                      result["cases"][0]["verdict"]["reason"])

    def test_later_block_coverage_cannot_disappear(self):
        cells = self.cells_file([xcell1()])
        cal = self.dir / "cal.json"
        self.assertEqual(self.aa_cmd(self.a_reports(8), cells, cal), 0)
        b = self.b_reports(4)
        xreport(b[-1], [
            ("extra", X_B_GEOM, "5", "ok", "legacy-lane")])
        out = self.dir / "result.json"
        self.refuse(self.abba_argv(cal, out, self.a_reports(4), b, cells),
                    "same cases")
        self.assertFalse(out.exists())

    def test_a_side_coverage_is_checked_before_calibration(self):
        cells = self.cells_file([xcell1(), xcell2()])
        out = self.dir / "missing-aa.json"
        err = StringIO()
        with redirect_stderr(err):
            self.assertEqual(self.aa_cmd(self.a_reports(10), cells, out), 2)
        self.assertIn("missing-row", err.getvalue())
        self.assertIn("side a", err.getvalue())
        self.assertFalse(out.exists())
        cells = self.cells_file([xcell1()], "one.json")
        paths = self.a_reports(8, rows=self.A_ROWS + [
            ("extra", X_A_GEOM, "5", "ok", "libhalo")])
        err = StringIO()
        with redirect_stderr(err):
            self.assertEqual(self.aa_cmd(paths, cells, out), 2)
        self.assertIn("unmatched-row", err.getvalue())
        self.assertIn("provider a", err.getvalue())
        self.assertFalse(out.exists())

    def test_two_cell_calibration_retains_multiplicity(self):
        cells = self.cells_file([xcell1(), xcell2()])
        cal = self.dir / "cal.json"
        rows = self.A_ROWS + [("moe_gemm_w4a8i8", X_A_GEOM.replace("M=1", "M=2"),
                               "10", "ok", "libhalo")]
        self.assertEqual(self.aa_cmd(self.a_reports(10, rows=rows), cells, cal), 0)
        data = json.loads(cal.read_text())
        self.assertEqual(data["familywise"]["cells"], 2)
        self.assertAlmostEqual(data["familywise"]["per_cell_confidence"], .95)
        for record in data["cases"].values():
            self.assertEqual(record["x_log_rank"], 5)
            self.assertEqual(record["n"], 5)

    def test_h13a_json_is_not_a_native_report(self):
        # The schema and field names are from legacy_lane_h13a.md. Deliberately
        # synthetic host inputs, never a claim that a provider executed.
        launch = dict(schema=1, case="M1-E512-TK10-N1280-K2560-W4H2",
                      kernel="r3_moe_gpu::lane_moe_gemv_w4h2<true>",
                      measurement_only=True, oracle_checked=False,
                      batch_us=[10.0] * 6, batches_requested=6, reps=10)
        oracle = dict(schema=1, reference="e4m3", checked_elements=12800,
                      status="pass", device_execution_verified=False,
                      launch_receipt_supplied=True)
        for name, data in (("launch.json", launch), ("oracle.json", oracle)):
            path = self.dir / name
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "unsupported-measurement-format"):
                kbench_ab.convergence_receipt(path)
        # Native Markdown remains parseable as an offline report; do not
        # translate either JSON document into that representation.
        self.assertTrue(kbench_ab.convergence_receipt(self.a_reports(1)[0])[
            "all_converged"])


if __name__ == "__main__":
    unittest.main()
