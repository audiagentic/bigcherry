"""Card-free H10 tests: evidence bundle writer, sanitization, verify, budget math.

rad-kbench 1.16 pinned report format, same as test_kbench_ab.py.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "lab" / "radiance"))
import kbench_ab  # noqa: E402
import kbench_evidence as ke  # noqa: E402


def report(rows):
    """Each row: (op, kernel, geometry, device_us, verdict, rel_l2, tolerance)."""
    lines = ["# radiance kernel libraries", "",
             "- fixture: `fixture.rkb`, 2 case(s) recorded test from `model.rad`",
             "", "## Correctness", "",
             "| op | kernel | library | domain | geometry | tuned | n | verdict | rel_l2 | tol |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for op, kernel, geom, us, verdict, rel, tol in rows:
        lines.append(f"| {chr(96)}{op}{chr(96)} | {chr(96)}{kernel}{chr(96)} | libr3 "
                     f"| device | {chr(96)}{geom}{chr(96)} | - | 1 | {verdict} "
                     f"| {rel} | {tol} |")
    lines += ["", "## Speed", "",
              "| op | kernel | library | geometry | device us | host us | min | p90 | n | ±% | MHz | operands | notes |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for op, kernel, geom, us, verdict, rel, tol in rows:
        lines.append(f"| {chr(96)}{op}{chr(96)} | {chr(96)}{kernel}{chr(96)} | libr3 "
                     f"| {chr(96)}{geom}{chr(96)} | {us} | - | {us} | {us} | 6 | 1.0 "
                     f"| 1500 | 16 KiB | - |")
    return "\n".join(lines) + "\n"


def case(n=4, time=10.0, op="gemm_nt", verdict="ok", kernel="gemm_bf16", size=4):
    return (op, kernel, f"n={n} dtype=bf16 M={size}", str(time), verdict, "1e-4", "1e-3")


class Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def bundle(self, run_id="H10T"):
        run_dir = self.dir / "runs" / run_id
        plan = dict(version=1, run_id=run_id, level="L1",
                    cells=[dict(id="c1", geometry_class="g1")],
                    cards=["gpu0"])
        evidence = ke.EvidenceRun(run_dir, plan)
        source = self.dir / "source.txt"
        if source.is_file():
            evidence.add_raw(source, name="source.txt")
        return evidence, run_dir


class SanitizeTests(Tmp):
    def test_secret_values_redacted_by_name(self):
        record = dict(API_TOKEN="abc", github_key="x", DB_PASSWORD="p",
                      my_secret="s", safe="keep", nested=dict(AUTH="z"))
        out = ke.sanitize_record(record, base=self.dir)
        self.assertEqual(out["safe"], "keep")
        for key in ("API_TOKEN", "github_key", "DB_PASSWORD", "my_secret"):
            self.assertEqual(out[key], "<redacted>")
        self.assertEqual(out["nested"]["AUTH"], "<redacted>")

    def test_paths_whole_and_embedded_compacted(self):
        inside = self.dir / "deep" / "file.log"
        self.assertEqual(ke.sanitize_record(str(inside), base=self.dir),
                         str(inside.relative_to(self.dir)))
        outside = "/host/somewhere/else/tool.bin"
        self.assertEqual(ke.sanitize_record(outside, base=self.dir), "tool.bin <abs>")
        text = "failed at /host/a/b/c.log (rc 2), tmp in /tmp ok, url https://h/p/x"
        self.assertEqual(ke.sanitize_record(text, base=self.dir),
                         "failed at c.log <abs> (rc 2), tmp in /tmp ok, url https://h/p/x")

    def test_bundle_contains_no_host_paths_or_secrets(self):
        (self.dir / "source.txt").write_text("raw payload", encoding="utf-8")
        evidence, run_dir = self.bundle()
        plan_file = (run_dir / "plan.json").read_text(encoding="utf-8")
        self.assertNotIn(str(self.dir), plan_file)
        self.assertNotIn("/host/", plan_file)
        evidence.add_progress(dict(TOKEN="leak-me", note="ran /host/x/y/z.py",
                                   report=str(run_dir / "raw" / "source.txt")))
        progress = (run_dir / "progress.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("leak-me", progress)
        self.assertNotIn("/host/", progress)
        self.assertIn("z.py <abs>", progress)
        self.assertIn("raw/source.txt", progress)


class BundleAtomicTests(Tmp):
    def test_partial_until_complete_then_verifies(self):
        evidence, run_dir = self.bundle()
        self.assertFalse((run_dir / "sha256sums.txt").exists())
        self.assertEqual(ke.verify_run(run_dir),
                         ["incomplete: sha256sums.txt missing (run never completed)"])
        evidence.add_cell(dict(id="c1", status="ok"))
        evidence.complete("pass", ["line one"])
        self.assertEqual(ke.verify_run(run_dir), [])
        manifest = json.loads((run_dir / "manifest.json").read_text())
        self.assertEqual(manifest["cells"], dict(completed=1, failed=0, skipped=0))

    def test_failed_write_leaves_target_and_no_tmp(self):
        target = self.dir / "out" / "f.txt"
        ke.atomic_write(target, "v1")
        with self.assertRaises(TypeError):
            ke.atomic_write(target, None)
        self.assertEqual(target.read_text(encoding="utf-8"), "v1")
        self.assertEqual(list(target.parent.glob("*.tmp")), [])

    def test_hash_mutation_missing_and_unlisted_detected(self):
        (self.dir / "source.txt").write_text("raw payload", encoding="utf-8")
        evidence, run_dir = self.bundle()
        evidence.complete("pass", ["ok"])
        (run_dir / "raw" / "source.txt").write_text("tampered", encoding="utf-8")
        (run_dir / "stray.txt").write_text("x", encoding="utf-8")
        (run_dir / "plan.json").unlink()
        problems = ke.verify_run(run_dir)
        self.assertIn("mismatch: raw/source.txt", problems)
        self.assertIn("unlisted: stray.txt", problems)
        self.assertIn("missing: plan.json", problems)

    def test_core_file_removed_from_disk_and_list_is_absent(self):
        evidence, run_dir = self.bundle()
        evidence.complete("pass", ["ok"])
        (run_dir / "plan.json").unlink()
        sums = [line for line in
                (run_dir / "sha256sums.txt").read_text().splitlines()
                if not line.endswith("plan.json")]
        ke.atomic_write(run_dir / "sha256sums.txt", "\n".join(sums) + "\n")
        self.assertIn("absent: plan.json", ke.verify_run(run_dir))

    def test_cell_status_counts(self):
        evidence, run_dir = self.bundle()
        for status in ("ok", "failed", "timed_out", "unverified",
                       "missing-b", "skipped"):
            evidence.add_cell(dict(id="x", status=status))
        with self.assertRaises(ValueError):
            evidence.add_cell(dict(id="y"))
        evidence.complete("nonpass", ["s"])
        manifest = json.loads((run_dir / "manifest.json").read_text())
        self.assertEqual(manifest["cells"],
                         dict(completed=1, failed=4, skipped=1))

    def test_schemas_fail_closed(self):
        with self.assertRaises(ValueError):
            ke.EvidenceRun(self.dir / "bad1", dict(version=0, run_id="X"))
        with self.assertRaises(ValueError):
            ke.EvidenceRun(self.dir / "bad2", dict(version=1, run_id="../x"))
        with self.assertRaises(ValueError):
            ke.EvidenceRun(self.dir / "bad3",
                           dict(version=1, run_id="X", cells=[]))
        evidence, run_dir = self.bundle()
        with self.assertRaises(ValueError):
            evidence.complete("maybe", [])
        evidence.complete("pass", ["ok"])
        ke.atomic_write(run_dir / "manifest.json",
                        json.dumps(dict(version=1, result="maybe",
                                        cells=dict(completed=0, failed=0))) + "\n")
        self.assertIn("manifest.result: must be pass or nonpass",
                      ke.verify_run(run_dir))


class CompactTests(Tmp):
    def test_compact_receipt_portable_and_complete(self):
        (self.dir / "source.txt").write_text("raw payload", encoding="utf-8")
        evidence, run_dir = self.bundle()
        evidence.add_cell(dict(id="c1", status="ok"))
        evidence.complete("pass", ["all ok"])
        out = self.dir / "compact"
        receipt_path = ke.compact_record(run_dir, out)
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        text = receipt_path.read_text(encoding="utf-8")
        self.assertNotIn(str(self.dir), text)
        self.assertNotIn(" <abs>", text)
        self.assertEqual(receipt["status"], "complete")
        manifest_hash = ke.sha256_file(run_dir / "manifest.json")
        self.assertEqual(receipt["manifest_sha256"], manifest_hash)
        self.assertIn("plan.json", receipt["files"])
        self.assertIn(manifest_hash, receipt["files"].values())
        readme = (out / "README.md").read_text(encoding="utf-8")
        self.assertIn("all ok", readme)
        self.assertIn("manifest.json", readme)

    def test_compact_of_partial_bundle_reports_problems(self):
        evidence, run_dir = self.bundle()
        out = self.dir / "compact2"
        receipt = json.loads(ke.compact_record(run_dir, out).read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "partial")
        self.assertTrue(receipt["problems"])


class EstimatorTests(Tmp):
    def plan(self):
        return dict(version=1, run_id="H10B", level="L1", cards=["gpu0"],
                    cells=[dict(id="c1", geometry_class="g1"),
                           dict(id="c2", geometry_class="g2")],
                    arms=2, aa_blocks=1, ab_blocks=1,
                    setup_s=5, cooldown_s=3, cleanup_s=2, buffer_s=10)

    def test_kwh_unit_conversion(self):
        # 600 card-minutes = 10 h; at 100 W that is 1.0 kWh, at 200 W 2.0
        self.assertEqual(ke.board_kwh(600.0, 100.0, 200.0), (1.0, 2.0))
        self.assertEqual(ke.board_kwh(60000.0, 10.0, 20.0), (10.0, 20.0))
        self.assertEqual(ke.board_kwh(600.0, None, 50.0), (None, None))

    def test_p90_order_statistic(self):
        self.assertEqual(ke.empirical_p90([30, 10, 20]), 30)
        self.assertEqual(ke.empirical_p90(list(range(1, 11))), 9)
        with self.assertRaises(ValueError):
            ke.empirical_p90([])

    def test_budget_from_probe(self):
        est = ke.estimate_budget(self.plan(),
                                 probe=dict(geometry_class="g1", wall_s=60),
                                 power=dict(watts_low=100, watts_high=200,
                                            source="receipt"))
        # positions per cell = arms + 2*aa + 4*ab = 8; only c1 observed
        # setup/cooldown scale with blocks (aa+ab=2), cleanup/buffer one-shot
        self.assertEqual(est["per_cell_s"], dict(c1=60.0, c2=None))
        self.assertEqual(est["phases_s"]["measurement"], 480.0)
        self.assertEqual(est["phases_s"]["setup"], 10.0)
        self.assertEqual(est["phases_s"]["cooldown"], 6.0)
        self.assertEqual(est["total_s"], 480 + 10 + 6 + 2 + 10)
        self.assertAlmostEqual(est["wall_minutes"], est["total_s"] / 60.0)
        self.assertAlmostEqual(est["bdf_minutes"], est["wall_minutes"])  # one card
        self.assertAlmostEqual(est["kwh"]["low"], est["bdf_minutes"] * 100 / 60000.0)
        self.assertAlmostEqual(est["kwh"]["high"], est["bdf_minutes"] * 200 / 60000.0)
        self.assertEqual(est["status"], "incomplete")
        self.assertIn("c2", est["unobserved_cells"])

    def test_budget_history_p90_and_l0_zero_card(self):
        plan = self.plan()
        plan["level"] = "L0"
        est = ke.estimate_budget(plan,
                                 history=dict(g1=[10, 20, 30], g2=[5, 15, 25]))
        self.assertEqual(est["per_cell_s"], dict(c1=30.0, c2=25.0))
        self.assertEqual(est["bdf_minutes"], 0.0)
        self.assertEqual(est["cpu_minutes"], est["wall_minutes"])
        self.assertEqual(est["status"], "ok")
        self.assertIsNone(est["kwh"])
        self.assertTrue(any("no power receipt" in f for f in est["flags"]))

    def test_budget_rejects_bad_plan(self):
        with self.assertRaises(ValueError):
            ke.estimate_budget(dict(version=2, cards=["g"], cells=[dict(id="c")]))
        with self.assertRaises(ValueError):
            ke.estimate_budget(dict(version=1, cards=[], cells=[dict(id="c")]))

    def test_budget_cli_writes_estimate(self):
        plan_path = self.dir / "plan.json"
        plan_path.write_text(json.dumps(self.plan()), encoding="utf-8")
        probe_path = self.dir / "probe.json"
        probe_path.write_text(json.dumps(dict(geometry_class="g1", wall_s=60)),
                              encoding="utf-8")
        out = self.dir / "estimate.json"
        code = kbench_ab.main(["budget", "--plan", str(plan_path),
                               "--probe", str(probe_path), "--out", str(out)])
        self.assertEqual(code, 0)
        est = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(est["status"], "incomplete")
        self.assertIn("flags", est)


class CliEvidenceTests(Tmp):
    def write_reports(self, rows_a, rows_b, prefix="r"):
        a = self.dir / (prefix + "a.report.md")
        b = self.dir / (prefix + "b.report.md")
        a.write_text(report(rows_a), encoding="utf-8")
        b.write_text(report(rows_b), encoding="utf-8")
        return a, b

    def test_compare_emit_evidence_bundle(self):
        a, b = self.write_reports([case(), case(n=8, time=25, op="add")],
                                  [case(time=9.0), case(n=8, time=20, op="add")])
        out = self.dir / "cmp" / "ab"
        code = kbench_ab.main(["compare", str(a), str(b), "--out", str(out),
                               "--emit-evidence", "H10CMP"])
        self.assertEqual(code, 0)
        run_dir = out.parent / "evidence" / "H10CMP"
        self.assertEqual(ke.verify_run(run_dir), [])
        manifest = json.loads((run_dir / "manifest.json").read_text())
        self.assertEqual(manifest["result"], "pass")
        self.assertEqual(manifest["cells"], dict(completed=2, failed=0, skipped=0))
        cells = [json.loads(line) for line in
                 (run_dir / "cells.jsonl").read_text().splitlines() if line]
        self.assertEqual(sorted(c["status"] for c in cells), ["B faster", "B faster"])
        plan = json.loads((run_dir / "plan.json").read_text())
        fixture_line = "- fixture: `fixture.rkb`, 2 case(s) recorded test from `model.rad`"
        self.assertEqual(plan["fixture_provenance_sha256"],
                         hashlib.sha256(fixture_line.encode()).hexdigest())
        self.assertEqual(sorted(p.name for p in (run_dir / "raw").iterdir()),
                         sorted(["0." + a.name, "1." + b.name]))

    def test_compare_emit_evidence_missing_case_nonpass(self):
        a, b = self.write_reports([case(), case(n=8, time=25, op="add")],
                                  [case(time=9.0)])
        out = self.dir / "cmp2" / "ab"
        code = kbench_ab.main(["compare", str(a), str(b), "--out", str(out),
                               "--emit-evidence", "H10MISS"])
        self.assertEqual(code, 0)
        run_dir = out.parent / "evidence" / "H10MISS"
        self.assertEqual(ke.verify_run(run_dir), [])
        manifest = json.loads((run_dir / "manifest.json").read_text())
        self.assertEqual(manifest["result"], "nonpass")
        cells = [json.loads(line) for line in
                 (run_dir / "cells.jsonl").read_text().splitlines() if line]
        self.assertIn("missing-b", [c["status"] for c in cells])

    def test_evidence_verify_and_compact_cli(self):
        (self.dir / "source.txt").write_text("raw", encoding="utf-8")
        evidence, run_dir = self.bundle()
        evidence.complete("pass", ["done"])
        self.assertEqual(kbench_ab.main(["evidence", str(run_dir), "--verify"]), 0)
        out = self.dir / "compact3"
        self.assertEqual(kbench_ab.main(["evidence", str(run_dir), "--compact",
                                         "--out", str(out)]), 0)
        self.assertTrue((out / "receipt.json").is_file())
        self.assertTrue((out / "README.md").is_file())
        partial = self.dir / "partial"
        ke.EvidenceRun(partial, dict(version=1, run_id="P1"))
        self.assertEqual(kbench_ab.main(["evidence", str(partial), "--verify"]), 1)

    def runner_args(self, emit=None):
        fixture = self.dir / "fixture.rkb"
        fixture.write_text("synthetic fixture; no hardware used", encoding="utf-8")
        sides = {}
        for label in ("a", "b"):
            home = self.dir / ("home-" + label)
            (home / "bin").mkdir(parents=True, exist_ok=True)
            (home / "bin" / "rad-kbench").write_text("synthetic binary", encoding="utf-8")
            (home / "kernels").mkdir(exist_ok=True)
            (home / "kernels" / "libr3.so").write_bytes(b"synthetic library")
            sides[label] = dict(name=label, radiance_home=str(home),
                                kernels=["libr3"], env={"CUSTOM": label})
        sidefile = self.dir / "sides.json"
        sidefile.write_text(json.dumps(sides), encoding="utf-8")
        argv = ["run", "--sides", str(sidefile), "--fixture", str(fixture),
                "--out", str(self.dir / "out"), "--device", "0", "--op", "gemm_nt",
                "--op", "add", "--timeout-s", "7.25"]
        if emit:
            argv += ["--emit-evidence", emit]
        return argv

    def report_success(self, cmd, **kwargs):
        op = cmd[cmd.index("--op") + 1]
        Path(cmd[cmd.index("--report") + 1]).write_text(
            report([case(op=op)]), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    def test_run_emit_evidence_full_pass_and_failure(self):
        argv = self.runner_args(emit="H10RUN")
        with patch.object(kbench_ab.subprocess, "run",
                          side_effect=self.report_success):
            self.assertEqual(kbench_ab.main(argv), 0)
        run_dir = self.dir / "out" / "evidence" / "H10RUN"
        self.assertEqual(ke.verify_run(run_dir), [])
        manifest = json.loads((run_dir / "manifest.json").read_text())
        self.assertEqual(manifest["result"], "pass")
        self.assertEqual(manifest["cells"], dict(completed=4, failed=0, skipped=0))
        progress = (run_dir / "progress.jsonl").read_text(encoding="utf-8")
        self.assertNotIn(str(self.dir), progress)
        self.assertEqual(len([l for l in progress.splitlines() if l]), 4)
        raw_names = sorted(p.name for p in (run_dir / "raw").iterdir())
        self.assertEqual(raw_names, ["a.add.report.md", "a.gemm_nt.report.md",
                                     "b.add.report.md", "b.gemm_nt.report.md",
                                     "run.json"])

    def test_run_emit_evidence_failure_still_durable(self):
        argv = self.runner_args(emit="H10FAIL")
        counter = {"n": 0}

        def fake(cmd, **kwargs):
            counter["n"] += 1
            if counter["n"] == 1:
                return SimpleNamespace(returncode=9, stdout="", stderr="failed")
            return self.report_success(cmd, **kwargs)

        with patch.object(kbench_ab.subprocess, "run", side_effect=fake):
            self.assertEqual(kbench_ab.main(argv), 1)
        run_dir = self.dir / "out" / "evidence" / "H10FAIL"
        self.assertEqual(ke.verify_run(run_dir), [])
        manifest = json.loads((run_dir / "manifest.json").read_text())
        self.assertEqual(manifest["result"], "nonpass")
        self.assertEqual(manifest["cells"], dict(completed=3, failed=1, skipped=0))



class ReviewRegressionTests(Tmp):
    def test_fresh_attempt_and_sealed_bundle(self):
        evidence, run_dir = self.bundle()
        evidence.add_cell(dict(status="ok"))
        evidence.complete("pass", [])
        before = (run_dir / ke.SUMS_NAME).read_bytes()
        with self.assertRaises(FileExistsError):
            ke.EvidenceRun(run_dir, dict(version=1, run_id="H10T"))
        self.assertEqual((run_dir / ke.SUMS_NAME).read_bytes(), before)
        with self.assertRaises(ValueError):
            evidence.add_cell(dict(status="ok"))

    def test_atomic_jsonl_failure_keeps_previous_and_count(self):
        evidence, run_dir = self.bundle()
        evidence.add_cell(dict(status="ok"))
        target = run_dir / "cells.jsonl"
        before = target.read_bytes()
        with patch.object(ke.os, "replace", side_effect=OSError("injected rename failure")):
            with self.assertRaises(OSError):
                evidence.add_cell(dict(status="failed"))
        self.assertEqual(target.read_bytes(), before)
        self.assertEqual(evidence.failed_cells, 0)
        self.assertEqual(list(run_dir.glob("*.tmp")), [])
        self.assertTrue(ke.verify_run(run_dir))

    def test_raw_names_cannot_escape_or_overwrite(self):
        evidence, run_dir = self.bundle()
        source = self.dir / "payload"
        source.write_text("one")
        for name in ("../escape", "/escape", "a/b", "bad\nname"):
            with self.assertRaises(ValueError):
                evidence.add_raw(source, name)
        evidence.add_raw(source, "one")
        source.write_text("two")
        with self.assertRaises(ValueError):
            evidence.add_raw(source, "one")
        self.assertEqual((run_dir / "raw" / "one").read_text(), "one")

    def test_failed_and_skipped_cells_force_nonpass(self):
        for status in ("invalid", "skipped", "unverified"):
            evidence, run_dir = self.bundle(status)
            evidence.add_cell(dict(status=status))
            evidence.complete("pass", [])
            self.assertEqual(json.loads((run_dir / "manifest.json").read_text())["result"], "nonpass")

    def test_manifest_extras_cannot_forge_result(self):
        evidence, _ = self.bundle()
        with self.assertRaises(ValueError):
            evidence.complete("pass", [], {"result": "pass"})

    def test_sum_list_refuses_escape_and_duplicates(self):
        evidence, run_dir = self.bundle()
        evidence.complete("pass", [])
        sums = run_dir / ke.SUMS_NAME
        before = sums.read_text()
        sums.write_text(before + before.splitlines()[0] + "\n" + "0" * 64 + "  ../outside\n")
        self.assertIn("malformed: sha256sums.txt entry", ke.verify_run(run_dir))

    def test_compact_does_not_copy_unsafe_summary_paths(self):
        evidence, run_dir = self.bundle()
        evidence.complete("pass", [])
        (run_dir / "summary.md").write_text("local /host/private/place/file.txt")
        out = self.dir / "compact"
        ke.compact_record(run_dir, out)
        self.assertNotIn("/host/private", (out / "README.md").read_text())
        with self.assertRaises(ValueError):
            ke.compact_record(run_dir, run_dir / "compact")

    def test_argv_credentials_are_redacted(self):
        value = ke.sanitize_record(["--api-token", "abc", "--password=def", "--out", "/host/a/file"], base=self.dir)
        self.assertNotIn("abc", str(value))
        self.assertNotIn("def", str(value))
        self.assertNotIn("/host/", str(value))

    def test_estimator_refuses_invalid_and_unsupported_inputs(self):
        base = dict(version=1, cards=["gpu0"], cells=[dict(id="c", geometry_class="g")])
        for key, value in (("arms", 1.5), ("ab_blocks", -1), ("setup_s", -1),
                           ("buffer_s", float("nan")), ("parallelism", 2), ("level", "L4"),
                           ("cards", ["gpu0", "gpu0"]),
                           ("cells", [dict(id="c"), dict(id="c")])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                ke.estimate_budget(dict(base, **{key: value}))
        for wall in (-1, float("nan"), float("inf")):
            with self.subTest(wall=wall), self.assertRaises(ValueError):
                ke.estimate_budget(base, probe=dict(geometry_class="g", wall_s=wall))
        with self.assertRaises(ValueError):
            ke.board_kwh(60, 200, 100)

    def test_compare_bad_correctness_is_nonpass_and_duplicate_raw_names_survive(self):
        a = self.dir / "a" / "op.report.md"
        b = self.dir / "b" / "op.report.md"
        a.parent.mkdir()
        b.parent.mkdir()
        a.write_text(report([case()]))
        b.write_text(report([case(verdict="FAIL")]))
        out = self.dir / "cmp" / "out"
        self.assertEqual(kbench_ab.main(["compare", str(a), str(b), "--out", str(out), "--emit-evidence", "BAD"]), 0)
        run_dir = out.parent / "evidence" / "BAD"
        self.assertEqual(ke.verify_run(run_dir), [])
        self.assertEqual(len(list((run_dir / "raw").iterdir())), 2)
        self.assertEqual(json.loads((run_dir / "manifest.json").read_text())["result"], "nonpass")


class ScopedBudgetTests(Tmp):
    def test_architecture_history_transfer_build_and_l0(self):
        plan = dict(version=1, level="L1", cards=["card0", "card1"],
                    architecture="gfxA", cells=[dict(id="c", geometry_class="g")],
                    transfer_s=60, build_cpu_s=120)
        # Wrong architecture probe is ignored. Two check passes × 30s + transfer.
        est = ke.estimate_budget(plan, probe=dict(geometry_class="g", architecture="gfxB", wall_s=900),
                                 history={"gfxA": {"g": [10, 20, 30]}})
        self.assertEqual(est["total_s"], 120)
        self.assertEqual(est["bdf_minutes"], 4)
        self.assertEqual(est["cpu_minutes"], 2)
        cpu = ke.estimate_budget(dict(plan, level="L0", cards=[]),
                                 probe=dict(geometry_class="g", architecture="gfxA", wall_s=30))
        self.assertEqual(cpu["bdf_minutes"], 0)
        self.assertEqual(cpu["cpu_minutes"], 4)

    def test_verifier_rejects_bad_counts_and_nonobject_manifest(self):
        evidence, run_dir = self.bundle()
        evidence.add_cell(dict(status="ok"))
        evidence.complete("pass", [])
        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["cells"]["completed"] = 50
        manifest_path.write_text(json.dumps(manifest))
        self.assertIn("manifest.cells: differs from cells.jsonl", ke.verify_run(run_dir))
        manifest_path.write_text("[]")
        self.assertIn("manifest: must be a JSON object", ke.verify_run(run_dir))


if __name__ == "__main__":
    unittest.main()
