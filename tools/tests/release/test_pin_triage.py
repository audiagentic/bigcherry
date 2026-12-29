"""Read-only pin-triage over a real temporary bare upstream mirror."""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from bigcherry.cli import engine_scope, main
from bigcherry.core import components, paths
from bigcherry.release import pin_triage

REWRITE = paths.REPO_ROOT / "engines" / "radiance" / "rewrite" / "r3_rewrite.py"


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, text=True, capture_output=True).stdout.strip()


class PinTriageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "upstream"
        self.source.mkdir()
        git(self.source, "init", "-q")
        self._source("line one\nlaunch(a);\nline three\n")
        self._put("core/engine.cpp", "old core\n")
        self._put("abi/rad_abi.h", "#define RAD_ABI_VERSION 7u\n")
        self._put("Dockerfile", "FROM base\n")
        self._commit("initial upstream")
        git(self.source, "tag", "v1")
        self._source("line ONE\nlaunch(a);\nline three\n")
        self._put("core/engine.cpp", "new core\n")
        self._commit("runtime: adjust engine")
        git(self.source, "tag", "v2")
        self.mirror = self.root / "upstream.git"
        subprocess.run(["git", "clone", "--quiet", "--bare", str(self.source), str(self.mirror)], check=True)

        self.component_root = self.root / "libr3"
        (self.component_root / "native").mkdir(parents=True)
        shutil.copyfile(REWRITE, self.component_root / "r3_rewrite.py")
        (self.component_root / "rewrites.txt").write_text("launch(a); ==> launch_gfx11(a);\n")
        (self.component_root / "native" / "k.hip.rw").write_text(
            "@@ find 1\nline one\n@@ replace\nline 1 native\n@@ end\n"
            "@@ find 1\nline 1 native\n@@ replace\nline 2 native\n@@ end\n"
        )
        self.component = components.Component(
            name="libfix", engine="radiance", root=self.component_root,
            targets=("gfx1100",), built_against="v1", outputs=("kernels/x.so",), settings={},
            coupling={"upstream-headers": (), "upstream-files": ("abi/rad_abi.h",),
                      "upstream-source-globs": (), "patch-provided-files": (),
                      "protocol-flags": (), "owned-flags": (), "runtime-env": (),
                      "abi-version": 7, "option-registry": ""},
        )
        self.recipes = self.root / "recipes.toml"
        self.recipes.write_text('pinned = "v1"\n')
        self.vendor = self.root / "vendor"
        self.vendor.mkdir()
        (self.vendor / "do-not-edit").write_text("untouched")
        packaging = self.root / "engines/radiance/fork/packaging.toml"
        packaging.parent.mkdir(parents=True)
        packaging.write_text('[[edit]]\nfile="Dockerfile"\nname="fixture"\nold="FROM base"\nnew="FROM release"\n')
        self.context = SimpleNamespace(
            project_root=self.root,
            engine="radiance", upstream_repo=self.mirror,
            vendor_root=self.vendor, patches_root=self.root / "patches",
        )
        self.descriptor = SimpleNamespace(patch_id="radtest")
        self.patches = [
            patch.object(pin_triage, "recipes_path", return_value=self.recipes),
            patch.object(pin_triage.components, "load_all", return_value={"libfix": self.component}),
            patch.object(pin_triage, "_origin_roots", return_value={"libfix": self.component_root}),
            patch.object(pin_triage.patch_registry, "load_registry", return_value=SimpleNamespace(descriptors=[self.descriptor])),
            patch.object(pin_triage.patch_registry, "load_implementation", return_value=[SimpleNamespace(path="core/engine.cpp")]),
            patch.object(pin_triage, "_patch_sequence", return_value=[]),
        ]
        for mocked in self.patches:
            mocked.start()
            self.addCleanup(mocked.stop)

    def _put(self, file: str, content: str) -> None:
        path = self.source / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    def _source(self, content: str) -> None:
        self._put("libr4d/k.hip", content)

    def _commit(self, message: str) -> None:
        git(self.source, "add", ".")
        git(self.source, "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", message)

    def test_shared_exchange_shadow_is_checked_against_each_card(self):
        root = self.root / "exchange"
        table = root / "components/kernel-shared/exchange/rows.cpp"
        table.parent.mkdir(parents=True)
        table.write_text('"ar_new_host" "ar_known_host"')
        (root / "reference").mkdir()
        (root / "reference/shadows.toml").write_text(
            '[[shadow]]\nlibrary="libexchange"\nrow="ar_known_host"\n')
        for card, name in (("libr3d", "ar_new_host"), ("libr4d", "ar_known_host")):
            rows = root / "target" / card / "rows.cpp"
            rows.parent.mkdir(parents=True)
            rows.write_text(f'"{name}"')
        self.assertEqual(pin_triage._shadow_candidates(root / "base", root / "target", root),
                         {"libexchange_gfx11": ["ar_new_host"]})

    def test_changed_anchors_patch_targets_exact_drift_and_read_only(self):
        state = git(self.source, "status", "--porcelain")
        vendor = (self.vendor / "do-not-edit").read_bytes()
        before_source = (self.source / "libr4d" / "k.hip").read_bytes()
        report = pin_triage.run(engine="radiance", target_ref="v2", context=self.context)
        self.assertEqual(report["commit_count"], 1)
        self.assertEqual(report["verdict"], "patches-affected")
        self.assertEqual(report["rewrite_anchors"]["libr4d/k.hip"], ["libfix/native/k.hip.rw", "libfix/rewrites.txt"])
        self.assertEqual(report["patch_anchors"]["core/engine.cpp"], ["radtest"])
        self.assertTrue(report["core_commit_subjects"][0].endswith("runtime: adjust engine"))
        self.assertEqual(report["counts"]["drift_failures"], 2)
        self.assertEqual(list(report["drift_failures"]), ["libfix/native/k.hip.rw"])
        self.assertIn("block 1", report["drift_details"][0]["failure"])
        self.assertIn("block 2", report["drift_details"][1]["failure"])
        # Block 1's only line changed upstream: nothing of it is left to project. Block 2 finds block 1's output,
        # so with block 1 manual it is manual too, never a guess.
        repair = report["repair"]
        self.assertEqual(repair["verified"], [])
        manual = {item["anchor"]: item for item in repair["manual"]}
        self.assertIn("nothing of it is left", manual["libfix/native/k.hip.rw block 1"]["reason"])
        self.assertEqual(manual["libfix/native/k.hip.rw block 1"]["candidates"][0]["text"], "line ONE")
        self.assertIn("does not apply at the current pin", manual["libfix/native/k.hip.rw block 2"]["reason"])
        self.assertIn("not semantically equal", pin_triage.format_report(report))
        self.assertEqual(git(self.source, "status", "--porcelain"), state)
        self.assertEqual((self.vendor / "do-not-edit").read_bytes(), vendor)
        self.assertEqual((self.source / "libr4d" / "k.hip").read_bytes(), before_source)
        self.assertFalse((self.vendor / "libr4d").exists())

    def test_verdict_drift_only_when_no_patch_target_moves(self):
        with patch.object(pin_triage.patch_registry, "load_registry", return_value=SimpleNamespace(descriptors=[])):
            report = pin_triage.run(engine="radiance", target_ref="v2", context=self.context)
        self.assertEqual(report["verdict"], "drift-only")
        self.assertEqual(report["counts"]["patch_target_files"], 0)
        self.assertEqual(report["counts"]["drift_failures"], 2)

    def test_same_pin_has_clean_verdict(self):
        report = pin_triage.run(engine="radiance", target_ref="v1", context=self.context)
        self.assertEqual(report["verdict"], "clean")
        self.assertEqual(report["counts"]["changed_files"], 0)
        self.assertFalse(report["drift_details"])

    def test_native_block_needs_production_edit_on_existing_file(self):
        from bigcherry.patcher import Edit, FilePatch

        rules = self.component_root / "native" / "k.hip.rw"
        rules.write_text(rules.read_text().replace("line one", "patched line"))
        edit = Edit(id="supply-anchor", anchor="^line one$", mode="replace",
                    text="patched line", guard="^patched line$")
        sequence = [("radtest", FilePatch(path="libr4d/k.hip", edits=(edit,)))]
        with patch.object(pin_triage, "_patch_sequence", return_value=sequence):
            current = pin_triage.run(engine="radiance", target_ref="v1", context=self.context)
            changed = pin_triage.run(engine="radiance", target_ref="v2", context=self.context)
        self.assertEqual(current["drift_failures"], {})
        self.assertIn("libfix/native/k.hip.rw", changed["drift_failures"])
        self.assertEqual((self.vendor / "do-not-edit").read_text(), "untouched")

    def test_rule_for_a_source_a_patch_creates_is_not_pristine_drift(self):
        (self.component_root / "native" / "bc_made.h.rw").write_text("@@ find 1\nx\n@@ replace\ny\n@@ end\n")
        files = [SimpleNamespace(path="core/engine.cpp"), SimpleNamespace(path="libr4d/bc_made.h")]
        with patch.object(pin_triage.patch_registry, "load_implementation", return_value=files):
            report = pin_triage.run(engine="radiance", target_ref="v1", context=self.context)
        self.assertEqual(report["patch_owned_rewrites"], ["libfix/native/bc_made.h.rw"])
        self.assertNotIn("libfix/native/bc_made.h.rw", report["drift_failures"])
        self.assertEqual(report["verdict"], "patches-affected" if report["patch_anchors"] else "clean")
        self.assertIn("checked on the patched tree after rebase", pin_triage.format_report(report))

    def test_rule_for_a_missing_source_no_patch_creates_stays_drift(self):
        (self.component_root / "native" / "bc_orphan.h.rw").write_text("@@ find 1\nx\n@@ replace\ny\n@@ end\n")
        report = pin_triage.run(engine="radiance", target_ref="v1", context=self.context)
        self.assertEqual(report["patch_owned_rewrites"], [])
        self.assertEqual(report["drift_failures"]["libfix/native/bc_orphan.h.rw"], ["libr4d has no source bc_orphan.h"])
        self.assertEqual(report["verdict"], "drift-only")

    def test_coupling_breaks_clean_verdict_at_same_revision(self):
        self.component.coupling["upstream-files"] = ("abi/renamed_header.h",)
        report = pin_triage.run(engine="radiance", target_ref="v1", context=self.context)
        self.assertEqual(report["verdict"], "coupling-affected")
        self.assertGreater(report["counts"]["coupling_failures"], 0)
        self.assertIn("libfix", report["coupling_failures"])

    def test_compose_probes_without_leaking_failed_edits_or_their_dependents(self):
        from bigcherry.patch import patchset, rebase
        from bigcherry.patch.apply import Edit, FilePatch

        units = {
            "broken": (Edit("first", "original", " temporary"), Edit("missing", "absent", " failed")),
            "dependent": (Edit("dependent", "original", " dependent"),),
            "implicit": (Edit("unlisted", "temporary", " consumer"),),
            "absorbed": (Edit("absorbed", "absent", "original"),),
            "working": (Edit("working", "original", " later"),),
        }
        modules = tuple(SimpleNamespace(patch_id=name, requires=("broken",) if name == "dependent" else (),
                                        content_hash=name, conflicts=(), state="validated") for name in units)
        target = self.vendor / "source.cpp"
        target.write_text("original")
        with (patch.object(patchset, "resolve_exact", return_value=patchset.ResolvedPatchSet(modules)),
              patch.object(rebase, "_load_module_patches",
                           side_effect=lambda _, m: [FilePatch(target.name, units[m.patch_id])])):
            good, omitted = pin_triage._triage_patches(self.context, list(units), self.vendor, "v2")
        self.assertEqual(good, ["working"])
        self.assertEqual(target.read_text(), "original")
        self.assertEqual([o["status"] for o in omitted],
                         [rebase.STATUS_FAILED, rebase.STATUS_BLOCKED, rebase.STATUS_QUARANTINED,
                          rebase.STATUS_UPSTREAM_ABSORBED])
        self.assertEqual(omitted[0]["edits"][0]["edit_id"], "missing")
        self.assertEqual(omitted[1]["blocked_by"], ["broken"])

    def test_compose_isolated_sources_continue_after_failure_and_require_all_arches(self):
        from bigcherry.core import config
        from bigcherry.patch import compose_check

        self.context.work_root = self.root
        self.context.config_path = self.root / "config"
        seen = []

        def apply(engine, ids, tree):
            source = tree / "core/engine.cpp"
            self.assertEqual(source.read_text(), "new core\n")
            source.write_text("patched")
            seen.extend(ids)
            if ids == ["broken"]:
                raise compose_check.ComposeError("broken anchor")
            return {"sample": ["core/engine.cpp"]}

        def probe(context, ids, tree, sha):
            if ids == ["broken", "partial"]:
                return ["partial"], [{"patch_id": "broken", "status": "FAILED_NEEDS_RECONCILIATION",
                                       "blocked_by": [], "edits": []}]
            return ids, []

        cfg = SimpleNamespace(sources=["native", "broken", "partial", "working"])
        reports = [compose_check.Report(checked=["gfx1100 a (host pass, syntax)"]),
                   compose_check.Report(checked=["gfx1030 c (device pass, syntax)", "gfx1100 a (host pass, syntax)", "gfx1201 b (device pass, syntax)"])]
        with (patch.object(config, "load", return_value=cfg),
              patch.object(compose_check, "production_ids", side_effect=lambda _, n: {"native": [], "partial": ["broken", n]}.get(n, [n])),
              patch.object(pin_triage, "_triage_patches", side_effect=probe),
              patch.object(compose_check, "apply_to_tree", side_effect=apply),
              patch.object(compose_check, "run", side_effect=reports) as compile_units):
            result = pin_triage.run(engine="radiance", target_ref="v2", context=self.context, compose=True, repair=False)
        self.assertEqual(seen, ["broken", "partial", "working"])
        self.assertEqual(compile_units.call_args.kwargs["mode"], "syntax")
        self.assertEqual(compile_units.call_args.kwargs["touched"], ["core/engine.cpp"])
        self.assertEqual(result["verdict"], "composition-affected")
        self.assertIn("broken anchor", pin_triage.format_report(result))
        cells = result["composition"]["sources"]
        self.assertEqual(cells["partial"]["errors"], ["gfx1030: no compile pass", "gfx1201: no compile pass"])
        self.assertEqual(cells["partial"]["composed"], ["partial"])
        self.assertIn("broken: FAILED_NEEDS_RECONCILIATION", pin_triage.format_report(result))
        self.assertEqual(compile_units.call_args.kwargs["arches"], ["gfx1030", "gfx1100", "gfx1201"])
        self.assertEqual(cells["working"]["errors"], [])
        self.assertEqual(cells["working"]["syntax_checks"], {"gfx1030": 1, "gfx1100": 1, "gfx1201": 1})
        self.assertEqual(cells["native"]["patches"], 0)
        self.assertEqual((self.vendor / "do-not-edit").read_text(), "untouched")
        self.assertFalse(list(self.root.glob("pin-compose-*")))

    def test_abi_move_is_advisory_but_a_missing_abi_fails_composition(self):
        from bigcherry.core import config

        self.context.work_root = self.root
        self.context.config_path = self.root / "config"
        with patch.object(config, "load", return_value=SimpleNamespace(sources={})):
            changed = pin_triage._compose(self.context, "v1", "v2", 8)
            self.assertEqual(changed["abi_mismatch"], {"libfix": 7})
            self.assertTrue(changed["ok"])
            self.assertFalse(pin_triage._compose(self.context, "v1", "v2", None)["ok"])

    def test_shadow_screen_only_reports_new_names_on_the_same_card(self):
        current = self.root / "before"
        target = self.root / "after"
        for root in (current, target):
            (root / "libr3d").mkdir(parents=True)
        (current / "libr3d/r3d_rows.cpp").write_text('ROW("existing")')
        (target / "libr3d/r3d_rows.cpp").write_text('ROW("existing") ROW("fresh") ROW("plain") ROW("known")')
        (self.root / "reference").mkdir()
        (self.root / "reference/shadows.toml").write_text('[[shadow]]\nlibrary="libr3d-bc"\nrow="bc_known"')
        for lib in ("libr3d-bc", "libr4d-bc"):
            folder = self.root / "components" / lib
            folder.mkdir(parents=True)
            (folder / "rows.cpp").write_text('"existing" "bc_fresh" "plain" "bc_known"')
        self.assertEqual(pin_triage._shadow_candidates(current, target, self.root),
                         {"libr3d-bc": ["bc_fresh", "plain"]})

    def test_json_cli_parses_and_scope_is_engine(self):
        self.assertEqual(engine_scope.scope("pin-triage"), engine_scope.ENGINE)
        args = main.build_parser().parse_args(["--engine", "radiance", "pin-triage", "v2", "--json"])
        engine_scope.resolve(args, main.build_parser())
        with patch.object(pin_triage.ProjectContext, "resolve", return_value=self.context):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(args.func(args), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["verdict"], "patches-affected")
        self.assertEqual(sorted(report["repair"]), ["manual", "note", "verified"])
        self.assertEqual(report["counts"]["repair_manual"], 2)

    def test_no_repair_is_the_exposure_only_pass(self):
        args = main.build_parser().parse_args(["--engine", "radiance", "pin-triage", "v2", "--json", "--no-repair"])
        engine_scope.resolve(args, main.build_parser())
        with patch.object(pin_triage.ProjectContext, "resolve", return_value=self.context), \
                patch.object(pin_triage, "_repair", side_effect=AssertionError("repair ran")):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(args.func(args), 0)
        report = json.loads(output.getvalue())
        self.assertIsNone(report["repair"])
        self.assertEqual(report["counts"]["drift_failures"], 2)

    def test_missing_mirror_is_environment_error_not_a_drift_verdict(self):
        context = SimpleNamespace(**{**vars(self.context), "upstream_repo": self.root / "absent"})
        with self.assertRaisesRegex(pin_triage.PinTriageError, "bare mirror"):
            pin_triage.run(engine="radiance", target_ref="v2", context=context)


if __name__ == "__main__":
    unittest.main()
