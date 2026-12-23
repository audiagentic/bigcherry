"""A composition of clean radiance source fails on an edit whose guard already matches, instead of dropping it."""
from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bigcherry.patch import apply as patcher  # noqa: E402
from bigcherry.patch import source as psi  # noqa: E402
from bigcherry.patch.apply import Edit, FilePatch  # noqa: E402

#: The second edit's guard matches the text the first one adds.
FIRST = Edit(id="e1", anchor="one", text="\nMARKER")
SECOND = Edit(id="e2", anchor="two", text="\nOTHER MARKER", guard="MARKER")

PATCH_PY = """\
from bigcherry.patcher import Edit, FilePatch
STATE = 'untested'
GROUP = 'core'
PATCHES = [FilePatch(path='a.txt', edits=(%s))]
"""
E1 = "Edit(id='e1', anchor='one', text='\\nMARKER'),"
E2 = "Edit(id='e2', anchor='two', text='\\nOTHER MARKER', guard='MARKER'),"


class CheckTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "a.txt").write_text("one\ntwo\n", encoding="utf-8")

    def _error(self, patches, engine="radiance"):
        results = patcher.apply_all(patches, self.root)
        self.assertTrue(all(result.ok for result in results))
        return patcher.skipped_edit_error(engine, results)

    def test_names_the_edit_an_earlier_edit_of_the_patch_hid(self) -> None:
        error = self._error([FilePatch(path="a.txt", edits=(FIRST, SECOND))])
        self.assertIn("edit e2 of a.txt was skipped", error)
        self.assertNotIn("edit e1", error)

    def test_names_the_edit_an_earlier_patch_hid(self) -> None:
        error = self._error([FilePatch(path="a.txt", edits=(FIRST,)), FilePatch(path="a.txt", edits=(SECOND,))])
        self.assertIn("edit e2 of a.txt was skipped", error)

    def test_clean_composition_passes_and_a_second_application_stays_harmless(self) -> None:
        patches = [FilePatch(path="a.txt", edits=(FIRST,))]
        self.assertIsNone(self._error(patches))
        composed = (self.root / "a.txt").read_text(encoding="utf-8")
        again = patcher.apply_all(patches, self.root)
        self.assertTrue(all(result.ok for result in again))
        self.assertEqual(patcher.skipped_edits(again), [("a.txt", "e1")])
        self.assertEqual((self.root / "a.txt").read_text(encoding="utf-8"), composed)


class ComposerTests(unittest.TestCase):
    """The same through a composer: radiance refuses, llama.cpp builds as before."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.source, self.patches_root = base / "source", base / "patches"
        self.source.mkdir()
        self.patches_root.mkdir()
        (self.source / "a.txt").write_text("one\ntwo\n", encoding="utf-8")
    def _write(self, patch_id: str) -> None:
        (self.patches_root / f"{patch_id}.py").write_text(PATCH_PY % (E1 + E2), encoding="utf-8")

    def _compose(self, engine: str, patch_id: str) -> str:
        self._write(patch_id)
        composition = [(patch_id, hashlib.sha256((self.patches_root / f"{patch_id}.py").read_bytes()).hexdigest())]
        psi._apply_composition(self.source, composition, overlay_root=None, engine=engine,
                               patches_root=self.patches_root)
        return (self.source / "a.txt").read_text(encoding="utf-8")

    def test_radiance_refuses(self) -> None:
        with self.assertRaisesRegex(psi.PatchSourceIsolationError, "rad0001_flat: edit e2 of a.txt was skipped"):
            self._compose("radiance", "rad0001_flat")

    def test_llamacpp_with_a_skipped_edit_builds_as_before(self) -> None:
        self.assertEqual(self._compose("llamacpp", "0001_flat"), "one\nMARKER\ntwo\n")


def _pinned_radiance() -> Path | None:
    try:
        from bigcherry.patch import pinned_source
        return pinned_source.pinned_checkout("radiance")
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError):
        return None


@unittest.skipUnless(_pinned_radiance(), "needs the pinned radiance checkout")
class EverySourceTests(unittest.TestCase):
    """Every named radiance source, alone and with each experiment it admits."""

    def test_no_edit_is_skipped(self) -> None:
        from bigcherry.campaign import source as campaign_source
        from bigcherry.core import config
        from bigcherry.core.context import ProjectContext
        from bigcherry.patch import patchset, registry

        context = ProjectContext.resolve(engine="radiance")
        recipes = config.load(context.config_path)
        catalog = patchset.catalog("radiance", directory=context.patches_root)
        patches = registry.load_registry("radiance", context.patches_root)
        pristine = _pinned_radiance()
        composed, errors = set(), []
        for experiment in (None, *recipes.experiments):
            for name in recipes.sources:
                try:
                    plan = campaign_source.source_plan_for(
                        "radiance", recipes, name, catalog=catalog, catalog_directory=context.patches_root,
                        experiment=experiment)
                    plan = campaign_source.resolve_materialization_inputs("radiance", context, plan)
                except (ValueError, campaign_source.CampaignSourceError):
                    # An experiment a source cannot take; every source must still resolve on its own.
                    if experiment is None:
                        raise
                    continue
                if plan.patch_ids in composed:
                    continue
                composed.add(plan.patch_ids)
                loaded = [patch for patch_id in plan.patch_ids for patch in registry.load_implementation(
                    "radiance", patches.get(patch_id), root=context.patches_root)]
                results = patcher.apply_all(loaded, pristine, dry_run=True)
                if error := patcher.skipped_edit_error("radiance", results):
                    errors.append(f"source {name}, experiment {experiment}:\n{error}")
        self.assertTrue(composed)
        self.assertEqual(errors, [], "\n".join(errors))


if __name__ == "__main__":
    unittest.main()
