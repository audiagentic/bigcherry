"""Card-free admission of the Qwen4 whole-expert + native weight-table experiment.

This is a composition contract, not evidence of a prequeued worker, a device
build, output parity, or the historical serving throughput.
"""
from __future__ import annotations

import unittest
from unittest import mock

from bigcherry.core import config, engines, paths
from bigcherry.patch import patchset


class Qwen4CombinedExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        layout = engines.load(paths.REPO_ROOT, "radiance")
        with mock.patch.object(config, "_sdk_root", return_value=paths.REPO_ROOT):
            cls.recipes = config.load(layout.recipes_path(paths.REPO_ROOT))
        cls.root = layout.patches_root(paths.REPO_ROOT)

    def test_selection_is_explicit_and_default_off(self):
        recipes = self.recipes
        whole = recipes.experiments["qwen4-whole-expert"].patches
        tables = recipes.experiments["native-device-weight-tables"].patches
        combined = recipes.experiments["qwen4-whole-expert-device-tables"].patches
        self.assertEqual(combined, whole + tables)
        self.assertEqual(len(combined), len(set(combined)))
        self.assertEqual(len(whole), 1)
        self.assertEqual(len(tables), 1)
        for source in recipes.sources.values():
            selected = {
                item
                for group in source.patch_sets
                for item in recipes.patch_sets[group].patches
            }
            self.assertTrue(set(combined).isdisjoint(selected), source.name)

    def test_exact_source_composition_resolves_both_packages_and_prerequisites(self):
        recipes = self.recipes
        production = [
            item
            for group in recipes.sources["radiance"].patch_sets
            for item in recipes.patch_sets[group].patches
        ]
        combined = recipes.experiments["qwen4-whole-expert-device-tables"].patches
        selection = patchset.resolve_exact(
            "radiance", [*production, *combined], directory=self.root,
            required_state=None,
        )
        selected = [module.patch_id for module in selection.modules]
        for item in combined:
            self.assertEqual(selected.count(item), 1)
            self.assertTrue((self.root / item / "patch.toml").is_file())
        self.assertIn("rad0002_moe_remote_handoff", selected)
        self.assertLess(selected.index(combined[0]), selected.index(combined[1]))


if __name__ == "__main__":
    unittest.main()
