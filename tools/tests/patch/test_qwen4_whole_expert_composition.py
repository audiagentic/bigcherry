"""Card-free admission of the promoted Qwen4 whole-expert split and device weight tables: both are in the managed
radiance source, no experiment selects them, and the exact composition resolves each once with its prerequisites."""
from __future__ import annotations

import unittest
from unittest import mock

from bigcherry.core import config, engines, paths
from bigcherry.patch import patchset

WHOLE = "rad0101_qwen4_whole_expert_split"
TABLES = "rad0102_native_device_weight_tables"


class Qwen4WholeExpertCompositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        layout = engines.load(paths.REPO_ROOT, "radiance")
        with mock.patch.object(config, "_sdk_root", return_value=paths.REPO_ROOT):
            cls.recipes = config.load(layout.recipes_path(paths.REPO_ROOT))
        cls.root = layout.patches_root(paths.REPO_ROOT)

    def test_no_experiment_selects_the_promoted_patches(self):
        for name, experiment in self.recipes.experiments.items():
            self.assertNotIn(WHOLE, experiment.patches, name)
            self.assertNotIn(TABLES, experiment.patches, name)
        self.assertNotIn("qwen4-whole-expert", self.recipes.experiments)
        self.assertNotIn("qwen4-whole-expert-device-tables", self.recipes.experiments)

    def test_exact_source_composition_resolves_both_once(self):
        production = [
            item
            for group in self.recipes.sources["radiance"].patch_sets
            for item in self.recipes.patch_sets[group].patches
        ]
        selection = patchset.resolve_exact("radiance", production, directory=self.root, required_state=None)
        selected = [module.patch_id for module in selection.modules]
        for item in (WHOLE, TABLES):
            self.assertEqual(selected.count(item), 1)
        self.assertIn("rad0002_moe_remote_handoff", selected)


if __name__ == "__main__":
    unittest.main()
