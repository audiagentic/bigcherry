"""RUM79. The component owns all three units and tracks their upstream methods."""
from pathlib import Path
import tomllib
import unittest

from bigcherry.release.pin_triage import defined_functions, function_text

COMPONENT = Path(__file__).resolve().parents[3] / "components/kv-cache"


class Rad0082ReplacedPoliciesTests(unittest.TestCase):
    def test_each_owned_unit_tracks_its_functions(self):
        units = tomllib.loads((COMPONENT / "origins.toml").read_text())["unit"]
        self.assertEqual({u["upstream-path"] for u in units},
                         {"core/mem/prefix.cpp", "core/mem/kvtier.cpp", "core/mem/prefix_file.cpp"})
        for unit in units:
            source = (COMPONENT / unit["owned-source"]).read_text()
            self.assertFalse(set(defined_functions(source)) - set(unit["functions"]))
            for fn in unit["functions"]:
                self.assertTrue(function_text(source, fn), fn)

    def test_cache_policy_calls_the_component_once(self):
        for unit, cls, members in (
            ("prefix", "PrefixCache", ("evict_lru", "trim_sparing", "drop_clean",
                                       "drop_stragglers", "clear", "drop_offdevice")),
            ("tier", "IdleTiers", ("plan_writeback", "plan")),
        ):
            wrappers = (COMPONENT / "engine" / ("prefix.cpp" if unit == "prefix" else "kvtier.cpp")).read_text()
            policies = (COMPONENT / "engine" / f"{unit}_bc.cpp").read_text()
            for member in members:
                name = f"{cls}::{member}"
                body = "\n".join(function_text(wrappers, name))
                self.assertEqual(body.count(f"return bc_{member}("), 1, name)
                self.assertEqual(len(function_text(policies, f"{cls}::bc_{member}")), 1)
                self.assertFalse(function_text(policies, name))

    def test_no_patch_changes_sources_the_component_replaces(self):
        from bigcherry.patch import patchset, registry

        root = COMPONENT.parents[1] / "patches"
        replaced = {u["upstream-path"] for u in tomllib.loads((COMPONENT / "origins.toml").read_text())["unit"]}
        catalog = registry.load_registry("radiance", root)
        for module in patchset.catalog("radiance", directory=root):
            edits = registry.load_implementation("radiance", catalog.get(module.patch_id), root=root)
            self.assertFalse(replaced.intersection(edit.path for edit in edits), module.patch_id)
