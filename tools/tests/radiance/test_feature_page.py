"""The feature page: complete text for every entry, status words from records only, and no drift."""
import unittest

from bigcherry.analysis import feature_page
from bigcherry.analysis.radiance_catalog import CATALOG, LIMITS, NOT_FEATURES, TEXT
from bigcherry import serving_layouts
from bigcherry.core import paths

CONFIGS = serving_layouts.packed_files(paths.REPO_ROOT)


class FeaturePageTests(unittest.TestCase):
    def test_every_entry_has_text(self):
        self.assertEqual(set(TEXT), {f.feature_id for f in CATALOG})
        self.assertTrue(all(title and summary for title, summary in TEXT.values()))

    def test_every_setting_has_an_entry(self):
        """A setting of a layout, and a hand-off or helper field of the serving schema, needs a feature or a reason."""
        import re

        import yaml

        known = {key for f in CATALOG for key in f.controls.split()} | set(NOT_FEATURES)
        used = set()
        for path in serving_layouts.layout_files(paths.REPO_ROOT):
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
            for model in doc["models"].values():
                used |= set(model)
            used |= {f"server.{key}" for key in doc.get("server", {})}
        # Every x-bigcherry key the reader accepts, from its own table (diagnostics and time limits are not features).
        reader = (paths.REPO_ROOT / "engines/radiance/components/serving/xbigcherry.cpp").read_text(encoding="utf-8")
        table = reader[reader.index(" table = {"):reader.index("static const auto with_limits")]
        sections = re.split(r'\n        \{"([a-z-]+)", \{', table)
        found = dict(zip(sections[1::2], sections[2::2]))
        self.assertTrue({"power", "handoff", "helper", "memory"} <= set(found))
        for section, body in found.items():
            if section != "diagnostics":
                used |= {f"x.{section}.{key}" for key in re.findall(r'\{"([a-z0-9-]+)", Kind::', body)}
        used = {key for key in used if ".".join(key.split(".")[:2]) != "x.power"}   # one entry for the section
        self.assertIn("x.power", known)
        self.assertEqual(sorted(used - known), [], "add a CATALOG entry, or say in NOT_FEATURES why it is none")
        self.assertTrue(set(LIMITS) <= set(TEXT))

    def test_committed_page_is_the_generated_one(self):
        text = feature_page.render(CONFIGS, feature_page.read_proofs(paths.REPO_ROOT / feature_page.PROOFS))
        self.assertEqual((paths.REPO_ROOT / feature_page.PAGE).read_text(encoding="utf-8"), text,
                         "run: python -m bigcherry feature-report --page")

    def test_status_words_follow_the_records(self):
        def one(**record):
            return feature_page.word([{"feature_id": "f", "model": "m", "release": "r1", **record}], "f", "m")

        self.assertEqual(feature_page.word([], "f", "m"), "not proven")
        self.assertEqual(one(answer="acted"), "runs, effect not measured (r1)")
        self.assertEqual(one(answer="acted", evidence="e.md"), "proven (r1, [record](e.md))")
        self.assertEqual(one(answer="idle"), "not proven")
        self.assertEqual(one(answer="ignored"), "not supported")
        self.assertEqual(one(answer="does_not_apply", reason="a dense model"), "does not apply: a dense model")

    def test_a_switched_off_feature_is_not_listed_as_set(self):
        feature = next(f for f in CATALOG if f.feature_id == "speculation")
        self.assertEqual(feature_page.settings(feature, {"num-speculative-tokens": 0, "x": {}}), {})
        self.assertEqual(feature_page.settings(feature, {"num-speculative-tokens": 3, "x": {}}),
                         {"num-speculative-tokens": 3})


if __name__ == "__main__":
    unittest.main()
