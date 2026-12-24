"""The feature page: complete text for every entry, status words from records only, and no drift."""
import unittest

from bigcherry.analysis import feature_page
from bigcherry.analysis.radiance_catalog import CATALOG, TEXT
from bigcherry.core import paths

CONFIGS = paths.REPO_ROOT / "engines" / "radiance" / "configs"


class FeaturePageTests(unittest.TestCase):
    def test_every_entry_has_text(self):
        self.assertEqual(set(TEXT), {f.feature_id for f in CATALOG})
        self.assertTrue(all(title and summary for title, summary in TEXT.values()))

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
