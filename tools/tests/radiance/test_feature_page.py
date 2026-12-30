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
        proofs = feature_page.read_proofs(paths.REPO_ROOT / feature_page.PROOFS)
        for page, kernels in ((feature_page.PAGE, False), (feature_page.KERNEL_PAGE, True)):
            self.assertEqual((paths.REPO_ROOT / page).read_text(encoding="utf-8"),
                             feature_page.render(CONFIGS, proofs, kernels=kernels),
                             "run: python -m bigcherry feature-report --page")

    def test_cells_follow_the_records(self):
        def one(**record):
            return feature_page.word([{"feature_id": "f", "model": "m", "release": "bc-radiance-1", **record}], "f", "m")

        self.assertEqual(feature_page.word([], "f", "m"), ("no recorded test yet", ""))
        self.assertEqual(feature_page.word([], "f", "m", used=False), ("not used", ""))
        self.assertEqual(one(answer="acted"), ("1", ""))
        self.assertEqual(feature_page.word([{"feature_id": "f", "model": "m", "answer": "acted", "release": "lab 1"}],
                                           "f", "m", used=False), ("not used today; test build", ""))
        two = [{"feature_id": "f", "model": "m", "answer": "acted", "release": f"bc-radiance-{n}", "evidence": f"{n}.md"}
               for n in (1, 2)]
        two[0]["measurement"] = "+11 %"
        self.assertEqual(feature_page.word(two, "f", "m"), ("[2](2.md), [1](1.md)", "+11 % ([1](1.md))"))
        self.assertEqual(one(answer="acted", evidence="e.md", measurement="+11 %"), ("[1](e.md)", "+11 %"))
        self.assertEqual(one(answer="idle"), ("not proven", ""))
        self.assertEqual(one(answer="ignored"), ("not supported", ""))
        self.assertEqual(one(answer="does_not_apply", reason="a dense model"), ("does not apply: a dense model", ""))

    def test_every_table_lists_every_model(self):
        import re

        page = (paths.REPO_ROOT / feature_page.PAGE).read_text(encoding="utf-8")
        tables = re.findall(r"^\| Model \| Test \| Measured \|\n\|---\|---\|---\|\n((?:\|.*\n)+)", page, re.M)
        self.assertGreater(len(tables), 10)
        for table in tables:
            self.assertEqual([line.split("|")[1].strip() for line in table.splitlines()],
                             ["flashnext", "glimmer", "nemochonk", "qwen27b", "qwen4"])

    def test_groups_sources_and_records(self):
        self.assertEqual({f.group for f in CATALOG}, set(feature_page.GROUPS))
        page = (paths.REPO_ROOT / feature_page.PAGE).read_text()
        kernels = (paths.REPO_ROOT / feature_page.KERNEL_PAGE).read_text()
        self.assertIn(f"]({feature_page.KERNEL_PAGE.name})", page)
        for group in feature_page.GROUPS:
            self.assertEqual(page.count(f"\n## {group}\n"), 1)
        for file in serving_layouts.layout_files(paths.REPO_ROOT):
            self.assertNotIn(file.stem, page + kernels)
        for name in ("libexchange_gfx11.so", "libr4d-bc.so", "libr3moe.so", "libr2d-bc.so",
                     "attn_decode_h128_gqa16w_b16i8kv_bc", "| `bf16_i8` | BF16 | INT8 |"):
            self.assertIn(name, page + kernels)
        for proof in feature_page.read_proofs(paths.REPO_ROOT / feature_page.PROOFS):
            self.assertIn(proof["feature_id"], TEXT)
            if "evidence" in proof:
                self.assertTrue((paths.REPO_ROOT / feature_page.PAGE.parent / proof["evidence"]).is_file())
            if "measurement" in proof:
                self.assertIn(proof["measurement"], page + kernels)
        for row in feature_page.read_proofs(paths.REPO_ROOT / feature_page.POWER):
            if "evidence" in row:
                self.assertTrue((paths.REPO_ROOT / feature_page.PAGE.parent / row["evidence"]).is_file())

    def test_registered_rows_include_standalone_descriptors_and_gemv(self):
        import re

        source = (feature_page.COMPONENTS / "libr4d-bc/extra_rows.cpp").read_text()
        # Require a fourth field (description) to skip the three-string kOps list.
        names = set(re.findall(r'\{\s*"([^"]+)"\s*,\s*"\w+"\s*,\s*"\w+"\s*,\s*"', source))
        self.assertIn("moe_gemm_w4a8", names)
        names.remove("moe_gemm_w4a8")  # base descriptor, renamed by the GEMV factory
        names.add("moe_gemm_w4a8_gemv_bc")
        rows = feature_page.libraries()
        actual = {line.split("`")[3] for line in rows if line.startswith("| `libr4d-bc` |")}
        self.assertEqual(actual, names)
        self.assertTrue({"gemm_iq8r_nt_m16_bc", "qkv_norm_rope_kv_store_h128_b16i8_bc"} <= actual)

    def test_unknown_operation_names_the_row(self):
        from unittest.mock import patch

        with patch.object(feature_page, "registered_rows", return_value=[("new_row", "new_op")]):
            with self.assertRaisesRegex(ValueError, "new_op.*new_row"):
                feature_page.libraries()

    def test_disabled_fallback_and_stock_power_have_no_example(self):
        features = {f.feature_id: f for f in CATALOG}
        for off in (False, "off"):
            self.assertEqual(feature_page.settings(features["draft_fallback"], {"draft-hybrid": off}), {})
        for profile in ("stock", "efficient"):
            config = {"x": {"power": {"profile": profile}}}
            self.assertEqual(bool(feature_page.settings(features["power_profile"], config)), profile != "stock")

    def test_public_copy_uses_release_links(self):
        page = feature_page.render(CONFIGS, feature_page.read_proofs(paths.REPO_ROOT / feature_page.PROOFS),
                                   public=True)
        self.assertIn("](without-p2p.md)", page)
        self.assertIn("/releases/tag/bc-radiance-2130.10.0", page)
        self.assertNotIn("../evidence/", page)

    def test_every_example_parses_and_names_no_layouts_path(self):
        import re

        import yaml

        page = (paths.REPO_ROOT / feature_page.PAGE).read_text(encoding="utf-8")
        fragments = re.findall(r"^```yaml\n(.*?)^```", page, re.M | re.S)
        self.assertGreater(len(fragments), 10)
        for fragment in fragments:
            self.assertIsInstance(yaml.safe_load(fragment), dict, fragment)
        self.assertNotIn("@layouts/", page)
        self.assertIn(feature_page.OWN_HEAT, page)

    def test_every_patch_and_component_of_production_belongs_to_a_feature(self):
        import tomllib

        from bigcherry.campaign import source
        from bigcherry.core import config
        from bigcherry.core.context import ProjectContext
        from bigcherry.patch import patchset

        context = ProjectContext.resolve(engine="radiance")
        plan = source.source_plan_for(
            context.engine, config.load(context.config_path), "radiance",
            catalog=patchset.catalog(context.engine, directory=context.patches_root), catalog_directory=context.patches_root)
        named = {word for feature in CATALOG for word in feature.provider.split()}
        patches = {patch_id.split("_")[0] for patch_id in plan.patch_ids}
        self.assertTrue(patches)
        self.assertEqual(sorted(patches - named), [], "name the patch in the provider of its CATALOG entry")
        declaration = tomllib.loads((paths.REPO_ROOT / "engines/radiance/engine.toml").read_text(encoding="utf-8"))
        components = {name for name, path in declaration["components"].items()
                      if not tomllib.loads((paths.REPO_ROOT / path / "component.toml").read_text(encoding="utf-8")).get("experimental")}
        self.assertEqual(sorted(components - named), [], "name the component in the provider of its CATALOG entry")

    def test_launcher_keys_are_known_and_engine_keys_are_options(self):
        from bigcherry.analysis import feature_keys

        reader = (paths.REPO_ROOT / "engines/radiance/components/serving/xbigcherry.cpp").read_text(encoding="utf-8")
        used = set()
        for path in serving_layouts.layout_files(paths.REPO_ROOT):
            used |= {f"x.{key}" for key in feature_page.read_config(path)["x"]}
        for feature in CATALOG:
            for key in feature.controls.split():
                if key.startswith("x.") and key not in used:
                    self.assertTrue(all(f'"{part}"' in reader for part in key.split(".")[1:]), key)
        options = '"--tp" "--p2p"'
        catalog = [CATALOG[0].__class__("f", "P", "native", "tp no-such-key x.a server.b", "t")]
        self.assertEqual(feature_keys.unknown_engine_keys(options, catalog), ["f: no-such-key"])

    def test_a_switched_off_feature_is_not_listed_as_set(self):
        feature = next(f for f in CATALOG if f.feature_id == "speculation")
        self.assertEqual(feature_page.settings(feature, {"num-speculative-tokens": 0, "x": {}}), {})
        self.assertEqual(feature_page.settings(feature, {"num-speculative-tokens": 3, "x": {}}),
                         {"num-speculative-tokens": 3})


if __name__ == "__main__":
    unittest.main()
