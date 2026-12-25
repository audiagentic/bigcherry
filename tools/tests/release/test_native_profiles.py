"""A serving config is its native YAML (the TOML catalogue is gone); the release ships exactly those files."""
from __future__ import annotations

import importlib.util
import re
import tempfile
import unittest
from pathlib import Path

import yaml

from bigcherry import serving_layouts
from bigcherry.release import runtime_assets as assets

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "layouts/radiance"
SERVING = ROOT / "engines/radiance/components/serving"
NAMES = sorted(p.stem for p in serving_layouts.packed_files(ROOT))


def load(name: str) -> dict:
    return yaml.safe_load((serving_layouts.layout_path(ROOT, name)).read_text(encoding="utf-8"))


def paths(document: dict) -> dict:
    """Every leaf of a config as {yaml path: value}; description, variant-of, differs and recommended (bc-serve init's
    choice) are provenance, not settings."""
    leaves: dict = {}

    def walk(node, prefix):
        if isinstance(node, dict):
            for key, value in node.items():
                walk(value, f"{prefix}.{key}" if prefix else key)
        else:
            leaves[prefix] = node

    walk({k: v for k, v in document.items() if k != "x-bigcherry"}, "")
    walk({k: v for k, v in document["x-bigcherry"].items()
          if k not in ("description", "variant-of", "differs", "recommended")}, "x-bigcherry")
    return leaves


class NativeProfileTests(unittest.TestCase):
    def test_the_release_ships_exactly_the_config_yaml_files(self):
        self.assertEqual(set(assets.NATIVE_RELEASE_PROFILES), {p.name for p in serving_layouts.packed_files(ROOT)})
        self.assertEqual(list(assets.NATIVE_RELEASE_PROFILES), sorted(assets.NATIVE_RELEASE_PROFILES))
        for name in assets.NATIVE_RELEASE_PROFILES:
            self.assertRegex(name, r"^[a-z0-9-]+\.yaml$")

    def test_each_yaml_names_one_model_and_a_card_per_rank(self):
        for name in NAMES:
            with self.subTest(name=name):
                text = (serving_layouts.layout_path(ROOT, name)).read_text(encoding="utf-8")
                tp = int(re.search(r"^    tp: (\d+)$", text, re.M).group(1))
                cards = re.search(r"^cards: \[(.*)\]$", text, re.M).group(1).split(", ")
                self.assertEqual(cards, [str(i) for i in range(tp)])
                self.assertEqual(len(re.findall(r"^    model: ", text, re.M)), 1)

    def test_the_released_set_follows_the_configs_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            configs = root / serving_layouts.FOLDERS[1]
            configs.mkdir(parents=True)
            self.assertEqual(assets.native_release_profiles(root), ())
            (configs / "zz-new.yaml").write_text("x: 1\n")
            (configs / "aa-first.yaml").write_text("x: 1\n")
            (configs / "notes.txt").write_text("not a config\n")
            self.assertEqual(assets.native_release_profiles(root), ("aa-first.yaml", "zz-new.yaml"))
            (configs / "aa-first.yaml").unlink()
            self.assertEqual(assets.native_release_profiles(root), ("zz-new.yaml",))

    def test_the_install_side_names_no_config(self):
        cpp = (SERVING / "release_archive.cpp").read_text(encoding="utf-8")
        self.assertNotIn("kNativeProfiles", cpp)
        self.assertNotRegex(cpp, r'"configs/(flashnext|qwen)')

    def test_each_config_has_a_closed_x_bigcherry_section(self):
        for name in NAMES:
            with self.subTest(name=name):
                section = load(name)["x-bigcherry"]
                self.assertEqual(section["schema"], 1)
                # A shipped config names no power profile (the host's `default` applies) or `stock`, the one profile every
                # host has; the config's comment says why.
                if "power" in section:
                    self.assertEqual(section["power"], {"profile": "stock"})
                self.assertTrue(section["description"] and section["ranks"])
                self.assertLessEqual(set(section), {"schema", "description", "variant-of", "recommended", "differs", "ranks", "helpers",
                                                    "service", "memory", "handoff", "helper", "kernels", "tuning", "diagnostics", "power"})
                tp = next(iter(load(name)["models"].values()))["tp"]
                self.assertEqual(sum(r["count"] for r in section["ranks"]), tp)
                self.assertEqual("variant-of" in section, "differs" in section)

    def test_every_config_states_its_kv_dtype(self):
        """A shipped config's cache must not come from bc-serve's fallback, which follows the standard and can change."""
        for name in NAMES:
            with self.subTest(name=name):
                model = next(iter(load(name)["models"].values()))
                self.assertIn("kv-cache-dtype", model)

    def test_the_resolver_fallback_is_the_standard_kv_dtype(self):
        source = (SERVING / "serving.cpp").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r'add\("engine\.kv_cache_dtype", "string", "(\w+)"', source), ["bf16_i8"])

    def test_a_variant_differs_from_its_base_exactly_where_it_says(self):
        for name in NAMES:
            section = load(name)["x-bigcherry"]
            if "variant-of" not in section:
                continue
            with self.subTest(name=name):
                mine, base = paths(load(name)), paths(load(section["variant-of"]))
                actual = {k for k in mine.keys() | base.keys() if mine.get(k) != base.get(k) and k != "server.port"}
                self.assertEqual(actual, set(section["differs"]))

    def test_the_resolver_test_presets_are_generated_from_the_yaml_files(self):
        """A preset (test_config_presets.inc) is named after, and generated from, its shipped YAML: it cannot drift."""
        spec = importlib.util.spec_from_file_location("gen_fixture_presets", SERVING / "gen_fixture_presets.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name in NAMES:
            model, = load(name)["models"].values()
            steps = model.get("prefill-interleave")
            with self.subTest(name=name):
                preset = module.preset(serving_layouts.layout_path(ROOT, name))
                if type(steps) is int:
                    self.assertIn(f'tuning.prefill_interleave={steps}"', preset)
                else:
                    self.assertNotIn("tuning.prefill_interleave=", preset)
        self.assertEqual((SERVING / "test_config_presets.inc").read_text(encoding="utf-8"), module.render(),
                         "run engines/radiance/components/serving/gen_fixture_presets.py --write")


if __name__ == "__main__":
    unittest.main()
