"""A serving config is its native YAML (the TOML catalogue is gone), one file per layout under layouts/radiance."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

import yaml

from bigcherry import serving_layouts

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "layouts/radiance"
SERVING = ROOT / "engines/radiance/components/serving"
NAMES = sorted(p.stem for p in serving_layouts.packed_files(ROOT))


def load(name: str) -> dict:
    return yaml.safe_load((serving_layouts.layout_path(ROOT, name)).read_text(encoding="utf-8"))


def load_any(name: str) -> dict:
    """A layout by name, packed or not."""
    found, = CONFIGS.glob(f"*/{name}.yaml")
    return yaml.safe_load(found.read_text(encoding="utf-8"))


def differences(mine: dict, base: dict) -> set:
    """The settings two configs do not share. The port says where a server listens, not what it does."""
    a, b = paths(mine), paths(base)
    return {k for k in a.keys() | b.keys() if a.get(k) != b.get(k) and k != "server.port"}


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
    def test_each_yaml_names_one_model_and_a_card_per_rank(self):
        for name in NAMES:
            with self.subTest(name=name):
                text = (serving_layouts.layout_path(ROOT, name)).read_text(encoding="utf-8")
                tp = int(re.search(r"^    tp: (\d+)$", text, re.M).group(1))
                cards = re.search(r"^cards: \[(.*)\]$", text, re.M).group(1).split(", ")
                self.assertEqual(cards, [str(i) for i in range(tp)])
                self.assertEqual(len(re.findall(r"^    model: ", text, re.M)), 1)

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
                self.assertLessEqual(set(section), {"schema", "description", "variant-of", "recommended", "differs", "ranks", "helpers", "min-release", "calibration",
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
        for found in sorted(CONFIGS.glob("*/*.yaml")):
            section = load_any(found.stem)["x-bigcherry"]
            if "variant-of" not in section:
                continue
            with self.subTest(name=found.stem):
                actual = differences(load_any(found.stem), load_any(section["variant-of"]))
                self.assertEqual(actual, set(section["differs"]))

    def test_the_variant_comparison_sees_a_changed_added_and_dropped_setting(self):
        base = {"server": {"port": 1}, "models": {"m": {"tp": 1, "gone": 2}}, "x-bigcherry": {"description": "base"}}
        mine = {"server": {"port": 2}, "models": {"m": {"tp": 2}}, "x-bigcherry": {"description": "mine", "new": 3}}
        self.assertEqual(differences(mine, base), {"models.m.tp", "models.m.gone", "x-bigcherry.new"})

if __name__ == "__main__":
    unittest.main()
