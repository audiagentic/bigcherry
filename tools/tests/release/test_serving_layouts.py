"""RSC50's rules for layouts/radiance: one ordered production layout a model, one name across both folders, an index entry
for every test layout."""
from __future__ import annotations

import tomllib
import unittest

import yaml

from bigcherry import serving_layouts
from bigcherry.core import paths

ROOT = paths.REPO_ROOT


def problems(production: dict, test: dict, index: dict, experimental: set) -> list[str]:
    """``production`` and ``test`` are {layout name: parsed YAML}; ``index`` is the parsed index.toml."""
    found = [f"{name}: a name exists once across both folders" for name in sorted(set(production) & set(test))]
    models = {name: next(iter(data["models"])) for name, data in production.items()}
    ordered = {model: entry["layout"] for model, entry in index["production"].items() if entry.get("ordered")}
    if len(set(models.values())) != len(models):
        found.append("production holds two layouts of one model")
    if ordered != {model: name for name, model in models.items()}:
        found.append("production differs from the ordered layouts of the index")
    if set(index["test"]) != set(test):
        found.append(f"test layouts and index entries differ: {sorted(set(index['test']) ^ set(test))}")
    for name, entry in index["test"].items():
        if entry.get("state") not in ("new", "starts", "eligible", "rejected") or not entry.get("question") or not entry.get("plan"):
            found.append(f"{name}: the index needs question, plan and a state")
        elif entry["state"] in ("eligible", "rejected") and not entry.get("evidence"):
            found.append(f"{name}: {entry['state']} without evidence")
    for name, data in production.items():
        libraries = {k.strip() for k in str(data.get("server", {}).get("kernels", "")).split(",")}
        found += [f"{name}: production names the experimental library {lib}" for lib in sorted(libraries & experimental)]
    return found


def load(folder: str) -> dict:
    return {p.stem: yaml.safe_load(p.read_text(encoding="utf-8")) for p in (ROOT / folder).glob("*.yaml")}


class ServingLayouts(unittest.TestCase):
    def setUp(self):
        self.production, self.test = (load(folder) for folder in serving_layouts.FOLDERS)
        self.index = tomllib.loads((ROOT / serving_layouts.INDEX).read_text(encoding="utf-8"))
        components = (ROOT / "engines/radiance/components").glob("*/component.toml")
        self.experimental = {data["name"] for data in (tomllib.loads(p.read_text(encoding="utf-8")) for p in components)
                             if data.get("experimental")}

    def test_the_checked_in_layouts_keep_the_rules(self):
        self.assertEqual(problems(self.production, self.test, self.index, self.experimental), [])

    def test_each_rule_catches_its_break(self):
        model = {"models": {"qwen4": {}}, "server": {"kernels": "libr3d-exp,libref"}}
        name = next(iter(self.test))
        breaks = {
            "two layouts of one model": ({**self.production, "second": model}, self.test, self.index, set()),
            "once across both folders": ({**self.production, name: model}, self.test, self.index, set()),
            "index entries differ": (self.production, {**self.test, "unlisted": model}, self.index, set()),
            "experimental library": ({**self.production, "second": model}, self.test, self.index, {"libr3d-exp"}),
        }
        for expected, arguments in breaks.items():
            with self.subTest(expected):
                self.assertTrue(any(expected in line for line in problems(*arguments)), problems(*arguments))


if __name__ == "__main__":
    unittest.main()
