"""The private layout and optional power setting are ordinary editable files."""
import json
import unittest
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


class RuntimeConfig(unittest.TestCase):
    def test_control(self):
        settings = yaml.safe_load((HERE / "hy41-shared.yaml").read_text())
        model, = settings["models"].values()
        self.assertEqual(settings["x-bigcherry"]["power"]["profile"], "stock")
        self.assertNotIn("helpers", settings["x-bigcherry"])
        cfg = json.loads((HERE / "target.json").read_text())
        self.assertEqual(len(cfg["experts_per_rank"]), model["tp"])
        self.assertEqual(sum(cfg["experts_per_rank"]), 512)
        self.assertEqual(model["num-speculative-tokens"], 0)
        self.assertEqual(model["kv-cache-method"], "overlap")

    def test_tuning_only_caps_gfx1100_engine_clocks(self):
        profiles = yaml.safe_load((HERE / "power-profiles.xtx2750.yaml").read_text())["profiles"]
        self.assertEqual(profiles["default"], {"extends": "stock"})
        trial = profiles["xtx2750"]
        self.assertEqual(trial["default_mode"], "observe")
        rule, = trial["rules"]
        self.assertEqual((rule["role"], rule["arch"]), ("engine", "gfx1100"))
        self.assertEqual(rule["settings"], {"sclk_max_mhz": 2750})
