"""The HY01 reference input check does not constrain runtime settings."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from lock_target import verify_inputs

HERE = Path(__file__).resolve().parent


class ReferenceInputs(unittest.TestCase):
    def test_heat_size_before_model_read(self):
        with self.assertRaisesRegex(ValueError, "heat"):
            verify_inputs(None, HERE / "target.json")

    def test_new_heat_order_does_not_require_compilation(self):
        with tempfile.TemporaryDirectory() as root:
            model = Path(root) / "model"
            heat = Path(root) / "heat"
            # A tiny stand-in for the reference draft planes.
            model.write_bytes(b"abc")
            with patch("lock_target.directory", return_value={"plane": [(0, 3)]}), patch(
                "lock_target.STOCK_PLANES", hashlib.sha256(b"abc").hexdigest()
            ):
                for value in (0, 1):
                    heat.write_bytes(bytes([value]) * 262144)
                    verify_inputs(model, heat)
                model.write_bytes(b"xyz")
                with self.assertRaisesRegex(ValueError, "DFly"):
                    verify_inputs(model, heat)

    def test_tuning_only_caps_gfx1100_engine_clocks(self):
        profiles = yaml.safe_load((HERE / "power-profiles.xtx2750.yaml").read_text())["profiles"]
        self.assertEqual(profiles["default"], {"extends": "stock"})
        trial = profiles["xtx2750"]
        self.assertEqual(trial["default_mode"], "observe")
        rule, = trial["rules"]
        self.assertEqual((rule["role"], rule["arch"]), ("engine", "gfx1100"))
        self.assertEqual(rule["settings"], {"sclk_max_mhz": 2750})
