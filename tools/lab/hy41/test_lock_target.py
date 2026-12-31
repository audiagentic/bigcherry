"""Offline checks for the frozen integrated Hy4.1 build."""

import json
import tempfile
import unittest
from pathlib import Path

from lock_target import HERE, emit, verify_inputs


class LockTarget(unittest.TestCase):
    def test_profile(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            target = HERE / "target.json"
            cfg = directory / "layout"
            header = directory / "profile.h"
            emit(target, cfg, header)
            self.assertIn("gfx1030", header.read_text())
            self.assertIn("host-kv-mib: 4096", (cfg / "hy41-shared.yaml").read_text())
            for key, value in [
                ("layout_sha256", "0" * 64),
                ("engine_archs", ["gfx1100"] * 3),
                ("expert_device", {"arch": "gfx1030", "min_free_mib": 1}),
                ("expert_device", {"arch": "gfx1100", "min_free_mib": 16300}),
                ("cold_experts_per_layer", [20, 46, 46]),
            ]:
                with self.subTest(key=key, value=value):
                    altered = json.loads(target.read_text())
                    altered[key] = value
                    path = directory / "altered.json"
                    path.write_text(json.dumps(altered))
                    with self.assertRaises(ValueError):
                        emit(path, cfg, directory / "bad.h")
                    self.assertFalse((directory / "bad.h").exists())

    def test_reject_untrained_heat(self):
        with self.assertRaisesRegex(ValueError, "heat"):
            verify_inputs(None, HERE / "target.json", "0" * 64)
