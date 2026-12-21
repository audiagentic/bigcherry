"""Check Nano experiment isolation and reference selection before leasing."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import yaml

SOURCE = Path(__file__).resolve().parents[2] / "lab/radiance/nck_trace_configs.py"
spec = importlib.util.spec_from_file_location("configs", SOURCE)
configs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(configs)


class Configs(unittest.TestCase):
    def test_comparisons(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = root / "jobs"
            configs.generate(root, ["a", "b", "c"], root / "docs", jobs, 4096, 512)

            def model(key):
                return yaml.safe_load((jobs / f"{key}.yaml").read_text())["models"][
                    "nemochonk"
                ]

            ref = model("record")
            self.assertEqual(ref["rank-devices"], "c")
            self.assertEqual(ref["kld-record"], model("reference")["kld-ref"])
            for arm in ("pair", "three"):
                prefix = f"{arm}4096-"
                serial = model(prefix + "record")
                pipe = model(prefix + "pipe")
                self.assertEqual(serial["kld-record"], pipe["kld-ref"])
                self.assertNotEqual(serial["kld-record"], ref["kld-record"])
                self.assertEqual(model(prefix + "tp1")["kld-ref"], ref["kld-record"])
                self.assertEqual(model(arm)["model"], ref["model"])
                self.assertEqual(pipe["tp-ownership"], serial["tp-ownership"])
                self.assertEqual(pipe["pipelined-prefill-min-rows"], 512)
                self.assertEqual(serial["pipelined-prefill"], "off")
                self.assertEqual(pipe["pipelined-prefill"], "on")
                self.assertEqual(pipe["max-num-batched-tokens"], 4096)
                self.assertEqual(pipe["num-speculative-tokens"], 0)
                self.assertEqual(pipe["expert-split"], "164,164,184")
                self.assertEqual(pipe["kv-cache-dtype"], "bf16")
                self.assertEqual(pipe["rank-devices"], "a,b,c")
                self.assertTrue((jobs / ("forced" + arm)).is_dir())
            with self.assertRaises(FileExistsError):
                configs.generate(root, ["a", "b", "c"], root / "docs", jobs, 2048, 256)

    def test_reject_duplicate_rank(self):
        with self.assertRaises(ValueError):
            configs.model_config(Path("models"), ["a", "b", "b"], "pair", 2048, 256)
