"""The private launcher uses the same model settings with different executors."""
import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml


class Layout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(sys, "path", [str(Path(__file__).parent), *sys.path]):
            cls.module = importlib.import_module("layout")

    def test_one_layout_per_build(self):
        for role in self.module.ROLES:
            with self.subTest(role=role), tempfile.TemporaryDirectory() as d:
                path = self.module.render(role, Path(d))
                cfg = yaml.safe_load(path.read_text())
                self.assertEqual(cfg, self.module.layout(role))
                model = cfg["models"]["hy41"]
                bc = cfg["x-bigcherry"]
                self.assertEqual(cfg["cards"], list(range(model["tp"])))
                self.assertEqual(sum(rank["count"] for rank in bc["ranks"]), model["tp"])
                self.assertEqual(model["ngram-placement"], "ram")
                self.assertEqual(model["kv-cache-dtype"], "i8")
                self.assertEqual(model["kv-cache-tokens"], 32768 if role == "owner" else 1048576)
                self.assertEqual(model["max-model-len"], model["kv-cache-tokens"])
                helper = role in {"cold", "owner", "helpers", "1m-512"}
                for key in ("helpers", "helper", "handoff"):
                    self.assertEqual(key in bc, helper)
                if helper:
                    self.assertEqual(bc["handoff"]["max-rows"], model["max-num-batched-tokens"])
                self.assertEqual("libhyfour" in cfg["server"]["kernels"], role in {"engine", "prefill"})

    def test_shared_model(self):
        control = self.module.layout("shared")
        self.assertEqual(self.module.layout("cold")["models"], control["models"])
        engine = self.module.layout("engine")
        self.assertEqual(engine["models"]["hy41"].pop("max-num-seqs"), 8)
        control["models"]["hy41"].pop("max-num-seqs")
        self.assertEqual(engine["models"], control["models"])
        self.assertEqual(engine["x-bigcherry"]["ranks"], control["x-bigcherry"]["ranks"])
        self.assertEqual(engine["x-bigcherry"]["power"], control["x-bigcherry"]["power"])

    def test_prefill_changes_only_batch(self):
        engine = self.module.layout("engine")
        engine["models"]["hy41"]["max-num-batched-tokens"] = 1024
        self.assertEqual(engine, self.module.layout("prefill"))

    def test_unrecognised_role(self):
        with self.assertRaises(ValueError):
            self.module.layout("unknown")

    def test_four_device_trials_share_one_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            for trial in self.module.TRIALS:
                cfg = yaml.safe_load(self.module.render("prefill", Path(tmp), trial).read_text())
                bc, model = cfg["x-bigcherry"], cfg["models"]["hy41"]
                self.assertIn("ts_pieces=4", bc.pop("tuning")["tune-pin"])
                if trial in ("overlap", "locked"):
                    self.assertEqual(model.pop("kv-cache-method"), "overlap")
                    self.assertEqual(bc["memory"]["host-kv-mib"], 4096)
                    bc["memory"]["host-kv-mib"] = 0
                    if trial == "locked":
                        self.assertEqual(bc["memory"]["host-pool-mib"], 17927)
                        bc["description"] = self.module.layout("prefill")["x-bigcherry"]["description"]
                if trial in ("draft2", "draft4"):
                    self.assertEqual(model["num-speculative-tokens"], int(trial[-1]))
                    self.assertEqual(model.pop("draft-max-lanes"), 1)
                    self.assertEqual(model.pop("draft-hybrid"), "off")
                    model["num-speculative-tokens"] = 0
                self.assertEqual(cfg, self.module.layout("prefill"))
        for role in ("tp3", "helpers", "engine"):
            with self.assertRaises(ValueError):
                self.module.layout(role, "draft2")
