"""Host-only feature review, including synthetic RAD metadata with no tensor payload."""
import json
import struct
import tempfile
import unittest
from pathlib import Path

from bigcherry.analysis.radiance_features import CATALOG, metadata, read_config, review
from bigcherry.cli import engine_scope, feature_report
from bigcherry.cli.main import build_parser
from bigcherry.core import engines, feature_registry, paths


def collect(*args):
    parser = build_parser()
    options = parser.parse_args(["feature-report", *map(str, args)])
    engine_scope.resolve(options, parser)
    return feature_report.collect(options)


def pack(path, **fields):
    strings = bytearray(b"\0unseen\0")

    def add(text):
        offset = len(strings)
        strings.extend(text.encode() + b"\0")
        return offset

    rows = b"".join(struct.pack("<QI4xq", add(k), 1 if isinstance(v, int) else 2,
                                v if isinstance(v, int) else add(v)) for k, v in fields.items())
    header = struct.pack("<II30Q", 0x31444152, 2, 248 + len(strings) + len(rows),
                         1, 0, 0, 0, 0, 248, len(strings), 248 + len(strings), len(fields), *([0] * 20))
    path.write_bytes(header + strings + rows)


class FeatureReportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.pack = self.root / "model.rad"
        self.yaml = self.root / "new.yaml"
        self.yaml.write_text("models:\n  unseen:\n    model: model.rad\n    num-speculative-tokens: 3\n")

    def test_roster_and_catalog_coverage(self):
        report = collect("--all")
        ids = {f.feature_id for f in CATALOG}
        self.assertEqual(len(ids), len(CATALOG))
        self.assertTrue(set(feature_registry.feature_ids(engines.RADIANCE)) <= ids)
        self.assertTrue({f"NCK{i}" for i in range(13, 22)} <= {f.plan for f in CATALOG})
        root = paths.REPO_ROOT / "engines" / engines.RADIANCE / "configs"
        self.assertEqual({p.stem for p in root.rglob("*.yaml")}, {p["name"] for p in report["profiles"]})
        for p in report["profiles"]:
            self.assertEqual(p["unclassified"], [], p["name"])
            self.assertEqual(set(p["features"]), ids)
        self.assertEqual(report, collect("--all"))

    def test_only_stock_power_is_classified(self):
        from bigcherry.analysis.radiance_features import _unclassified

        self.assertEqual(_unclassified({"x": {"power": {"profile": "stock"}}}), [])
        self.assertEqual(_unclassified({"x": {"power": {"profile": "efficient"}}}), ["x.power.profile"])

    def test_live_provider_inventory(self):
        inventory = collect("--inventory")["inventory"]
        self.assertFalse(inventory["unresolved_patch_references"])
        for group in ("patches", "components"):
            self.assertTrue(inventory[group])
            for name, provider in inventory[group].items():
                self.assertTrue(provider["features"], name)
        self.assertIn("expert_workers", inventory["components"]["moe-remote"]["features"])
        self.assertNotIn("libr3d-exp", inventory["components"])

    def test_native_tuning_rows_have_a_feature(self):
        from bigcherry.analysis.radiance_features import native_options
        from bigcherry.bench.radiance_lab_records import TUNING_DIAGNOSTIC_OPTIONS, reconcile_tuning_diagnostics

        rows = [{"option": flag, "source": "default", "value": "1"} for flag in TUNING_DIAGNOSTIC_OPTIONS]
        rows.append({"option": "--api-key", "value": "private", "source": "env"})
        native = {"startup_failed": False, "unsupported_configuration": False, "configuration": rows}
        observed = native_options(reconcile_tuning_diagnostics(native, {"--tp": "1"}))
        self.assertNotIn("--api-key", observed)
        self.assertEqual(observed["--draft-depth"]["features"], ["adaptive_mtp"])
        self.assertEqual(observed["--prefill-span-pass"]["features"], ["grouped_prefill"])
        self.assertEqual([flag for flag, row in observed.items() if not row["features"]], [])

    def test_equal_depth_does_not_identify_drafter(self):
        for fields, trait in [({"mtp.n_layers": "1"}, "mtp"),
                              ({"draft.architectures": "DFlash2DraftModel"}, "dflash2"), ({}, None)]:
            pack(self.pack, n_expert=0, **fields)
            result = collect(self.yaml, "--model-root", self.root)["profiles"][0]
            self.assertEqual(result["features"]["expert_workers"]["state"], "inapplicable")
            for fid in ("mtp", "dflash2"):
                self.assertIs(result["traits"][fid], True if trait == fid else None)
        self.assertEqual(len(list(self.root.iterdir())), 2)

    def test_new_model_without_preset(self):
        pack(self.pack, n_expert=512, **{"dsa.topk": "2048", "mtp.n_layers": "1",
                                         "draft.architectures": "DFlash2DraftModel"})
        profile = collect("--container", self.pack)["profiles"][0]
        self.assertEqual(profile["metadata"]["architecture"], "unseen")
        self.assertTrue(all(profile["traits"][k] for k in ("moe", "sparse", "mtp", "dflash2")))
        self.assertEqual(profile["features"]["helper_combine"]["state"], "unknown")

    def test_conflicts_and_disabled(self):
        cfg = {"x": {"memory": {"new-field": 3}}, "tp": 3, "tp-ownership": "ffn=1,2", "expert-split": "1,1,1",
               "draft-window": "adaptive", "draft-depth": "adaptive", "draft-suffix": True,
               "pipelined-prefill": "off", "prefill-span-pass": "step", "new-option": True}
        result = review("example", cfg, {"n_expert": 4})
        self.assertEqual(result["unclassified"], ["new-option", "x.memory.new-field"])
        for fid in ("adaptive_mtp", "suffix", "expert_split", "ownership", "grouped_prefill"):
            self.assertEqual(result["features"][fid]["state"], "blocked")
        self.assertEqual(result["features"]["pipelined_prefill"]["state"], "disabled")

    def test_diff_and_gap_grouping(self):
        other = self.root / "other.yaml"
        other.write_text(self.yaml.read_text().replace(": 3", ": 0"))
        data = collect(self.yaml, other, "--diff", "--model-root", self.root)
        self.assertIn("speculation", data["changes"])
        self.assertEqual(data["profiles"][0]["container"], "missing")
        gaps = [g for g in data["gaps"] if g["feature_id"] == "expert_workers"]
        self.assertEqual([g["profiles"] for g in gaps], [["new", "other"]])

    def test_admission_snapshot_is_unbound(self):
        entries = [dict(engine=engines.RADIANCE, feature_id=fid, state="active",
                        observed_at="2026-01-01T00:00:00Z", reason_code="configured", reason_detail="test")
                   for fid in feature_registry.feature_ids(engines.RADIANCE)]
        snapshot = self.root / "admission.json"
        snapshot.write_text(json.dumps(entries))
        result = collect(self.yaml, "--snapshot", snapshot)
        self.assertEqual(result["unbound_admission"]["mtp"]["interpretation"], "speculative depth only")
        self.assertEqual(result["profiles"][0]["features"]["mtp"]["state"], "unknown")
        snapshot.write_text(json.dumps(entries[:-1]))
        with self.assertRaises(ValueError):
            collect("--snapshot", snapshot)

    def test_refuse_bad_inputs(self):
        self.yaml.write_text("models: {x: {model: x, model: y}}")
        with self.assertRaises(ValueError):
            read_config(self.yaml)
        self.yaml.write_text("models: {x: {model: ../outside.rad}}")
        with self.assertRaises(ValueError):
            collect(self.yaml, "--model-root", self.root)
        self.pack.write_bytes(b"RAD1")
        with self.assertRaises(ValueError):
            metadata(self.pack)
        pack(self.pack, n_expert=0)
        buf = bytearray(self.pack.read_bytes())
        struct.pack_into("<Q", buf, 64, 1 << 40)
        self.pack.write_bytes(buf)
        with self.assertRaises(ValueError):
            metadata(self.pack)
