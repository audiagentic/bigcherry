"""MRC04 contract: narrow keys, provenance and lock-safe store (no engine needed)."""

import re
import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

from bigcherry.core import paths
from bigcherry.__main__ import main
from bigcherry.core import calibration_records as cr

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/calibration"


class CalibrationRecordsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.inputs = {
            "model": "m1",
            "engine_cards": [{"arch": "gfx1201"}],
            "helper_cards": [],
        }
        self.absent = {
            k: "not observed"
            for k in cr.key_declaration("radiance.live_policy")["quantity_fields"]
            if k != "txn_p50_ns"
        }
        self.record = cr.new_record(
            "radiance.live_policy",
            self.inputs,
            {"measurements": {"txn_p50_ns": 100}, "absent": self.absent},
            {
                "build_id": "a" * 64,
                "plan_key": "b" * 64,
                "source_revision": "rev-main",
                "run_id": "run-a",
                "host_facts_digest": "c" * 64,
                "recorded_at": "2026-11-20",
            },
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_narrow_key_across_builds_and_nonkey_inputs(self):
        other = copy.deepcopy(self.record)
        other["provenance"].update(
            {"build_id": "d" * 64, "plan_key": "e" * 64, "run_id": "run-b"}
        )
        self.assertEqual(cr.validate_record(other), other)
        self.assertEqual(self.record["key"]["sha256"], other["key"]["sha256"])
        changed = cr.new_record(
            "radiance.live_policy",
            self.inputs | {"engine_build": "x"},
            other["quantities"],
            other["provenance"],
        )
        self.assertEqual(changed["key"], self.record["key"])
        inputs = dict(self.inputs, model="m2")
        self.assertNotEqual(
            cr.new_record(
                "radiance.live_policy",
                inputs,
                self.record["quantities"],
                other["provenance"],
            )["key"],
            self.record["key"],
        )
        for forbidden in ("engine_build", "host_pool_mib", "helper_budgets_mib"):
            invalid = copy.deepcopy(self.record)
            invalid["key"]["inputs"][forbidden] = "x"
            with self.assertRaises(cr.CalibrationError):
                cr.validate_record(invalid)

    def test_atomic_put_get_and_explicit_replace(self):
        store = cr.CalibrationStore(self.root)
        store.put(self.record)
        self.assertEqual(
            store.get("radiance.live_policy", self.record["key"]["sha256"]), self.record
        )
        with self.assertRaisesRegex(cr.CalibrationError, "already exists"):
            store.put(self.record)
        updated = copy.deepcopy(self.record)
        updated["quantities"]["measurements"]["txn_p50_ns"] = 200
        store.put(updated, replace=True)
        self.assertEqual(
            store.get("radiance.live_policy", self.record["key"]["sha256"]), updated
        )
        self.assertEqual(len(store.list()), 1)
        self.assertTrue((self.root / ".lock").exists())

    def test_quantity_partition_is_strict(self):
        missing = copy.deepcopy(self.record)
        missing["quantities"]["absent"].pop("hot_set_k")
        with self.assertRaisesRegex(cr.CalibrationError, "hot_set_k"):
            cr.validate_record(missing)
        invalid = copy.deepcopy(self.record)
        invalid["quantities"]["measurements"]["txn_p50_ns"] = -1
        with self.assertRaises(cr.CalibrationError):
            cr.validate_record(invalid)

    def test_native_identity_matches_the_declared_fields(self):
        import re

        source = (
            Path(__file__).resolve().parents[3]
            / "engines/radiance/components/serving/plan_cache.cpp"
        ).read_text()
        body = re.search(r"Json policy_identity\(const Json& spec\) \{(.*?)\n\}", source, re.DOTALL).group(1)
        cards = re.search(r'return \{\{"engine_cards", engines\}, \{"helper_cards", helpers\}\};', source)
        self.assertIsNotNone(cards)
        native = {"engine_cards", "helper_cards", *re.findall(r'identity\["([^"]+)"\]', body)}
        self.assertEqual(
            sorted(native), cr.key_declaration("radiance.live_policy")["key_fields"]
        )

    def test_locked_racing_writers_publish_one_complete_record(self):
        from concurrent.futures import ThreadPoolExecutor

        store = cr.CalibrationStore(self.root)
        with ThreadPoolExecutor(max_workers=8) as pool:
            jobs = [
                pool.submit(store.put, copy.deepcopy(self.record)) for _ in range(8)
            ]
        outcomes = []
        for result in jobs:
            try:
                result.result()
                outcomes.append("written")
            except cr.CalibrationError as exc:
                self.assertIn("already exists", str(exc))
                outcomes.append("duplicate")
        self.assertEqual(outcomes.count("written"), 1)
        self.assertEqual(
            store.get("radiance.live_policy", self.record["key"]["sha256"]), self.record
        )

    def test_bad_hash_and_traversal_are_refused(self):
        record = copy.deepcopy(self.record)
        record["key"]["sha256"] = "f" * 64
        with self.assertRaisesRegex(cr.CalibrationError, "digest"):
            cr.validate_record(record)
        with self.assertRaises(cr.CalibrationError):
            cr.CalibrationStore(self.root).get("../../other", "a" * 64)
        bad = copy.deepcopy(self.record)
        bad["provenance"].pop("host_facts_digest")
        with self.assertRaises(cr.CalibrationError):
            cr.validate_record(bad)

    def test_new_form_reads_migrated_fixture(self):
        # The store the native converter writes for the production record of 2026-11-20 (the C++ test
        # bc_live_policy_migrate_test keeps this fixture equal to the converter's output).
        fixture = FIXTURES / "production-2026-11-20.migrated.toml"
        before = fixture.read_bytes()
        rows = cr.read_native_toml(fixture)
        self.assertEqual([row["status"] for row in rows], ["current"])
        key = "gfx1201 / gfx1100,gfx1100,gfx1030 / test-model"
        self.assertEqual(rows[0]["key"], key)
        record = rows[0]["record"]
        self.assertEqual(record["key"]["inputs"]["model"], "test-model")
        self.assertEqual(
            record["provenance"]["build_id"],
            "e75a7480d023bf57f7a1db66cc26581813411ddd4521a19db5424008061ffb24",
        )
        self.assertIn("abort_quiescent_ns", record["quantities"]["absent"])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["calibration", "validate", "--store", str(fixture)]), 0)
        self.assertEqual(json.loads(output.getvalue())["valid"], 1)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["calibration", "list", "--store", str(fixture)]), 0)
        self.assertEqual(json.loads(output.getvalue())[0]["key"], key)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(
                main(["calibration", "show", "--store", str(fixture), "--kind", "radiance.live_policy", "--key", key]),
                0,
            )
        self.assertEqual(json.loads(output.getvalue())["record"], record)
        self.assertEqual(fixture.read_bytes(), before)

    def test_bad_native_rows_are_reported_not_activated(self):
        text = (FIXTURES / "production-2026-11-20.migrated.toml").read_text()
        path = self.root / "bad.toml"
        path.write_text(text.replace("heat_watermarked = 0", "heat_watermarked = 2"))
        self.assertEqual([row["status"] for row in cr.read_native_toml(path)], ["invalid"])
        path.write_text(text + text[text.index("\n[[live_policy_record]]"):])
        with self.assertRaisesRegex(cr.CalibrationError, "second record of one identity"):
            cr.read_native_toml(path)

    def test_what_serving_refuses_is_never_current(self):
        text = (FIXTURES / "production-2026-11-20.migrated.toml").read_text()
        path = self.root / "row.toml"
        for old, new in (
            ('layout = "flashnext-4gpu"\nobjective', 'objective'),      # required text field
            ('objective = "balanced"\nseeded', 'objective = ""\nseeded'),
            ("txn_p50_ns = 3028779239", "txn_p50_ns = 4028779239"),     # above p95
            ("lane_lost_ns = 12613082", "hot_set_k = 12613082"),        # a prior among the costs
            ("lane_lost_ns = 12613082", "lane_lost_ns = 12613082\nunheard_of_ns = 1"),
        ):
            self.assertIn(old, text)
            path.write_text(text.replace(old, new, 1))
            self.assertEqual([row["status"] for row in cr.read_native_toml(path)], ["invalid"], new)

    def test_the_native_quantity_names_are_the_ones_serving_reads(self):
        source = (paths.REPO_ROOT / "engines/radiance/components/serving/live_policy_migrate.cpp").read_text()
        for function, names in (("cost_names", cr._NATIVE_COSTS), ("prior_names", cr._NATIVE_PRIORS)):
            body = source[source.index(f"{function}() {{"):]
            self.assertEqual(set(re.findall(r'"(\w+)"', body[:body.index("};")])), names, function)

    def test_a_store_in_an_old_form_is_refused_with_the_command(self):
        for name in ("production-2026-11-20.toml", "production-2026-11-19-with-hash-only.toml"):
            with self.assertRaisesRegex(cr.CalibrationError, "bc-serve calibration-migrate --store"):
                cr.read_native_toml(FIXTURES / name)
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(
                main(["calibration", "validate", "--store", str(FIXTURES / "production-2026-11-20.toml")]), 1
            )


if __name__ == "__main__":
    unittest.main()
