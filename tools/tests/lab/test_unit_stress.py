"""Card-free stress orchestration and fingerprint tests (no HIP calls)."""
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab.radiance import unit_harness as uh
from lab.radiance import unit_stress as us


class StressTests(unittest.TestCase):
    def test_native_shapes_are_policy_derived(self):
        spec = {"shapes": [[12, 32], [32, 32], [128, 64]],
                "rows": [1, 5, 16, 65, 128]}
        self.assertEqual(us.selected_cases(spec, uh), "128:64:16,128:64:128")
        self.assertEqual(us.selected_cases({"cases": []}, uh), "")

    def test_hash_and_reference_mismatch_and_first_time(self):
        f = {"cases": {}, "iterations": 0}
        h = {"A": "1234567890123456", "B": "0000000000000000"}
        self.assertFalse(us.update_cases(f, h, 0.1))
        self.assertFalse(us.update_cases(f, h, 0.2))
        errors = us.update_cases(f, {"A": "abcdefabcdefabcd", "B": h["B"]}, 0.3)
        self.assertEqual(len(errors), 1)
        self.assertEqual(f["cases"]["A"]["iterations"], 3)
        self.assertEqual(f["cases"]["A"]["mismatches"], 1)
        self.assertEqual(f["cases"]["A"]["first_mismatch_seconds"], 0.3)
        self.assertEqual(f["cases"]["B"]["mismatches"], 0)
        # After a missing inventory, do not quietly account a partial iteration.
        self.assertTrue(us.update_cases(f, {"A": h["A"]}, 0.4))
        self.assertEqual(f["iterations"], 3)
        self.assertTrue(us.update_cases(f, h, 0.5,
                                        {"A": "ffffffffffffffff", "B": h["B"]}))
        self.assertEqual(f["cases"]["A"]["mismatches"], 2)
        self.assertTrue(us.update_cases({"cases": {}, "iterations": 0}, h, 0.1,
                                        {"A": h["A"]}))

    def fake_state(self, parent, name="gdn_scan"):
        b = parent / ("built-" + name)
        b.mkdir()
        for filename in ("plugin.so", "selftest", "reference.so"):
            (b / filename).write_text("mock HAMMERDONE " if filename == "selftest" else "mock",
                                      encoding="utf-8")
        state = {
            "family": name, "arch": "gfx1201",
            "selftest": str(b / "selftest"), "plugin": str(b / "plugin.so"),
            "reference_plugin": str(b / "reference.so"),
            "artifact_sha256": {"plugin": name, "selftest": name, "family_policy": name},
        }
        (b / "build.json").write_text(json.dumps(state), encoding="utf-8")
        return b

    def test_integration_fake_runner_stops_on_wrong_hash_and_keeps_logs(self):
        from bigcherry.hardware import lease
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build = self.fake_state(root)
            out = root / "stress"
            call = []
            def runner(binary, plugin, argv, env, timeout, *, stop_event=None):
                call.append((argv, env, timeout))
                digest = "0000000000000001" if len(call) == 1 else "0000000000000002"
                return "UNITDEVICE 0000:09:00.0 gfx1201\nUNITHASH scan " + digest + "\n"
            with patch.object(lease, "held_by_this_process", return_value=True), \
                 patch.object(uh, "require_artifacts"), \
                 patch.object(uh, "device_index", return_value="2"), \
                 patch.object(uh, "run_selftest", side_effect=runner), \
                 patch.object(us, "read_telemetry", return_value={"sensors": {"fake": 1}}):
                result = us.stage_stress(
                    out, bdf="0000:09:00.0", minutes=0.25, reference=None,
                    build_dirs=[build], workers=1, telemetry_seconds=0.01, uh=uh, min_mean_power_fraction=0.6)
            self.assertEqual(result["verdict"], "NONPASS")
            self.assertEqual(result["families"]["gdn_scan"]["cases"]["scan"]["mismatches"], 1)
            self.assertGreaterEqual(len(call), 2)
            self.assertEqual(call[0][0], ["--case", "gdn_chunk_scan_k128_v128_c64_bf16"])
            self.assertEqual(call[0][1]["UH_DET_GENERIC"], "1")
            self.assertTrue((out / "stress-run-000001-gdn_scan.log").is_file())
            self.assertTrue((out / "stress-run-000002-gdn_scan.log").is_file())
            self.assertTrue((out / "stress-telemetry.jsonl").is_file())
            self.assertEqual(json.loads((out / "stress.json").read_text())["status"], "complete")

    def test_fake_oracle_failure_stops_even_with_a_hash(self):
        from bigcherry.hardware import lease
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build = self.fake_state(root)
            def bad(*args, **kwargs):
                return ("UNITDEVICE 0000:09:00.0 gfx1201\n"
                        "UNITHASH scan 0000000000000001\n  FAIL numeric oracle\n")
            with patch.object(lease, "held_by_this_process", return_value=True), \
                 patch.object(uh, "require_artifacts"), \
                 patch.object(uh, "device_index", return_value="2"), \
                 patch.object(uh, "run_selftest", side_effect=bad), \
                 patch.object(us, "read_telemetry", return_value={}):
                result = us.stage_stress(
                    root / "out", bdf="0000:09:00.0", minutes=0.2,
                    reference=None, build_dirs=[build], workers=1,
                    telemetry_seconds=0.01, uh=uh, min_mean_power_fraction=0.6)
            self.assertEqual(result["verdict"], "NONPASS")
            self.assertIn("numeric oracle", str(result["failures"]))
            self.assertEqual(result["iterations"], 0)

    def test_lease_and_reference_provenance_refusal(self):
        from bigcherry.hardware import lease
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build = self.fake_state(root)
            with patch.object(lease, "held_by_this_process", return_value=False), \
                 self.assertRaisesRegex(uh.HarnessError, "GPU lease"):
                us.stage_stress(root / "out", bdf="0000:09:00.0", minutes=0.1,
                                reference=None, build_dirs=[build], workers=1,
                                telemetry_seconds=1, uh=uh, min_mean_power_fraction=0.6)
            self.assertFalse((root / "out" / "stress.json").exists())
            stock = root / "stock.json"
            stock.write_text(json.dumps({"status": "complete", "verdict": "PASS",
                                         "arch": "gfx1201", "bdf": "0000:03:00.0",
                                         "families": {"gdn_scan": {}}}))
            with patch.object(lease, "held_by_this_process", return_value=True), \
                 patch.object(uh, "require_artifacts"), \
                 patch.object(uh, "device_index", return_value="0"), \
                 self.assertRaisesRegex(uh.HarnessError, "same physical card"):
                us.stage_stress(root / "out", bdf="0000:09:00.0", minutes=0.1,
                                reference=stock, build_dirs=[build], workers=1,
                                telemetry_seconds=1, uh=uh, min_mean_power_fraction=0.6)

    def test_timeout_cancels_stuck_runner_and_keeps_nonpass_evidence(self):
        from bigcherry.hardware import lease
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build = self.fake_state(root)
            def hung(binary, plugin, argv, env, timeout, *, stop_event=None):
                self.assertIsNotNone(stop_event)
                self.assertTrue(stop_event.wait(2), "controller failed to cancel hung child")
                return "FAIL stress cancelled\n"
            with patch.object(lease, "held_by_this_process", return_value=True), \
                 patch.object(uh, "require_artifacts"), \
                 patch.object(uh, "device_index", return_value="0"), \
                 patch.object(uh, "run_selftest", side_effect=hung), \
                 patch.object(us, "read_telemetry", return_value={}):
                result = us.stage_stress(
                    root / "out", bdf="0000:09:00.0", minutes=0.001,
                    reference=None, build_dirs=[build], workers=1,
                    telemetry_seconds=0.01, uh=uh, min_mean_power_fraction=0.6)
            self.assertEqual(result["verdict"], "NONPASS")
            self.assertTrue(any("deadline exceeded" in err for err in result["failures"]))
            self.assertTrue((root / "out" / "stress-run-000001-gdn_scan.log").exists())

    def test_passing_stock_reference_and_bad_profile_mismatch(self):
        from bigcherry.hardware import lease
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build = self.fake_state(root)
            stamp = {"hash": "1111111111111111", "offset": 0}
            def runner(binary, plugin, argv, env, timeout, *, stop_event=None):
                clock.now += 25.0  # one run's length, on the clock the controller reads
                return ("UNITDEVICE 0000:09:00.0 gfx1201\n"
                        "UNITHASH state " + stamp["hash"] + "\n")
            def sensors(bdf):
                return {
                    "controls": {"vddgfx_offset_mv": stamp["offset"],
                                 "sclk_offset_mhz": 0, "power_cap_w": 300000000},
                    "device_identity": {"device": "mock"}, "default_cap_uw": 300000000,
                    "sensors": {"temp1_input": {"value": 50000, "unit": "mC", "status": "supported"}, "power1_average": {"value": 240000000, "unit": "uW", "status": "supported"}},
                }
            # Only a run moves this clock, so two runs fit the one-minute window on a runner of any speed.
            clock = SimpleNamespace(now=0.0, time=time.time)
            clock.monotonic = lambda: clock.now
            with patch.object(us, "time", clock), \
                 patch.object(lease, "held_by_this_process", return_value=True), \
                 patch.object(uh, "require_artifacts"), \
                 patch.object(uh, "device_index", return_value="2"), \
                 patch.object(uh, "run_selftest", side_effect=runner), \
                 patch.object(us, "read_telemetry", side_effect=sensors):
                stock = us.stage_stress(
                    root / "stock", bdf="0000:09:00.0", minutes=1.0,
                    reference=None, build_dirs=[build], workers=1,
                    telemetry_seconds=0.01, uh=uh, min_mean_power_fraction=0.6)
                self.assertEqual(stock["verdict"], "PASS", stock["failures"])
                self.assertEqual(stock["families"]["gdn_scan"]["cases"]["state"]["iterations"], 2)
                self.assertEqual(stock["power_state_first"]["controls"]["vddgfx_offset_mv"], 0)
                stamp["offset"] = -100
                stamp["hash"] = "2222222222222222"
                bad = us.stage_stress(
                    root / "bad", bdf="0000:09:00.0", minutes=1.0,
                    reference=root / "stock" / "stress.json",
                    build_dirs=[build], workers=1, telemetry_seconds=0.01, uh=uh, min_mean_power_fraction=0.6)
            self.assertEqual(bad["verdict"], "NONPASS", bad["failures"])
            self.assertEqual(bad["families"]["gdn_scan"]["cases"]["state"]["mismatches"], 1)
            self.assertIn("stock=", " ".join(bad["failures"]), bad["failures"])
            self.assertEqual(bad["power_state_first"]["controls"]["vddgfx_offset_mv"], -100)

    def test_changed_power_readback_cancels_stress(self):
        from bigcherry.hardware import lease
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build = self.fake_state(root)
            samples = []
            def runner(binary, plugin, argv, env, timeout, *, stop_event=None):
                self.assertTrue(stop_event.wait(2))
                return "FAIL stress cancelled\n"
            def sensors(bdf):
                samples.append(1)
                return {"controls": {"vddgfx_offset_mv": 0 if len(samples) == 1 else -100},
                        "default_cap_uw": 300000000, "device_identity": {"device": "mock"}}
            with patch.object(lease, "held_by_this_process", return_value=True), \
                 patch.object(uh, "require_artifacts"), \
                 patch.object(uh, "device_index", return_value="0"), \
                 patch.object(uh, "run_selftest", side_effect=runner), \
                 patch.object(us, "read_telemetry", side_effect=sensors):
                result = us.stage_stress(
                    root / "out", bdf="0000:09:00.0", minutes=0.1,
                    reference=None, build_dirs=[build], workers=1,
                    telemetry_seconds=0.01, uh=uh, min_mean_power_fraction=0.6)
            self.assertEqual(result["verdict"], "NONPASS")
            self.assertTrue(any("power controls" in err for err in result["failures"]))
            self.assertGreaterEqual(result["telemetry_samples"], 2)

    def test_concurrent_workers_different_families(self):
        from bigcherry.hardware import lease
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = self.fake_state(root, "gdn_scan")
            b = self.fake_state(root, "rmsnorm")
            barrier = threading.Barrier(2)
            completed = []
            def runner(binary, plugin, argv, env, timeout, *, stop_event=None):
                completed.append(argv[1])
                if len(completed) <= 2:
                    barrier.wait(timeout=2)
                # Stop promptly after the first full wave.
                return ("UNITDEVICE 0000:09:00.0 gfx1201\nUNITHASH " + argv[1]
                        + " 0000000000000001\n  FAIL fake oracle\n")
            with patch.object(lease, "held_by_this_process", return_value=True), \
                 patch.object(uh, "require_artifacts"), \
                 patch.object(uh, "device_index", return_value="0"), \
                 patch.object(uh, "run_selftest", side_effect=runner), \
                 patch.object(us, "read_telemetry", return_value={}):
                result = us.stage_stress(
                    root / "stress", bdf="0000:09:00.0", minutes=0.25,
                    reference=None, build_dirs=[a,b], workers=2,
                    telemetry_seconds=0.01, uh=uh, min_mean_power_fraction=0.6)
            self.assertEqual(result["verdict"], "NONPASS")
            self.assertEqual(len(completed), 2)
            self.assertEqual(set(completed), {
                "gdn_chunk_scan_k128_v128_c64_bf16", "rmsnorm_bf16"})


    def test_hammer_transcript_requires_monotone_completions(self):
        transcript = (
            "HAMMERBASE gemm_i8a8_tiled 1111111111111111\n"
            "HAMMERCHECK gemm_i8a8_tiled 4000 0.2 1111111111111111\n"
            "HAMMERCHECK gemm_i8a8_tiled 8000 0.4 2222222222222222\n"
            "HAMMERDONE gemm_i8a8_tiled 1 8000 2 100.0 4000 0.4\n"
        )
        record, errors = us.parse_hammer(transcript, "gemm_i8a8_tiled")
        self.assertFalse(errors)
        self.assertEqual(record["done"]["queue_depth"], 4000)
        self.assertEqual(record["checks"][1], (8000, 0.4, "2222222222222222"))
        self.assertTrue(us.parse_hammer(transcript.replace("8000 0.4", "3000 0.4", 1),
                                        "gemm_i8a8_tiled")[1])
        self.assertTrue(us.parse_hammer("HAMMERCHECK gemm_i8a8_tiled 2 0.1 abc\n",
                                        "gemm_i8a8_tiled")[1])
        self.assertTrue(us.parse_hammer(transcript.replace("HAMMERDONE", "HAMMERSKIP"),
                                        "gemm_i8a8_tiled")[1])

    def test_hammer_stock_reference_low_load_and_bad_hash(self):
        from bigcherry.hardware import lease
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build = self.fake_state(root, "i8a8")
            stamp = {"hash": "1111111111111111", "power": 240000000}
            launches = []
            def runner(binary, plugin, argv, env, timeout, *, stop_event=None):
                time.sleep(0.04)  # allow multiple telemetry ticks as a sustained process would
                launches.append((argv, env))
                row = env["UH_HAMMER_ROW"]
                digest = stamp["hash"]
                return (f"UNITDEVICE 0000:09:00.0 gfx1201\n"
                        f"HAMMERBASE {row} {digest}\n"
                        f"HAMMERCHECK {row} 4000 0.2 {digest}\n"
                        f"HAMMERCHECK {row} 8000 0.4 {digest}\n"
                        f"HAMMERDONE {row} 0 8000 2 100.0 4000 0.4\n")
            def sensors(bdf):
                return {
                    "controls": {"vddgfx_offset_mv": 0, "sclk_offset_mhz": 0,
                                 "power_cap_w": 300000000},
                    "default_cap_uw": 300000000, "device_identity": {"device": "mock"},
                    "sensors": {"power1_average": {"status": "supported", "value": stamp["power"]}},
                }
            opts = dict(bdf="0000:09:00.0", minutes=0.001, build_dirs=[build],
                        workers=1, telemetry_seconds=0.01, uh=uh, hammer=True,
                        check_seconds=0.2, calibrate_iterations=32,
                        min_mean_power_fraction=0.6)
            with patch.object(lease, "held_by_this_process", return_value=True), \
                 patch.object(uh, "require_artifacts"), \
                 patch.object(uh, "device_index", return_value="2"), \
                 patch.object(uh, "run_selftest", side_effect=runner), \
                 patch.object(us, "read_telemetry", side_effect=sensors):
                stock = us.stage_stress(root / "stock", reference=None, **opts)
                self.assertEqual(stock["verdict"], "PASS")
                self.assertTrue(stock["load_qualified"])
                self.assertEqual(stock["power_sustained_observation"]["mean_fraction_of_cap"], 0.8)
                self.assertEqual(stock["families"]["i8a8"]["hammer_metrics"]["checks"], 2)
                self.assertEqual(len(launches), 1)  # one selftest for the entire hammer
                self.assertEqual(launches[0][0][0], "--perfw8")
                self.assertEqual(launches[0][1]["UH_HAMMER_CHECK_SECONDS"], "0.2")
                self.assertEqual(launches[0][1]["UH_HAMMER_CALIB_ITERS"], "32")
                stamp["power"] = 25000000
                low = us.stage_stress(root / "low", reference=None, **opts)
                self.assertEqual(low["verdict"], "INSUFFICIENT_LOAD")
                self.assertFalse(low["load_qualified"])
                self.assertLess(low["power_sustained_observation"]["mean_fraction_of_cap"], 0.1)
                stamp["power"] = 240000000
                short = us.stage_stress(root / "short", reference=None,
                                        **{**opts, "minutes": 1})
                self.assertEqual(short["verdict"], "NONPASS")
                self.assertIn("before requested duration", str(short["failures"]))
                stamp["hash"] = "2222222222222222"
                bad = us.stage_stress(root / "bad", reference=root / "stock" / "stress.json", **opts)
                self.assertEqual(bad["verdict"], "NONPASS")
                self.assertEqual(bad["families"]["i8a8"]["cases"]["gemm_i8a8_tiled"]["first_mismatch_seconds"], 0.0)
                self.assertGreater(bad["families"]["i8a8"]["cases"]["gemm_i8a8_tiled"]["mismatches"], 0)

    def test_hammer_runtime_mismatch_time_and_unsupported_families(self):
        from bigcherry.hardware import lease
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build = self.fake_state(root, "attn_decode_i8")
            row = "attn_decode_h256_gqa6_i8"
            def runner(binary, plugin, argv, env, timeout, *, stop_event=None):
                self.assertEqual(env["UH_HAMMER_Q"], "8")
                self.assertEqual(env["UH_HAMMER_CTX"], "4096")
                return (f"UNITDEVICE 0000:09:00.0 gfx1201\n"
                        f"HAMMERBASE {row} 1111111111111111\n"
                        f"HAMMERCHECK {row} 10 0.3 1111111111111111\n"
                        f"HAMMERCHECK {row} 20 0.7 2222222222222222\n"
                        f"HAMMERDONE {row} 1 20 2 30000.0 10 0.7\n"
                        "FAIL selftest process exit 1: process/lease status\n")
            with patch.object(lease, "held_by_this_process", return_value=True), \
                 patch.object(uh, "require_artifacts"), \
                 patch.object(uh, "device_index", return_value="2"), \
                 patch.object(uh, "run_selftest", side_effect=runner), \
                 patch.object(us, "read_telemetry", return_value={
                    "controls": {"vddgfx_offset_mv": 0, "sclk_offset_mhz": 0, "power_cap_w": 300000000},
                    "default_cap_uw": 300000000, "device_identity": {"device": "mock"},
                    "sensors": {"power1_average": {"status": "supported", "value": 240000000}},
                }):
                out = us.stage_stress(root / "bad", bdf="0000:09:00.0", minutes=0.001,
                    reference=None, build_dirs=[build], workers=1,
                    telemetry_seconds=0.01, uh=uh, hammer=True,
                    check_seconds=0.3, calibrate_iterations=8, min_mean_power_fraction=0.6)
                self.assertEqual(out["verdict"], "NONPASS")
                case = out["families"]["attn_decode_i8"]["cases"][row]
                self.assertEqual(case["first_mismatch_seconds"], 0.7)
                self.assertEqual(case["mismatches"], 1)
                gdn = self.fake_state(root, "gdn_state")
                with self.assertRaisesRegex(uh.HarnessError, "no safe hammer fixture"):
                    us.stage_stress(root / "other", bdf="0000:09:00.0", minutes=0.001,
                        reference=None, build_dirs=[gdn], workers=1, telemetry_seconds=0.01,
                        uh=uh, hammer=True, check_seconds=0.3,
                        calibrate_iterations=8, min_mean_power_fraction=0.6)

if __name__ == "__main__":
    unittest.main()


def test_telemetry_reuses_gpu_power_state_reader():
    from bigcherry.hardware import ai_probe, gpu_power, power_probe
    from types import SimpleNamespace
    state = {"controls": {"power_cap_w": 10}, "identity": {"device": "fake"},
             "default_cap_uw": 10}
    with patch.object(ai_probe, "snapshot", return_value=(state, Path("fake-hwmon"))), \
         patch.object(ai_probe, "telemetry_sample", return_value={}), \
         patch.object(power_probe, "read_int", return_value=SimpleNamespace(value=None, status="unreadable")), \
         patch.object(gpu_power, "read_state", return_value=gpu_power.State(power_cap_uw=10)) as read:
        row = us.read_telemetry("fake-device")
    read.assert_called_once_with("fake-device", "amdgpu", "fake-hwmon")
    assert row["power_state"]["power_cap_uw"] == 10
