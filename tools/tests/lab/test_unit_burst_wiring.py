"""Card-free integration for burst/coverage wiring; mocks never open the GPU."""
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bigcherry.hardware import lease
from lab.radiance import unit_harness as uh
from lab.radiance import unit_stress as us
from lab.radiance.unit_burst import COVERAGE_ORDER
from test_unit_stress import StressTests


class BurstWiringTests(unittest.TestCase):
    def test_coverage_transcript_and_reference_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build = StressTests().fake_state(root, "step_coverage")
            stamp = {"digest": "1111111111111111", "fixture": "1111111111111111"}
            calls = []
            def runner(binary, plugin, argv, env, timeout, *, stop_event=None):
                calls.append((argv, env))
                self.assertEqual(argv, ["--case", "attn_prefill_h256_gqa6_i8"])
                self.assertEqual(env["UH_HAMMER_Q"], "512")
                self.assertEqual(env["UH_HAMMER_CTX"], "12000")
                self.assertEqual(env["UH_HAMMER_BURST_DUTY"], "0.5")
                self.assertEqual(env["UH_HAMMER_BURST_PERIOD_MS"], "40")
                self.assertEqual(env["UH_HAMMER_COVERAGE"], "1")
                self.assertEqual(env["UH_HAMMER_DMA_BYTES"], str(1024 * 1024))
                time.sleep(0.035)
                row = env["UH_HAMMER_ROW"]
                h = stamp["digest"]
                baseline_lines = "".join(
                    f"HAMMERCOVERAGEBASE {row} {name} {stamp['fixture']}\n"
                    for name in COVERAGE_ORDER)
                return (f"UNITDEVICE 0000:09:00.0 gfx1201\n"
                        f"HAMMERBASE {row} {h}\n"
                        f"HAMMERBURST {row} 0.5 40\n"
                        f"HAMMERDMA {row} 1048576\n"
                        f"HAMMERCOVERAGE {row} {' '.join(COVERAGE_ORDER)}\n"
                        f"{baseline_lines}"
                        f"HAMMERCHECK {row} 10 0.04 {h}\n"
                        f"HAMMERCHECK {row} 20 0.08 {h}\n"
                        f"HAMMERBURSTEND {row} 0 2\n"
                        f"HAMMERDONE {row} 0 20 2 4000.0 10 0.08\n")
            def probe(bdf):
                return {"controls": {"vddgfx_offset_mv": 0, "sclk_offset_mhz": 0,
                                     "power_cap_w": 300000000},
                        "default_cap_uw": 300000000, "device_identity": {"device": "mock"},
                        "sensors": {"power1_average": {"status": "supported",
                                                       "value": 240000000}}}
            opts = {"bdf": "0000:09:00.0", "minutes": 0.001, "build_dirs": [build],
                        "workers": 1, "telemetry_seconds": 0.01, "uh": uh, "hammer": True,
                        "calibrate_iterations": 8, "min_mean_power_fraction": 0.6,
                        "burst": True, "burst_duty": 0.5, "burst_period_ms": 40,
                        "coverage": True, "dma_mib": 1}
            with patch.object(lease, "held_by_this_process", return_value=True), \
                 patch.object(uh, "require_artifacts"), \
                 patch.object(uh, "device_index", return_value="2"), \
                 patch.object(uh, "run_selftest", side_effect=runner), \
                 patch.object(us, "read_telemetry", side_effect=probe):
                stock = us.stage_stress(root / "stock", reference=None, **opts)
                self.assertEqual(stock["verdict"], "PASS", stock["failures"])
                self.assertEqual(stock["families"]["step_coverage"]["burst_metrics"]["overruns"], 0)
                stamp["fixture"] = "2222222222222222"
                fixture_bad = us.stage_stress(root / "fixture_bad",
                    reference=root / "stock" / "stress.json", **opts)
                self.assertEqual(fixture_bad["verdict"], "NONPASS")
                self.assertIn("rmsnorm_bf16", str(fixture_bad["failures"]))
                self.assertEqual(fixture_bad["families"]["step_coverage"]
                                 ["burst_metrics"]["first_fixture_mismatch_seconds"], 0.0)
                self.assertEqual(fixture_bad["families"]["step_coverage"]
                                 ["cases"]["attn_prefill_h256_gqa6_i8"]
                                 ["first_mismatch_seconds"], 0.0)
                stamp["fixture"] = "1111111111111111"
                stamp["digest"] = "2222222222222222"
                bad = us.stage_stress(root / "bad",
                                      reference=root / "stock" / "stress.json", **opts)
                self.assertEqual(bad["verdict"], "NONPASS")
                self.assertIn("baseline=", str(bad["failures"]))
                with self.assertRaisesRegex(uh.HarnessError, "stock workload parameters differ"):
                    us.stage_stress(root / "other", reference=root / "stock" / "stress.json",
                                    **{**opts, "burst_period_ms": 50})
                self.assertEqual(len(calls), 3)

    def test_invalid_mode_refuses_before_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for kwargs in ({"burst":True, "burst_duty":0.5, "burst_period_ms":40},
                           {"hammer":True, "burst":True, "burst_duty":1,
                            "burst_period_ms":40},
                           {"hammer":True, "coverage":True},
                           {"hammer":True, "burst":True, "burst_duty":0.5,
                            "burst_period_ms":40, "dma_mib":0}):
                with self.subTest(kwargs=kwargs), self.assertRaises(uh.HarnessError):
                    us.stage_stress(root/"out", bdf="0000:09:00.0",
                                    minutes=0.001, reference=None, build_dirs=[],
                                    workers=1, telemetry_seconds=1, uh=uh,
                                    min_mean_power_fraction=0.6, **kwargs)


if __name__ == "__main__":
    unittest.main()
