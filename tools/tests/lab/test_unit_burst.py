"""No-device tests for the burst metadata and in-order fixture instrumentation."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab.radiance.unit_burst import COVERAGE_ORDER, parse_burst_metadata


class BurstTests(unittest.TestCase):
    row = "attn_prefill_h256_gqa6_i8"

    def transcript(self, *, overruns=0, coverage=True, dma=True):
        lines = [
            f"HAMMERBURST {self.row} 0.5 40",
            f"HAMMERBURSTEND {self.row} {overruns} 2",
        ]
        if coverage:
            lines.append(f"HAMMERCOVERAGE {self.row} " + " ".join(COVERAGE_ORDER))
            lines.extend(f"HAMMERCOVERAGEBASE {self.row} {name} 1111111111111111"
                         for name in COVERAGE_ORDER)
        if dma:
            lines.append(f"HAMMERDMA {self.row} 1048576")
        return "\n".join(lines)

    def parse(self, s, **kw):
        return parse_burst_metadata(s, self.row, burst=True, duty=0.5,
                                    period_ms=40, coverage=True, dma_mib=1,
                                    checks=2, **kw)

    def test_complete_valid(self):
        data, failures = self.parse(self.transcript())
        self.assertFalse(failures)
        self.assertEqual(data["coverage"], list(COVERAGE_ORDER))
        self.assertEqual(data["dma_mib_each_direction"], 1)
        self.assertEqual(data["overruns"], 0)

    def test_missing_wrong_and_duplicate_metadata(self):
        for text in (
            self.transcript(coverage=False),
            self.transcript(dma=False),
            self.transcript().replace(
                f"HAMMERCOVERAGEBASE {self.row} {COVERAGE_ORDER[0]}",
                f"HAMMERCOVERAGEBASE {self.row} unknown"),
            self.transcript() + "\n" + (
                f"HAMMERCOVERAGEBASE {self.row} {COVERAGE_ORDER[0]} 1111111111111111"),
            self.transcript().replace("0.5 40", "0.5 41"),
            self.transcript() + "\n" + self.transcript().splitlines()[0],
            self.transcript().replace("gdn_chunk_scan_k128_v128_c64_bf16", "other"),
            self.transcript().replace("HAMMERBURSTEND", "HAMMERNOEND"),
        ):
            with self.subTest(text=text[:60]):
                _, failures = self.parse(text)
                self.assertTrue(failures)

    def test_overrun_is_not_a_valid_rhythm(self):
        data, failures = self.parse(self.transcript(overruns=1))
        self.assertEqual(data["overruns"], 1)
        self.assertIn("pacing not achieved", " ".join(failures))

    def test_fixture_first_mismatch_timestamp(self):
        text = self.transcript() + (
            f"\nHAMMERCOVERAGEFAIL {self.row} {COVERAGE_ORDER[0]} "
            "0.123456 2222222222222222 1111111111111111")
        data, failures = self.parse(text)
        self.assertIn("coverage fixture output changed", " ".join(failures))
        self.assertAlmostEqual(data["first_fixture_mismatch_seconds"], 0.123456)
        self.assertEqual(data["fixture_failures"][0]["row"], COVERAGE_ORDER[0])

    def test_no_unrequested_records(self):
        _, failures = parse_burst_metadata(self.transcript(), self.row, burst=False,
                                           duty=None, period_ms=None,
                                           coverage=False, dma_mib=None, checks=2)
        self.assertTrue(failures)
        data, failures = parse_burst_metadata(
            "\n".join(self.transcript(coverage=False, dma=False).splitlines()[:2]),
            self.row, burst=True, duty=0.5, period_ms=40,
            coverage=False, dma_mib=None, checks=2)
        self.assertFalse(failures)
        self.assertEqual(data["overruns"], 0)


if __name__ == "__main__":
    unittest.main()
