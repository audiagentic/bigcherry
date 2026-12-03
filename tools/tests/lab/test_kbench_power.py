"""H11 card-free power telemetry adapter tests: fake timestamped samples, no hardware, no clock."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lab.radiance import kbench_power as kp  # noqa: E402

NS = 1_000_000_000
E = 100_000_000_000  # a monotonic-epoch offset in ns, so absolute timestamps look real


def at(offset_s, value):
    return (E + int(offset_s * NS), value)


def trace(offset_values, **kw):
    return [at(offset, value) for offset, value in offset_values], E + int(kw["start"] * NS), E + int(kw["end"] * NS)


class PowerEnergyTest(unittest.TestCase):
    def estimate(self, offset_values, start_s, end_s, **kw):
        samples, start_ns, end_ns = trace(offset_values, start=start_s, end=end_s)
        return kp.power_energy(samples, start_ns, end_ns, **kw)

    def test_constant_power_aligned_window(self):
        receipt = self.estimate([(i, 1) for i in range(11)], 0, 10, unit="watts")
        self.assertEqual(receipt["status"], "estimated")
        self.assertEqual(receipt["method"], "trapezoid_power")
        self.assertEqual(receipt["joules"], 10.0)  # 1 W over 10 s
        self.assertEqual(receipt["cadence_ns"], NS)
        self.assertEqual(receipt["max_gap_ns"], NS)
        self.assertEqual(receipt["samples"], 11)

    def test_edge_interpolation(self):
        # Window starts/ends mid-interval: power at the edges is interpolated. The right edge is
        # flat on purpose: a symmetric ramp at both edges would let flat (un-interpolated)
        # clipping cancel out in the total.
        receipt = self.estimate([(9.9, 2), (10.1, 4), (10.3, 4), (10.5, 4), (10.7, 4), (10.9, 4),
                                 (11.1, 4)], 10, 11, unit="watts")
        self.assertEqual(receipt["status"], "estimated")
        self.assertAlmostEqual(receipt["joules"], 3.95, places=9)  # (2+4)/2 interp: (3+4)*.05 + 4W*.8 + 4W*.1
        self.assertEqual(receipt["samples"], 7)
        self.assertEqual(receipt["cadence_ns"], 200_000_000)

    def test_samples_exactly_at_edges_need_no_interpolation(self):
        receipt = self.estimate([(10, 2), (10.5, 4), (11, 2)], 10, 11, unit="watts")
        self.assertAlmostEqual(receipt["joules"], 3.0, places=9)

    def test_single_missed_poll_is_interpolated(self):
        # One missing poll (a 2x gap at the trace's own 0.1 s cadence) is within tolerance.
        receipt = self.estimate([(0, 1), (0.1, 1), (0.3, 1), (0.4, 1), (0.5, 1)], 0, 0.5, unit="watts")
        self.assertEqual(receipt["status"], "estimated")
        self.assertEqual(receipt["joules"], 0.5)
        self.assertEqual(receipt["max_gap_ns"], 200_000_000)

    def test_two_missed_polls_refuse_the_window(self):
        # A stalled sampler: a 3x gap at the 0.1 s cadence is more than one missed poll.
        receipt = self.estimate([(0, 1), (0.1, 1), (0.4, 1), (0.5, 1)], 0, 0.5, unit="watts")
        self.assertEqual(receipt["status"], "unavailable")
        self.assertEqual(receipt["reason"], "gap_exceeds_cadence")
        self.assertEqual(receipt["gap_ns"], 300_000_000)
        self.assertEqual(receipt["cadence_ns"], 100_000_000)
        self.assertIsNone(receipt["joules"])

    def test_clock_drift_gap_uses_the_covering_chain_cadence(self):
        # The window is covered at 0.05 s cadence even though the rest of the trace polled slower;
        # the 0.3 s gap inside the window must be judged against the window's own cadence.
        receipt = self.estimate([(0, 1), (0.5, 1), (1.0, 1), (1.05, 1), (1.3, 1), (1.35, 1)], 1.0, 1.35,
                                unit="watts")
        self.assertEqual(receipt["reason"], "gap_exceeds_cadence")
        self.assertEqual(receipt["cadence_ns"], 50_000_000)

    def test_backward_timestamp_refuses(self):
        receipt = self.estimate([(0, 1), (0.1, 1), (0.2, 1), (0.15, 1), (0.5, 1)], 0, 0.5, unit="watts")
        self.assertEqual(receipt["reason"], "non_monotone_timestamps")
        self.assertEqual(receipt["index"], 3)

    def test_equal_timestamps_refuse(self):
        receipt = self.estimate([(0, 1), (0.1, 1), (0.1, 1), (0.5, 1)], 0, 0.5, unit="watts")
        self.assertEqual(receipt["reason"], "non_monotone_timestamps")

    def test_missing_sample_in_covering_chain_refuses(self):
        receipt = self.estimate([(0, 1), (0.1, 1), (0.2, None), (0.3, 1), (0.4, 1)], 0, 0.4, unit="watts")
        self.assertEqual(receipt["reason"], "missing_sample")
        self.assertEqual(receipt["index"], 2)

    def test_missing_sample_before_the_window_is_irrelevant(self):
        receipt = self.estimate([(0, None), (0.1, 1), (0.2, 1), (0.3, 1), (0.4, 1), (0.5, 1)], 0.2, 0.4,
                                unit="watts")
        self.assertEqual(receipt["status"], "estimated")
        self.assertEqual(receipt["joules"], 0.2)

    def test_window_start_uncovered(self):
        receipt = self.estimate([(1, 1), (2, 1), (3, 1)], 0, 2, unit="watts")
        self.assertEqual(receipt["reason"], "window_start_uncovered")

    def test_window_end_uncovered(self):
        receipt = self.estimate([(0, 1), (1, 1)], 0, 2, unit="watts")
        self.assertEqual(receipt["reason"], "window_end_uncovered")

    def test_degenerate_inputs(self):
        self.assertEqual(kp.power_energy([at(0, 1)], E, E + NS)["reason"], "empty_trace")
        self.assertEqual(kp.power_energy([], E, E + NS)["reason"], "empty_trace")
        self.assertEqual(self.estimate([(0, 1), (1, 1)], 0, 0, unit="watts")["reason"], "degenerate_window")
        self.assertEqual(self.estimate([(0, 1), (1, 1)], 1, 0, unit="watts")["reason"], "degenerate_window")
        self.assertEqual(kp.power_energy([at(0, 1), at(1, 1)], E + 0.5, E + NS)["reason"], "degenerate_window")

    def test_unit_conversion_equivalence(self):
        shape = [(0, 1), (0.5, 2), (1, 1)]
        expected = self.estimate(shape, 0, 1, unit="watts")
        self.assertEqual(expected["status"], "estimated")
        for factor, unit in ((1000, "milliwatts"), (1000, "mW"), (1_000_000, "microwatts"), (1_000_000, "uW")):
            receipt = self.estimate([(o, v * factor) for o, v in shape], 0, 1, unit=unit)
            self.assertEqual(receipt["status"], "estimated")
            self.assertAlmostEqual(receipt["joules"], expected["joules"], places=9)

    def test_invalid_unit_refuses(self):
        receipt = self.estimate([(0, 1), (1, 1)], 0, 1, unit="volts")
        self.assertEqual(receipt["reason"], "invalid_unit")

    def test_negative_and_non_int_values_refuse(self):
        self.assertEqual(self.estimate([(0, -1), (1, 1)], 0, 1, unit="watts")["reason"], "negative_value")
        self.assertEqual(self.estimate([(0, 1.0), (1, 1)], 0, 1, unit="watts")["reason"], "malformed_sample")
        self.assertEqual(self.estimate([(0, True), (1, 1)], 0, 1, unit="watts")["reason"], "malformed_sample")
        # a float timestamp is not a monotonic-epoch ns value: malformed, before any bracketing
        self.assertEqual(kp.power_energy([(E + 0.5, 1), (E + NS, 1)], E, E + NS, unit="watts")["reason"],
                         "malformed_sample")

    def test_receipt_is_json_serialisable(self):
        good = self.estimate([(0, 1), (1, 1)], 0, 1, unit="watts")
        bad = self.estimate([(0, 1), (1, 1)], 0, 2, unit="watts")
        for receipt in (good, bad):
            round_trip = json.loads(json.dumps(receipt, sort_keys=True))
            self.assertEqual(round_trip["status"], receipt["status"])


class CounterEnergyTest(unittest.TestCase):
    def counter(self, offset_values, start_s, end_s, **kw):
        samples, start_ns, end_ns = trace(offset_values, start=start_s, end=end_s)
        return kp.counter_energy(samples, start_ns, end_ns, continuity_validated=True, **kw)

    def test_monotone_delta_without_range(self):
        receipt = self.counter([(0, 100), (1, 400), (2, 700)], 0, 2)
        self.assertEqual(receipt["status"], "measured")
        self.assertEqual(receipt["method"], "energy_counter")
        self.assertAlmostEqual(receipt["joules"], 600 * 1e-6, places=15)
        self.assertEqual(receipt["wraps"], 0)
        self.assertEqual(receipt["max_range"], None)

    def test_sub_window_delta(self):
        receipt = self.counter([(0, 100), (1, 400), (2, 700)], 1, 2)
        self.assertAlmostEqual(receipt["joules"], 300 * 1e-6, places=15)

    def test_wrap_is_normalised_and_counted(self):
        receipt = self.counter([(0, 950), (1, 60)], 0, 1, max_range=1000)
        self.assertEqual(receipt["status"], "measured")
        self.assertAlmostEqual(receipt["joules"], 110 * 1e-6, places=15)  # (60 - 950) mod 1000
        self.assertEqual(receipt["wraps"], 1)

    def test_wrap_counted_per_interval(self):
        receipt = self.counter([(0, 950), (0.5, 10), (1, 60)], 0, 1, max_range=1000)
        self.assertAlmostEqual(receipt["joules"], 110 * 1e-6, places=15)
        self.assertEqual(receipt["wraps"], 1)

    def test_counter_unit_joules(self):
        receipt = self.counter([(0, 1), (1, 0)], 0, 1, unit="joules", max_range=2)
        self.assertEqual(receipt["joules"], 1.0)
        self.assertEqual(receipt["wraps"], 1)

    def test_decrease_without_range_refuses_reset_or_wrap(self):
        receipt = self.counter([(0, 950), (1, 60)], 0, 1)
        self.assertEqual(receipt["status"], "unavailable")
        self.assertEqual(receipt["reason"], "counter_decrease_without_range")
        self.assertIsNone(receipt["joules"])

    def test_out_of_range_value_refuses(self):
        self.assertEqual(self.counter([(0, 1000), (1, 60)], 0, 1, max_range=1000)["reason"], "counter_out_of_range")
        self.assertEqual(self.counter([(0, -5), (1, 60)], 0, 1)["reason"], "counter_out_of_range")
        self.assertEqual(self.counter([(0, 100), (1, 60)], 0, 1, max_range=0)["reason"], "invalid_max_range")

    def test_missing_reads_refuse_counter_continuity(self):
        # The counter accumulates while the sampler is away; a None read is skipped.
        receipt = self.counter([(0, 100), (0.5, None), (1, 400)], 0, 1)
        self.assertEqual(receipt["reason"], "missing_sample")

    def test_all_missing_reads_refuse(self):
        receipt = self.counter([(0, None), (1, None)], 0, 1)
        self.assertEqual(receipt["reason"], "no_counter_reads")

    def test_unbracketed_window_refuses(self):
        self.assertEqual(self.counter([(1, 100), (2, 400)], 0, 1)["reason"], "window_start_uncovered")
        self.assertEqual(self.counter([(0, 100), (1, 400)], 0, 2)["reason"], "window_end_uncovered")

    def test_backward_timestamp_refuses(self):
        receipt = self.counter([(0, 100), (1, 400), (0.9, 450)], 0, 1)
        self.assertEqual(receipt["reason"], "non_monotone_timestamps")


class EnergyReceiptTest(unittest.TestCase):
    def good_power(self):
        samples, start_ns, end_ns = trace([(0, 1_000_000), (0.5, 2_000_000), (1, 1_000_000)],
                                          start=0, end=1)
        return samples, start_ns, end_ns

    def good_counter(self):
        samples, start_ns, end_ns = trace([(0, 100_000), (1, 450_000)], start=0, end=1)
        return samples, start_ns, end_ns

    def test_prefers_the_hardware_counter(self):
        counter, start_ns, end_ns = self.good_counter()
        receipt = kp.energy_receipt(start_ns, end_ns, power=self.good_power()[0], counter=counter, counter_continuity_validated=True,
                                    power_unit="microwatts", counter_unit="microjoules")
        self.assertEqual(receipt["method"], "energy_counter")
        self.assertAlmostEqual(receipt["joules"], 350 * 1e-3, places=12)

    def test_falls_back_to_the_power_trace(self):
        power, start_ns, end_ns = self.good_power()
        counter = [at(0, 900_000), at(1, 100_000)]  # a decrease with no modulus: refused
        receipt = kp.energy_receipt(start_ns, end_ns, power=power, counter=counter, counter_continuity_validated=True,
                                    power_unit="microwatts")
        self.assertEqual(receipt["method"], "trapezoid_power")
        self.assertAlmostEqual(receipt["joules"], 1.5, places=9)  # (1+2)/2*.5s + (2+1)/2*.5s, in W

    def test_all_sources_unavailable_reports_each_reason(self):
        power, start_ns, end_ns = trace([(0, 1), (0.1, 1), (0.5, 1), (0.6, 1), (0.7, 1)], start=0, end=0.6)
        counter = [at(0, 900_000), at(1, 100_000)]
        receipt = kp.energy_receipt(start_ns, end_ns, power=power, counter=counter, power_unit="watts")
        self.assertEqual(receipt["status"], "unavailable")
        self.assertEqual(receipt["reason"], "all_sources_unavailable")
        self.assertEqual([s["reason"] for s in receipt["sources"]],
                         ["counter_decrease_without_range", "gap_exceeds_cadence"])

    def test_no_samples(self):
        receipt = kp.energy_receipt(E, E + NS)
        self.assertEqual(receipt["reason"], "no_samples")


class ConversionTest(unittest.TestCase):
    def test_to_watts(self):
        self.assertAlmostEqual(kp.to_watts(1_000_000, "uW"), 1.0, places=15)
        self.assertAlmostEqual(kp.to_watts(1500, "milliwatts"), 1.5, places=15)
        with self.assertRaises(ValueError):
            kp.to_watts(1, "volts")

    def test_to_joules(self):
        self.assertAlmostEqual(kp.to_joules(2_000_000, "microjoules"), 2.0, places=15)
        self.assertAlmostEqual(kp.to_joules(200_000, "uJ"), 0.2, places=15)
        self.assertEqual(kp.to_joules(3, "J"), 3.0)
        with self.assertRaises(ValueError):
            kp.to_joules(1, "watts")

    def test_samples_from_rows(self):
        rows = [{"power1_average": {"time_ns": 10, "value": 100, "status": "supported", "unit": "uW"}},
                {"power1_average": {"time_ns": 20, "value": None, "status": "unreadable", "unit": "uW"}}]
        self.assertEqual(kp.samples_from_rows(rows), [(10, 100), (20, None)])




class ReviewRegressionTest(unittest.TestCase):
    def test_multiple_wraps_accumulate_full_intervals(self):
        r = kp.counter_energy([(0, 900), (10, 100), (20, 900), (30, 100)], 0, 30,
                              unit="J", max_range=1000, continuity_validated=True)
        self.assertEqual(r["joules"], 1200)
        self.assertEqual(r["wraps"], 2)

    def test_counter_edges_are_clipped_and_labelled_estimated(self):
        r = kp.counter_energy([(0, 0), (10, 100), (20, 300)], 5, 15,
                              unit="J", continuity_validated=True)
        self.assertEqual(r["joules"], 150)
        self.assertEqual(r["status"], "estimated")

    def test_modulus_does_not_validate_a_reset(self):
        r = kp.counter_energy([(0, 900), (10, 100)], 0, 10, max_range=1000)
        self.assertEqual(r["reason"], "counter_continuity_unverified")

    def test_sparse_window_cannot_calibrate_its_own_gap(self):
        r = kp.power_energy([(0, 1), (1, 1), (11, 1), (12, 1)], 2, 10, unit="W")
        self.assertEqual(r["reason"], "gap_exceeds_cadence")
        self.assertEqual(kp.power_energy([(0, 1), (10, 1)], 0, 10)["reason"], "cadence_unavailable")

    def test_even_cadence_split_uses_shorter_observed_interval(self):
        r = kp.power_energy([(0, 1), (1, 1), (11, 1)], 0, 11, unit="W")
        self.assertEqual(r["reason"], "gap_exceeds_cadence")

    def test_unhashable_unit_refuses(self):
        self.assertEqual(kp.power_energy([(0, 1), (1, 1)], 0, 1, unit=[])["reason"], "invalid_unit")

    def test_linear_clock_drift_and_offset_corrected(self):
        # Sensor runs twice as fast, with different epoch; boundary seconds are monotonic ns.
        samples = [(100, 2), (120, 2), (140, 2)]
        aligned = kp.align_clock(samples, [(100, E), (140, E + 2 * NS)])
        self.assertEqual(aligned, [at(0, 2), at(1, 2), at(2, 2)])
        self.assertEqual(kp.power_energy(aligned, E, E + 2 * NS, unit="W")["joules"], 4)
        for anchors in ([(100, 0), (100, 1)], [(100, 0), (140, -1)], [(110, 0), (140, NS)]):
            with self.assertRaises(ValueError):
                kp.align_clock(samples, anchors)

    @staticmethod
    def rows():
        return [{"device_identity": {"device": "fake"}, "controls": {"cap": 10},
                 "sensors": {"power1_average": {"time_ns": t, "value": 2,
                             "status": "supported", "unit": "W"}}} for t in (E, E + NS, E + 2 * NS)]

    def test_stress_rows_units_and_status_are_authoritative(self):
        rows = self.rows()
        self.assertEqual(kp.telemetry_energy(rows, E, E + 2 * NS)["joules"], 4)
        rows[1]["sensors"]["power1_average"]["status"] = "unreadable"
        r = kp.telemetry_energy(rows, E, E + 2 * NS)
        self.assertEqual(r["sources"][0]["reason"], "missing_sample")
        rows[1]["sensors"]["power1_average"]["unit"] = "mW"
        self.assertEqual(kp.telemetry_energy(rows, E, E + 2 * NS)["reason"], "malformed_telemetry")

    def test_context_change_refuses(self):
        for key in ("controls", "device_identity", "power_state"):
            rows = self.rows()
            rows[1][key] = {"changed": True}
            self.assertEqual(kp.telemetry_energy(rows, E, E + NS)["reason"], "telemetry_context_changed")

    def test_record_uses_h10_raw_and_progress_protocol(self):
        class Run:
            def add_raw(self, path):
                self.path = path
                return "raw/telemetry.jsonl"
            def add_progress(self, record):
                self.progress = record
        run = Run()
        r = kp.record_energy(run, "telemetry.jsonl", self.rows(), E, E + 2 * NS,
                             completed_calls=2, scope="board")
        self.assertEqual(r["gross_j_per_op"], 2)
        self.assertEqual(run.progress["energy"], r)
        self.assertEqual(run.progress["raw"], "raw/telemetry.jsonl")
        with self.assertRaises(ValueError):
            kp.record_energy(run, "telemetry.jsonl", self.rows(), E, E + NS,
                             completed_calls=0, scope="board")


if __name__ == "__main__":
    unittest.main()
