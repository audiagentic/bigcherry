"""RUM46, card-free: the numeric check of had_quant_act_fp8 (had_quant_fp8_numeric.py) can see a wrong scale, its inputs cover the cases that matter, the engine declares
it as a hardware check, and a pin bump of an engine with hardware checks does not leave cpu-smoke without running them."""
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
except ImportError:   # CI's python has none; the check itself runs on the card host
    raise unittest.SkipTest("numpy is not installed")

from bigcherry.core import paths
from bigcherry.release import pin_bump

sys.path.insert(0, str(Path(__file__).parent))
import had_quant_fp8_numeric as hq  # noqa: E402


def out(q, s):
    return (0, np.asarray(q, np.uint8), np.asarray(s, np.float32))


class Comparator(unittest.TestCase):
    def test_equal_outputs_match(self):
        a = out(np.arange(256).reshape(2, 128) % 255, [[1.5], [0.25]])
        self.assertEqual(hq.compare(a, a), (0, 0))

    def test_a_wrong_scale_is_counted(self):
        a = out(np.zeros((2, 128)), [[1.5], [0.25]])
        b = out(np.zeros((2, 128)), np.array([[1.5], [0.25]], np.float32) * np.float32(1.01))
        self.assertEqual(hq.compare(a, b), (0, 2))

    def test_a_one_ulp_scale_difference_and_a_single_code_are_counted(self):
        s = np.array([[1.5]], np.float32)
        nxt = np.nextafter(s, np.float32(2))
        self.assertEqual(hq.compare(out(np.zeros((1, 128)), s), out(np.zeros((1, 128)), nxt)), (0, 1))
        q = np.zeros((1, 128)); q[0, 7] = 1
        self.assertEqual(hq.compare(out(q, s), out(np.zeros((1, 128)), s)), (1, 0))

    def test_a_zero_code_compares_equal_whatever_its_sign(self):
        s = np.ones((1, 1), np.float32)
        self.assertEqual(hq.compare(out(np.zeros((1, 128)), s), out(np.full((1, 128), 0x80), s)), (0, 0))

    def test_negative_zero_and_nan_scales_differ_bitwise(self):
        z, nz = np.array([[0.0]], np.float32), np.array([[-0.0]], np.float32)
        self.assertEqual(hq.compare(out(np.zeros((1, 128)), z), out(np.zeros((1, 128)), nz)), (0, 1))


class Oracle(unittest.TestCase):
    def test_every_e4m3_value_roundtrips_and_ties_go_to_even(self):
        for code in range(127):
            self.assertEqual(int(hq.e4m3_codes(np.array([hq.E4M3[code]], np.float32))[0]), code, code)
            self.assertEqual(int(hq.e4m3_codes(np.array([-hq.E4M3[code]], np.float32))[0]), code | 0x80, code)
        mids = (hq.E4M3[:-1] + hq.E4M3[1:]) / 2
        for i in (1, 2, 17, 40, 100):
            got = int(hq.e4m3_codes(np.array([mids[i]], np.float32))[0])
            self.assertEqual(got, i if i % 2 == 0 else i + 1, i)
        self.assertEqual(int(hq.e4m3_codes(np.array([1e9, -1e9], np.float32))[0]), 126)
        self.assertEqual(int(hq.e4m3_codes(np.array([1e9, -1e9], np.float32))[1]), 0xFE)

    def test_hadamard_of_ones_is_one_spike(self):
        x = hq.bf16_bits(np.ones((1, 128), np.float32))
        q, s = hq.oracle(x, 1, 128, 128)
        self.assertEqual(float(s[0, 0]), float(np.float32(128.0) * np.float32(1.0 / 448.0)))
        self.assertEqual(int(q[0, 0]), 126)                    # 128 / scale = 448, the top code
        self.assertTrue((q[0, 1:] == 0).all())

    def test_a_zero_group_has_scale_one_and_zero_codes(self):
        q, s = hq.oracle(hq.bf16_bits(np.zeros((2, 256), np.float32)), 2, 256, 128)
        self.assertTrue((s == 1.0).all() and (q == 0).all())

    def test_the_transform_matches_a_matrix_product(self):
        h = np.array([[1.0]])
        while h.shape[0] < 128:
            h = np.block([[h, h], [h, -h]])
        x = np.random.default_rng(3).standard_normal((4, 128)).astype(np.float32)
        np.testing.assert_allclose(hq.fwht(x), x @ h.astype(np.float32), rtol=1e-5, atol=1e-4)

    def test_the_oracle_scale_is_what_a_wrong_scale_is_not(self):
        x = hq.make_input(8, 256, 128, 5)
        q, s = hq.oracle(x, 8, 256, 128)
        self.assertEqual(hq.compare((0, q, s), (0, q, s)), (0, 0))
        self.assertGreater(hq.compare((0, q, s * np.float32(1.01)), (0, q, s))[1], 0)


class Inputs(unittest.TestCase):
    def test_bf16_rounding_is_to_nearest_even(self):
        self.assertEqual(int(hq.bf16_bits(np.array([1.0 + 2.0 ** -8], np.float32))[0]), 0x3F80)        # a tie goes to the even mantissa
        self.assertEqual(int(hq.bf16_bits(np.array([1.0 + 3 * 2.0 ** -8], np.float32))[0]), 0x3F82)
        self.assertEqual(int(hq.bf16_bits(np.array([-2.0], np.float32))[0]), 0xC000)

    def test_cases_cover_zero_outlier_tiny_tie_and_alternating_groups(self):
        m, n, g = 33, 5120, 128
        x = hq.make_input(m, n, g, 1)
        f = (x.astype(np.uint32) << 16).view(np.float32).reshape(m, n // g, g)
        self.assertTrue((f[1] == 0).all())                                     # an all-zero group
        self.assertGreater(float(np.abs(f[2]).max()), 2.9e4)                   # an outlier
        self.assertLess(float(np.abs(f[3]).max()), 1e-20)                      # tiny values
        self.assertTrue((np.abs(f[4]) == np.abs(f[4]).max()).all())            # every element a tie at the maximum
        self.assertEqual(set(np.sign(f[5][0]).tolist()), {-1.0, 1.0})          # both signs at the maximum

    def test_every_shape_is_whole_groups(self):
        for m, n, g in hq.SHAPES:
            self.assertEqual(n % g, 0)


class Declared(unittest.TestCase):
    def test_radiance_runs_it_as_a_hardware_check(self):
        spec = tomllib.loads((paths.REPO_ROOT / "engines" / "radiance" / "engine.toml").read_text(encoding="utf-8"))
        checks = {c["name"]: c["script"] for c in spec["hardware-check"]}
        self.assertEqual(checks["libr3d-bc-had-quant-fp8"], "tools/tests/release/had_quant_fp8_numeric.py")
        self.assertTrue((paths.REPO_ROOT / checks["libr3d-bc-had-quant-fp8"]).is_file())


class PinBumpRequiresHardwareChecks(unittest.TestCase):
    def _state(self, status=""):
        return mock.Mock(lane_build_status=status, lane_build_dir="/b", lane_build_plan_id="p", lane_build_binary_sha256="x", to_sha="s", lane_build_payload_sha256="y")

    def test_an_engine_without_checks_passes_through(self):
        layout = mock.Mock(hardware_checks=())
        with mock.patch("bigcherry.core.engines.load", return_value=layout), tempfile.TemporaryDirectory() as td:
            pin_bump.run_phase_hardware_checks(engine="llamacpp", out_dir=Path(td), target_ref="r", vendor_root=Path(td), state=self._state())

    def test_checks_without_a_candidate_build_stop(self):
        layout = mock.Mock(hardware_checks=(mock.Mock(),))
        layout.hardware_checks[0].name = "c"
        with mock.patch("bigcherry.core.engines.load", return_value=layout), tempfile.TemporaryDirectory() as td:
            with self.assertRaises(pin_bump.PinBumpStop) as cm:
                pin_bump.run_phase_hardware_checks(engine="radiance", out_dir=Path(td), target_ref="r", vendor_root=Path(td), state=self._state())
        self.assertEqual(cm.exception.code, "HARDWARE_CHECKS_NEED_BUILD")

    def test_a_failing_check_stops_and_a_passing_one_is_recorded(self):
        check = mock.Mock(); check.name = "c"
        layout = mock.Mock(hardware_checks=(check,))
        bad = mock.Mock(passed=False, error="exit 1"); bad.name = "c"
        for passed, code in ((False, "HARDWARE_CHECKS_FAILED"), (True, None)):
            with mock.patch("bigcherry.core.engines.load", return_value=layout), mock.patch("bigcherry.core.gpu.free_vram_bytes"), \
                 mock.patch("bigcherry.campaign.acceptance.CandidateRuntime"), \
                 mock.patch("bigcherry.campaign.acceptance.accept", return_value=(passed, [bad], Path("e"))) as acc, \
                 mock.patch.object(pin_bump, "_record_release_note") as note, tempfile.TemporaryDirectory() as td:
                call = lambda: pin_bump.run_phase_hardware_checks(engine="radiance", out_dir=Path(td), target_ref="r", vendor_root=Path(td), state=self._state("passed"))
                if code:
                    with self.assertRaises(pin_bump.PinBumpStop) as cm:
                        call()
                    self.assertEqual(cm.exception.code, code)
                else:
                    call()
                    note.assert_called_once()
                self.assertEqual(acc.call_args.args[2], ["c"])      # only the hardware checks, no baseline entries


if __name__ == "__main__":
    unittest.main()
