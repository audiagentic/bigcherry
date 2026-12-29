"""wave_scan.py: the wave-slot arithmetic, what counts as a loss, and the exit codes. No card, no ROCm."""
import tempfile
import unittest

from tools.lab.radiance import wave_scan

GFX1100, GFX1201 = 0x41, 0x4E


class WaveScanTests(unittest.TestCase):
    def test_192_registers_keep_eight_waves_and_193_do_not(self):
        self.assertEqual((wave_scan.waves(192, GFX1201), wave_scan.waves(193, GFX1201)), (8, 7))
        self.assertEqual(wave_scan.waves(16, GFX1100), 16)

    def test_fewer_waves_or_more_spills_is_a_loss(self):
        key = lambda name: ("lib.so", GFX1201, name)
        old = {key("waves"): (191, 0, 32), key("spills"): (100, 4, 32), key("better"): (193, 0, 32), key("only_old"): (1, 0, 32)}
        new = {key("waves"): (193, 0, 32), key("spills"): (100, 9, 32), key("better"): (191, 0, 32)}
        self.assertEqual([row[2] for row in wave_scan.losses(old, new)], ["spills", "waves"])

    def test_an_unreadable_folder_exits_2(self):
        with tempfile.TemporaryDirectory() as empty:
            self.assertEqual(wave_scan.main([empty, empty]), 2)
        self.assertEqual(wave_scan.main([]), 2)


if __name__ == "__main__":
    unittest.main()
