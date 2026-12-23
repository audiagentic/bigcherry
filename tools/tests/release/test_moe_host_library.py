"""KSR08: the host side of the remote-MoE hand-off is a library of its own, which the mailbox library links to. A built-tree
check: set BC_RADIANCE_HOME to a build's radiance_home (skips without one)."""
import os
import subprocess
import unittest
from pathlib import Path

HOME = os.environ.get("BC_RADIANCE_HOME")


def readelf(*args):
    return subprocess.run(["readelf", "-W", *map(str, args)], check=True, capture_output=True, text=True).stdout


@unittest.skipUnless(HOME, "BC_RADIANCE_HOME names no built tree")
class MoeHostLibrary(unittest.TestCase):
    def setUp(self):
        self.host = Path(HOME) / "helpers/libbc_moe_host.so"
        self.plugin = Path(HOME) / "kernels/libr3moe.so"

    def runpath(self, library):
        lines = [line for line in readelf("-d", library).splitlines() if "(RUNPATH)" in line or "(RPATH)" in line]
        self.assertEqual(len(lines), 1, lines)
        return lines[0].split("[", 1)[1].rstrip("]").split(":")

    def test_the_plugin_loads_the_host_library_from_the_release(self):
        self.assertIn("Shared library: [libbc_moe_host.so]", readelf("-d", self.plugin))
        own = self.runpath(self.plugin)
        sdk = self.runpath(self.host)
        self.assertEqual(len(sdk), 1, sdk)          # the ROCm lib directory only
        self.assertEqual(list(dict.fromkeys(own)), ["$ORIGIN/../helpers", *sdk])   # the linker may repeat the ROCm one
        self.assertTrue((Path(sdk[0]) / "libamdhip64.so").exists(), sdk)

    def test_the_host_library_has_no_kernels_and_calls_none_by_name(self):
        self.assertNotIn(".hip_fatbin", readelf("-S", self.host))
        undefined = [line.split()[-1] for line in readelf("--dyn-syms", self.host).splitlines() if " UND " in line]
        self.assertEqual([name for name in undefined if "r3_moe_" in name], [])


if __name__ == "__main__":
    unittest.main()
