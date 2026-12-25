"""rad0137: the export is added once, in front of the launch entry point, and only there."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

from bigcherry.patch.apply import apply_patch

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "rad0137", ROOT / "engines/radiance/patches/rad0137_helper_code_preload/patch.py")
PATCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PATCH)


class CodePreloadPatch(unittest.TestCase):
    def test_export_is_added_once_before_the_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "core/device/aql.cpp"
            target.parent.mkdir(parents=True)
            target.write_text(PATCH.NAMES + PATCH.META + 'extern "C" {\n' + PATCH.LAUNCH + "}\n}\n")
            for _ in range(2):
                apply_patch(PATCH.PATCHES[0], Path(tmp))
            text = target.read_text()
            self.assertEqual(text.count("int rad_code_preload(int ord)"), 1)
            self.assertEqual(text.count("is loaded after the program loaded its own"), 1)
            self.assertLess(text.index("int rad_code_preload"), text.index("hipError_t hipLaunchKernel"))

    def test_the_helper_calls_it_before_its_lanes_start(self):
        worker = (ROOT / "engines/radiance/components/moe-remote/r3_moe_worker.cpp").read_text()
        self.assertLess(worker.index("rad_code_preload(ord)"), worker.index("if (!lanes.start())"))


if __name__ == "__main__":
    unittest.main()
