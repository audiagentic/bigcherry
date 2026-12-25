"""rad0138: each edit lands once, and the net runs before the stall is reported."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

from bigcherry.patch.apply import apply_patch

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "rad0138", ROOT / "engines/radiance/patches/rad0138_stream_reload/patch.py")
PATCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PATCH)


class StreamReloadPatch(unittest.TestCase):
    def test_edits_apply_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "core/device/aql.cpp"
            target.parent.mkdir(parents=True)
            target.write_text("struct Dev {\n" + PATCH.DEV + PATCH.FOUND + PATCH.DUMP + "}\nstruct Stall {\n" + PATCH.SAMPLED
                              + PATCH.STALLED + "}\n}\n};\n" + PATCH.WAIT + "}\n" + 'extern "C" {\n' + PATCH.LAUNCH + "}\n}\n")
            for _ in range(2):
                apply_patch(PATCH.PATCHES[0], Path(tmp))
            text = target.read_text()
            for once in ("bool        no_mes", "bool reload_waited()", "t_waited = s;", "bool reloaded = false;",
                         "int rad_stream_reload(hipStream_t st)", "int rad_stream_progress(", "mes_fw_version"):
                self.assertEqual(text.count(once), 1, once)
            self.assertLess(text.index("bool reload_waited()"), text.index("reloaded && reload_waited()"))

    def test_the_helper_reloads_at_a_park_before_the_limit_is_lifted(self):
        lanes = (ROOT / "engines/radiance/components/moe-remote/worker_lanes.h").read_text()
        park = lanes[lanes.index("Park park_lane("):]
        self.assertLess(park.index("gpu_.sync_lane(lane)"), park.index('reload_lane(lane, "park")'))
        self.assertLess(park.index('reload_lane(lane, "park")'), park.index("set_publish_limit(lane, UINT32_MAX)"))


if __name__ == "__main__":
    unittest.main()
