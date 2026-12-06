"""RUM34: the release carries upstream's libr3d, built unchanged, inside its verified bundle membership."""
import fnmatch
import tomllib
import unittest

from bigcherry.core import paths
from bigcherry.release import runtime_assets

ROOT = paths.REPO_ROOT
COMP = ROOT / "engines/radiance/components/libr3d"


class Libr3dNativeTests(unittest.TestCase):
    def test_component_builds_the_upstream_directory_only(self):
        spec = tomllib.loads((COMP / "component.toml").read_text())
        self.assertEqual((spec["name"], spec["targets"], spec["outputs"]),
                         ("libr3d", ["gfx1100"], ["kernels/libr3d.so"]))
        self.assertEqual(sorted(p.name for p in COMP.iterdir()), ["CMakeLists.txt", "README.md", "component.toml"])
        cmake = (COMP / "CMakeLists.txt").read_text()
        self.assertIn('add_subdirectory("${RADIANCE_SRC}/libr3d" libr3d)', cmake)
        self.assertIn("set(RAD_GPU_TARGETS gfx1100)", cmake)
        self.assertNotIn("add_library", cmake)
        self.assertNotIn(".hip", cmake.replace("libr3d/", ""))

    def test_engine_lists_the_component(self):
        engine = tomllib.loads((ROOT / "engines/radiance/engine.toml").read_text())
        self.assertEqual(engine["components"]["libr3d"], "engines/radiance/components/libr3d")

    def test_bundle_membership_takes_the_library(self):
        members = [pattern for pattern, _required in runtime_assets.RUN_MANIFEST]
        self.assertTrue(any(fnmatch.fnmatch("radiance_home/kernels/libr3d.so", p) for p in members))
