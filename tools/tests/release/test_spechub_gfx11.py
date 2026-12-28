"""Card-free guards for the gfx1100 spechub build and draft configurations."""
import tomllib
import unittest
from pathlib import Path

from bigcherry import serving_layouts
from bigcherry.core import components, engines, paths


ROOT = paths.REPO_ROOT
COMPONENT = ROOT / "engines/radiance/components/libgeneric-gfx11"


class SpechubGfx11Tests(unittest.TestCase):
    def test_registered_component_releases_both_plugins(self):
        component = components.load_all(ROOT, engines.RADIANCE)["libgeneric-gfx11"]
        self.assertEqual(component.targets, ("gfx1100",))
        self.assertIn("kernels/spechub_gfx11.so", component.outputs)
        recipes = tomllib.loads(
            (ROOT / "engines/radiance/recipes.toml").read_text()
        )
        self.assertEqual(component.built_against, recipes["pinned"])
        self.assertIn(
            "plugin/spechub/*",
            component.coupling["upstream-source-globs"],
        )

    def test_draft_kernel_lists(self):
        import yaml

        for filename, mixed in (
            ("glimmer15-tp2-xtx-iq8r.yaml", False),
            ("glimmer15-tp3-iq8r-bf16i8.yaml", True),
            ("glimmer15-tp3-iq8r.yaml", True),
            ("nemochonk-tp3-xtx.yaml", True),
        ):
            with self.subTest(config=filename):
                config = yaml.safe_load(
                    serving_layouts.layout_path(paths.REPO_ROOT, filename).read_text()
                )
                libraries = serving_layouts.kernel_list(config).split(",")
                self.assertEqual(libraries.count("spechub_gfx11"), 1)
                self.assertEqual(libraries.count("spechub"), int(mixed))
                self.assertEqual(len(libraries), len(set(libraries)))

    def test_upstream_build_and_unique_plugin_identity(self):
        cmake = (COMPONENT / "CMakeLists.txt").read_text()
        self.assertIn("${RADIANCE_SRC}/plugin/spechub", cmake)
        self.assertIn('set(RAD_GPU_TARGETS "${R3_TARGETS}")', cmake)
        self.assertIn("OUTPUT_NAME spechub_gfx11", cmake)
        self.assertIn(
            "rad_plugin_info=bc_upstream_spechub_info", cmake
        )
        wrapper = (COMPONENT / "bc_spechub_info.cpp").read_text()
        self.assertIn('result.name = "spechub_gfx11";', wrapper)


if __name__ == "__main__":
    unittest.main()
