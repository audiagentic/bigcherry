"""RCS23: each architecture carries its own IQR overlay ahead of its base."""
import unittest

import yaml

from bigcherry import serving_layouts
from bigcherry.core import components, engines, paths


def kernel_lines():
    for path in serving_layouts.packed_files(paths.REPO_ROOT):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        yield path.name, serving_layouts.kernel_list(data).split(","), data["x-bigcherry"]["ranks"]


class KernelOrderTests(unittest.TestCase):
    def test_every_rank_has_its_plugins_in_order(self):
        archs = yaml.safe_load((paths.REPO_ROOT / "engines/radiance/archs.yaml").read_text())["arch"]
        for name, tokens, ranks in kernel_lines():
            for group in ranks:
                plugins = [p.removesuffix(".so") for p in archs[group["arch"]]["plugins"]]
                self.assertEqual([p for p in tokens if p in plugins], plugins, name)

    def test_the_overlay_ships_as_a_kernel_library_of_the_release(self):
        declared = components.load_all(paths.REPO_ROOT, engines.RADIANCE)
        self.assertIn("libr4d-bc", declared)
        self.assertEqual(list(declared["libr4d-bc"].outputs), ["kernels/libr4d-bc.so"])

if __name__ == "__main__":
    unittest.main()
