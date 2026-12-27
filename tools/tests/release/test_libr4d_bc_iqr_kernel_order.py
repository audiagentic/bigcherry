"""RCS23: the owned IQR overlay is a required kernel library of every layout that runs a libr3d-bc rank, listed before it. Every shipped config also
lists each plugin archs.yaml gives its engine ranks' cards: admission refuses one that does not."""
import re
import tomllib
import unittest
from pathlib import Path

from bigcherry import serving_layouts
from bigcherry.core import components, engines, paths

CONFIGS = paths.REPO_ROOT / "layouts" / "radiance"
OVERLAY, BASES = "libr4d-bc", ("libr3d-bc", "libr4d")


def kernel_lines():
    """(config name, kernels list, serves an IQR container): the IQR variants (iq4r, iq6r) are named in the model path."""
    for path in serving_layouts.packed_files(paths.REPO_ROOT):
        text = path.read_text(encoding="utf-8")
        m = re.search(r"(?m)^\s*kernels:\s*(\S+)", text)
        model = re.search(r"(?m)^\s*model:\s*(\S+)", text)
        if m:
            yield path.name, m.group(1).split(","), bool(model and re.search(r"iq[46]r", model.group(1)))


class KernelOrderTests(unittest.TestCase):
    def test_every_layout_with_a_libr3d_bc_rank_lists_the_overlay_first(self):
        seen = 0
        for name, tokens, _ in kernel_lines():
            if "libr3d-bc" in tokens:
                seen += 1
                self.assertIn(OVERLAY, tokens, f"{name}: libr3d-bc does not build the IQR units; list {OVERLAY} first")
                self.assertEqual([k for k in tokens if k not in {"libexchange", "libexchange_gfx11"}][0], OVERLAY, name)
        self.assertGreater(seen, 0)

    def test_no_layout_lists_the_overlay_without_the_base_it_overlays(self):
        for name, tokens, _ in kernel_lines():
            if OVERLAY in tokens:
                self.assertTrue(any(base in tokens for base in BASES), f"{name}: {OVERLAY} without a base library")
                bases = [tokens.index(b) for b in BASES if b in tokens]
                self.assertLess(tokens.index(OVERLAY), min(bases), f"{name}: {OVERLAY} must come before its bases")

    def test_every_config_lists_the_plugins_of_its_engine_ranks(self):
        archs = (paths.REPO_ROOT / "engines" / "radiance" / "archs.yaml").read_text(encoding="utf-8")
        plugins = {arch: [p.strip().strip('"').removesuffix(".so") for p in listed.split(",")]
                   for arch, listed in re.findall(r"(?ms)^  (gfx\w+):$.*?^    plugins: \[([^\]]*)\]", archs)}
        for name, tokens, _ in kernel_lines():
            text = serving_layouts.layout_path(paths.REPO_ROOT, name).read_text(encoding="utf-8")
            ranks = re.search(r"(?m)^  ranks:\n((?:    - .*\n)+)", text)
            self.assertIsNotNone(ranks, name)
            for arch in re.findall(r'arch: "(gfx\w+)"', ranks.group(1)):
                self.assertLessEqual(set(plugins[arch]), set(tokens), f"{name}: kernels lack a plugin of {arch}")

    def test_the_overlay_ships_as_a_kernel_library_of_the_release(self):
        declared = components.load_all(paths.REPO_ROOT, engines.RADIANCE)
        self.assertIn("libr4d-bc", declared)
        self.assertEqual(list(declared["libr4d-bc"].outputs), ["kernels/libr4d-bc.so"])

if __name__ == "__main__":
    unittest.main()
