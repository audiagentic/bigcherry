"""Kernel-library order guard for the shipped serving configs (RCS29).

libr3d listed ahead of libr3_generic displaces bands libr3_generic would serve (docs/evidence/2026-12-07-libr3d-handoff-slice1: 40 to 49
bands on Qwen4 and Flash-Next, a wrong-output stretch up to KLD 14.9 that vanished with libr3d after generic). Our overlay rows must also stay
ahead of the base library they override.
"""
from __future__ import annotations

import unittest

import yaml

from bigcherry.core import paths

CONFIGS = paths.REPO_ROOT / "engines" / "radiance" / "configs"


def kernel_lists():
    for cfg in sorted(CONFIGS.glob("*.yaml")):
        text = yaml.safe_load(cfg.read_text())
        raw = (text.get("server") or {}).get("kernels", "")
        yield cfg.name, [k for k in str(raw).replace(":", ",").split(",") if k]


class KernelListOrder(unittest.TestCase):
    def test_libr3d_is_never_ahead_of_libr3_generic(self):
        for name, libs in kernel_lists():
            if "libr3d" in libs:
                self.assertIn("libr3_generic", libs, f"{name}: libr3d is listed without libr3_generic")
                self.assertLess(libs.index("libr3_generic"), libs.index("libr3d"), f"{name}: libr3d is ahead of libr3_generic")

    def test_the_overlay_is_ahead_of_the_libraries_it_overrides(self):
        for name, libs in kernel_lists():
            if "libr3d-bc" in libs:
                for base in ("libr3", "libr3d"):
                    if base in libs:
                        self.assertLess(libs.index("libr3d-bc"), libs.index(base), f"{name}: libr3d-bc must precede {base}")

    def test_the_lists_are_read(self):
        self.assertGreater(len(list(kernel_lists())), 10)


if __name__ == "__main__":
    unittest.main()
