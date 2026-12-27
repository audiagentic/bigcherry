"""Kernel-library order guard for the shipped serving configs (RCS29).

libr3d listed ahead of libgeneric_gfx11 displaces bands libgeneric_gfx11 would serve (docs/evidence/2026-12-07-libr3d-handoff-slice1: 40 to 49
bands on Qwen4 and Flash-Next, a wrong-output stretch up to KLD 14.9 that vanished with libr3d after generic). Our overlay rows must also stay
ahead of the base library they override.
"""
from __future__ import annotations

import unittest

import yaml

from bigcherry import serving_layouts
from bigcherry.core import paths

CONFIGS = paths.REPO_ROOT / "layouts" / "radiance"


def kernel_lists():
    for cfg in serving_layouts.packed_files(paths.REPO_ROOT):
        text = yaml.safe_load(cfg.read_text())
        raw = (text.get("server") or {}).get("kernels", "")
        yield cfg.name, [k for k in str(raw).replace(":", ",").split(",") if k]


class KernelListOrder(unittest.TestCase):
    def test_libr3d_is_never_ahead_of_libgeneric_gfx11(self):
        for name, libs in kernel_lists():
            if "libr3d" in libs:
                self.assertIn("libgeneric_gfx11", libs, f"{name}: libr3d is listed without libgeneric_gfx11")
                self.assertLess(libs.index("libgeneric_gfx11"), libs.index("libr3d"), f"{name}: libr3d is ahead of libgeneric_gfx11")

    def test_the_overlay_is_ahead_of_the_libraries_it_overrides(self):
        for name, libs in kernel_lists():
            if "libr3d-bc" in libs:
                for base in ("libr3d",):
                    if base in libs:
                        self.assertLess(libs.index("libr3d-bc"), libs.index(base), f"{name}: libr3d-bc must precede {base}")

    def test_multi_rank_layouts_list_both_exchange_providers_first(self):
        providers = {"libexchange", "libexchange_gfx11"}
        for group in ("production", "test"):
            for cfg in (CONFIGS / group).glob("*.yaml"):
                with self.subTest(layout=cfg.name):
                    data = yaml.safe_load(cfg.read_text())
                    ranks = data["x-bigcherry"]["ranks"]
                    libs = data["server"]["kernels"].split(",")
                    if sum(rank["count"] for rank in ranks) > 1:
                        self.assertEqual(set(libs[:2]), providers)
                        self.assertFalse(providers.intersection(libs[2:]))
                    else:
                        self.assertFalse(providers.intersection(libs))

    def test_the_lists_are_read(self):
        self.assertGreater(len(list(kernel_lists())), 10)


if __name__ == "__main__":
    unittest.main()
