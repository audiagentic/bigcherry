"""A shipped serving config that names a library built for one card family lists every library built for exactly that family.

A band the engine resolves for a card needs a row from a library that has code for that card. libr3d-bc is BigCherry's overlay over upstream's libr3d (the
rows it does not carry come from libr3d), so a kernels list that names libr3d-bc and not libr3d leaves those bands with no kernel: on 2090.7.3 the 27B start
stopped with "230 device band(s) resolved to no kernel" (gemm_nt, gdn_kkt_solve, gdn_chunk_scan, had_quant_act_i8g, ...) when #2762 deleted the 13 rows libr3d serves.
The card-family libraries are the components whose `targets` is exactly that one architecture and whose output is a libr* kernel library (the
generic libraries and the multi-architecture libr4d-bc are not). Card-free: the configs and component manifests are read."""
import re
import tomllib
import unittest

import yaml

from bigcherry import serving_layouts
from bigcherry.core import paths

ROOT = paths.REPO_ROOT / "engines" / "radiance"


def family_libraries():
    """{architecture: {library name}} over the components built for exactly one architecture."""
    out = {}
    for toml in sorted((ROOT / "components").glob("*/component.toml")):
        data = tomllib.loads(toml.read_text(encoding="utf-8"))
        targets, name = data.get("targets", []), data["name"]
        if len(targets) == 1 and re.fullmatch(r"libr\d[a-z]*(-bc)?", name) and any(o.startswith("kernels/") for o in data.get("outputs", [])):
            out.setdefault(targets[0], set()).add(name)
    return out


def kernels_lists():
    for path in serving_layouts.packed_files(paths.REPO_ROOT):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        yield path, serving_layouts.kernel_list(data).split(",")
    for path in sorted((ROOT / "examples").glob("*.yaml")):
        for line in path.read_text(encoding="utf-8").splitlines():
            match = re.match(r"\s*kernels:\s*(\S+)\s*$", line)
            if match:
                yield path, match.group(1).split(",")


class ShippedConfigs(unittest.TestCase):
    def test_the_card_family_libraries_are_the_expected_ones(self):
        self.assertEqual(family_libraries().get("gfx1100"), {"libr3d", "libr3d-bc"})

    def test_a_config_naming_one_lists_them_all(self):
        families = family_libraries()
        checked = 0
        for path, listed in kernels_lists():
            for arch, libraries in families.items():
                if libraries & set(listed):
                    checked += 1
                    self.assertEqual(sorted(libraries - set(listed)), [], f"{path.name} names a {arch} library but not all of them: {listed}")
        self.assertGreater(checked, 0)

    def test_each_engine_card_has_its_generic_when_generic_is_named(self):
        # Once a generic is named the loader stops auto-loading the others.
        # Architecture groups can interleave, so compare only providers of the same card.
        for path, listed in kernels_lists():
            if not {"libgeneric_gfx11", "libgeneric"}.intersection(listed):
                continue
            for generic, chips in (("libgeneric_gfx11", ("libr3d-bc",)), ("libgeneric", ("libr4d-bc", "libr4d"))):
                for chip in chips:
                    if chip in listed:
                        self.assertIn(generic, listed, path.name)
                        self.assertLess(listed.index(chip), listed.index(generic), path.name)


if __name__ == "__main__":
    unittest.main()
