"""A shipped serving config that names a library built for one card family lists every library built for exactly that family.

A band the engine resolves for a card needs a row from a library that has code for that card. libr3d-bc is BigCherry's overlay over upstream's libr3d (the
rows it does not carry come from libr3d), so a kernels list that names libr3d-bc and not libr3d leaves those bands with no kernel: on 2090.7.3 the 27B start
stopped with "230 device band(s) resolved to no kernel" (gemm_nt, gdn_kkt_solve, gdn_chunk_scan, had_quant_act_i8g, ...) when #2762 deleted the 13 rows libr3d serves.
The card-family libraries are the components whose `targets` is exactly that one architecture and whose output is a libr* kernel library (the
generic libraries and the multi-architecture libr4d-bc are not). Card-free: the configs and component manifests are read."""
import re
import tomllib
import unittest

from bigcherry.core import paths

ROOT = paths.REPO_ROOT / "engines" / "radiance"
CONFIG_DIRS = (ROOT / "configs", ROOT / "examples")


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
    for directory in CONFIG_DIRS:
        for path in sorted(directory.glob("*.yaml")):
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

    def test_naming_a_generic_library_names_every_generic_library_and_chip_libraries_stay_ahead(self):
        # The loader takes the generic libraries on its own only while the list names none (core/plugin/loader.cpp, auto_generic): naming
        # libgeneric_gfx11 alone left the gfx1201 rank without libgeneric's cast, embed_lookup, scatter_rows, rope_table, gdn_conv_prep, ... ("394 device
        # band(s) resolved to no kernel" on 2090.7.5). Both engine card families' generic libraries are named together, behind the chip libraries.
        generic = ("libgeneric_gfx11", "libgeneric")
        seen = 0
        for path, listed in kernels_lists():
            if not set(generic) & set(listed):
                continue
            seen += 1
            self.assertEqual(sorted(set(generic) - set(listed)), [], f"{path.name} names a generic library but not both: {listed}")
            for chip in ("libr4d-bc", "libr3d-bc", "libr4d"):
                if chip in listed:
                    self.assertLess(listed.index(chip), min(listed.index(g) for g in generic), f"{path.name}: {chip} must stay ahead of the generic libraries")
        self.assertGreater(seen, 0)


if __name__ == "__main__":
    unittest.main()
