"""The shadow gate: a row of ours that replaces an upstream row of the same name is listed with its status.

engines/radiance/reference/shadows.toml is the list. The built test compares it with the rows the built libraries really
declare (loaded with no card); the card-free tests cover the comparison and the list's form. A component's built-plugin
test run names its library and the upstream libraries of its card in the environment:
BC_SHADOW_LIBRARY, BC_SHADOW_OURS (the built .so), BC_SHADOW_UPSTREAM (upstream library names, ',' separated) and
BC_SHADOW_HOMES (runtime homes to take them from, first that has each wins: the lane's radiance_home, then the installed prefix).
"""
from __future__ import annotations

import ctypes
import os
import re
import tomllib
import unittest
from pathlib import Path

from bigcherry.core import paths

LIST = paths.REPO_ROOT / "engines" / "radiance" / "reference" / "shadows.toml"
LIBRARIES = ("libexchange", "libexchange_gfx11", "libr3d-bc", "libr4d-bc", "libr2d-bc")
STATUSES = ("unmeasured", "kept-faster", "kept-slower-upstream", "kept-accuracy", "kept-list-order",
            "kept-no-upstream", "to-upstream")


class _Row(ctypes.Structure):  # the first two members of RadKernelInfo (abi/rad_abi.h)
    _fields_ = [("name", ctypes.c_char_p), ("op", ctypes.c_char_p)]


def rows_of(so: str) -> list[str]:
    lib = ctypes.CDLL(so, mode=os.RTLD_NOW | os.RTLD_LOCAL)
    lib.rad_kernel_count.restype = ctypes.c_int
    lib.rad_kernel_at.restype = ctypes.POINTER(_Row)
    lib.rad_kernel_at.argtypes = [ctypes.c_int]
    return [lib.rad_kernel_at(i).contents.name.decode() for i in range(lib.rad_kernel_count())]


def base(name: str) -> str:
    """A row's name without our marks (the _bc suffix, the bc_ prefix)."""
    return re.sub(r"_bc$", "", re.sub(r"^bc_", "", name))


def find_upstream(names: list[str], homes: list[str]) -> list[str]:
    found = []
    for name in names:
        hits = [Path(home) / "kernels" / f"{name}.so" for home in homes]
        so = next((hit for hit in hits if hit.is_file()), None)
        if so is None:
            raise AssertionError(f"upstream library {name}.so is in none of {homes}")
        found.append(str(so))
    return found


def entries(path: Path = LIST) -> list[dict]:
    return tomllib.loads(path.read_text(encoding="utf-8")).get("shadow", [])


def problems(library: str, ours: list[str], upstream: list[str], listed: list[dict]) -> list[str]:
    up = {base(name) for name in upstream}
    shadows = {name for name in ours if base(name) in up}
    named = {entry["row"] for entry in listed if entry["library"] == library}
    return ([f"{library}: {row} replaces an upstream row of the same name and is not in shadows.toml" for row in sorted(shadows - named)]
            + [f"{library}: shadows.toml lists {row}, which replaces no upstream row (delete the entry)" for row in sorted(named - shadows)])


class ShadowListTests(unittest.TestCase):
    def test_every_entry_is_complete_and_listed_once(self):
        seen = set()
        for entry in entries():
            self.assertLessEqual({"library", "row", "upstream", "slice", "status"}, set(entry), entry)
            self.assertIn(entry["library"], LIBRARIES, entry)
            self.assertIn(entry["status"], STATUSES, entry)
            if entry["status"] != "unmeasured":
                self.assertTrue(entry.get("evidence"), f"{entry['row']}: a row kept after review names its measurement")
            key = (entry["library"], entry["row"])
            self.assertNotIn(key, seen)
            seen.add(key)

    def test_an_unlisted_and_a_stale_shadow_both_fail(self):
        listed = [{"library": "libr3d-bc", "row": "kept_bc"}, {"library": "libr3d-bc", "row": "gone_bc"}]
        found = problems("libr3d-bc", ["kept_bc", "bc_new_row", "ours_only_bc"], ["kept", "new_row", "other"], listed)
        self.assertEqual(len(found), 2)
        self.assertIn("bc_new_row replaces", found[0])
        self.assertIn("lists gone_bc", found[1])
        self.assertEqual(problems("libr3d-bc", ["kept_bc"], ["kept"], listed[:1]), [])


class BuiltShadowTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("BC_SHADOW_OURS"), "set by a component's built-plugin test run")
    def test_the_built_library_shadows_only_what_the_list_says(self):
        library = os.environ["BC_SHADOW_LIBRARY"]
        libraries = find_upstream(os.environ["BC_SHADOW_UPSTREAM"].split(","), os.environ["BC_SHADOW_HOMES"].split(","))
        upstream = [row for so in libraries for row in rows_of(so)]
        plugin = ctypes.CDLL(os.environ["BC_SHADOW_OURS"])
        for name in ("bc_r4d_configure_helper", "bc_r4d_helper_config"):
            self.assertFalse(hasattr(plugin, name), name)
        ours = rows_of(os.environ["BC_SHADOW_OURS"])
        self.assertTrue(ours and upstream)
        self.assertEqual(problems(library, ours, upstream, entries()), [])


if __name__ == "__main__":
    unittest.main()
