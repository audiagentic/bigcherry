"""patch-lint refuses new edits of upstream test files and other forms of appended struct fields (RUM79)."""
from __future__ import annotations

import re
import tomllib
import unittest
from unittest import mock

from bigcherry.core.context import ProjectContext
from bigcherry.patch import upstream_tests
from bigcherry.patcher import Edit, FilePatch

ROOT = ProjectContext.resolve(engine="radiance").patches_root
LOAD = upstream_tests.patch_registry.load_implementation
#: A package with a listed edit, read from the list so that archiving a patch needs no change here.
LISTED = tomllib.loads((ROOT / upstream_tests.LIST_FILE).read_text(encoding="utf-8"))["keep"][0]


def problems_with(*extra: FilePatch) -> list[str]:
    """The lint's findings with ``extra`` added to one real package."""
    def load(engine, descriptor, **kwargs):
        found = list(LOAD(engine, descriptor, **kwargs))
        if descriptor.patch_id == LISTED["patch"]:
            found.extend(extra)
        return found

    with mock.patch.object(upstream_tests.patch_registry, "load_implementation", load):
        return upstream_tests.problems("radiance", ROOT)


def edit(anchor: str, text: str, mode: str = "replace") -> Edit:
    return Edit(id="new-edit", anchor=anchor, mode=mode, text=text, guard=re.escape(text))


class UpstreamTestEditTests(unittest.TestCase):
    def test_the_tree_as_it_is_passes(self) -> None:
        self.assertEqual(problems_with(), [])

    def test_a_new_edit_of_an_upstream_test_file_is_refused(self) -> None:
        found = problems_with(FilePatch(path="tests/mem_test.cpp", edits=(edit("TEST\\(x\\)", "TEST(y)"),)))
        self.assertEqual(len(found), 1)
        self.assertIn("tests/mem_test.cpp:new-edit: edits an upstream test file", found[0])

    def test_an_include_at_the_end_or_at_the_option_table_is_allowed(self) -> None:
        line = '#include "bc_new.inc"\n'
        self.assertEqual(problems_with(
            FilePatch(path="tests/mem_test.cpp", edits=(edit(upstream_tests.END, line, "insert_after"),)),
            FilePatch(path="tests/config_test.cpp",
                      edits=(edit(upstream_tests.OPTION_TABLE, line, "insert_after"),))), [])

    def test_the_option_table_takes_nothing_but_an_include(self) -> None:
        found = problems_with(FilePatch(path="tests/config_test.cpp", edits=(
            edit(upstream_tests.OPTION_TABLE, '{ "--x", { "1" } },\n', "insert_after"),)))
        self.assertEqual(len(found), 1)

    def test_a_listed_edit_that_is_gone_is_reported(self) -> None:
        def load(engine, descriptor, **kwargs):
            return [] if descriptor.patch_id == LISTED["patch"] else LOAD(engine, descriptor, **kwargs)

        with mock.patch.object(upstream_tests.patch_registry, "load_implementation", load):
            found = upstream_tests.problems("radiance", ROOT)
        for edit_id in LISTED["edits"]:
            self.assertTrue(any(f"{LISTED['patch']}:{edit_id} is listed" in line for line in found), found)

    def test_an_appended_field_is_anchored_on_the_closing_line_alone(self) -> None:
        for anchor, ok in ((re.escape("} RadBuildCtx;"), True),
                           (re.escape("} RadBatch;\n"), True),
                           (re.escape("    int attn_shard;\n} RadBuildCtx;"), False),
                           (re.escape("    const int32_t* mm_cu;\n} RadBatch;\n"), False)):
            found = problems_with(FilePatch(path="abi/rad_builder.h", edits=(edit(anchor, "int added;"),)))
            self.assertEqual(found == [], ok, (anchor, found))


if __name__ == "__main__":
    unittest.main()
