"""RCS29: every row of libr3 is moved, planned, host-pending or dropped, and the table says which (and why).

Offline: the table is well formed, `moved` is exactly the set of rows with a libr3d-bc twin, the generated document is
current. With the built libr3 (BC_REFERENCE_SO, always in the lane): the table's row set equals the built registry's, so a
row added to or lost from libr3, or one the table missed, fails.
"""
import ctypes
import unittest

try:
    from . import libr3_row_disposition as disp
    from .test_attn_prefill_built_so import REF, _skip_unless
    from .test_libr3d_bc_reference_rows import EXPECTED_ROWS, NO_TWIN, TWIN_OF, _load
except ImportError:  # run from tools/tests/release
    import libr3_row_disposition as disp
    from test_attn_prefill_built_so import REF, _skip_unless
    from test_libr3d_bc_reference_rows import EXPECTED_ROWS, NO_TWIN, TWIN_OF, _load

PLANNED = {"S08e", "S09", "S10", "S11", "S12"}


def twin(name):
    return name[:-3] if name.endswith("_bc") else name


# libr3 rows that have a libr3d-bc twin but whose twin does not cover a graphed band (hc_read_e4m3_bc needs inject 1; Qwen4's last hc_read has inject 0): planned, S12.
TWIN_LEAVES_BAND_UNCOVERED = {"hc_read_e4m3"}


class Disposition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = disp.load()
        cls.rows = cls.table["rows"]
        cls.groups = cls.table["groups"]

    def test_every_row_is_one_state_with_a_known_group(self):
        for name, entry in self.rows.items():
            self.assertEqual(len(entry), 2, name)
            state, group = entry
            self.assertIn(state, disp.STATES, name)
            self.assertIn(group, self.groups, name)
        used = {g for _, g in self.rows.values()}
        self.assertEqual(sorted(set(self.groups) - used), [], "a group no row uses")
        for group, info in self.groups.items():
            self.assertTrue(info["reason"], group)
            self.assertIn(info["class"], ("-", "likely-reuse", "useless"), group)

    def test_group_matches_state(self):
        for name, (state, group) in self.rows.items():
            if state == "moved":
                self.assertEqual(group, "moved", name)
            elif state == "planned":
                self.assertIn(group, PLANNED, name)
            elif state == "host-pending":
                self.assertEqual(group, "collective-reached", name)
            else:
                self.assertNotIn(group, PLANNED | {"moved", "collective-reached"}, name)
                self.assertIn(self.groups[group]["class"], ("likely-reuse", "useless"), name)

    def test_moved_is_exactly_the_rows_with_a_libr3d_bc_twin(self):
        twins = {TWIN_OF.get(n) or twin(n) for n in EXPECTED_ROWS if n not in NO_TWIN}
        moved = {n for n, (state, _) in self.rows.items() if state == "moved"}
        # a twin whose constraints leave out a band a graph selects from libr3 is not that row moved (test_libr3_selection_coverage): it stays planned
        moved |= TWIN_LEAVES_BAND_UNCOVERED
        self.assertEqual(sorted(twins - set(self.rows)), [], "a libr3d-bc row whose libr3 twin the table does not list")
        self.assertEqual(sorted(moved ^ twins), [], "moved rows and libr3d-bc twins differ: move the row's entry with the row")

    def test_the_document_is_current(self):
        self.assertEqual(disp.DOC.read_text(encoding="utf-8"), disp.render(self.table),
                         "regenerate: python -m tools.tests.release.libr3_row_disposition")

    @_skip_unless(REF, "no reference plugin: set BC_REFERENCE_SO to a built libr3.so")
    def test_the_table_lists_exactly_the_rows_of_the_built_libr3(self):
        lib = _load(REF)
        built = {lib.rad_kernel_at(i)[0].name.decode() for i in range(lib.rad_kernel_count())}
        self.assertEqual(len(built), lib.rad_kernel_count(), "libr3 registers a row name twice")
        self.assertEqual(sorted(built - set(self.rows)), [], "libr3 rows the table does not list (add each with a state)")
        self.assertEqual(sorted(set(self.rows) - built), [], "table rows libr3 no longer registers (remove them)")


if __name__ == "__main__":
    unittest.main()
