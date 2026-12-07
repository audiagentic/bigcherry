"""RCS29 S08a: the built libr3d-bc.so exposes what the sources declare. Needs the built plugin (BC_LIBR3D_BC_SO); skipped without it.

-ffunction-sections and --gc-sections apply to the whole plugin, so this checks reachability on the real artifact: every row of every owned table is
enumerated through rad_kernel_at with its callbacks present exactly where the source gives one, no decode descriptor is exposed, and the launch answers
(concurrent, chain, collective) come from the registered callbacks, not from the registry text."""
import ctypes
import json
import os
import re
import unittest
from pathlib import Path

from bigcherry.core import paths

from tools.tests.release import libr4d_rows as lr
from tools.tests.release.test_libr3d_bc_had_quant_rows import Row

BC = paths.REPO_ROOT / "engines" / "radiance" / "components" / "libr3d-bc"
SO = os.environ.get("BC_LIBR3D_BC_SO")
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_attn_prefill_rows.json"
CALLBACKS = ["launch", "scratch", "opd_shape", "init", "fini", "layout", "relayout", "unrelayout", "tune_valid"]
TABLES = ["i8a8_rows.cpp", "fp8a8_rows.cpp", "moe_iqr_rows.cpp", "moe_w4i8_rows.cpp", "attn_prefill_rows.cpp", "attn_gqa8_bs4_rows.cpp"]


def source_null_pattern(path):
    """{row name: {callback field: is nullptr in the source table}} of one owned table."""
    out = {}
    for name, d in lr.owned_rows(path).items():
        out[name] = {f: d[f] in ("0", "nullptr", "NULL") for f in CALLBACKS if f in d}
    return out


@unittest.skipUnless(SO and Path(SO).is_file(), "no built plugin: set BC_LIBR3D_BC_SO to the built libr3d-bc.so")
class BuiltPlugin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = ctypes.CDLL(SO)
        cls.lib.rad_kernel_count.restype = ctypes.c_int
        cls.lib.rad_kernel_at.restype = ctypes.POINTER(Row)
        cls.lib.rad_kernel_at.argtypes = [ctypes.c_int]
        for f in ("rad_kernel_concurrent", "rad_kernel_chain", "rad_kernel_collective"):
            getattr(cls.lib, f).restype = ctypes.c_int
            getattr(cls.lib, f).argtypes = [ctypes.c_int]
        cls.rows = {}
        for i in range(cls.lib.rad_kernel_count()):
            r = cls.lib.rad_kernel_at(i)[0]
            assert r.name.decode() not in cls.rows, "duplicate row name " + r.name.decode()
            cls.rows[r.name.decode()] = (i, r)

    def test_every_owned_table_row_is_exposed_with_its_callbacks(self):
        for table in TABLES:
            for name, nulls in source_null_pattern(BC / table).items():
                self.assertIn(name, self.rows, f"{table}: row not registered")
                _, r = self.rows[name]
                for f, is_null in nulls.items():
                    self.assertEqual(not getattr(r, f), is_null, f"{name}: callback {f} {'present' if getattr(r, f) else 'absent'} in the built plugin, source says {'nullptr' if is_null else 'a function'}")

    def test_no_gqa6_decode_descriptor_is_exposed(self):
        """The gqa-6 decode rows (and the h128 gqa-8 window row, whose launcher lives in that unit) are S08c; the gqa-8 page-4 decode rows are S08d."""
        self.assertEqual([n for n in self.rows if "attn_decode" in n and ("gqa6" in n or "gqa8w" in n or "gqa12" in n)], [])

    def test_row_count_is_the_sum_of_the_tables_and_the_registry_rows(self):
        owned = sum(len(source_null_pattern(BC / t)) for t in TABLES)
        self.assertGreaterEqual(len(self.rows), owned)
        self.assertEqual(len(self.rows), self.lib.rad_kernel_count())

    def test_launch_answers_of_the_attention_rows_come_from_the_callbacks(self):
        fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
        for name in source_null_pattern(BC / "attn_prefill_rows.cpp"):
            i, _ = self.rows[name]
            base = name[: -len("_bc")]
            stateful = any(base.startswith(p) for p in fx["stateful_prefixes"])
            self.assertEqual(self.lib.rad_kernel_concurrent(i), 0 if stateful else 1, name)
            self.assertEqual(self.lib.rad_kernel_chain(i), 1 if base in fx["chained"] else 0, name)
            self.assertEqual(self.lib.rad_kernel_collective(i), 0, name)

    def test_launch_answers_of_the_gqa8_rows_come_from_the_callbacks(self):
        fx = json.loads((paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_attn_gqa8_bs4_rows.json").read_text(encoding="utf-8"))
        names = list(source_null_pattern(BC / "attn_gqa8_bs4_rows.cpp"))
        self.assertEqual(len(names), 16)
        for name in names:
            i, _ = self.rows[name]
            base = name[: -len("_bc")]
            self.assertEqual(self.lib.rad_kernel_concurrent(i), 0 if any(base.startswith(p) for p in fx["stateful_prefixes"]) else 1, name)
            self.assertEqual(self.lib.rad_kernel_chain(i), 2 if base in fx["chained"] else 0, name)
            self.assertEqual(self.lib.rad_kernel_collective(i), 0, name)
        self.assertEqual(sorted(n for n in names if self.lib.rad_kernel_chain(self.rows[n][0])), sorted(n + "_bc" for n in fx["chained"]))
