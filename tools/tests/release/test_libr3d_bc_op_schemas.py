"""RCS29: libr3d-bc declares libr3's op schemas itself, so it can take libr3's place in every kernel list.

The loader refuses a plugin set in which a row's op has no schema, and architectures choose graph forms by whether an op is declared. So the
built libr3d-bc must declare exactly what libr3 declared: upstream's schemas for the ops of libr4d's row table (gen_schema_ops.py), and
those of its own rows. Then every shipped list and every archs.yaml helper list can swap libr3 for libr3d-bc without another plugin.
"""
import ctypes
import json
import os
import re
import sys
import unittest
from pathlib import Path

from bigcherry.core import paths
from tools.tests.release import shipped_graph_selections as sel
from tools.tests.release import test_libr3_selection_coverage as cov

COMPONENT = paths.REPO_ROOT / "engines" / "radiance" / "components" / "libr3d-bc"
sys.path.insert(0, str(COMPONENT))
import gen_schema_ops  # noqa: E402

SO = os.environ.get("BC_LIBR3D_BC_SO")
REFERENCE = os.environ.get("BC_REFERENCE_SO")
REQUIRE = os.environ.get("BC_REQUIRE_BUILT") == "1"
SWAPPED = {"libr3", "libr3d-bc"}


class Schema(ctypes.Structure):
    _fields_ = [("op", ctypes.c_char_p)]


def declared(so):
    lib = ctypes.CDLL(str(so), mode=ctypes.RTLD_LOCAL)
    lib.rad_kernel_schema_at.restype = ctypes.POINTER(Schema)
    ops = [lib.rad_kernel_schema_at(i).contents.op.decode() for i in range(lib.rad_kernel_schema_count())]
    assert len(ops) == len(set(ops)), "an op is declared twice"
    assert not lib.rad_kernel_schema_at(-1) and not lib.rad_kernel_schema_at(len(ops))
    return set(ops)


def helper_lists():
    """{arch: the kernel libraries its expert helper loads} from archs.yaml, without .so."""
    text = (paths.REPO_ROOT / "engines" / "radiance" / "archs.yaml").read_text(encoding="utf-8")
    return {arch: [p.removesuffix(".so") for p in re.findall(r'"([^"]+)"', plugins)]
            for arch, plugins in re.findall(r"^  (gfx\w+):\n(?:    .*\n)*?    plugins: \[([^\]]*)\]", text, re.M)}


class TableReader(unittest.TestCase):
    def test_reads_the_op_of_every_entry_through_parentheses_strings_and_braces(self):
        text = 'x;\nstatic const RadKernelInfo kKernels[] = {\n { "a", ("op_b"), "}, {", f(1, 2), { 3, 4 } },\n { "c", "op_a", \'}\' },\n};\nint y[] = { 1 };\n'
        self.assertEqual(gen_schema_ops.table_ops(text), ["op_a", "op_b"])

    def test_anything_unexpected_stops_the_build(self):
        for text in ("int main() {}", "static const RadKernelInfo kKernels[] = { ROW(a) };", 'static const RadKernelInfo kKernels[] = { { "a", OP } };'):
            with self.assertRaises(SystemExit):
                gen_schema_ops.table_ops(text)


class BuiltSchemas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (SO and Path(SO).is_file()):
            if REQUIRE:
                raise AssertionError("BC_REQUIRE_BUILT is set but BC_LIBR3D_BC_SO is not a built libr3d-bc.so")
            raise unittest.SkipTest("no built plugin: set BC_LIBR3D_BC_SO")
        cls.ops = declared(SO)

    def test_declares_exactly_what_libr3_declares(self):
        if not (REFERENCE and Path(REFERENCE).is_file()):
            self.assertFalse(REQUIRE, "BC_REQUIRE_BUILT is set but BC_REFERENCE_SO is not at hand")
            self.skipTest("no built libr3: set BC_REFERENCE_SO")
        libr3 = declared(REFERENCE)
        self.assertEqual((sorted(libr3 - self.ops), sorted(self.ops - libr3)), ([], []), "(missing, extra) against libr3")

    def test_every_own_row_has_its_schema(self):
        self.assertEqual({op for _, op, _ in cov.load_rows(SO)} - self.ops, set())

    def test_every_shipped_list_with_libr3_swapped_declares_what_its_graph_uses(self):
        """The ops of the recorded graphs of every configuration whose list has libr3 (or its successor): declared by libr3d-bc alone."""
        graphs = json.loads(sel.FIXTURE.read_text(encoding="utf-8"))
        lists = {name: cfg["kernels"] for name, cfg in cov.shipped_configs().items() if SWAPPED & set(cfg["kernels"])}
        self.assertEqual(set(lists), set(graphs), "a configuration with libr3 in its list needs a recorded graph")
        self.assertEqual({n: sorted({b["op"] for b in graphs[n]} - self.ops) for n in lists if {b["op"] for b in graphs[n]} - self.ops}, {})

    def test_every_helper_list_with_libr3_swapped_declares_what_its_recordings_use(self):
        lists = {arch: libs for arch, libs in helper_lists().items() if SWAPPED & set(libs)}
        self.assertEqual(list(lists), ["gfx1100"], "archs.yaml: the gfx1100 helper is the one that loads libr3 (or its successor)")
        asked = {name for recorded in json.loads(cov.HELPERS.read_text(encoding="utf-8")).values() for name in recorded}  # libr3's row names
        twins = {name: op for name, op, _ in cov.load_rows(SO)}
        self.assertEqual(sorted(n for n in asked if n + "_bc" not in twins), [], "recorded helper rows without a libr3d-bc twin")
        used = {twins[n + "_bc"] for n in asked}
        self.assertTrue(used)
        self.assertEqual(sorted(used - self.ops), [])


if __name__ == "__main__":
    unittest.main()
