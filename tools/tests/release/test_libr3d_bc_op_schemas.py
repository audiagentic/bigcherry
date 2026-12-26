"""RCS29: libr3d-bc declares libr3's op schemas itself, so it can take libr3's place in every kernel list.

The loader refuses a plugin set in which a row's op has no schema, and architectures choose graph forms by whether an op is declared. So the
built libr3d-bc must declare exactly what libr3 declared: upstream's schemas for the ops of libr4d's row table (gen_schema_ops.py), and
those of its own rows. Then every shipped list and every archs.yaml helper list can swap libr3 for libr3d-bc without another plugin.

The whole schema records (parameters, operands, doc) are compared with a fixture written from the built libr3, which outlives libr3's
removal. A radiance pin bump that changes a schema rewrites it: `python -m tools.tests.release.test_libr3d_bc_op_schemas --write <plugin.so>`.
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
from tools.tests.release import built_rows as cov

COMPONENT = paths.REPO_ROOT / "engines" / "radiance" / "components" / "libr3d-bc"
sys.path.insert(0, str(COMPONENT))
import gen_schema_ops  # noqa: E402

SO = os.environ.get("BC_LIBR3D_BC_SO")
REQUIRE = os.environ.get("BC_REQUIRE_BUILT") == "1"
SWAPPED = {"libr3", "libr3d-bc"}
FIXTURE = Path(__file__).parent / "fixtures" / "libr3d_bc_op_schemas.json"


class Param(ctypes.Structure):
    _fields_ = [("key", ctypes.c_char_p), ("type", ctypes.c_int), ("required", ctypes.c_int), ("role", ctypes.c_int)]


class Operand(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("role", ctypes.c_int), ("optional", ctypes.c_int)]


class Schema(ctypes.Structure):
    _fields_ = [("op", ctypes.c_char_p), ("params", ctypes.POINTER(Param)), ("n_params", ctypes.c_int),
                ("operands", ctypes.POINTER(Operand)), ("n_operands", ctypes.c_int), ("doc", ctypes.c_char_p)]


def text_of(value):
    return None if value is None else value.decode()


def declared(so):
    """{op: its complete schema record} as the built plugin exports it."""
    lib = ctypes.CDLL(str(so), mode=ctypes.RTLD_LOCAL)
    lib.rad_kernel_schema_at.restype = ctypes.POINTER(Schema)
    count = lib.rad_kernel_schema_count()
    assert not lib.rad_kernel_schema_at(-1) and not lib.rad_kernel_schema_at(count)
    records = {}
    for i in range(count):
        sc = lib.rad_kernel_schema_at(i).contents
        records[sc.op.decode()] = {
            "params": [[text_of(p.key), p.type, p.required, p.role] for p in (sc.params[j] for j in range(sc.n_params))],
            "operands": [[text_of(o.name), o.role, o.optional] for o in (sc.operands[j] for j in range(sc.n_operands))],
            "doc": text_of(sc.doc)}
    assert len(records) == count, "an op is declared twice"
    return records


def fixture_text(records):
    return "{\n" + ",\n".join(f"{json.dumps(op)}: {json.dumps(records[op])}" for op in sorted(records)) + "\n}\n"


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
        cls.records = declared(SO)
        cls.ops = set(cls.records)

    def assert_matches_fixture(self, records):
        want = json.loads(FIXTURE.read_text(encoding="utf-8"))
        # rad0146 adds one optional integer to schema 150, shared by both ops.
        # Select the expectation from the graph producer, independently of the
        # schema header and the plugin under test. Keep the stock fixture exact.
        src = os.environ.get("BC_RADIANCE_SRC")
        if src:
            producer = Path(src) / "arch/common/rad_block_moe_q.h"
            if "/* NCK26_DOWN_TOTAL */" in producer.read_text(encoding="utf-8"):
                for op in ("moe_gemm_q", "moe_gemm_q_gated"):
                    want[op]["params"].insert(1, ["experts_total", 1, 0, 0])
        self.assertEqual((sorted(set(want) - set(records)), sorted(set(records) - set(want))), ([], []), "(missing, extra) ops")
        self.assertEqual(sorted(op for op in want if records[op] != want[op]), [], "ops whose schema record differs")

    def test_declares_exactly_libr3s_schema_records(self):
        self.assert_matches_fixture(self.records)

    def test_asks_for_the_generic_library_as_libr3_does(self):
        """Without this the loader leaves libr3_generic out of a list that has no libr3, and rope, cast, the samplers and the like have no
        device kernel (docs/evidence/2026-12-08-rcs29-standalone-list)."""
        lib = ctypes.CDLL(str(SO), mode=ctypes.RTLD_LOCAL)
        self.assertEqual(lib.rad_plugin_uses_generic(), 1)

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
    if sys.argv[1:2] == ["--write"]:
        FIXTURE.write_text(fixture_text(declared(sys.argv[2])), encoding="utf-8")
    else:
        unittest.main()
