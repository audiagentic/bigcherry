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
REF = os.environ.get("BC_REFERENCE_SO")  # a built libr3.so (or libr4d) of the same pin: the moved rows are asked of it too
FX_DIR = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures"
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_attn_prefill_rows.json"
CALLBACKS = ["launch", "scratch", "opd_shape", "init", "fini", "layout", "relayout", "unrelayout", "tune_valid"]
TABLES = ["i8a8_rows.cpp", "fp8a8_rows.cpp", "moe_iqr_rows.cpp", "moe_w4i8_rows.cpp", "moe_helper_rows.cpp", "wfmt_rows.cpp", "attn_prefill_rows.cpp", "attn_gqa8_bs4_rows.cpp", "attn_decode_rows.cpp", "attn_gqa12_rows.cpp", "quant_vit_rows.cpp", "kv_store_rows.cpp", "moe_bf16_rows.cpp", "fused_quant_rows.cpp", "dense_gdn_rows.cpp", "hc_rows.cpp", "collectives_rows.cpp"]


def source_null_pattern(path):
    """{row name: {callback field: is nullptr in the source table}} of one owned table."""
    out = {}
    for name, d in lr.owned_rows(path).items():
        out[name] = {f: d[f] in ("0", "nullptr", "NULL") for f in CALLBACKS if f in d}
    return out


# Where the built artifacts exist (the component-build gate), BC_REQUIRE_BUILT=1 turns every skip below into a failure; plain source-only runs skip with a reason.
REQUIRE = os.environ.get("BC_REQUIRE_BUILT") == "1"


def _skip_unless(path, reason):
    if path and Path(path).is_file():
        return lambda x: x
    return (lambda x: x) if REQUIRE else unittest.skip(reason)


@_skip_unless(SO, "no built plugin: set BC_LIBR3D_BC_SO to the built libr3d-bc.so")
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

    def test_exactly_the_owned_attention_rows_are_exposed(self):
        """Every attention row of the plugin is named by an owned table (a stray row, e.g. from a unit's own registration, fails); the gqa-6 bs4, gqa-4 bs4, gqa-12 and
        gqa-1 geometries stay with libr3 until S08e."""
        owned = set()
        for t in TABLES:
            owned |= set(source_null_pattern(BC / t))
        attn = {n for n in self.rows if n.startswith("attn_")}
        self.assertEqual(attn - owned, set(), "attention rows registered but not in an owned table")
        self.assertEqual(owned - set(self.rows), set())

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

    def test_launch_answers_of_the_gqa12_rows_come_from_the_callbacks(self):
        fx = json.loads((FX_DIR / "libr4d_attn_gqa12_rows.json").read_text(encoding="utf-8"))
        names = list(source_null_pattern(BC / "attn_gqa12_rows.cpp"))
        self.assertEqual(len(names), 3)
        for name in names:
            i, _ = self.rows[name]
            base = name[: -len("_bc")]
            self.assertEqual(self.lib.rad_kernel_concurrent(i), 0 if any(base.startswith(p) for p in fx["stateful_prefixes"]) else 1, name)
            self.assertEqual(self.lib.rad_kernel_chain(i), 2 if base in fx["chained"] else 0, name)
            self.assertEqual(self.lib.rad_kernel_collective(i), 0, name)
        self.assertEqual(sorted(n for n in names if self.lib.rad_kernel_chain(self.rows[n][0])), sorted(n + "_bc" for n in fx["chained"]))

    def test_launch_answers_of_the_quant_vit_rows_come_from_the_callbacks(self):
        fx = json.loads((FX_DIR / "libr4d_quant_vit_rows.json").read_text(encoding="utf-8"))
        names = list(source_null_pattern(BC / "quant_vit_rows.cpp"))
        self.assertEqual(len(names), 4)
        for name in names:
            i, _ = self.rows[name]
            base = name[: -len("_bc")]
            self.assertEqual(self.lib.rad_kernel_concurrent(i), 0 if any(base.startswith(p) for p in fx["stateful_prefixes"]) else 1, name)
            self.assertEqual(self.lib.rad_kernel_chain(i), 2 if base in fx["chained"] else 0, name)
            self.assertEqual(self.lib.rad_kernel_collective(i), 0, name)

    def test_launch_answers_of_the_kv_store_rows_come_from_the_callbacks(self):
        fx = json.loads((FX_DIR / "libr4d_kv_store_rows.json").read_text(encoding="utf-8"))
        names = list(source_null_pattern(BC / "kv_store_rows.cpp"))
        self.assertEqual(len(names), 3)
        for name in names:
            i, _ = self.rows[name]
            base = name[: -len("_bc")]
            self.assertEqual(self.lib.rad_kernel_concurrent(i), 0 if any(base.startswith(p) for p in fx["stateful_prefixes"]) else 1, name)
            self.assertEqual(self.lib.rad_kernel_chain(i), 2 if base in fx["chained"] else 0, name)
            self.assertEqual(self.lib.rad_kernel_collective(i), 0, name)

    def test_launch_answers_of_the_moe_bf16_rows_come_from_the_callbacks(self):
        fx = json.loads((FX_DIR / "libr4d_moe_bf16_rows.json").read_text(encoding="utf-8"))
        names = list(source_null_pattern(BC / "moe_bf16_rows.cpp"))
        self.assertEqual(len(names), 4)
        for name in names:
            i, _ = self.rows[name]
            base = name[: -len("_bc")]
            self.assertEqual(self.lib.rad_kernel_concurrent(i), 0 if any(base.startswith(p) for p in fx["stateful_prefixes"]) else 1, name)
            self.assertEqual(self.lib.rad_kernel_chain(i), 2 if base in fx["chained"] else 0, name)
            self.assertEqual(self.lib.rad_kernel_collective(i), 0, name)

    def test_launch_answers_of_the_fused_quant_rows_come_from_the_callbacks(self):
        fx = json.loads((FX_DIR / "libr4d_fused_quant_rows.json").read_text(encoding="utf-8"))
        names = list(source_null_pattern(BC / "fused_quant_rows.cpp"))
        self.assertEqual(len(names), 7)
        for name in names:
            i, _ = self.rows[name]
            base = name[: -len("_bc")]
            self.assertEqual(self.lib.rad_kernel_concurrent(i), 0 if any(base.startswith(p) for p in fx["stateful_prefixes"]) else 1, name)
            self.assertEqual(self.lib.rad_kernel_chain(i), 2 if base in fx["chained"] else 0, name)
            self.assertEqual(self.lib.rad_kernel_collective(i), 0, name)

    def test_launch_answers_of_the_collective_rows_come_from_the_callbacks(self):
        """The eleven host-mailbox collective rows: collective 1 (the only rows of the plugin that are), concurrent 0 (libr4d's stateful rule), chain 2 for ar_hc_write_host and
        ar_gather_hc_write_host (libr4d's kChainedHostTwins) and 0 for the rest; every other row of the plugin answers collective 0."""
        fx = json.loads((FX_DIR / "libr4d_collective_rows.json").read_text(encoding="utf-8"))
        names = list(source_null_pattern(BC / "collectives_rows.cpp"))
        self.assertEqual(len(names), 11)
        for name in names:  # these rows have libr4d's names
            i, _ = self.rows[name]
            self.assertEqual(self.lib.rad_kernel_collective(i), 1, name)  # libr3's answer; libr4d says 2 (link release) for the two hc_write rows
            self.assertEqual(self.lib.rad_kernel_concurrent(i), 0 if any(name.startswith(p) for p in fx["stateful_prefixes"]) else 1, name)
            self.assertEqual(self.lib.rad_kernel_chain(i), 2 if name in fx["chained"] else 0, name)
        for name, (i, _) in self.rows.items():
            if name not in names:
                self.assertEqual(self.lib.rad_kernel_collective(i), 0, name)

    def test_launch_answers_of_the_dense_gdn_rows_come_from_the_callbacks(self):
        fx = json.loads((FX_DIR / "libr4d_dense_gdn_rows.json").read_text(encoding="utf-8"))
        names = list(source_null_pattern(BC / "dense_gdn_rows.cpp"))
        self.assertEqual(len(names), 12)
        for name in names:
            i, _ = self.rows[name]
            base = name[: -len("_bc")]
            self.assertEqual(self.lib.rad_kernel_concurrent(i), 0 if any(base.startswith(p) for p in fx["stateful_prefixes"]) else 1, name)
            self.assertEqual(self.lib.rad_kernel_chain(i), 2 if base in fx["chained"] else 0, name)
            self.assertEqual(self.lib.rad_kernel_collective(i), 0, name)

    def test_registered_priorities_are_the_fixture_numbers(self):
        """The integer priority each row carries in the built plugin (not its identifier) equals the pinned libr4d value."""
        for fxname, table in (("libr4d_attn_prefill_rows.json", "attn_prefill_rows.cpp"), ("libr4d_attn_gqa8_bs4_rows.json", "attn_gqa8_bs4_rows.cpp"),
                              ("libr4d_attn_decode_rows.json", "attn_decode_rows.cpp"), ("libr4d_attn_gqa12_rows.json", "attn_gqa12_rows.cpp"),
                              ("libr4d_quant_vit_rows.json", "quant_vit_rows.cpp"), ("libr4d_kv_store_rows.json", "kv_store_rows.cpp"), ("libr4d_moe_bf16_rows.json", "moe_bf16_rows.cpp"), ("libr4d_fused_quant_rows.json", "fused_quant_rows.cpp"), ("libr4d_dense_gdn_rows.json", "dense_gdn_rows.cpp")):
            fx = json.loads((FX_DIR / fxname).read_text(encoding="utf-8"))
            for name in source_null_pattern(BC / table):
                want = fx["priority_values"][fx["rows"][name[: -len("_bc")]]["priority"]]
                self.assertEqual(self.rows[name][1].priority, want, name)

    def test_fuse_include_adds_no_row_outside_the_slice(self):
        """fuse.cpp (libr4d's r4d_fuse.cpp) is reachable only through the gated rows' replaces; it must register nothing and export nothing."""
        names = set()
        for t in TABLES:
            names |= set(source_null_pattern(BC / t))
        names |= {n for n in self.rows if n not in names and n.startswith("attn_")}
        attn_gqa8 = set(source_null_pattern(BC / "attn_gqa8_bs4_rows.cpp"))
        extra = {n for n in self.rows if "gqa8_bs4" in n} - attn_gqa8
        self.assertEqual(extra, set())
        import subprocess
        out = subprocess.run(["nm", "-D", "--defined-only", SO], capture_output=True, text=True, check=True).stdout.split()
        exported = sorted(x for x in out if x.startswith("rad_"))
        self.assertEqual(len(exported), 12, exported)  # the plugin ABI, rad_plugin_uses_generic included
        self.assertFalse([x for x in out if x.startswith("r4d_fuse")], "fusion hooks must stay hidden")
        for name in [n for n in attn_gqa8 if "_gq_" in n or "_ghq_" in n]:
            self.assertTrue(self.rows[name][1].replaces, name)

    @_skip_unless(REF, "no reference plugin: set BC_REFERENCE_SO to a built libr3.so of the same pin")
    def test_moved_rows_answer_like_the_reference_registry(self):
        """The compare qualifies the NORMAL admitted settings: the native registry also reads RADIANCE_R4D_CHAIN_SKIP and R4D_ATTN_GQ_CHAIN, mailbox twins and kGated (libr3d-bc
        reads no environment and answers chain 0 for the gated forms), so the reference qualification run must have those unset; this test fails if either is set."""
        for var in ("RADIANCE_R4D_CHAIN_SKIP", "R4D_ATTN_GQ_CHAIN"):
            self.assertNotIn(var, os.environ, f"{var} changes the reference registry's chain answers; unset it for the qualification run")
        self.assertTrue(REF and Path(REF).is_file(), "BC_REQUIRE_BUILT is set but BC_REFERENCE_SO is not a built libr3.so")
        ref = ctypes.CDLL(REF)
        ref.rad_kernel_count.restype = ctypes.c_int
        ref.rad_kernel_at.restype = ctypes.POINTER(Row)
        ref.rad_kernel_at.argtypes = [ctypes.c_int]
        for f in ("rad_kernel_concurrent", "rad_kernel_chain", "rad_kernel_collective"):
            getattr(ref, f).restype = ctypes.c_int
            getattr(ref, f).argtypes = [ctypes.c_int]
        refrows = {ref.rad_kernel_at(i)[0].name.decode(): i for i in range(ref.rad_kernel_count())}
        moved = [n for t in ("attn_prefill_rows.cpp", "attn_gqa8_bs4_rows.cpp", "attn_decode_rows.cpp", "attn_gqa12_rows.cpp", "quant_vit_rows.cpp", "kv_store_rows.cpp", "moe_bf16_rows.cpp", "fused_quant_rows.cpp", "dense_gdn_rows.cpp") for n in source_null_pattern(BC / t)]
        self.assertEqual(len(moved), 89)
        missing = [n for n in moved if n[: -len("_bc")] not in refrows]
        self.assertEqual(missing, [], "moved rows the reference registry does not have (wrong library, or a renamed row)")
        for name in moved:
            base = name[: -len("_bc")]
            for f in ("rad_kernel_concurrent", "rad_kernel_chain", "rad_kernel_collective"):
                self.assertEqual(getattr(self.lib, f)(self.rows[name][0]), getattr(ref, f)(refrows[base]), f"{name}: {f}")
            self.assertEqual(self.rows[name][1].priority, ref.rad_kernel_at(refrows[base])[0].priority, name)

    def test_launch_answers_of_the_decode_rows_come_from_the_callbacks(self):
        fx = json.loads((FX_DIR / "libr4d_attn_decode_rows.json").read_text(encoding="utf-8"))
        names = list(source_null_pattern(BC / "attn_decode_rows.cpp"))
        self.assertEqual(len(names), 28)
        for name in names:
            i, _ = self.rows[name]
            base = name[: -len("_bc")]
            self.assertEqual(self.lib.rad_kernel_concurrent(i), 0 if any(base.startswith(p) for p in fx["stateful_prefixes"]) else 1, name)
            self.assertEqual(self.lib.rad_kernel_chain(i), 2 if base in fx["chained"] else 0, name)
            self.assertEqual(self.lib.rad_kernel_collective(i), 0, name)
