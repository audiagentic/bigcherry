"""RCS29 S08e part 3: The FP8 store and packed page-4 and page-16 stores (plain and fused) are served by libr3d-bc from libr4d's
units r4d_model_bf16 and r4d_qk_norm_rope_gate.

Pinned here: the owned row table against libr4d's descriptors after macro expansion, every field (fixtures/libr4d_kv_store_rows.json, extracted from the pinned
libr4d source; refresh after a pin bump with `PYTHONPATH=tools python tools/tests/release/test_kv_store_rows_in_libr3d_bc.py --refresh <radiance source tree>`);
libr4d's concurrent and chain answers; and that both units are built unchanged (no rewrite block, one wrapper each)."""
import copy
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

from bigcherry.core import paths

try:
    from . import libr4d_rows as lr
except ImportError:  # run as a script (--refresh)
    sys.path.insert(0, str(Path(__file__).parent))
    import libr4d_rows as lr

ENGINE = paths.REPO_ROOT / "engines" / "radiance"
BC = ENGINE / "components" / "libr3d-bc"
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_kv_store_rows.json"
ROWS = ["kv_store_fp8", "kv_store_page16_b16i8", "qk_norm_rope_gate_kv_store_page16_b16i8"]
PACKED = ['kv_store_b16i8', 'qk_norm_rope_gate_kv_store_b16i8']
ROWS += PACKED
ROW_MAP = {n + "_bc": n for n in ROWS}
HAVE_SRC = lr.R4D.is_file()


def extract():
    src = lr.R4D.read_text(encoding="utf-8")
    rows = lr.pp_extract_r4d(lr.SRC, [n for n in ROWS if n not in PACKED])
    # The packed launchers take page size from their arguments. Only page 16
    # has a descriptor in libr4d, so derive the page-4 contract from it.
    for name in PACKED:
        base = name.replace("_b16i8", "_page16_b16i8")
        row = rows[name] = copy.deepcopy(rows[base])
        row["name"] = name
        row["shape"] = "H256/page4"
        block = next(c for c in row["constraints"] if c[0] == "block_size")
        assert block[2] == "16"
        block[2] = "4"
    enum = (lr.SRC / "libr4d" / "r4d_plugin.h").read_text(encoding="utf-8")
    prio = {i: int(re.search(rf"\b{i}\s*=\s*(\d+)", enum).group(1)) for i in sorted({r["priority"] for r in rows.values()})}
    return {"rows": rows, "priority_values": prio, **lr.lists(src, ROWS)}


class KvStoreRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.path = BC / "kv_store_rows.cpp"

    def test_row_table_matches_libr4d_descriptors_in_every_field(self):
        owned = lr.owned_rows(self.path)
        self.assertEqual(len(owned), 6)
        owned.pop("kv_store_page16_h128_b16i8_bc")   # GLM09: our own head-128 row, libr4d has none
        lr.pp_compare(self, owned, self.fx["rows"], ROW_MAP)

    def test_packed_page_and_dtype(self):
        for name in PACKED:
            for field, index, expected, wrong in (("block_size", 2, "4", "16"), ("kv_dtype", 3, "bf16_i8", "i8")):
                with self.subTest(row=name, field=field):
                    owned = lr.owned_rows(self.path)
                    owned.pop("kv_store_page16_h128_b16i8_bc")
                    constraint = next(c for c in owned[name + "_bc"]["constraints"] if c[0] == field)
                    self.assertEqual(constraint[index], expected)
                    constraint[index] = wrong
                    with self.assertRaises(AssertionError):
                        lr.pp_compare(self, owned, self.fx["rows"], ROW_MAP)

    def test_every_field_class_is_checked(self):
        text = self.path.read_text(encoding="utf-8")
        mutations = {
            "operation name": ('"kv_store", "attn"', '"kv_store_x", "attn"'),
            "family": ('"kv_store", "attn"', '"kv_store", "gemm"'),
            "priority": ("R4D_PRIO_ONLY, k_kv_store_fp8", "R4D_PRIO_ATTN_DECODE, k_kv_store_fp8"),
            "exec domain": ("RAD_DOMAIN_DEVICE", "RAD_DOMAIN_HOST"),
            "constraint count": ('RAD_CEQ("block_size", 16), RAD_CIN("kv_dtype", "bf16_i8"),\n};\n\nconst RadConstraint k_qk', 'RAD_CIN("kv_dtype", "bf16_i8"),\n};\n\nconst RadConstraint k_qk'),
            "constraint value": ('RAD_CEQ("head_dim", 256)', 'RAD_CEQ("head_dim", 128)'),
            "constraint kind": ('RAD_CGE("block_size", 1)', 'RAD_CEQ("block_size", 1)'),
            "constraint dtype": ('RAD_CIN("q_dtype", "bf16")', 'RAD_CIN("q_dtype", "f16")'),
            "declared count": ("(int)(sizeof(k_kv_store_fp8) / sizeof(k_kv_store_fp8[0]))", "1"),
            "string inner whitespace": ("Resident packed KV store", "Resident  packed KV store"),
            "launch callback": ("r4d_rad_kv_store_fp8, nullptr,", "r4d_rad_kv_store_b16i8, nullptr,"),
            "scratch callback": ("r4d_rad_kv_store_fp8, nullptr,", "r4d_rad_kv_store_fp8, r4d_rad_kv_store_fp8,"),
            "operand shape": ("r4d_shape_kv_store, nullptr, nullptr, 0},\n    {\"kv_store_page16", "r4d_shape_qk_norm_rope_gate_kv_store, nullptr, nullptr, 0},\n    {\"kv_store_page16"),
            "fusion hook": ("nullptr, r4d_fuse_qk_norm_rope_gate_kv_store, 0}", "nullptr, nullptr, 0}"),
            "capabilities": ("r4d_shape_qk_norm_rope_gate_kv_store, nullptr, r4d_fuse_qk_norm_rope_gate_kv_store, 0}", "r4d_shape_qk_norm_rope_gate_kv_store, nullptr, r4d_fuse_qk_norm_rope_gate_kv_store, 1}"),
        }
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            for what, (old, new) in mutations.items():
                self.assertIn(old, text, what)
                p = Path(td) / "m.cpp"
                p.write_text(text.replace(old, new, 1), encoding="utf-8")
                with self.assertRaises(AssertionError, msg=what):
                    lr.pp_compare(self, lr.owned_rows(p), self.fx["rows"], ROW_MAP)

    def test_priority_identifiers_carry_the_fixture_values(self):
        owned = {d["priority"] for d in lr.owned_rows(self.path).values()}
        self.assertTrue(owned <= set(self.fx["priority_values"]), owned - set(self.fx["priority_values"]))

    @unittest.skipUnless(HAVE_SRC, "libr4d source not at hand (set BC_RADIANCE_SRC or check out vendor/radiance)")
    def test_fixture_matches_pinned_source(self):
        want, have = self.fx, extract()
        if want != have:
            self.fail(lr.drift_failure(want, have, "PYTHONPATH=tools python tools/tests/release/test_kv_store_rows_in_libr3d_bc.py --refresh <radiance source tree>"))

    def test_concurrent_and_chain_answers_follow_libr4d(self):
        for n in ROWS:
            self.assertFalse(any(n.startswith(p) for p in self.fx["stateful_prefixes"]), f"libr4d answers concurrent 0 for {n}")
        text = self.path.read_text(encoding="utf-8")
        owned = re.findall(r'"([a-z0-9_]+)_bc",\n', text.split("kChainedRows[] = {")[1].split("};")[0])
        self.assertEqual(owned, self.fx["chained"])
        reg = (BC / "registry.cpp").read_text(encoding="utf-8")
        self.assertIn("bc_kv_store_owns(k)", reg.split("rad_kernel_concurrent")[1].split("rad_kernel_collective")[0])
        self.assertIn("bc_kv_store_chain(k)", reg.split("rad_kernel_chain")[1])

    def test_units_are_built_unchanged(self):
        cm = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        for wrapper in ("model_bf16:r4d_model_bf16", "qk_norm:r4d_qk_norm_rope_gate"):
            unit = wrapper.split(":")[1]
            self.assertEqual(cm.count(wrapper), 1, wrapper)
            self.assertEqual(sorted(p.name for p in (BC / "native").glob(f"*{unit}*")), [], unit)
        self.assertIn("kv_store_rows.cpp", cm)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--refresh":
        lr.SRC = Path(sys.argv[2])
        lr.R4D = lr.SRC / "libr4d" / "r4d_rows.cpp"
        FIXTURE.write_text(json.dumps(extract(), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {FIXTURE}")
    else:
        unittest.main()
