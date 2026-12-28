"""Check the H256 GQA6 packed rows and the H128 FP8 drafter row against the pinned upstream descriptors.

Only the H256 launch and scratch callbacks use the native XTX packed implementation.
Refresh the upstream fixture after a pin bump with
PYTHONPATH=tools python tools/tests/release/test_attn_decode_rows_in_libr3d_bc.py --refresh <radiance source tree>.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from bigcherry.core import paths
from bigcherry.core.component_coupling import component_build_text

try:
    from . import libr4d_rows as lr
except ImportError:  # run as a script (--refresh)
    sys.path.insert(0, str(Path(__file__).parent))
    import libr4d_rows as lr

ENGINE = paths.REPO_ROOT / "engines" / "radiance"
BC = ENGINE / "components" / "libr3d-bc"
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_attn_decode_rows.json"
ROWS = ['attn_prefill_h256_gqa6_b16i8', 'attn_decode_h256_gqa6_b16i8', 'attn_decode_h128_gqa4_fp8kv']
ROW_MAP = {n + "_bc": n for n in ROWS}
HAVE_SRC = lr.R4D.is_file()


def extract():
    src = lr.R4D.read_text(encoding="utf-8")
    rows = lr.pp_extract_r4d(lr.SRC, ROWS)
    enum = (lr.SRC / "libr4d" / "r4d_plugin.h").read_text(encoding="utf-8")
    prio = {i: int(re.search(rf"\b{i}\s*=\s*(\d+)", enum).group(1)) for i in sorted({r["priority"] for r in rows.values()})}
    return {"rows": rows, "priority_values": prio, **lr.lists(src, ROWS)}


class DecodeRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.path = BC / "attention/attn_decode_rows.cpp"

    def rows_as_registered(self):
        rows = json.loads(json.dumps(self.fx["rows"]))
        decode = rows["attn_decode_h256_gqa6_b16i8"]
        decode.update(launch="bc_packed_decode_g6", scratch="bc_packed_decode_g6_scratch")
        rows["attn_prefill_h256_gqa6_b16i8"].update(launch="bc_packed_prefill_g6", scratch="bc_packed_prefill_g6_scratch")
        return rows

    @unittest.skipUnless(HAVE_SRC, "needs the pinned Radiance source")
    def test_packed_decode_uses_the_same_split_setting_for_launch_and_scratch(self):
        packed = BC.parent / "kernel-shared" / "packed"
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, "-B", str(packed / "generate.py"),
                            str(lr.SRC / "libr3d"), tmp, "6"], check=True)
            self.assertEqual({p.name for p in Path(tmp).iterdir()}, {"packed_decode_g6.hip", "packed_prefill_g6.hip"})
            prefill = (Path(tmp) / "packed_prefill_g6.hip").read_text()
            self.assertIn("#define R3DH_P_SLOTS     48", prefill)
            self.assertIn("#define R3DH_P_UNITS_MAX (8 * R3DH_P_SLOTS)", prefill)
            self.assertIn("packed_prefill<6, 16>(a, s)", prefill)
            unit = (Path(tmp) / "packed_decode_g6.hip").read_text()
        self.assertEqual(unit.count('const int sp = (int)r3dh_geti_or(a, "splits", 0);'), 2)
        self.assertIn("decode_scratch<256, 6, 16, PACKED_OPT>(a, 784)", unit)
        self.assertIn("packed_decode<6, Gate::none, 16>(a, s)", unit)
        self.assertIn("R3DH_D_OPT & ~O_PF8 & ~O_FOLDQ", unit)

    def test_attention_family_inputs(self):
        parent = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertEqual(parent.count("include(attention/units.cmake)"), 1)
        family = (BC / "attention/units.cmake").read_text(encoding="utf-8")
        for name in ("attn_decode_rows", "attn_prefill_rows", "attn_h128_gqa8_rows",
                     "attn_h128_gqa16_rows", "packed_rows", "attn_h128_i8_prefill", "attn_h128_i8_decode"):
            self.assertEqual(parent.count('"${' + name + '}"'), 1, name)
            self.assertEqual(family.count("set(" + name + " "), 1, name)

    def test_row_table_matches_libr4d_descriptors_in_every_field(self):
        owned = lr.owned_rows(self.path)
        self.assertEqual(len(owned), 3)
        lr.pp_compare(self, owned, self.rows_as_registered(), ROW_MAP)

    def test_every_field_class_is_checked(self):
        text = self.path.read_text(encoding="utf-8")
        mutations = {
            "operation name": ('"attn_paged", "attn"', '"attn_paged_x", "attn"'),
            "priority": ("R4D_PRIO_ATTN_DECODE,", "R4D_PRIO_ATTN_PREFILL,"),
            "exec domain": ("RAD_DOMAIN_DEVICE", "RAD_DOMAIN_HOST"),
            "constraint count": ('RAD_CEQ("window", 0), ', ""),
            "constraint value": ('RAD_CEQ("gqa", 6)', 'RAD_CEQ("gqa", 7)'),
            "constraint dtype": ('RAD_CIN("q_dtype", "bf16")', 'RAD_CIN("q_dtype", "f16")'),
            "declared count": ("(int)(sizeof(k_attn_prefill_h256_gqa6_b16i8) / sizeof(k_attn_prefill_h256_gqa6_b16i8[0]))", "6"),
            "declared count form": ("(int)(sizeof(k_attn_prefill_h256_gqa6_b16i8) / sizeof(k_attn_prefill_h256_gqa6_b16i8[0]))", "(int)(sizeof(k_attn_prefill_h256_gqa6_b16i8) / sizeof(k_attn_decode_h256_gqa6_b16i8[0]))"),
            "string inner whitespace": ("H256/GQA6/page16", "H256/ GQA6/page16"),
            "launch callback": ("bc_packed_prefill_g6,", "r4d_rad_attn_decode_h256_gqa6_page16_b16i8,"),
            "scratch callback": ("r4d_rad_attn_decode_h128_scratch", "r4d_rad_attn_decode_h256_scratch"),
            "operand shape": ("r4d_shape_attn_paged,", "nullptr,"),
            "capabilities": ("RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT", "0"),
            "tunable table": ("tAttnSplit, (int)(sizeof(tAttnSplit)", "nullptr, (int)(sizeof(tAttnSplit)"),
            "fusion hook": ("nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT}", "r4d_fuse_attn_paged_gate_quant, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT}"),
        }
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            for what, (old, new) in mutations.items():
                self.assertIn(old, text, what)
                p = Path(td) / "m.cpp"
                p.write_text(text.replace(old, new, 1), encoding="utf-8")
                with self.assertRaises(AssertionError, msg=what):
                    lr.pp_compare(self, lr.owned_rows(p), self.rows_as_registered(), ROW_MAP)

    def test_priority_identifiers_carry_the_fixture_values(self):
        owned = {d["priority"] for d in lr.owned_rows(self.path).values()}
        self.assertTrue(owned <= set(self.fx["priority_values"]), owned - set(self.fx["priority_values"]))

    @unittest.skipUnless(HAVE_SRC, "libr4d source not at hand (set BC_RADIANCE_SRC or check out vendor/radiance)")
    def test_fixture_matches_pinned_source(self):
        want, have = self.fx, extract()
        if want != have:
            self.fail(lr.drift_failure(want, have, "PYTHONPATH=tools python tools/tests/release/test_attn_decode_rows_in_libr3d_bc.py --refresh <radiance source tree>"))

    def test_concurrent_and_chain_answers_follow_libr4d(self):
        for n in ROWS:
            self.assertFalse(any(n.startswith(p) for p in self.fx["stateful_prefixes"]), f"libr4d answers concurrent 0 for {n}")
        text = self.path.read_text(encoding="utf-8")
        owned = re.findall(r'"([a-z0-9_]+)_bc",\n', text.split("kChainedRows[] = {")[1].split("};")[0])
        self.assertEqual(owned, self.fx["chained"])
        self.assertEqual(len(owned), 2)
        reg = (BC / "registry.cpp").read_text(encoding="utf-8")
        self.assertIn("bc_attn_decode_owns(k)", reg.split("rad_kernel_concurrent")[1].split("rad_kernel_collective")[0])
        self.assertIn("bc_attn_decode_chain(k)", reg.split("rad_kernel_chain")[1])

    def test_only_the_required_geometry_wrappers_are_added_and_none_is_rewritten(self):
        cm = component_build_text(BC)
        self.assertEqual(cm.count("attn_decode_rows.cpp"), 1)
        self.assertEqual(cm.count("r4d-src/r4d_attn_paged_h256_gqa6.hip"), 1)
        geos = re.search(r"foreach\(geo ([^)]*)\)", cm).group(1).split()
        self.assertEqual(sorted(geos), ["h128_gqa4", "h128_gqa8w"])
        self.assertEqual(cm.count("r4d-src/r4d_attn_paged_${geo}.hip"), 1)  # one template: each geometry unit is compiled exactly once, from libr4d's text
        self.assertEqual(cm.count("${attn_geo_wrappers}"), 1)
        for g in geos:
            self.assertEqual(sorted(p.name for p in (BC / "native").glob(f"*{g}*")), [], f"{g}: a rewrite block would make it more than the shim")
        for d in self.fx["rows"].values():
            self.assertEqual(d["replaces"], "0")
        self.assertEqual(self.path.read_text(encoding="utf-8").count("r4d_fuse"), 0)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--refresh":
        lr.SRC = Path(sys.argv[2])
        lr.R4D = lr.SRC / "libr4d" / "r4d_rows.cpp"
        FIXTURE.write_text(json.dumps(extract(), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {FIXTURE}")
    else:
        unittest.main()
