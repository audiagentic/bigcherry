"""RCS29 S09: libr4d's GDN and prefetch rows are served by libr3d-bc from libr4d's units.

Pinned here: the owned row table against libr4d's descriptors after macro expansion, every field (fixtures/libr4d_dense_gdn_rows.json, extracted from the pinned
libr4d source; refresh after a pin bump with `PYTHONPATH=tools python tools/tests/release/test_dense_gdn_rows_in_libr3d_bc.py --refresh <radiance source tree>`);
libr4d's concurrent and chain answers; and the private gfx1100 E4M3 conversion rules."""
import json
import os
import re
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
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_dense_gdn_rows.json"
ROWS = ["gdn_recurrent_update_k128_v128_bf16_fp32state", "gdn_conv_recurrent_update_k128_v128_bf16",
        "prefetch"]
TUNABLES = ("tPrefetch",)
ROW_MAP = {n + "_bc": n for n in ROWS}
HAVE_SRC = lr.R4D.is_file()


def extract():
    src = lr.R4D.read_text(encoding="utf-8")
    rows = lr.pp_extract_r4d(lr.SRC, ROWS)
    enum = (lr.SRC / "libr4d" / "r4d_plugin.h").read_text(encoding="utf-8")
    prio = {i: int(re.search(rf"\b{i}\s*=\s*(\d+)", enum).group(1)) for i in sorted({r["priority"] for r in rows.values()})}
    text = lr.preprocess(lr.R4D, lr.r4d_include_dirs(lr.SRC))
    return {"rows": rows, "priority_values": prio, "tunables": {a: lr.pp_tunables(text, a) for a in TUNABLES}, **lr.lists(src, ROWS)}


def owned_tunables(path, array):
    return lr.pp_tunables(lr._strip_comments(Path(path).read_text(encoding="utf-8")), array)


class DenseGdnRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.path = BC / "dense/dense_gdn_rows.cpp"

    def test_row_table_matches_libr4d_descriptors_in_every_field(self):
        owned = lr.owned_rows(self.path)
        self.assertEqual(len(owned), len(ROWS))
        lr.pp_compare(self, owned, self.fx["rows"], ROW_MAP)

    def test_every_field_class_is_checked(self):
        text = self.path.read_text(encoding="utf-8")
        mutations = {
            "operation name": ('"prefetch", "misc"', '"prefetch_x", "misc"'),
            "family": ('"prefetch", "misc"', '"prefetch", "other"'),
            "priority": ("R4D_PRIO_ONLY, k_prefetch", "R4D_PRIO_GEMM_SKINNY, k_prefetch"),
            "exec domain": ("RAD_DOMAIN_DEVICE", "RAD_DOMAIN_HOST"),
            "constraint count": ('RAD_CEQ("conv_width", 4),', ''),
            "constraint value": ('RAD_CGE("bytes", 1)', 'RAD_CGE("bytes", 2)'),
            "constraint kind": ('RAD_CGE("bytes", 1)', 'RAD_CEQ("bytes", 1)'),
            "declared count": ("(int)(sizeof(k_prefetch) / sizeof(k_prefetch[0]))", "2"),
            "string inner whitespace": ("read a weight", "read  a weight"),
            "launch callback": ("r4d_rad_prefetch,", "r4d_rad_other,"),
            "tunable table": ("tPrefetch, (int)", "nullptr, (int)"),
            "layout hook": ("r4d_rad_layout_any", "r4d_rad_other"),
            "fusion hook": ("nullptr, r4d_fuse_gdn_conv_recurrent_update, 0}", "nullptr, nullptr, 0}"),
        }
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            for what, (old, new) in mutations.items():
                self.assertIn(old, text, what)
                p = Path(td) / "m.cpp"
                p.write_text(text.replace(old, new, 1), encoding="utf-8")
                with self.assertRaises(AssertionError, msg=what):
                    lr.pp_compare(self, lr.owned_rows(p), self.fx["rows"], ROW_MAP)

    def test_prefetch_tunables_match_libr4d(self):
        for array in TUNABLES:
            got = owned_tunables(self.path, array)
            self.assertEqual(got, self.fx["tunables"][array], array)
            self.assertTrue(all(t["count_matches"] for t in got), array)
        text = self.path.read_text(encoding="utf-8")
        for what, (old, new) in {
            "value": ("64, 32, 128", "64, 32, 256"),
            "key": ('"nb"', '"nx"'),
            "default": ("64, \"workgroups", "32, \"workgroups"),
        }.items():
            self.assertIn(old, text, what)
            with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
                p = Path(td) / "m.cpp"
                p.write_text(text.replace(old, new, 1), encoding="utf-8")
                self.assertNotEqual([owned_tunables(p, a) for a in TUNABLES], [self.fx["tunables"][a] for a in TUNABLES], what)

    def test_prefetch_workgroup_count_hook_takes_libr4ds_default(self):
        cfg = (BC / "r4d_cfg.cpp").read_text(encoding="utf-8")
        body = cfg.split('r4d_cfg_prefetch_nb(const RadArgs* a) {')[1].split("}")[0]
        default = {t["key"]: t["default"] for t in self.fx["tunables"]["tPrefetch"]}["nb"]
        self.assertIn('rad_args_geti(a, "nb", &v) ? v : ' + default, body)

    def test_gdn_geometry_without_scan(self):
        self.assertNotIn("r4d_gdn_chunk_scan", component_build_text(BC))
        self.assertIn("void r4d_gdn_dims(", self.path.read_text(encoding="utf-8"))

    def test_priority_identifiers_carry_the_fixture_values(self):
        owned = {d["priority"] for d in lr.owned_rows(self.path).values()}
        self.assertTrue(owned <= set(self.fx["priority_values"]), owned - set(self.fx["priority_values"]))

    @unittest.skipUnless(HAVE_SRC, "libr4d source not at hand (set BC_RADIANCE_SRC or check out vendor/radiance)")
    def test_fixture_matches_pinned_source(self):
        want, have = self.fx, extract()
        if want != have:
            self.fail(lr.drift_failure(want, have, "PYTHONPATH=tools python tools/tests/release/test_dense_gdn_rows_in_libr3d_bc.py --refresh <radiance source tree>"))

    def test_concurrent_and_chain_answers_follow_libr4d(self):
        for n in ROWS:
            self.assertFalse(any(n.startswith(p) for p in self.fx["stateful_prefixes"]), f"libr4d answers concurrent 0 for {n}")
        text = self.path.read_text(encoding="utf-8")
        owned = re.findall(r'"([a-z0-9_]+)_bc",\n', text.split("kChainedRows[] = {")[1].split("};")[0])
        self.assertEqual(owned, self.fx["chained"])
        reg = (BC / "registry.cpp").read_text(encoding="utf-8")
        self.assertIn("bc_dense_gdn_owns(k)", reg.split("rad_kernel_concurrent")[1].split("rad_kernel_collective")[0])
        self.assertIn("bc_dense_gdn_chain(k)", reg.split("rad_kernel_chain")[1])

    def test_parent_includes_dense_units(self):
        parent = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertEqual(parent.count("include(dense/units.cmake)"), 1)
        for table in ("dense_gdn_rows", "fused_quant_rows", "i8a8_rows"):
            self.assertEqual(parent.count('"${' + table + '}"'), 1, table)

    def test_only_the_e4m3_producer_has_a_native_rule(self):
        cm = component_build_text(BC)
        self.assertNotIn("r4d_gemm_w2a8_nt.hip", cm)
        for unit in ("r4d_gdn_recurrent_update_k128_v128_bf16_fp32state", "r4d_prefetch"):
            self.assertIn(unit + ".hip", cm)
            self.assertEqual(sorted(p.name for p in (BC / "native").glob(f"*{unit}*")), [unit + ".hip.rw"] if unit == "r4d_gdn_recurrent_update_k128_v128_bf16_fp32state" else [], unit)
        self.assertIn("${CMAKE_CURRENT_LIST_DIR}/dense_gdn_rows.cpp", cm)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--refresh":
        lr.SRC = Path(sys.argv[2])
        lr.R4D = lr.SRC / "libr4d" / "r4d_rows.cpp"
        FIXTURE.write_text(json.dumps(extract(), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {FIXTURE}")
    else:
        unittest.main()
