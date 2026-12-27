"""GLM02 and GLM15. Check the GQA16 int8 rows against the pinned descriptors
and check the packed global, window and scalar bands independently.
Refresh the int8 fixture with --refresh <radiance source tree> after a pin bump."""
import json
import os
import re
import sys
import tempfile
import tomllib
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
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_attn_h128_gqa16_rows.json"
KINDS = "bf16kv i8 i4r i6r".split()
ROWS = ['attn_prefill_h128_gqa16_i8', 'attn_decode_h128_gqa16_i8', 'attn_window_h128_gqa16_i8kv']
ROW_MAP = {n + "_bc": n for n in ROWS}
HAVE_SRC = lr.R4D.is_file()


def extract():
    src = lr.R4D.read_text(encoding="utf-8")
    text = lr.preprocess(lr.R4D, lr.r4d_include_dirs(lr.SRC))
    rows = lr.pp_extract_r4d(lr.SRC, ROWS)
    enum = (lr.SRC / "libr4d" / "r4d_plugin.h").read_text(encoding="utf-8")
    prio = {i: int(re.search(rf"\b{i}\s*=\s*(\d+)", enum).group(1)) for i in sorted({r["priority"] for r in rows.values()})}
    gated = re.search(r"kGated\[\] = \{(.*?)\};", lr._strip_comments(src), re.S).group(1)
    return {"rows": rows, "priority_values": prio, "tunables": lr.pp_tunables(text), "gated": [n for n in ROWS if f'"{n}"' in gated], **lr.lists(src, ROWS)}


def owned_tunables(path):
    return lr.pp_tunables(lr._strip_comments(Path(path).read_text(encoding="utf-8")))


# Served by libr3d's kernels without O_FOLDQ (attn_h128_i8_*.hip): only their launcher and scratch differ from libr4d's.
OWN_KERNELS = ("attn_prefill_h128_gqa16_i8", "attn_decode_h128_gqa16_i8")


def own_kernels(rows):
    for name in OWN_KERNELS:
        for field in ("launch", "scratch"):
            assert "r4d_rad_" in rows[name][field], (name, field)
            rows[name][field] = rows[name][field].replace("r4d_rad_", "bc_rad_")
    return rows


class Gqa16Rows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.path = BC / "attention/attn_h128_gqa16_rows.cpp"

    def rows_as_registered(self):
        """libr4d's descriptors: this table deviates from them in the _bc suffix of the names and the kernels of OWN_KERNELS."""
        return own_kernels(json.loads(json.dumps(self.fx["rows"])))

    def test_row_table_matches_libr4d_descriptors_in_every_field(self):
        owned = lr.owned_rows(self.path)
        self.assertEqual(len(owned), len(ROWS))
        lr.pp_compare(self, owned, self.rows_as_registered(), ROW_MAP)

    def test_tunable_table_matches_libr4d(self):
        got = owned_tunables(BC / "attn_tunables.h")
        self.assertEqual(got, self.fx["tunables"])
        for table in ("attention/attn_h128_gqa16_rows.cpp", "attention/attn_decode_rows.cpp"):
            self.assertEqual((BC / table).read_text(encoding="utf-8").count('#include "attn_tunables.h"'), 1, table)
            self.assertNotIn("kSplits", (BC / table).read_text(encoding="utf-8").replace("attn_tunables.h", ""), table)
        self.assertTrue(all(t["count_matches"] for t in got))

    def test_every_field_class_is_checked(self):
        text = self.path.read_text(encoding="utf-8")
        mutations = {
            "operation name": ('"attn_paged", "attn"', '"attn_paged_x", "attn"'),
            "priority": ("R4D_PRIO_ATTN_DECODE,", "R4D_PRIO_ATTN_PREFILL,"),
            "exec domain": ("RAD_DOMAIN_DEVICE", "RAD_DOMAIN_HOST"),
            "constraint count": ('RAD_CEQ("window", 0), ', ""),
            "constraint value": ('RAD_CEQ("gqa", 16)', 'RAD_CEQ("gqa", 15)'),
            "constraint dtype": ('RAD_CIN("kv_dtype", "i8")', 'RAD_CIN("kv_dtype", "i4")'),
            "declared count": ("(int)(sizeof(kDecI8) / sizeof(kDecI8[0]))", "6"),
            "declared count form": ("(int)(sizeof(kDecI8) / sizeof(kDecI8[0]))", "(int)(sizeof(kPrefI8) / sizeof(kPrefI8[0]))"),
            "string inner whitespace": ("paged attention, causal or not, split-KV", "paged attention, causal or not,  split-KV"),
            "launch callback": ("bc_rad_attn_decode_h128_gqa16_i8,", "r4d_rad_attn_decode_h128_gqa16_bf16,"),
            "scratch callback": ("bc_rad_attn_decode_h128_gqa16_i8_scratch,", "r4d_rad_attn_decode_h128_gqa16_scratch,"),
            "window scratch callback": ("r4d_rad_attn_window_h128_scratch", "r4d_rad_attn_decode_h128_gqa16_scratch"),
            "operand shape": ("bc_rad_attn_prefill_h128_gqa16_i8, bc_rad_attn_prefill_h128_gqa16_i8_scratch, nullptr, nullptr, nullptr", "bc_rad_attn_prefill_h128_gqa16_i8, bc_rad_attn_prefill_h128_gqa16_i8_scratch, nullptr, nullptr, r4d_shape_attn_paged"),
            "window lower bound": ('RAD_CGE("window", 0),', 'RAD_CGE("window", 1),'),
            "tunable table": ("tAttnSplit, (int)(sizeof(tAttnSplit)", "nullptr, (int)(sizeof(tAttnSplit)"),
        }
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            for what, (old, new) in mutations.items():
                self.assertIn(old, text, what)
                p = Path(td) / "m.cpp"
                p.write_text(text.replace(old, new, 1), encoding="utf-8")
                with self.assertRaises(AssertionError, msg=what):
                    lr.pp_compare(self, lr.owned_rows(p), self.rows_as_registered(), ROW_MAP)

    def test_tunable_mutations_are_caught(self):
        text = (BC / "attn_tunables.h").read_text(encoding="utf-8")
        for what, (old, new) in {"value": ("{ 0, 8, 16, 32, 64 }", "{ 0, 8, 16, 32, 128 }"), "default": ("sizeof(kSplits[0])), 0,", "sizeof(kSplits[0])), 8,"),
                                 "key": ('"splits"', '"split"'), "doc": ("split law", "split rule"), "count": ("(int)(sizeof(kSplits) / sizeof(kSplits[0]))", "4")}.items():
            self.assertIn(old, text, what)
            with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
                p = Path(td) / "m.cpp"
                p.write_text(text.replace(old, new, 1), encoding="utf-8")
                got = owned_tunables(p)
                self.assertFalse(got == self.fx["tunables"] and all(t["count_matches"] for t in got), what)

    def test_priority_identifiers_carry_the_fixture_values(self):
        owned = {d["priority"] for d in lr.owned_rows(self.path).values()}
        self.assertTrue(owned <= set(self.fx["priority_values"]), owned - set(self.fx["priority_values"]))

    @unittest.skipUnless(HAVE_SRC, "libr4d source not at hand (set BC_RADIANCE_SRC or check out vendor/radiance)")
    def test_fixture_matches_pinned_source(self):
        want, have = self.fx, extract()
        if want != have:
            self.fail(lr.drift_failure(want, have, "PYTHONPATH=tools python tools/tests/release/test_attn_h128_gqa16_in_libr3d_bc.py --refresh <radiance source tree>"))

    def test_concurrent_and_chain_answers_follow_libr4d(self):
        for n in ROWS:
            self.assertFalse(any(n.startswith(p) for p in self.fx["stateful_prefixes"]), f"libr4d answers concurrent 0 for {n}")
        self.assertEqual(self.fx["gated"], [], "the opt-in chain list of libr4d names none of these rows")
        text = self.path.read_text(encoding="utf-8")
        owned = re.findall(r'"([a-z0-9_]+)_bc",', text.split("kChainedRows[] = {")[1].split("};")[0])
        # the int8 rows follow libr4d; the packed decode and window rows are our own (GLM15), chained like them
        packed = ["attn_decode_h128_gqa16_b16i8", "attn_decode_h128_gqa16w_b16i8", "attn_window_h128_gqa16_b16i8kv"]
        self.assertEqual(owned, self.fx["chained"] + packed)
        self.assertEqual(len(self.fx["chained"]), 2)
        reg = (BC / "registry.cpp").read_text(encoding="utf-8")
        self.assertIn("bc_attn_h128_gqa16_owns(k)", reg.split("rad_kernel_concurrent")[1].split("rad_kernel_collective")[0])
        self.assertIn("bc_attn_h128_gqa16_chain(k)", reg.split("rad_kernel_chain")[1])

    def test_packed_native_dispatch(self):
        rows = lr.owned_rows(self.path, "kOwnB16")
        self.assertEqual(len(rows), 5)
        for name, row in rows.items():
            short = "_window_" in name
            window = short or "16w_" in name
            decode = "_decode_" in name
            bounds = [["q_len", "RAD_C_GE", "64" if window else "9", "0"]]
            if short:
                bounds = [["q_len", "RAD_C_GE", "9", "0"], ["q_len", "RAD_C_LE", "63", "0"]]
            elif decode:
                bounds = [["q_len", "RAD_C_LE", "8", "0"]]
            self.assertEqual(row["constraints"], [
                ["window", "RAD_C_GE" if window else "RAD_C_EQ", str(int(window)), "0"],
                ["head_dim", "RAD_C_EQ", "128", "0"], ["gqa", "RAD_C_EQ", "16", "0"],
                ["block_size", "RAD_C_EQ", "16", "0"], ["causal", "RAD_C_EQ", "1", "0"],
                *bounds,
                ["q_dtype", "RAD_C_IN", "0", "bf16"], ["kv_dtype", "RAD_C_IN", "0", "bf16_i8"],
            ])
            if short:
                self.assertEqual(row["launch"], "bc_rad_attn_window_h128_gqa16_b16i8")
                self.assertEqual(row["scratch"], "r4d_rad_attn_window_h128_scratch")
                self.assertEqual(row["capabilities"], "0")
                continue
            self.assertEqual(row["launch"], "bc_rad_" + name[:-3])
            self.assertEqual(row["scratch"], row["launch"] + "_scratch" if decode or not window else "0")
            self.assertEqual(row["capabilities"], "1ull << 0" if not (window or decode) else "0")

    def test_packed_causal_coverage(self):
        rows = lr.owned_rows(self.path, "kOwnB16")
        for window in (0, 1, 2048):
            for q in (*range(1, 66), 2048):
                for causal in (0, 1):
                    shape = {"window": window, "causal": causal, "q_len": q}
                    matches = []
                    for name, row in rows.items():
                        if all({
                            "RAD_C_EQ": shape[key] == int(v),
                            "RAD_C_LE": shape[key] <= int(v),
                            "RAD_C_GE": shape[key] >= int(v),
                        }[op] for key, op, v, _ in row["constraints"] if key in shape):
                            matches.append(name)
                    self.assertEqual(len(matches), causal, (shape, matches))

    def test_xtx_wrappers_and_independent_window_rewrites(self):
        cm = component_build_text(BC)
        self.assertEqual(cm.count('#include \\"../r4d-src/r4d_attn_paged_h128_gqa16.hip\\"'), 1)
        self.assertEqual(cm.count('#include \\"../r4d-src/r4d_attn_paged_window.hip\\"'), 1)
        self.assertEqual(sorted(p.name for p in (BC / "native").glob("*gqa16*")), [])
        # the window unit's one rewrite (GLM11) changes only what BC_WIN_NATIVE_LAUNCH guards, which its wrapper alone defines
        self.assertEqual(sorted(p.name for p in (BC / "native").glob("*window*")), ["r4d_attn_paged_window.hip.rw"])
        self.assertEqual(cm.count("#define BC_WIN_NATIVE_LAUNCH"), 1)
        sharing = (ENGINE / "patches" / "unit-sharing.toml").read_text(encoding="utf-8")
        units = tomllib.loads(sharing)["unit"]
        self.assertNotIn("r4d_attn_paged_h128_gqa16", units)
        self.assertEqual(units["r4d_attn_paged_window"]["layers"],
                         ["rewrite:libr3d-bc", "rewrite:libr4d-bc"])
        r9700 = BC.parent / "libr4d-bc"
        self.assertTrue((r9700 / "native" / "r4d_attn_paged_window.hip.rw").is_file())
        self.assertNotIn("BC_WIN_NATIVE_LAUNCH", (r9700 / "CMakeLists.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--refresh":
        lr.SRC = Path(sys.argv[2])
        lr.R4D = lr.SRC / "libr4d" / "r4d_rows.cpp"
        FIXTURE.write_text(json.dumps(extract(), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {FIXTURE}")
    else:
        unittest.main()
