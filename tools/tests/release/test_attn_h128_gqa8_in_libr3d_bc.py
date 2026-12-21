"""RCS29 S08d: Qwen4's gqa-8, 4-token-page attention rows are served by libr3d-bc from libr4d's unit r4d_attn_paged_h256_gqa8_bs4.

Pinned here: the owned row table against libr4d's descriptors after macro expansion, every field (fixtures/libr4d_attn_h128_gqa8_rows.json, extracted from
the pinned libr4d source; refresh after a pin bump with `PYTHONPATH=tools python tools/tests/release/test_attn_h128_gqa8_in_libr3d_bc.py --refresh <radiance
source tree>`); the one tunable table and its values; libr4d's concurrent and chain answers (chain only for the four plain decode rows; the gated forms
are outside the chain list and outside its opt-in list); and that the unit is built unchanged (no rewrite block, one wrapper, libr4d's fusion hooks)."""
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
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_attn_h128_gqa8_rows.json"
KINDS = "bf16kv i8 i4r i6r".split()
ROWS = ['attn_prefill_h128_gqa8_i8', 'attn_prefill_h128_gqa8_bf16kv', 'attn_decode_h128_gqa8_i8', 'attn_decode_h128_gqa8_bf16kv', 'attn_prefill_h128_gqa8w_i8',
        'attn_prefill_h128_gqa8w_bf16kv', 'attn_qrow_h128_gqa8_i8', 'attn_qrow_h128_gqa8_bf16kv']
QROW = [n for n in ROWS if 'qrow' in n]
ROW_MAP = {n + "_bc": n for n in ROWS}
HAVE_SRC = lr.R4D.is_file()


def extract():
    src = lr.R4D.read_text(encoding="utf-8")
    text = lr.preprocess(lr.R4D, lr.r4d_include_dirs(lr.SRC))
    rows = lr.pp_extract_r4d(lr.SRC, ROWS)
    enum = (lr.SRC / "libr4d" / "r4d_plugin.h").read_text(encoding="utf-8")
    # The owned packed window row has no upstream GQA8 descriptor in ROWS.
    # Pin its priority from the same enum without adding it to upstream rows.
    priorities = {r["priority"] for r in rows.values()} | {"R4D_PRIO_ATTN_WINDOW"}
    prio = {
        i: int(re.search(rf"\b{i}\s*=\s*(\d+)", enum).group(1))
        for i in sorted(priorities)
    }
    gated = re.search(r"kGated\[\] = \{(.*?)\};", lr._strip_comments(src), re.S).group(1)
    return {"rows": rows, "priority_values": prio, "tunables": lr.pp_tunables(text), "gated": [n for n in ROWS if f'"{n}"' in gated], **lr.lists(src, ROWS)}


def owned_tunables(path):
    return lr.pp_tunables(lr._strip_comments(Path(path).read_text(encoding="utf-8")))


class Gqa8Rows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.path = BC / "attn_h128_gqa8_rows.cpp"

    def rows_as_registered(self):
        """libr4d's descriptors with the two deliberate differences of the query-row rows: they are registered under attn_paged (the Glimmer block never asks for
        attn_paged_qrow) and start at q_len 9 (below it the decode rows answer, and one op group must not hold two rows for a shape)."""
        rows = json.loads(json.dumps(self.fx["rows"]))
        for n in QROW:
            r = rows[n]
            self.assertEqual(r["op"], "attn_paged_qrow")
            r["op"] = "attn_paged"
            i = [c[0] for c in r["constraints"]].index("q_len")
            r["constraints"].insert(i, ["q_len", "RAD_C_GE", "9", "0"])
            r["n_constraints"] = str(int(r["n_constraints"]) + 1)
        return rows

    def test_row_table_matches_libr4d_descriptors_in_every_field(self):
        owned = lr.owned_rows(self.path)
        self.assertEqual(len(owned), len(ROWS) + 3)
        owned = {n: r for n, r in owned.items() if n in ROW_MAP}
        lr.pp_compare(self, owned, self.rows_as_registered(), ROW_MAP)

    def test_packed_gqa8_rows(self):
        rows = {n: r for n, r in lr.owned_rows(self.path).items() if n not in ROW_MAP}
        self.assertEqual(set(rows), {
            "attn_prefill_h128_gqa8_b16i8_bc", "attn_decode_h128_gqa8_b16i8_bc",
            "attn_window_h128_gqa8_b16i8kv_bc",
        })
        for row in rows.values():
            constraints = row["constraints"]
            for key, op, value in (("head_dim", "RAD_C_EQ", "128"),
                                   ("gqa", "RAD_C_EQ", "8"),
                                   ("block_size", "RAD_C_EQ", "16")):
                self.assertTrue(any(list(c[:3]) == [key, op, value] for c in constraints))
            self.assertTrue(any(c[0] == "kv_dtype" and "bf16_i8" in str(c) for c in constraints))
        cm = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        wrapper = cm.split("GENERATE OUTPUT ${attn_h128_gqa8_wrapper}")[1].split("\n")[0]
        self.assertIn("attn_h128_gqa16_b16.inc", wrapper)
        native = (BC / "native/r4d_attn_paged_window.hip.rw").read_text(encoding="utf-8")
        self.assertIn("launch_attn<128, 8, 3>", native)

    def test_tunable_table_matches_libr4d(self):
        got = owned_tunables(BC / "attn_tunables.h")
        self.assertEqual(got, self.fx["tunables"])
        for table in ("attn_h128_gqa8_rows.cpp", "attn_decode_rows.cpp"):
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
            "constraint value": ('RAD_CEQ("gqa", 8)', 'RAD_CEQ("gqa", 7)'),
            "constraint dtype": ('RAD_CIN("kv_dtype", "i8")', 'RAD_CIN("kv_dtype", "i4")'),
            "declared count": ("(int)(sizeof(kDecI8) / sizeof(kDecI8[0]))", "6"),
            "declared count form": ("(int)(sizeof(kDecI8) / sizeof(kDecI8[0]))", "(int)(sizeof(kDecBf16) / sizeof(kDecBf16[0]))"),
            "string inner whitespace": ("paged attention, causal or not, split-KV", "paged attention, causal or not,  split-KV"),
            "launch callback": ("r4d_rad_attn_decode_h128_gqa8_i8,", "r4d_rad_attn_decode_h128_gqa8_bf16,"),
            "scratch callback": ("r4d_rad_attn_decode_h128_gqa8_i8_scratch", "r4d_rad_attn_decode_h128_gqa8_scratch"),
            "operand shape": ("r4d_rad_attn_prefill_h128_gqa8_i8, nullptr, nullptr, nullptr, nullptr", "r4d_rad_attn_prefill_h128_gqa8_i8, nullptr, nullptr, nullptr, r4d_shape_attn_paged"),
            "qrow lower bound": ('RAD_CGE("q_len", 9), ', ""),
            "tunable table": ("tAttnSplit, (int)(sizeof(tAttnSplit)", "nullptr, (int)(sizeof(tAttnSplit)"),
        }
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            for what, (old, new) in mutations.items():
                self.assertIn(old, text, what)
                p = Path(td) / "m.cpp"
                p.write_text(text.replace(old, new, 1), encoding="utf-8")
                with self.assertRaises(AssertionError, msg=what):
                    lr.pp_compare(self, {n: r for n, r in lr.owned_rows(p).items() if n in ROW_MAP}, self.rows_as_registered(), ROW_MAP)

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
            self.fail(lr.drift_failure(want, have, "PYTHONPATH=tools python tools/tests/release/test_attn_h128_gqa8_in_libr3d_bc.py --refresh <radiance source tree>"))

    def test_concurrent_and_chain_answers_follow_libr4d(self):
        for n in ROWS:
            self.assertFalse(any(n.startswith(p) for p in self.fx["stateful_prefixes"]), f"libr4d answers concurrent 0 for {n}")
        self.assertEqual(self.fx["gated"], [], "the opt-in chain list of libr4d names none of these rows")
        text = self.path.read_text(encoding="utf-8")
        owned = re.findall(r'"([a-z0-9_]+)_bc",\n', text.split("kChainedRows[] = {")[1].split("};")[0])
        self.assertEqual(owned, self.fx["chained"])
        self.assertEqual(sorted(owned), sorted(n for n in ROWS if re.fullmatch(r"attn_decode_h128_gqa8_\w+", n)))
        reg = (BC / "registry.cpp").read_text(encoding="utf-8")
        self.assertIn("bc_attn_h128_gqa8_owns(k)", reg.split("rad_kernel_concurrent")[1].split("rad_kernel_collective")[0])
        self.assertIn("bc_attn_h128_gqa8_chain(k)", reg.split("rad_kernel_chain")[1])

    def test_unit_is_built_unchanged_with_libr4ds_fusion_hooks(self):
        cm = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertEqual(cm.count("r4d-src/r4d_attn_paged_h256_gqa8_bs4.hip"), 1)
        # the one rewrite of the shared body changes only what BC_G8_NATIVE_LAUNCH guards (GLM11), which the h128 gqa-16 wrapper alone defines
        self.assertEqual(sorted(p.name for p in (BC / "native").glob("*gqa8*")), ["r4d_attn_paged_gqa8.hip.rw"])
        self.assertEqual(cm.count("#define BC_G8_NATIVE_LAUNCH"), 1)
        self.assertIn('#define BC_G8_NATIVE_LAUNCH 1', cm.split("GENERATE OUTPUT ${attn_h128_gqa16_wrapper}")[1].split("\n")[0])
        self.assertEqual((BC / "fuse.cpp").read_text(encoding="utf-8").count("#include <r4d_fuse.cpp>"), 1)
        sharing = (ENGINE / "patches" / "unit-sharing.toml").read_text(encoding="utf-8")
        self.assertNotIn("rewrite:libr3d-bc", sharing.split("[unit.r4d_attn_paged_gqa8]")[1].split("[unit.")[0])


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--refresh":
        lr.SRC = Path(sys.argv[2])
        lr.R4D = lr.SRC / "libr4d" / "r4d_rows.cpp"
        FIXTURE.write_text(json.dumps(extract(), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {FIXTURE}")
    else:
        unittest.main()
