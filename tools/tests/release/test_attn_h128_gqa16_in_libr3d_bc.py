"""Check packed GQA16 global, window and scalar bands and the shared split tunables."""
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
def extract():
    text = lr.preprocess(lr.R4D, lr.r4d_include_dirs(lr.SRC))
    return {"tunables": lr.pp_tunables(text)}


def owned_tunables(path):
    return lr.pp_tunables(lr._strip_comments(Path(path).read_text(encoding="utf-8")))



class Gqa16Rows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.path = BC / "attention/attn_h128_gqa16_rows.cpp"

    def test_tunable_table_matches_libr4d(self):
        got = owned_tunables(BC / "attn_tunables.h")
        self.assertEqual(got, self.fx["tunables"])
        for table in ("attention/attn_h128_gqa16_rows.cpp", "attention/attn_decode_rows.cpp"):
            self.assertEqual((BC / table).read_text(encoding="utf-8").count('#include "attn_tunables.h"'), 1, table)
            self.assertNotIn("kSplits", (BC / table).read_text(encoding="utf-8").replace("attn_tunables.h", ""), table)
        self.assertTrue(all(t["count_matches"] for t in got))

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

    @unittest.skipUnless(lr.R4D.is_file(), "libr4d source not at hand")
    def test_fixture_matches_pinned_source(self):
        want, have = self.fx, extract()
        if want != have:
            self.fail(lr.drift_failure(want, have, "PYTHONPATH=tools python tools/tests/release/test_attn_h128_gqa16_in_libr3d_bc.py --refresh <radiance source tree>"))

    def test_packed_decode_and_window_rows_chain(self):
        text = self.path.read_text(encoding="utf-8")
        owned = re.findall(r'"([a-z0-9_]+)_bc",', text.split("kChainedRows[] = {")[1].split("};")[0])
        packed = ["attn_decode_h128_gqa16_b16i8", "attn_decode_h128_gqa16w_b16i8", "attn_window_h128_gqa16_b16i8kv"]
        self.assertEqual(owned, packed)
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
        self.assertEqual(cm.count('#include \\"../r4d-src/r4d_attn_paged_h128_gqa16.hip\\"'), 0)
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
