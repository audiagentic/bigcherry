"""RCS29 S07c: the int8-activation routed-experts rows are served by libr3d-bc from libr4d's r4d_moe unit plus ONE block of libr3's rewrite.

What is pinned here: the owned row table against libr4d's descriptors (fixtures/libr4d_moe_w4i8_rows.json, extracted from the pinned libr4d source;
refresh after a pin bump with `PYTHONPATH=tools python tools/tests/release/test_moe_w4i8_in_libr3d_bc.py --refresh <radiance source tree>`); the
block itself (exactly one statement-level replacement; the activation tile's allocation extent only, the weight tile and every address untouched; its
extent equals libr3's for every tile width; the block equals libr3's up to the shim rename); r4d_cfg_gemm (supplied parameters win, defaults are libr4d's).
"""
import json
import os
import re
import shutil
import subprocess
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

COMPS = paths.REPO_ROOT / "engines" / "radiance" / "components"
BC, R3 = COMPS / "libr3d-bc", COMPS / "libr3"
SHIM = paths.REPO_ROOT / "engines" / "radiance" / "shim"
REWRITE = paths.REPO_ROOT / "engines" / "radiance" / "rewrite" / "r3_rewrite.py"
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_moe_w4i8_rows.json"
ROWS = {"moe_gemm_w4a8i8_bc": "moe_gemm_w4a8i8", "moe_gemm_w4a8i8_mod4_bc": "moe_gemm_w4a8i8_mod4"}
HAVE_SRC = lr.R4D.is_file()
UNIT = lr.SRC / "libr4d" / "r4d_moe.hip"


def extract():
    return lr.extract(lr.R4D.read_text(encoding="utf-8"), ROWS.values())


def blocks(path):
    out, find, repl, cur = [], None, None, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("@@ find"):
            cur = find = []
        elif line.startswith("@@ replace"):
            cur = repl = []
        elif line.startswith("@@ end"):
            out.append(("\n".join(find), "\n".join(repl)))
            cur = None
        elif cur is not None:
            cur.append(line)
    return out


class MoeW4I8Rows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = (BC / "moe_w4i8_rows.cpp").read_text(encoding="utf-8")
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_row_table_matches_libr4d_descriptors(self):
        lr.compare(self, self.rows, self.fx, ROWS)

    def test_every_field_class_is_checked(self):
        for what, (old, new) in lr.MUTATIONS.items():
            if old not in self.rows:
                continue
            broken = self.rows.replace(old, new, 1)
            with self.assertRaises(AssertionError, msg=what):
                lr.compare(self, broken, self.fx, ROWS)

    def test_mutation_set_reaches_every_class(self):
        reached = {w for w, (old, _) in lr.MUTATIONS.items() if old in self.rows}
        self.assertEqual(reached, set(lr.MUTATIONS), "every field class has a negative case that applies to this table")

    @unittest.skipUnless(HAVE_SRC, "libr4d source not at hand (set BC_RADIANCE_SRC or check out vendor/radiance)")
    def test_fixture_matches_pinned_source(self):
        want, have = self.fx, extract()
        if want != have:
            self.fail(lr.drift_failure(want, have, "PYTHONPATH=tools python tools/tests/release/test_moe_w4i8_in_libr3d_bc.py --refresh <radiance source tree>"))

    def test_concurrent_and_chain_answers_follow_libr4d(self):
        for r4d_name in ROWS.values():
            self.assertFalse(any(r4d_name.startswith(p) for p in self.fx["stateful_prefixes"]), f"libr4d answers concurrent 0 for {r4d_name}")
            self.assertIn(r4d_name, self.fx["chained"], f"libr4d chains {r4d_name}")
        reg = (BC / "registry.cpp").read_text(encoding="utf-8")
        self.assertIn("bc_moe_w4i8_owns(k)", reg)
        self.assertIn("bc_moe_w4i8_owns(k) ? 2", reg)

    def test_unit_is_built_with_the_one_rule_file_and_no_libr3(self):
        cm = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        for f in ("r4d_moe.hip", "moe_w4i8_rows.cpp", "r4d_cfg.cpp", "bc_gfx11_fp8.h"):
            self.assertIn(f, cm)
        code = "\n".join(l for l in cm.splitlines() if not l.lstrip().startswith("#"))
        self.assertNotIn("components/libr3/", code.replace("libr3d", ""), "libr3d-bc builds without libr3")
        self.assertFalse((BC / "moe_helpers.hip").exists(), "the run-map helpers come from libr4d's own r4d_moe.hip")
        self.assertEqual([p.name for p in (BC / "native").glob("r4d_moe*")], ["r4d_moe.hip.rw"])


class TheOneBlock(unittest.TestCase):
    def test_exactly_one_block_and_it_changes_only_the_activation_extent(self):
        b = blocks(BC / "native" / "r4d_moe.hip.rw")
        self.assertEqual(len(b), 1)
        find, repl = b[0]
        self.assertEqual(find.strip().splitlines()[1].strip(), "__shared__ uint8_t s_b[FN * lds_pitch<FK>()];")
        f, r = find.splitlines(), repl.splitlines()
        self.assertEqual(f[1], r[1], "the weight tile is not touched")
        self.assertEqual(r[0], f[0].replace("lds_pitch<FK>()", "bcg_moe_act_extent_row<FK>()"), "only the activation tile's extent changes")
        self.assertNotIn("stage8", repl, "no addressing code in the block")

    def test_block_equals_libr3s_up_to_the_helper_name(self):
        mine = blocks(BC / "native" / "r4d_moe.hip.rw")[0]
        theirs = [bl for bl in blocks(R3 / "native" / "r4d_moe.hip.rw") if "s_a[FM * r3_fp8_f16_pitch" in bl[1]]
        self.assertEqual(len(theirs), 1)
        self.assertEqual(mine[0], theirs[0][0])
        self.assertEqual(mine[1].replace("bcg_moe_act_extent_row", "r3_fp8_f16_pitch"), theirs[0][1].replace("   /* libr3: room for the activation tile as halves (R3_MOE_AHALF) */", ""))

    def test_extent_equals_libr3s_pitch_for_every_tile_width(self):
        def eval_helper(text, name):
            m = re.search(name + r"\(\)\s*\{(.*?)\n\}", text, re.S)
            body = m.group(1)
            consts = dict(re.findall(r"(k\w+) = (\d+)u", body))
            expr = re.search(r"return (.*);", body).group(1)
            return lambda fk: eval(re.sub(r"(\d+)u", r"\1", re.sub(r"\bFK\b", str(fk), expr)), {}, {k: int(v) for k, v in consts.items()})
        mine = eval_helper((SHIM / "bc_gfx11_compat.h").read_text(encoding="utf-8"), "bcg_moe_act_extent_row")
        theirs = eval_helper((R3 / "r3_compat.h").read_text(encoding="utf-8"), "r3_fp8_f16_pitch")
        for fk in (64, 128, 192, 256, 384, 512):
            self.assertEqual(mine(fk), theirs(fk), fk)
        self.assertEqual(mine(128), 288)
        self.assertEqual(mine(256), 544)

    @unittest.skipUnless(HAVE_SRC and UNIT.is_file(), "libr4d source not at hand")
    def test_rewrite_changes_one_line_and_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            out = td / "out"
            rules = td / "rules.txt"
            rules.write_text("# none\n")
            run = lambda native, o: subprocess.run([sys.executable, str(REWRITE), "--source", str(UNIT.parent), "--out", str(o), "--rules", str(rules),
                                                    "--native", str(native)], capture_output=True, text=True)
            r = run(BC / "native", out)
            self.assertEqual(r.returncode, 0, r.stderr)
            a = UNIT.read_text(encoding="utf-8").splitlines()
            b = (out / "r4d_moe.hip").read_text(encoding="utf-8").splitlines()
            changed = [(x, y) for x, y in zip(a, b) if x != y]
            self.assertEqual(len(a), len(b))
            self.assertEqual(len(changed), 1)
            self.assertIn("s_a[FM * lds_pitch<FK>()]", changed[0][0])
            self.assertIn("s_a[FM * bcg_moe_act_extent_row<FK>()]", changed[0][1])
            # an anchor that no longer matches (or matches twice) is a hard failure, not a skipped rule
            bad = td / "native"
            bad.mkdir()
            text = (BC / "native" / "r4d_moe.hip.rw").read_text(encoding="utf-8").replace("s_b[FN * lds_pitch<FK>()]", "s_b[FN * lds_pitch<FK + 1>()]", 1)
            (bad / "r4d_moe.hip.rw").write_text(text, encoding="utf-8")
            self.assertNotEqual(run(bad, td / "out2").returncode, 0)


CFG_TEST = r"""
#include <cstdio>
#include <cstring>
#include "rad_abi.h"
#include "r4d_args.h"
extern "C" void r4d_cfg_gemm(const RadArgs*, R4dGemmCfg*);
extern "C" void r4d_cfg_split(const RadArgs*, R4dSplitCfg*);
int main() {
    RadArgs none{}; R4dGemmCfg c{};
    r4d_cfg_gemm(&none, &c);
    std::printf("%d %d %d %d %d\n", c.wv, c.sk, c.mb, c.npw, c.nt);
    RadParam p[2]; std::memset(p, 0, sizeof p);
    p[0].kind = RAD_P_INT; p[0].key = "sk"; p[0].ival = 8;
    p[1].kind = RAD_P_INT; p[1].key = "mb"; p[1].ival = 3;
    RadArgs a{}; a.p = p; a.n_p = 2;
    r4d_cfg_gemm(&a, &c);
    std::printf("%d %d %d %d %d\n", c.wv, c.sk, c.mb, c.npw, c.nt);
    R4dSplitCfg sp{};
    r4d_cfg_split(&none, &sp);
    std::printf("%d\n", sp.splits);
    RadParam q[1]; std::memset(q, 0, sizeof q);
    q[0].kind = RAD_P_INT; q[0].key = "splits"; q[0].ival = 16;
    RadArgs b{}; b.p = q; b.n_p = 1;
    r4d_cfg_split(&b, &sp);
    std::printf("%d\n", sp.splits);
}
"""


class CfgGemm(unittest.TestCase):
    @unittest.skipUnless(HAVE_SRC and shutil.which(lr.host_cxx()), "libr4d headers or a host compiler not at hand")
    def test_supplied_params_win_and_defaults_are_libr4ds(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:  # /tmp may be noexec
            td = Path(td)
            (td / "t.cpp").write_text(CFG_TEST)
            inc = [f"-I{lr.SRC / 'abi'}", f"-I{lr.SRC / 'libr4d'}", f"-I{lr.SRC / 'kernelcommon'}"]
            r = subprocess.run([lr.host_cxx(), "-std=c++17", *inc, str(td / "t.cpp"), str(BC / "r4d_cfg.cpp"), "-o", str(td / "t")], capture_output=True, text=True)
            if r.returncode != 0:
                self.skipTest("host build of the cfg test failed (headers need a HIP toolchain): " + r.stderr[-200:])
            out = subprocess.run([str(td / "t")], capture_output=True, text=True, check=True).stdout.split("\n")
            # libr4d's untuned point: tGemmSkinny defaults wv, sk, mb, npw, nt
            src = lr.R4D.read_text(encoding="utf-8")
            table = re.search(r"static const RadTunable tGemmSkinny\[\] = \{(.*?)\n\};", src, re.S).group(1)
            deflt = [int(m) for m in re.findall(r'\{\s*"(?:wv|sk|mb|npw|nt)",\s*\w+,\s*NELEM\(\w+\),\s*(-?\d+),', table)]
            self.assertEqual(out[0], " ".join(map(str, deflt)))
            self.assertEqual(out[1], f"{deflt[0]} 8 3 {deflt[3]} {deflt[4]}")
            split = re.search(r"static const RadTunable tAttnSplit\[\] = \{(.*?)\n\};", src, re.S).group(1)
            split_default = re.findall(r'\{\s*"splits",\s*\w+,\s*NELEM\(\w+\),\s*(-?\d+),', split)
            self.assertEqual(split_default, ["0"])
            self.assertEqual(out[2], split_default[0])
            self.assertEqual(out[3], "16", "a supplied splits wins")

    def test_defaults_in_source_are_the_pinned_ones(self):
        text = (BC / "r4d_cfg.cpp").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r'key\("(\w+)", (-?\d+)\)', text), [("wv", "1"), ("sk", "0"), ("mb", "0"), ("npw", "1"), ("nt", "1")])
        self.assertIn('rad_args_geti(a, "splits", &v) ? v : 0', text)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--refresh":
        lr.SRC = Path(sys.argv[2])
        lr.R4D = lr.SRC / "libr4d" / "r4d_rows.cpp"
        FIXTURE.write_text(json.dumps(extract(), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {FIXTURE}")
    else:
        unittest.main()
