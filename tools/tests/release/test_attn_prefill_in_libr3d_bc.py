"""RCS29 S08a: the paged-prefill attention rows are served by libr3d-bc from libr4d's unit r4d_attn_paged_h256_gqa6.

Pinned here: the owned row table against libr4d's descriptors after macro expansion, every field (fixtures/libr4d_attn_prefill_rows.json, extracted from
the pinned libr4d source; refresh after a pin bump with `PYTHONPATH=tools python tools/tests/release/test_attn_prefill_in_libr3d_bc.py --refresh <radiance
source tree>`); libr4d's concurrent and chain answers; the transitional launch-site block file (equal to libr3's, six blocks, the attn_native accessor
called once per launch site and nowhere else); the two defines (one header, TU-local, O_R3NATIVE colliding with no other option
bit); the CMake guard that fails the build when the composed rad0056 headers lack the native implementation.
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
from bigcherry.core.component_coupling import component_tables

try:
    from . import libr4d_rows as lr
except ImportError:  # run as a script (--refresh)
    sys.path.insert(0, str(Path(__file__).parent))
    import libr4d_rows as lr

ENGINE = paths.REPO_ROOT / "engines" / "radiance"
BC = ENGINE / "components" / "libr3d-bc"
SHIM = ENGINE / "shim"
REWRITE = ENGINE / "rewrite" / "r3_rewrite.py"
PATCH = ENGINE / "patches" / "rad0056_b16i8_kv"
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_attn_prefill_rows.json"
ROWS = ['attn_prefill_h256_gqa6_bf16kv']
ROW_MAP = {n + "_bc": n for n in ROWS}
HAVE_SRC = lr.R4D.is_file()
UNIT = lr.SRC / "libr4d" / "r4d_attn_paged_h256_gqa6.hip"
RULE = BC / "native" / "r4d_attn_paged_h256_gqa6.hip.rw"


def extract():
    src = lr.R4D.read_text(encoding="utf-8")
    rows = lr.pp_extract_r4d(lr.SRC, ROWS)
    enum = (lr.SRC / "libr4d" / "r4d_plugin.h").read_text(encoding="utf-8")
    prio = {i: int(re.search(rf"\b{i}\s*=\s*(\d+)", enum).group(1)) for i in sorted({r["priority"] for r in rows.values()})}
    return {"rows": rows, "priority_values": prio, **lr.lists(src, ROWS)}


def blocks(path):
    out, cur, find, repl = [], None, None, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("@@ find"):
            cur = find = [line]  # the directive stays in the text: `find 1` and `find 1 or 0` are different rules
        elif line.startswith("@@ replace"):
            cur = repl = []
        elif line.startswith("@@ end"):
            out.append(("\n".join(find), "\n".join(repl)))
            cur = None
        elif cur is not None:
            cur.append(line)
    return out


def code_lines(path):
    return [l for l in path.read_text(encoding="utf-8").splitlines() if not l.lstrip().startswith("#") or l.startswith("#define") or l.startswith("#include")]


class AttnPrefillRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.rows_path = BC / "attn_prefill_rows.cpp"

    def rows_as_registered(self):
        """libr4d's descriptors with one difference: the prefill row starts above the decode sizes, which libr3d's decode row serves."""
        rows = json.loads(json.dumps(self.fx["rows"]))
        r = rows["attn_prefill_h256_gqa6_bf16kv"]
        r["constraints"].insert(0, ["q_len", "RAD_C_GE", "11", "0"])
        r["n_constraints"] = str(int(r["n_constraints"]) + 1)
        return rows

    def test_row_table_matches_libr4d_descriptors_in_every_field(self):
        lr.pp_compare(self, lr.owned_rows(self.rows_path), self.rows_as_registered(), ROW_MAP)

    def test_priority_identifiers_carry_the_fixture_values(self):
        """The rows name their priority by identifier; the fixture holds each identifier's value in the pinned r4d_plugin.h, so a re-valued enumerator
        is a fixture drift (test_fixture_matches_pinned_source), not an unnoticed change of selection order."""
        owned = {d["priority"] for d in lr.owned_rows(self.rows_path).values()}
        self.assertTrue(owned <= set(self.fx["priority_values"]), owned - set(self.fx["priority_values"]))

    def test_every_field_class_is_checked(self):
        text = self.rows_path.read_text(encoding="utf-8")
        mutations = {
            "operation name": ('"attn_paged", "attn"', '"attn_paged_x", "attn"'),
            "priority": ("R4D_PRIO_ATTN_PREFILL,", "R4D_PRIO_ATTN_DECODE,"),
            "exec domain": ("RAD_DOMAIN_DEVICE", "RAD_DOMAIN_HOST"),
            "constraint count": ('RAD_CEQ("window", 0), ', ""),
            "declared count": ("(int)(sizeof(kP_bf16kv) / sizeof(kP_bf16kv[0]))", "6"),
            "declared count form": ("(int)(sizeof(kP_bf16kv) / sizeof(kP_bf16kv[0]))", "(int)(sizeof(kRows) / sizeof(kRows[0]))"),
            "constraint dtype": ('RAD_CIN("kv_dtype", "bf16")', 'RAD_CIN("kv_dtype", "i4")'),
            "constraint value": ('RAD_CEQ("gqa", 6)', 'RAD_CEQ("gqa", 7)'),
            "string inner whitespace": ("paged block 16", "paged  block 16"),
            "launch callback": ("r4d_rad_attn_prefill_h256_bf16", "r4d_rad_attn_prefill_h256_bf17"),
            "scratch callback": ("r4d_rad_attn_prefill_h256_scratch", "nullptr"),
            "operand shape": ("nullptr, nullptr, r4d_shape_attn_paged,", "nullptr, nullptr, r4d_shape_attn_paged_sink,"),
            "capabilities": ("RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT", "0"),
            "tunables": ("nullptr, 0, nullptr, nullptr, nullptr,", "nullptr, 1, nullptr, nullptr, nullptr,"),
        }
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            for what, (old, new) in mutations.items():
                self.assertIn(old, text, what)
                p = Path(td) / "m.cpp"
                p.write_text(text.replace(old, new, 1), encoding="utf-8")
                with self.assertRaises(AssertionError, msg=what):
                    lr.pp_compare(self, lr.owned_rows(p), self.rows_as_registered(), ROW_MAP)

    @unittest.skipUnless(HAVE_SRC, "libr4d source not at hand (set BC_RADIANCE_SRC or check out vendor/radiance)")
    def test_fixture_matches_pinned_source(self):
        want, have = self.fx, extract()
        if want != have:
            self.fail(lr.drift_failure(want, have, "PYTHONPATH=tools python tools/tests/release/test_attn_prefill_in_libr3d_bc.py --refresh <radiance source tree>"))

    @unittest.skipUnless(HAVE_SRC, "abi headers not at hand")
    def test_macro_and_capability_definitions_match_the_abi_header(self):
        types = (lr.SRC / "abi" / "rad_types.h").read_text(encoding="utf-8")
        for name, line in lr.ABI_MACRO_LINES.items():
            self.assertIn(re.sub(r"\s+", " ", line), re.sub(r"\s+", " ", types), name)
        abi = (lr.SRC / "abi" / "rad_abi.h").read_text(encoding="utf-8")
        for name, value in lr.CAP_VALUES.items():
            self.assertIn(f"#define {name} {value}", abi)

    def test_concurrent_and_chain_answers_follow_libr4d(self):
        for n in ROWS:
            self.assertFalse(any(n.startswith(p) for p in self.fx["stateful_prefixes"]), f"libr4d answers concurrent 0 for {n}")
        self.assertEqual(self.fx["chained"], [], "libr4d chains none of the prefill rows")
        reg = (BC / "registry.cpp").read_text(encoding="utf-8")
        self.assertIn("bc_attn_prefill_owns(k)", reg.split("rad_kernel_concurrent")[1].split("rad_kernel_collective")[0])
        self.assertNotIn("bc_attn_prefill_owns", reg.split("rad_kernel_chain")[1])


class LaunchSiteBlocks(unittest.TestCase):

    def test_flag_algebra_is_kept_exactly(self):
        text = "\n".join(r for _, r in blocks(RULE))
        self.assertIn("constexpr int R3X = (XOPT & (O_QK8 | O_PV8)) ? 0 : O_R3NATIVE;", text)
        self.assertIn("constexpr int R3KL = R3X ? O_KLATE : 0;", text)
        self.assertEqual(text.count("(P_OPT & ~R3KL) | XOPT | R3X"), 4)
        self.assertEqual(text.count("| O_PSPLIT"), 4)
        self.assertEqual(text.count(", 0, Layout>"), 4)
        self.assertEqual(text.count("bc_engine_settings_snapshot().attn_native"), 4)
        for old in re.findall(r"else\n\s+hipLaunchKernelGGL\(\(.*?\n.*?\*a\);", text, re.S):
            self.assertIn("P_OPT |", old)
            self.assertNotIn("R3X", old)

    def test_no_environment_switch_and_one_accessor_only(self):
        for f in [RULE, BC / "attn_prefill_rows.cpp", SHIM / "bc_attn_native.h"]:
            body = f.read_text(encoding="utf-8")
            self.assertNotIn("getenv", body)
            self.assertNotIn("R3_ATTN_NATIVE", body)
        self.assertEqual(sorted(p.name for p in component_tables(BC) if "bc_engine_settings_snapshot" in p.read_text(encoding="utf-8")), [])

    @unittest.skipUnless(HAVE_SRC and UNIT.is_file(), "libr4d source not at hand")
    def test_rule_applies_to_the_pinned_unit_and_fails_closed(self):
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            td = Path(td)
            rules = td / "rules.txt"
            rules.write_text("# none\n")
            run = lambda native, o: subprocess.run([sys.executable, str(REWRITE), "--source", str(UNIT.parent), "--out", str(o), "--rules", str(rules),
                                                    "--native", str(native)], capture_output=True, text=True)
            r = run(BC / "native", td / "out")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("r4d_attn_paged_h256_gqa6.hip: 6 block(s)", r.stdout + r.stderr)
            before = UNIT.read_text(encoding="utf-8")
            after = (td / "out" / UNIT.name).read_text(encoding="utf-8")
            # The rule carries both launch signatures (`find 1 or 0`: the pinned unit has only the typed-layout one, so two of the four launch
            # blocks apply). Every prefill launch of the unit must be a rewritten one: a new launch site upstream, or a signature that stops
            # matching, leaves a plain launch behind and fails here rather than serving the original instantiation unnoticed.
            sites = re.findall(r"hipLaunchKernelGGL\(\(r4d_attn_prefill_kernel<", before)
            self.assertEqual(len(sites), 2, "the pinned unit has two prefill launch sites")
            self.assertEqual(after.count("bc_engine_settings_snapshot().attn_native"), len(sites))
            self.assertEqual(len(re.findall(r"hipLaunchKernelGGL\(\(r4d_attn_prefill_kernel<", after)), 2 * len(sites))
            self.assertIn("constexpr int R3X", after)
            self.assertEqual(before.count("bc_engine_settings"), 0)
            bad = td / "native"
            bad.mkdir()
            text = RULE.read_text(encoding="utf-8").replace("KVP, P_OPT | XOPT | O_PSPLIT, 0, Layout>", "KVP, P_OPT | XOPT | O_PSPLIT, 1, Layout>", 1)
            (bad / RULE.name).write_text(text, encoding="utf-8")
            self.assertNotEqual(run(bad, td / "out2").returncode, 0, "an anchor that stops matching is a hard failure")


class NativeDefines(unittest.TestCase):
    def test_one_header_owns_both_defines_tu_local(self):
        h = (SHIM / "bc_attn_native.h").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"#define (\w+) (\w+)", h), [("BC_LIBR3_NATIVE", "1"), ("O_R3NATIVE", "8388608"), ("O_R3EXACT", "16777216")])
        self.assertIn("rad0056", h)
        cm = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn('#include \\"bc_attn_native.h\\"', cm)
        self.assertNotIn("BC_LIBR3_NATIVE", re.sub(r"#.*", "", cm.replace('bc_b16_prefill_impl.h bc_b16_decode_impl.h', "")).replace("REGEX \"BC_LIBR3_NATIVE\"", "").replace("no BC_LIBR3_NATIVE form", ""))
        guard = cm.split("foreach(h bc_b16_prefill_impl.h bc_b16_decode_impl.h)")[1].split("endforeach()")[0]
        self.assertIn('REGEX "BC_LIBR3_NATIVE"', guard)
        self.assertIn("FATAL_ERROR", guard)

    def test_the_native_bit_collides_with_no_option_bit(self):
        value = int(re.search(r"#define O_R3NATIVE (\d+)", (SHIM / "bc_attn_native.h").read_text(encoding="utf-8")).group(1))
        self.assertEqual(value & (value - 1), 0, "an option bit is a single bit")
        files = [PATCH / "bc_b16_prefill_impl.h"]
        if HAVE_SRC:
            # The prefill kernel's option space. The decode unit has its own (its O_V8 is the same number in another family's mask).
            files += [lr.SRC / "libr4d" / n for n in ("r4d_attn_prefill_h256_gqa6.hip", "r4d_attn_args.h", "r4d_b16_kv.h")]
        seen = {}
        for f in files:
            if f.is_file():
                for name, num in re.findall(r"#define (O_\w+)\s+(\d+)\b", f.read_text(encoding="utf-8")):
                    if name != "O_R3NATIVE":
                        seen.setdefault(int(num), name)
        self.assertNotIn(value, seen, f"O_R3NATIVE collides with {seen.get(value)}")
        self.assertTrue(not HAVE_SRC or len(seen) > 8, "the option bits were found")

    def test_native_branch_is_enabled_in_the_preprocessed_impl_headers(self):
        """With only bc_attn_native.h's defines, the patch headers' native-only code (r3_acc_native_to_gfx12 in the prefill header, the r3_product11 lambda in the decode one) survives preprocessing; without them it does not.
        The configure guard greps for the macro's name; this checks the branch it selects."""
        for n, marker in (("bc_b16_prefill_impl.h", "r3_acc_native_to_gfx12"), ("bc_b16_decode_impl.h", "r3_product11")):
            with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
                td = Path(td)
                run = lambda body: lr.cpp_stubbed(td, body, [PATCH, SHIM])
                on = run(f'#include "bc_attn_native.h"\n#include "{PATCH / n}"\n')
                off = run(f'#include "{PATCH / n}"\n')
                self.assertIn(marker, on, n)
                self.assertNotIn(marker, off, n)

    def test_patch_headers_carry_the_native_implementation(self):
        # GLM15 shares the H128 static assertion across architectures.
        for n, count in (("bc_b16_prefill_impl.h", 11), ("bc_b16_decode_impl.h", 7)):
            self.assertEqual((PATCH / n).read_text(encoding="utf-8").count("BC_LIBR3_NATIVE"), count, n)

    def test_unit_is_compiled_once(self):
        cm = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertEqual(cm.count("r4d-src/r4d_attn_paged_h256_gqa6.hip"), 1)
        self.assertNotIn("r4d-src/r4d_attn_prefill_h256_gqa6.hip", cm)
        self.assertFalse((BC / "native" / "r4d_attn_prefill_h256_gqa6.hip.rw").exists(), "the prefill unit's single define is the shim header, not a rewrite")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--refresh":
        lr.SRC = Path(sys.argv[2])
        lr.R4D = lr.SRC / "libr4d" / "r4d_rows.cpp"
        FIXTURE.write_text(json.dumps(extract(), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {FIXTURE}")
    else:
        unittest.main()
