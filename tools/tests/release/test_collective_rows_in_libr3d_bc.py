"""RCS29 collectives: libr4d's host-mailbox collective rows (ar_gather_2rank_host, ar_oneshot_2rank_exact_host, ar_oneshot_2rank_wht6_host, ar_oneshot_2rank_wht6_lane_host,
ar_rmsnorm_had_quant_iq8r_host, ar_hc_write_host, ar_gather_hc_write_host and the three-rank ar_gather_3rank_host, ar_oneshot_3rank_exact_host, ar_twoshot_3rank_exact_host) are served by libr3d-bc from libr4d's units r4d_ar_entry, r4d_ar_gather_2rank,
r4d_ar_oneshot_2rank_exact, r4d_ar_oneshot_2rank_wht6 and r4d_ar_ln_had_quant_i8 and the three-rank units r4d_ar_gather_Nrank, r4d_ar_oneshot_Nrank_exact (also r4d_ar_wide_dims) and r4d_ar_twoshot_Nrank_exact.

libr4d does not list these rows: it derives each from the peer-to-peer row at load (r4d_rows.cpp host_twins). derived_rows() applies the same derivation to the pinned
descriptors (device.p2p 1 -> 0, `_host` on the name, the init replaced through host_init_for, "over P2P IPC scratch" and "peer-accessible" reworded), and the owned table is
compared with the result in every field (fixtures/libr4d_collective_rows.json, extracted from the pinned libr4d source; refresh after a pin bump with
`PYTHONPATH=tools python tools/tests/release/test_collective_rows_in_libr3d_bc.py --refresh <radiance source tree>`). Also pinned: the derivation rules and the init map in
the source, both tunable tables, libr4d's concurrent and chain answers, and that the units are built with the store-counter rewrite."""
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
except ImportError:  # run as a script (--refresh, or the generator)
    sys.path.insert(0, str(Path(__file__).parent))
    import libr4d_rows as lr

ENGINE = paths.REPO_ROOT / "engines" / "radiance"
BC = ENGINE / "components" / "libr3d-bc"
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_collective_rows.json"
BASE = ["ar_gather_2rank", "ar_oneshot_2rank_exact", "ar_oneshot_2rank_wht6", "ar_oneshot_2rank_wht6_lane", "ar_rmsnorm_had_quant_iq8r", "ar_hc_write", "ar_gather_hc_write",
        "ar_gather_3rank", "ar_oneshot_3rank_exact", "ar_twoshot_3rank_exact"]
ROWS = [n + "_host" for n in BASE]
ROW_MAP = {n + "_bc": n for n in ROWS}
# libr4d's host_init_for (r4d_rows.cpp): the init of a peer-to-peer row and the init of its host twin.
HOST_INIT = {"r4d_rad_ar_init": "r4d_rad_ar_host_init", "r4d_rad_ar_ln_init": "r4d_rad_ar_ln_host_init", "r4d_rad_ar_win_init": "r4d_rad_ar_win_host_init",
             "r4d_rad_ar_ln_win_init": "r4d_rad_ar_ln_win_host_init"}
UNITS = ["r4d_ar_entry", "r4d_ar_gather_2rank", "r4d_ar_oneshot_2rank_exact", "r4d_ar_oneshot_2rank_wht6", "r4d_ar_ln_had_quant_i8",
         "r4d_ar_oneshot_Nrank_exact", "r4d_ar_gather_Nrank", "r4d_ar_twoshot_Nrank_exact"]
HAVE_SRC = lr.R4D.is_file()


def _replaced(s, old, new):
    return s.replace(old, new, 1)


def host_twin(row):
    """The row libr4d's host_twins() derives from `row` (a pp_rows descriptor of a peer-to-peer row), or None when the row has no host twin."""
    h = dict(row)
    h["constraints"] = [list(c) for c in row["constraints"]]
    p2p = [c for c in h["constraints"] if c[0] == "device.p2p" and c[1] == "RAD_C_EQ" and c[2] == "1"]
    if row["init"] not in HOST_INIT or len(p2p) != 1:
        return None
    p2p[0][2] = "0"
    h["init"] = HOST_INIT[row["init"]]
    h["name"] = row["name"] + "_host"
    h["computes"] = (_replaced(row["computes"], "over P2P IPC scratch", "through a pinned host-memory mailbox") if "over P2P IPC scratch" in row["computes"]
                     else row["computes"] + ", exchanged through a pinned host-memory mailbox")
    h["shape"] = _replaced(_replaced(row["shape"], "all peer-accessible", "no peer access needed"), "peer-accessible", "no peer access needed")
    return h


def derived_rows(src_root=None):
    base = lr.pp_extract_r4d(src_root or lr.SRC, BASE)
    out = {}
    for n in BASE:
        t = host_twin(base[n])
        assert t is not None, n
        out[t["name"]] = t
    return out


def chained_names(src_text=None):
    """The rows of ROWS libr4d answers chain 2 for: its kChainedHostTwins list (the host twins' own list) and, for completeness, kChained."""
    src = src_text if src_text is not None else lr.R4D.read_text(encoding="utf-8")
    host = re.search(r"kChainedHostTwins\[\] = \{(.*?)\};", lr._strip_comments(src), re.S).group(1)
    return [n for n in ROWS if f'"{n}"' in host] + [n for n in lr.lists(src, ROWS)["chained"] if n not in ROWS]


def extract():
    src = lr.R4D.read_text(encoding="utf-8")
    rows = derived_rows()
    enum = (lr.SRC / "libr4d" / "r4d_plugin.h").read_text(encoding="utf-8")
    prio = {i: int(re.search(rf"\b{i}\s*=\s*(\d+)", enum).group(1)) for i in sorted({m for r in rows.values() for m in re.findall(r"R4D_PRIO_\w+", r["priority"])})}
    text = lr.preprocess(lr.R4D, lr.r4d_include_dirs(lr.SRC))
    return {"rows": rows, "priority_values": prio, "tunables": {a: lr.pp_tunables(text, a) for a in ("tAr", "tArLane")}, "chained": chained_names(src),
            "stateful_prefixes": lr.lists(src, ROWS)["stateful_prefixes"], "host_init_map": host_init_map(src)}


def host_init_map(src):
    body = re.search(r"RadInitFn host_init_for\(RadInitFn f\) \{(.*?)\n\}", src, re.S).group(1)
    return dict(re.findall(r"if \(f == (\w+)\)\s*return (\w+);", body))


def owned_tunables(path):
    text = lr._strip_comments(Path(path).read_text(encoding="utf-8"))
    return {a: lr.pp_tunables(text, a) for a in ("tAr", "tArLane")}


class CollectiveRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.path = BC / "collectives_rows.cpp"

    def test_row_table_matches_libr4d_host_twins_in_every_field(self):
        owned = lr.owned_rows(self.path)
        self.assertEqual(len(owned), 10)
        lr.pp_compare(self, owned, self.fx["rows"], ROW_MAP)

    def test_every_field_class_is_checked(self):
        text = self.path.read_text(encoding="utf-8")
        mutations = {
            "operation name": ('"ar_gather_2rank_host_bc", "all_gather"', '"ar_gather_2rank_host_bc", "all_reduce"'),
            "family": ('"ar_hc_write_host_bc", "ar_hc_write", "norm"', '"ar_hc_write_host_bc", "ar_hc_write", "quant"'),
            "priority": ("R4D_PRIO_ONLY, k_ar_hc_write_host", "R4D_PRIO_AR_ONESHOT, k_ar_hc_write_host"),
            "exec domain": ("RAD_DOMAIN_DEVICE", "RAD_DOMAIN_HOST"),
            "p2p constraint": ('RAD_CEQ("device.p2p", 0),\n};\n\nconst RadConstraint k_ar_oneshot_2rank_exact_host', 'RAD_CEQ("device.p2p", 1),\n};\n\nconst RadConstraint k_ar_oneshot_2rank_exact_host'),
            "constraint kind": ('RAD_CEQ("exact", 1)', 'RAD_CGE("exact", 1)'),
            "constraint dtype": ('RAD_CIN("dtype", "bf16 fp16")', 'RAD_CIN("dtype", "bf16")'),
            "declared count": ("(int)(sizeof(k_ar_gather_2rank_host) / sizeof(k_ar_gather_2rank_host[0]))", "1"),
            "tunables": ("tAr, (int)(sizeof(tAr) / sizeof((tAr)[0])), nullptr, r4d_rad_ar_host_init", "tArLane, (int)(sizeof(tArLane) / sizeof((tArLane)[0])), nullptr, r4d_rad_ar_host_init"),
            "init": ("nullptr, r4d_rad_ar_host_init, r4d_rad_ar_fini,\n     r4d_rad_ar_gather_2rank", "nullptr, r4d_rad_ar_win_host_init, r4d_rad_ar_fini,\n     r4d_rad_ar_gather_2rank"),
            "fini": ("r4d_rad_ar_host_init, r4d_rad_ar_fini,\n     r4d_rad_ar_gather_2rank", "r4d_rad_ar_host_init, nullptr,\n     r4d_rad_ar_gather_2rank"),
            "launch": ("r4d_rad_ar_fini,\n     r4d_rad_ar_gather_2rank", "r4d_rad_ar_fini,\n     r4d_rad_ar_oneshot_2rank_exact"),
            "string inner whitespace": ("through a pinned host-memory mailbox", "through a  pinned host-memory mailbox"),
            "scratch callback": ("r4d_rad_ar_gather_hc_write, r4d_rad_ar_gather_hc_write_scratch,", "r4d_rad_ar_gather_hc_write, nullptr,"),
            "operand shape": ("r4d_shape_ar_gather_hc_write,", "r4d_shape_ar_hc_write,"),
            "fusion hook": ("r4d_fuse_ar_gather_hc_write, 0}", "nullptr, 0}"),
        }
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            for what, (old, new) in mutations.items():
                self.assertIn(old, text, what)
                p = Path(td) / "m.cpp"
                p.write_text(text.replace(old, new, 1), encoding="utf-8")
                with self.assertRaises(AssertionError, msg=what):
                    lr.pp_compare(self, lr.owned_rows(p), self.fx["rows"], ROW_MAP)

    def test_the_derivation_is_the_one_libr4d_applies(self):
        """host_twin() mirrors host_twins(): a changed rule would make the fixture rows wrong without any row changing, so the rule's own text is pinned in the source."""
        if not HAVE_SRC:
            self.assertFalse(os.environ.get("BC_REQUIRE_BUILT") == "1", "BC_REQUIRE_BUILT is set but the libr4d source is not at hand")
            self.skipTest("libr4d source not at hand (set BC_RADIANCE_SRC or check out vendor/radiance)")
        src = lr.R4D.read_text(encoding="utf-8")
        self.assertEqual({k: v for k, v in host_init_map(src).items() if k in HOST_INIT}, HOST_INIT)
        for frag in ('c.op == RAD_C_EQ && c.ival == 1', 'c.ival = 0;', 'if (p2p != 1) continue;', 'std::string(k.name) + "_host"', '"over P2P IPC scratch"',
                     '"through a pinned host-memory mailbox"', '", exchanged through a pinned host-memory mailbox"', '"all peer-accessible", "no peer access needed"',
                     '"peer-accessible", "no peer access needed"', "h.info.init = init;"):
            self.assertIn(frag, src, frag)
        self.assertEqual({k: v for k, v in self.fx["host_init_map"].items() if k in HOST_INIT}, HOST_INIT)

    def test_tunable_tables_match_libr4d(self):
        got = owned_tunables(BC / "ar_tunables.h")
        for a in ("tAr", "tArLane"):
            self.assertEqual(got[a], self.fx["tunables"][a], a)
            self.assertTrue(all(t["count_matches"] for t in got[a]), a)
        text = (BC / "ar_tunables.h").read_text(encoding="utf-8")
        for old, new in (("{ \"nthreads\", kArNthreads, (int)(sizeof(kArNthreads) / sizeof(kArNthreads[0])), 1024,", "{ \"nthreads\", kArNthreads, (int)(sizeof(kArNthreads) / sizeof(kArNthreads[0])), 512,"),
                         ("const int64_t kArDrain[]    = { 1, 3 };", "const int64_t kArDrain[]    = { 1, 2, 3 };"),
                         ("{ \"nblocks\",  kArNblocks,  (int)(sizeof(kArNblocks) / sizeof(kArNblocks[0])),  8,", "{ \"nblocks\",  kArNblocks,  (int)(sizeof(kArNblocks) / sizeof(kArNblocks[0])),  4,")):
            self.assertIn(old, text, old)
            with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
                p = Path(td) / "m.h"
                p.write_text(text.replace(old, new, 1), encoding="utf-8")
                self.assertNotEqual(owned_tunables(p), self.fx["tunables"], old)

    def test_priority_identifiers_carry_the_fixture_values(self):
        owned = {m for d in lr.owned_rows(self.path).values() for m in re.findall(r"R4D_PRIO_\w+", d["priority"])}
        self.assertTrue(owned <= set(self.fx["priority_values"]), owned - set(self.fx["priority_values"]))

    def _need_source(self):
        if HAVE_SRC:
            return
        self.assertFalse(os.environ.get("BC_REQUIRE_BUILT") == "1", "BC_REQUIRE_BUILT is set but the libr4d source is not at hand")
        self.skipTest("libr4d source not at hand (set BC_RADIANCE_SRC or check out vendor/radiance)")

    def test_fixture_matches_pinned_source(self):
        self._need_source()
        want, have = self.fx, extract()
        if want != have:
            self.fail(lr.drift_failure(want, have, "PYTHONPATH=tools python tools/tests/release/test_collective_rows_in_libr3d_bc.py --refresh <radiance source tree>"))

    def test_concurrent_chain_and_collective_answers_follow_libr4d(self):
        for n in ROWS:
            self.assertTrue(any(n.startswith(p) for p in self.fx["stateful_prefixes"]), f"libr4d answers concurrent 1 for {n}, so the registry must too")
        text = self.path.read_text(encoding="utf-8")
        owned = re.findall(r'"([a-z0-9_]+)_bc",\n', text.split("kChainedRows[] = {")[1].split("};")[0])
        self.assertEqual(owned, self.fx["chained"])
        reg = (BC / "registry.cpp").read_text(encoding="utf-8")
        self.assertNotIn("bc_collectives_owns(k)", reg.split("rad_kernel_concurrent")[1].split("rad_kernel_collective")[0])
        self.assertIn("bc_collectives_owns(k)", reg.split("rad_kernel_collective")[1].split("rad_kernel_chain")[0])
        self.assertIn("bc_collectives_chain(k)", reg.split("rad_kernel_chain")[1])

    def test_the_units_are_built_with_the_store_counter_rewrite_and_the_native_define(self):
        cm = (BC / "CMakeLists.txt").read_text(encoding="utf-8")
        for u in UNITS:
            self.assertIn(u, cm, u)
        self.assertIn("collectives_rows.cpp", cm)
        self.assertIn("BC_LIBR3_NATIVE", cm.split("collective_units")[1].split("rad_add_plugin")[0])
        rules = (BC / "rewrites.txt").read_text(encoding="utf-8")
        libr3 = (paths.REPO_ROOT / "engines" / "radiance" / "components" / "libr3" / "rewrites.txt").read_text(encoding="utf-8")
        rule = 'asm volatile("s_wait_storecnt 0x0" ::: "memory") ==> asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory")'
        self.assertIn(rule, rules)
        self.assertIn(rule, libr3)
        self.assertFalse((BC / "native" / "r4d_fused_quant.hip.rw").exists(), "the global rule covers the fused-quantiser unit's one site")

    def test_pinned_units_have_only_the_gfx12_wait_the_rule_rewrites(self):
        """Pin-bump guard for the textual rule: the five units and the headers they include use s_wait_storecnt only in the exact form the rule rewrites, and no other gfx12-only
        s_wait_*cnt form (loadcnt, dscnt, kmcnt, samplecnt, bvhcnt)."""
        self._need_source()
        for f in [f"{u}.hip" for u in UNITS] + ["r4d_ar_wide.h", "r4d_ar_seq.h", "r4d_ar_oneshot_2rank_wht6.h", "r4d_fused_quant.hip"]:
            text = lr._strip_comments((lr.SRC / "libr4d" / f).read_text(encoding="utf-8"))
            self.assertEqual(len(re.findall(r"s_wait_storecnt\b", text)), text.count('asm volatile("s_wait_storecnt 0x0" ::: "memory")'), f)
            self.assertEqual(re.findall(r"s_wait_(?!storecnt\b)[a-z]*cnt\b", text), [], f)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--refresh":
        lr.SRC = Path(sys.argv[2])
        lr.R4D = lr.SRC / "libr4d" / "r4d_rows.cpp"
        FIXTURE.write_text(json.dumps(extract(), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {FIXTURE}")
    else:
        unittest.main()
