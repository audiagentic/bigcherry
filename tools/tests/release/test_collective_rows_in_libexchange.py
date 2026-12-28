"""RCS29 collectives: libr4d's host-mailbox collective rows (ar_gather_2rank_host, ar_oneshot_2rank_exact_host, ar_oneshot_2rank_wht6_host, ar_oneshot_2rank_wht6_lane_host,
ar_rmsnorm_had_quant_iq8r_host, ar_hc_write_host, ar_gather_hc_write_host and the three-rank ar_gather_3rank_host, ar_oneshot_3rank_exact_host, ar_twoshot_3rank_exact_host, and ar_twoshot_8rank_exact_host for its band cut) are served by the exchange libraries from libr4d's units r4d_ar_entry, r4d_ar_gather_2rank,
r4d_ar_oneshot_2rank_exact, r4d_ar_oneshot_2rank_wht6 and r4d_ar_ln_had_quant_i8 and the three-rank units r4d_ar_gather_Nrank, r4d_ar_oneshot_Nrank_exact (also r4d_ar_wide_dims) and r4d_ar_twoshot_Nrank_exact.

libr4d does not list these rows: it derives each from the peer-to-peer row at load (r4d_rows.cpp host_twins). derived_rows() applies the same derivation to the pinned
descriptors (device.p2p 1 -> 0, `_host` on the name, the init replaced through host_init_for, "over P2P IPC scratch" and "peer-accessible" reworded), and the owned table is
compared with the result in every field (fixtures/libr4d_collective_rows.json, extracted from the pinned libr4d source; refresh after a pin bump with
`PYTHONPATH=tools python tools/tests/release/test_collective_rows_in_libexchange.py --refresh <radiance source tree>`). Also pinned: the derivation rules and the init map in
the source, both tunable tables, libr4d's concurrent and chain answers, and that the units are built with the store-counter rewrite."""
import ctypes
import hashlib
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
    from . import exchange_source, libr4d_rows as lr
except ImportError:  # run as a script (--refresh, or the generator)
    sys.path.insert(0, str(Path(__file__).parent))
    import exchange_source
    import libr4d_rows as lr

ENGINE = paths.REPO_ROOT / "engines" / "radiance"
BC = ENGINE / "components" / "kernel-shared" / "exchange"
PLUGIN = ENGINE / "components" / "libexchange"
OVERLAY = ENGINE / "components" / "libr3d-bc"
FIXTURE = paths.REPO_ROOT / "tools" / "tests" / "release" / "fixtures" / "libr4d_collective_rows.json"
BASE = ["ar_gather_2rank", "ar_oneshot_2rank_exact", "ar_oneshot_2rank_wht6", "ar_oneshot_2rank_wht6_lane", "ar_rmsnorm_had_quant_iq8r", "ar_hc_write", "ar_gather_hc_write",
        "ar_gather_3rank", "ar_oneshot_3rank_exact", "ar_twoshot_3rank_exact", "ar_twoshot_8rank_exact"]
ROWS = [n + "_host" for n in BASE]
# The rows keep libr4d's names (no _bc suffix): ranks of different cards must issue the same collective kernels by name (RankContract below).
ROW_MAP = {n: n for n in ROWS}


class ExchangePlugin(unittest.TestCase):
    def test_built_exchange_table(self):
        from tools.tests.release.test_libr3d_bc_had_quant_rows import Row

        path = os.environ.get("BC_EXCHANGE_SO")
        if not path and not os.environ.get("BC_REQUIRE_BUILT"):
            self.skipTest("set BC_EXCHANGE_SO to the exchange plugin")
        self.assertTrue(path)
        library = ctypes.CDLL(path)
        library.rad_kernel_at.restype = ctypes.POINTER(Row)
        library.rad_kernel_schema_at.restype = ctypes.c_void_p
        fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
        count = library.rad_kernel_count()
        self.assertEqual(count, len(ROWS))
        self.assertFalse(library.rad_kernel_at(-1))
        self.assertFalse(library.rad_kernel_at(count))
        linked = {"ar_hc_write", "ar_gather_hc_write", "ar_rmsnorm_had_quant_i8g"}
        for i, name in enumerate(ROWS):
            row = library.rad_kernel_at(i).contents
            self.assertEqual(row.name.decode(), name)
            op = fx["rows"][name]["op"]
            self.assertEqual(row.op.decode(), op)
            self.assertTrue(row.launch and row.init and row.fini and row.opd_shape, name)
            self.assertEqual(library.rad_kernel_chain(i), 2 if name in fx["chained"] else 0, name)
            self.assertEqual(library.rad_kernel_concurrent(i), 0, name)
            release = Path(path).name == "libexchange.so" and op in linked
            self.assertEqual(library.rad_kernel_collective(i), 2 if release else 1, name)
        # These fields came from the previous gfx11 provider before the move.
        from tools.tests.release.test_libr3d_bc_reference_rows import answers
        expected = json.loads(FIXTURE.with_name("libr4d_exchange_answers.json").read_text())
        if Path(path).name == "libexchange.so":
            for record in expected.values():
                if record["op"] in linked:
                    record["collective"] = 2
        self.assertEqual(answers(path), expected)
        from tools.tests.release.test_libr3d_bc_op_schemas import declared
        records = json.loads(FIXTURE.with_name("libr3d_bc_op_schemas.json").read_text())
        self.assertEqual(declared(path), {r["op"]: records[r["op"]] for r in expected.values()})
        schemas = library.rad_kernel_schema_count()
        self.assertEqual(schemas, len({row["op"] for row in fx["rows"].values()}))
        self.assertTrue(all(library.rad_kernel_schema_at(i) for i in range(schemas)))
        self.assertFalse(library.rad_kernel_schema_at(-1))
        self.assertFalse(library.rad_kernel_schema_at(schemas))


# libr4d's host_init_for (r4d_rows.cpp): the init of a peer-to-peer row and the init of its host twin.
HOST_INIT = {"r4d_rad_ar_init": "r4d_rad_ar_host_init", "r4d_rad_ar_ln_init": "r4d_rad_ar_ln_host_init", "r4d_rad_ar_win_init": "r4d_rad_ar_win_host_init",
             "r4d_rad_ar_ln_win_init": "r4d_rad_ar_ln_win_host_init"}
UNITS = ["r4d_ar_entry", "r4d_ar_gather_2rank", "r4d_ar_oneshot_2rank_exact", "r4d_ar_oneshot_2rank_wht6", "r4d_ar_ln_had_quant_i8",
         "r4d_ar_oneshot_Nrank_exact", "r4d_ar_gather_Nrank", "r4d_ar_twoshot_Nrank_exact"]
# The axes of the three-rank two-shot that libr4d does not have: (key, values, default). They stand before libr4d's in both tables.
OUR_AXES = [("ts_coded_min", [0, 524288, 1048576, 2097152, 4194304, 8388608], 0),
             ("ts_once", [0, 1], 0),
             ("ts_pieces", [1, 2, 4, 8, 16], 1),
             ("ts_pieces_low", [1, 2, 4], 1),
             ("ts_pieces_low_min", [0, 24576, 32768, 40960, 45056, 49152, 53248, 61440, 73728, 98304], 0),
             ("ts_pieces_min", [0, 524288, 1048576, 2097152, 4194304, 8388608], 0),
             ("ts_fuse", [0, 1], 0),
             ("ts_duplex", [0, 1], 0)]
HAVE_SRC = lr.R4D.is_file()
REF = os.environ.get("BC_REFERENCE_SO")
# The whole of libr4d's two derivation functions, as a digest of their tokens (comments and layout ignored). host_twin() above is a hand mirror of them: ANY change to either
# body fails here, and is re-read against host_twin() before the digest is updated. Deliberately not part of the fixture, so a fixture refresh cannot absorb a rule change.
DERIVATION = {"const std::vector<HostTwin>& host_twins()": "817dda94ae9f90d51a0af862bd0d8a433c9c830b2bc6917b2936d7dcd3cfc8fa", "RadInitFn host_init_for(RadInitFn f)": "482ad5e9d68c31270a084f32f78a09a9b7b2f4a6fa8940a461456379c29873ef"}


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
    """The rows of ROWS libr4d answers chain 2 for, in ROWS order: named by its host twins' own list (kChainedHostTwins) OR by kChained / kBcChained (rad_kernel_chain matches a
    name against each)."""
    src = src_text if src_text is not None else lr.R4D.read_text(encoding="utf-8")
    host = re.search(r"kChainedHostTwins\[\] = \{(.*?)\};", lr._strip_comments(src), re.S).group(1)
    general = set(lr.lists(src, ROWS)["chained"])
    return [n for n in ROWS if f'"{n}"' in host or n in general]


def function_tokens(src, signature):
    """The tokens of the whole function whose definition starts with `signature` (comments dropped, whitespace normalised): signature through the closing brace."""
    text = lr._strip_comments(src)
    at = text.index(signature)
    open_brace = text.index("{", at)
    depth, i = 0, open_brace
    for tok in re.finditer(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|[{}]', text[open_brace:]):
        depth += {"{": 1, "}": -1}.get(tok.group(0), 0)
        if depth == 0:
            i = open_brace + tok.end()
            break
    return re.findall(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|\w+|[^\w\s]', text[at:i])


def derivation_digest(src, signature):
    return hashlib.sha256(" ".join(function_tokens(src, signature)).encode()).hexdigest()


def compiled_inputs(src_root, units):
    """Every libr4d / kernelcommon file the listed units compile: the units and, transitively, each quoted include found beside the including file, in libr4d or in kernelcommon."""
    dirs = [src_root / "libr4d", src_root / "kernelcommon"]
    todo = [src_root / "libr4d" / f"{u}.hip" for u in units]
    seen = []
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.append(f)
        for name in re.findall(r'^\s*#\s*include\s+"([^"]+)"', f.read_text(encoding="utf-8"), re.M):
            for d in [f.parent, *dirs]:
                if (d / name).is_file():
                    todo.append(d / name)
                    break
    return sorted(seen)


def extract():
    src = lr.R4D.read_text(encoding="utf-8")
    rows = derived_rows()
    enum = (lr.SRC / "libr4d" / "r4d_plugin.h").read_text(encoding="utf-8")
    prio = {i: int(re.search(rf"\b{i}\s*=\s*(\d+)", enum).group(1)) for i in sorted({m for r in rows.values() for m in re.findall(r"R4D_PRIO_\w+", r["priority"])})}
    text = lr.preprocess(lr.R4D, lr.r4d_include_dirs(lr.SRC))
    return {"rows": rows, "priority_values": prio, "tunables": {a: lr.pp_tunables(text, a) for a in ("tAr", "tArLane")}, "chained": chained_names(src),
            "stateful_prefixes": lr.lists(src, ROWS)["stateful_prefixes"], "host_init_map": host_init_map(src), "rank_contract": rank_contract()}


def _number(expression):
    """A constraint bound as the preprocessor leaves it: an integer or a sum of integers."""
    assert re.fullmatch(r"[0-9 +]+", expression), expression
    return sum(int(x) for x in expression.split("+"))


def band_cuts(rows, ops):
    """{op: {numel or M: cut points}} of the device rows of each op in `ops`. The engine splits an op into size bands at every bound of every row offered to the rank, whether
    or not that row can ever be selected there, so a bound is `<= c` for `<= c` and for `>= c + 1` alike."""
    out = {op: {} for op in ops}
    for r in rows:
        if r["op"] in out and r["domain"] == "RAD_DOMAIN_DEVICE":
            for key, kind, value, _ in r["constraints"]:
                if key in ("numel", "M") and kind in ("RAD_C_GE", "RAD_C_LE"):
                    out[r["op"]].setdefault(key, set()).add(_number(value) - (kind == "RAD_C_GE"))
    return {op: {key: sorted(v) for key, v in sorted(keys.items())} for op, keys in sorted(out.items())}


def exact_rows_at(rows, world):
    """The all-reduce and all-gather rows of `rows` a `world`-rank group can select on the exact wire (the only wire --rank-devices admits), over the host mailbox."""
    def offers(r):
        c = {(k, kind): v for k, kind, v, _ in r["constraints"]}
        return (r["op"] in ("all_reduce", "all_gather") and c.get(("device.p2p", "RAD_C_EQ")) == "0" and c.get(("world_size", "RAD_C_EQ")) == str(world)
                and c.get(("exact", "RAD_C_EQ")) != "0")
    return sorted(r["name"] for r in rows if offers(r))


def rank_contract(src_root=None):
    """What a rank on libr4d does that a rank on libexchange_gfx11 has to match, from the pinned source."""
    root = src_root or lr.SRC
    rows = list(lr.pp_rows(lr.preprocess(root / "libr4d" / "r4d_rows.cpp", lr.r4d_include_dirs(root)), "kKernels").values())
    twins = [h for h in map(host_twin, rows) if h]
    ops = {t["op"] for t in derived_rows(root).values()}
    return {"band_cuts": band_cuts(rows, ops), "exact_rows_at_3_ranks": exact_rows_at(twins, 3)}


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
        self.assertEqual(len(owned), 11)
        lr.pp_compare(self, owned, self.fx["rows"], ROW_MAP)

    def test_every_field_class_is_checked(self):
        text = self.path.read_text(encoding="utf-8")
        mutations = {
            "operation name": ('"ar_gather_2rank_host", "all_gather"', '"ar_gather_2rank_host", "all_reduce"'),
            "family": ('"ar_hc_write_host", "ar_hc_write", "norm"', '"ar_hc_write_host", "ar_hc_write", "quant"'),
            "priority": ("R4D_PRIO_ONLY, k_ar_hc_write_host", "R4D_PRIO_AR_ONESHOT, k_ar_hc_write_host"),
            "exec domain": ("RAD_DOMAIN_DEVICE", "RAD_DOMAIN_HOST"),
            "p2p constraint": ('RAD_CEQ("device.p2p", 0),\n};\n\nconst RadConstraint k_ar_oneshot_2rank_exact_host', 'RAD_CEQ("device.p2p", 1),\n};\n\nconst RadConstraint k_ar_oneshot_2rank_exact_host'),
            "constraint kind": ('RAD_CEQ("exact", 1)', 'RAD_CGE("exact", 1)'),
            "constraint dtype": ('RAD_CIN("dtype", "bf16 fp16")', 'RAD_CIN("dtype", "bf16")'),
            "declared count": ("(int)(sizeof(k_ar_gather_2rank_host) / sizeof(k_ar_gather_2rank_host[0]))", "1"),
            "tunables": ("tAr, (int)(sizeof(tAr) / sizeof((tAr)[0])), nullptr, r4d_rad_ar_host_init", "tArLane, (int)(sizeof(tArLane) / sizeof((tArLane)[0])), nullptr, r4d_rad_ar_host_init"),
            "init": ("nullptr, r4d_rad_ar_win_host_init, r4d_rad_ar_fini,\n     r4d_rad_ar_gather_2rank", "nullptr, r4d_rad_ar_host_init, r4d_rad_ar_fini,\n     r4d_rad_ar_gather_2rank"),
            "fini": ("r4d_rad_ar_win_host_init, r4d_rad_ar_fini,\n     r4d_rad_ar_gather_2rank", "r4d_rad_ar_win_host_init, nullptr,\n     r4d_rad_ar_gather_2rank"),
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
        for signature, want in DERIVATION.items():
            self.assertEqual(derivation_digest(src, signature), want, f"libr4d's {signature} changed: re-read it against host_twin(), then update DERIVATION")
        for signature, old, new in (("const std::vector<HostTwin>& host_twins()", "if (p2p != 1) continue;", "if (p2p < 1) continue;"),
                                    ("const std::vector<HostTwin>& host_twins()", "h.info = k;", "h.info = k; h.info.priority += 1;"),
                                    ("RadInitFn host_init_for(RadInitFn f)", "return nullptr;", "return f;")):
            body_at = src.index(signature)
            mutated = src[:body_at] + src[body_at:].replace(old, new, 1)
            self.assertNotEqual(mutated, src, old)
            self.assertNotEqual(derivation_digest(mutated, signature), DERIVATION[signature], old)
        self.assertEqual({k: v for k, v in self.fx["host_init_map"].items() if k in HOST_INIT}, HOST_INIT)

    def test_a_row_added_to_any_chain_list_is_seen(self):
        self._need_source()
        src = lr.R4D.read_text(encoding="utf-8")
        self.assertEqual(chained_names(src), self.fx["chained"])
        extra = "ar_gather_2rank_host"
        self.assertNotIn(extra, self.fx["chained"])
        for array in ("kChained", "kChainedHostTwins"):
            marker = f"{array}[] = {{"
            self.assertIn(marker, src)
            got = chained_names(src.replace(marker, f'{marker} "{extra}",', 1))
            self.assertEqual(got, [n for n in ROWS if n in self.fx["chained"] or n == extra], array)

    def test_tunable_tables_match_libr4d(self):
        got = owned_tunables(BC / "ar_tunables.h")
        for a in ("tAr", "tArLane"):
            ours, theirs = got[a][:len(OUR_AXES)], got[a][len(OUR_AXES):]
            self.assertEqual([(t["key"], t["values"], int(t["default"])) for t in ours], OUR_AXES, a)
            self.assertEqual(theirs, self.fx["tunables"][a], a)
            self.assertTrue(all(t["count_matches"] for t in got[a]), a)
        text = (BC / "ar_tunables.h").read_text(encoding="utf-8")
        for old, new in (("{ \"nthreads\", kArNthreads, (int)(sizeof(kArNthreads) / sizeof(kArNthreads[0])), 1024,", "{ \"nthreads\", kArNthreads, (int)(sizeof(kArNthreads) / sizeof(kArNthreads[0])), 512,"),
                         ("const int64_t kArDrain[]    = { 1, 3 };", "const int64_t kArDrain[]    = { 1, 2, 3 };"),
                         ("{ \"nblocks\",  kArNblocks,  (int)(sizeof(kArNblocks) / sizeof(kArNblocks[0])),  8,", "{ \"nblocks\",  kArNblocks,  (int)(sizeof(kArNblocks) / sizeof(kArNblocks[0])),  4,")):
            self.assertIn(old, text, old)
            with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
                p = Path(td) / "m.h"
                p.write_text(text.replace(old, new, 1), encoding="utf-8")
                changed = {a: rows[len(OUR_AXES):] for a, rows in owned_tunables(p).items()}
                self.assertNotEqual(changed, self.fx["tunables"], old)

    def test_three_rank_piece_floor(self):
        """Run the common entry's actual decision with the overlay's readers."""
        self._need_source()
        entry = exchange_source.generated(lr.SRC)["rad_ar_entry.h"]
        start = entry.index("    const long ts_floor = RAD_AR_FN(cfg_ar_ts_pieces_min)")
        stop = entry.index(";", entry.index("    const long ts_fuse =", start)) + 1
        program = r"""
#include "rad_abi.h"
#include <cstdio>
#include <initializer_list>
#include <mutex>
#include "exchange.h"
#define RAD_AR_FN(name) r4d_##name
#define RAD_AR_TAG "host"   /* the slice prints the floor line once */
#define R4D_AR_TS_MAX_PIECES 16
int choose(const RadArgs* a, long elements, long floor) {
    struct { long numel; } c{elements};
    struct { long pieces_min; } instance{floor};
    const auto* in = &instance;
""" + entry[start:stop] + r"""
    return ts_pieces + 100 * ts_fuse;
}
int main() {
    for (long low : {1L, 2L, 4L}) {
        for (long explicit_floor : {0L, 524288L}) {
            RadParam p[] = {RAD_INT("ts_pieces", 8), RAD_INT("ts_pieces_min", explicit_floor),
                            RAD_INT("ts_fuse", 1), RAD_INT("ts_pieces_low", low)};
            RadArgs a{};
            a.p = p;
            a.n_p = 4;
            const long floor = explicit_floor ? explicit_floor : 262144;
            if (choose(&a, floor-1, 262144) != (low == 4 ? 104 : low)) return 1;
            if (choose(&a, floor, 262144) != 108 || choose(&a, floor+1, 262144) != 108) return 2;
            a.n_p = 3;  // Existing pins omit the new axis.
            if (choose(&a, floor-1, 262144) != 1) return 3;
            // ts_pieces_low_min: one piece below it, the low form from it up to the floor. The choice reads only
            // the element count, the axes and the floor, which every rank shares.
            p[3] = RAD_INT("ts_pieces_low", low);
            RadParam q[] = {p[0], p[1], p[2], p[3], RAD_INT("ts_pieces_low_min", 49152)};
            a.p = q;
            a.n_p = 5;
            const long want = low == 4 ? 104 : low;
            if (choose(&a, 49151, 262144) != 1 || choose(&a, 49152, 262144) != want) return 4;
            if (choose(&a, floor-1, 262144) != want || choose(&a, floor, 262144) != 108) return 5;
        }
    }
}
"""
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            exe = Path(td) / "pieces"
            inc = [f for d in [*lr.r4d_include_dirs(lr.SRC), BC] for f in ("-I", str(d))]
            subprocess.run([lr.host_cxx(), "-std=c++17", *inc, "-x", "c++", "-",
                            str(BC / "config.cpp"), "-o", str(exe)],
                           input=program, text=True, check=True)
            subprocess.run([str(exe)], check=True)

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
            self.fail(lr.drift_failure(want, have, "PYTHONPATH=tools python tools/tests/release/test_collective_rows_in_libexchange.py --refresh <radiance source tree>"))

    def test_concurrent_chain_and_collective_answers_follow_libr4d(self):
        for n in ROWS:
            self.assertTrue(any(n.startswith(p) for p in self.fx["stateful_prefixes"]), f"libr4d answers concurrent 1 for {n}, so the registry must too")
        text = self.path.read_text(encoding="utf-8")
        owned = re.findall(r'"([a-z0-9_]+)",\n', text.split("kChainedRows[] = {")[1].split("};")[0])
        self.assertEqual(owned, self.fx["chained"])
    def test_the_units_are_built_with_the_store_counter_rewrite_and_the_native_define(self):
        cm = (PLUGIN / "CMakeLists.txt").read_text(encoding="utf-8")
        for u in UNITS:
            self.assertIn(u, cm, u)
        self.assertIn("collectives_rows.cpp", cm)
        self.assertIn("BC_LIBR3_NATIVE", cm.split("set(units")[1].split("rad_add_plugin")[0])
        rules = (PLUGIN / "rewrites.txt").read_text(encoding="utf-8")
        rule = 'asm volatile("s_wait_storecnt 0x0" ::: "memory") ==> asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory")'
        self.assertIn(rule, rules)
        self.assertFalse((PLUGIN / "native" / "r4d_fused_quant.hip.rw").exists(), "the global rule covers the fused-quantiser unit's one site")

    def test_pinned_units_have_only_the_gfx12_wait_the_rule_rewrites(self):
        """Pin-bump guard for the textual rule: every file the collective units and the fused quantiser compile (the CMake unit list plus their includes) uses s_wait_storecnt only
        in the exact form the rule rewrites, and no other gfx12-only s_wait_*cnt form (loadcnt, dscnt, kmcnt, samplecnt, bvhcnt)."""
        self._need_source()
        cm = (PLUGIN / "CMakeLists.txt").read_text(encoding="utf-8")
        units = re.search(r"set\(units ([^)]*)\)", cm).group(1).split()
        self.assertEqual(sorted(units), sorted([*UNITS, "r4d_fused_quant", "r4d_quant_act_fp8"]))
        files = compiled_inputs(lr.SRC, [*units, "r4d_fused_quant"])
        self.assertGreater(len(files), len(units) + 1, "no include was followed")
        sites = 0
        for f in files:
            text = lr._strip_comments(f.read_text(encoding="utf-8"))
            used = len(re.findall(r"s_wait_storecnt\b", text))
            sites += used
            self.assertEqual(used, text.count('asm volatile("s_wait_storecnt 0x0" ::: "memory")'), f.name)
            # a gfx12 branch under its own #if has its gfx11 form beside it (r4d_chain.h, 2.7.0): never compiled for gfx11
            ungated = re.sub(r"^#if defined\(__GFX12__\)\n.*?(?=^#(?:elif|else|endif))", "", text, flags=re.S | re.M)
            self.assertEqual(re.findall(r"s_wait_(?!storecnt\b)[a-z]*cnt\b", ungated), [], f.name)
        self.assertGreater(sites, 0)


class RankContract(unittest.TestCase):
    """Ranks of different cards (--rank-devices; two gfx1100 ranks on libexchange_gfx11, a gfx1201 rank on libr4d) meet at one all-reduce rendezvous by arrival order, and the engine
    refuses a start unless every rank issues the same collective kernels, by name, band and launch geometry (bc_rank_collectives_agree). So, for every collective op: the same
    row names, the same band cuts, and the same constraints, priority, tunables, concurrent and chain answers (the tests above) as libr4d's rows.

    Scope: the contract is for the qualified mixed-card topology, host mailbox (--p2p off) at three ranks on the exact wire. At two ranks the registered rows (gather,
    one-shot exact, wht6, wht6 lane, the fused norm / quantiser, the two hc_write rows) have libr4d's names and descriptors, but no two-card MIXED group is qualified and
    libr4d's two-rank row set is not required to be complete here. Four and eight ranks are not served by this table (the 8-rank row is there for its band cut), and the
    lossy wire is refused by --rank-devices admission. Launch-protocol parity is shown by serving, not by this test."""

    @classmethod
    def setUpClass(cls):
        cls.fx = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.owned = list(lr.owned_rows(BC / "collectives_rows.cpp").values())

    def test_every_collective_row_has_libr4ds_name(self):
        self.assertEqual(sorted(r["name"] for r in self.owned), sorted(self.fx["rows"]))

    def test_every_collective_op_has_libr4ds_band_cuts(self):
        ops = {r["op"] for r in self.owned}
        self.assertEqual(ops, set(self.fx["rank_contract"]["band_cuts"]))
        self.assertEqual(band_cuts(self.owned, ops), self.fx["rank_contract"]["band_cuts"])
        without = [r for r in self.owned if r["name"] != "ar_twoshot_8rank_exact_host"]
        self.assertNotEqual(band_cuts(without, ops), self.fx["rank_contract"]["band_cuts"], "the 8-rank row is the only source of the 8192 cut")

    def test_three_ranks_have_exactly_libr4ds_exact_rows(self):
        self.assertEqual(exact_rows_at(self.owned, 3), self.fx["rank_contract"]["exact_rows_at_3_ranks"])
        self.assertEqual(len(self.fx["rank_contract"]["exact_rows_at_3_ranks"]), 3)

    def test_no_other_libr3d_bc_table_adds_a_cut_to_a_collective_op(self):
        """A cut from any row of the plugin moves a band, so the collective ops' rows live in this table alone."""
        ops = set(self.fx["rank_contract"]["band_cuts"])
        for path in [*component_tables(BC), *component_tables(PLUGIN), *component_tables(OVERLAY)]:
            if path.name == "collectives_rows.cpp":
                continue
            text = lr._strip_comments(path.read_text(encoding="utf-8"))
            for op in ops:
                self.assertIsNone(re.search(rf'"[a-z0-9_]+",\s*"{op}",', text), f"{path.name} registers a row for {op}")


DRIVER = r'''
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "rad_abi.h"
#include "exchange.h"

int main(int argc, char** argv) {
    void* so = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!so) { std::fprintf(stderr, "%s\n", dlerror()); return 2; }
#define REF(name) auto ref_##name = reinterpret_cast<decltype(&name)>(dlsym(so, #name)); if (!ref_##name || ref_##name == &name) { std::fprintf(stderr, "no reference " #name "\n"); return 2; }
    REF(r4d_cfg_ar) REF(r4d_cfg_ar_ts_min)
    const char* keys[] = {"nblocks", "nthreads", "drain", "acq", "pub", "ts_min", "ts_pieces", "ts_pieces_low", "ts_pieces_low_min", "ts_pieces_min", "ts_fuse", "ts_duplex", "ts_once"};
    const long long numels[] = {1, 131071, 131072, 131073, 4194304};
    const int worlds[] = {2, 3, 4, 8};
    int cases = 0, bad = 0, fenced = 0, unfenced = 0;
    for (long long numel : numels)
    for (int world : worlds)
    for (int world_by_param = 0; world_by_param < 2; ++world_by_param)
    for (int n_t = 0; n_t < 2; ++n_t)
    for (int supplied = -2; supplied < (int)(sizeof(keys) / sizeof(keys[0])); ++supplied) {  // -2: nothing supplied, -1: every key, else one key
        std::vector<RadParam> p;
        auto add = [&p](const char* k, long long v) { RadParam x{}; x.key = k; x.kind = RAD_P_INT; x.ival = v; p.push_back(x); };
        for (int i = 0; i < (int)(sizeof(keys) / sizeof(keys[0])); ++i)
            if (supplied == -1 || supplied == i) add(keys[i], 3 + 2 * i);
        if (world_by_param) add("world_size", world);
        RadTensor t{};
        t.rank = 1; t.shape[0] = numel; t.stride[0] = 1;
        RadArgs a{};
        a.t = &t; a.n_t = n_t; a.p = p.data(); a.n_p = (int)p.size();
        a.world_size = world_by_param ? 1 : world;
        R4dArCfg mine{}, ref{};
        r4d_cfg_ar(&a, &mine);
        ref_r4d_cfg_ar(&a, &ref);
        ++cases;
        if (std::memcmp(&mine, &ref, sizeof(mine)) != 0 || r4d_cfg_ar_ts_min(&a) != ref_r4d_cfg_ar_ts_min(&a))
            ++bad;
        // The readers of our own axes, which libr4d does not have: the supplied value, else the table's default.
        const long long got[] = {r4d_cfg_ar_ts_pieces(&a), r4d_cfg_ar_ts_pieces_low(&a), r4d_cfg_ar_ts_pieces_low_min(&a), r4d_cfg_ar_ts_pieces_min(&a),
                                 r4d_cfg_ar_ts_fuse(&a), r4d_cfg_ar_ts_duplex(&a), r4d_cfg_ar_ts_once(&a)};
        const long long absent[] = {1, 1, 0, 0, 0, 0, 0};
        for (int i = 0; i < 7; ++i) {
            const int k = 6 + i;  // their places in keys[]
            if (got[i] != (supplied == -1 || supplied == k ? 3 + 2 * k : absent[i])) ++bad;
        }
        if (supplied == -2) {
            if (mine.drain == 1) ++fenced; else ++unfenced;
            const bool want = world == 4;
            if ((mine.drain == 1) != want || mine.pub != 1) ++bad;
        }
    }
    std::printf("cases %d bad %d fenced %d unfenced %d\n", cases, bad, fenced, unfenced);
    return 0;
}
'''


class ArLaunchConfig(unittest.TestCase):
    """The owned r4d_cfg_ar and ts_* readers (config.cpp), compiled for the host, answer exactly what libr4d's built ones answer (ours, which it does not have, answer the supplied value or the default): defaults, each key supplied, all supplied,
    the world size from the parameter or the launch, and the four-rank fence even with no tensor and below the old 131072-element threshold."""

    def test_owned_readers_equal_the_references(self):
        if not (REF and Path(REF).is_file() and HAVE_SRC):
            self.assertFalse(os.environ.get("BC_REQUIRE_BUILT") == "1", "BC_REQUIRE_BUILT is set but the libr4d source or BC_REFERENCE_SO is not at hand")
            self.skipTest("needs the libr4d source and BC_REFERENCE_SO (a built libr4d.so)")
        with tempfile.TemporaryDirectory(dir=os.environ.get("BC_WORK_ROOT") or None) as td:
            drv, exe = Path(td) / "drv.cpp", Path(td) / "drv"
            drv.write_text(DRIVER, encoding="utf-8")
            inc = [f for d in [*lr.r4d_include_dirs(lr.SRC), BC] for f in ("-I", str(d))]
            build = subprocess.run([lr.host_cxx(), "-std=c++17", "-O1", *inc, str(drv), str(BC / "config.cpp"), "-ldl", "-o", str(exe)], capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr[-1500:])
            run = subprocess.run([str(exe), REF], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr[-800:])
        got = dict(zip(*[iter(run.stdout.split())] * 2))
        self.assertEqual(got["bad"], "0", run.stdout)
        self.assertEqual(int(got["cases"]), 5 * 4 * 2 * 2 * 15)
        self.assertGreater(int(got["fenced"]), 0)
        self.assertGreater(int(got["unfenced"]), 0)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--refresh":
        lr.SRC = Path(sys.argv[2])
        lr.R4D = lr.SRC / "libr4d" / "r4d_rows.cpp"
        FIXTURE.write_text(json.dumps(extract(), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {FIXTURE}")
    else:
        unittest.main()
