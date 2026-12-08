"""RCS29: every row libr3d-bc registers is compared with the libr3 row it replaces, in the BUILT plugins (not in extracted text).

Needs both artifacts: BC_LIBR3D_BC_SO (the built libr3d-bc.so) and BC_REFERENCE_SO (the built libr3.so of the same pin). The component-build gate (libr3d-bc's CTest target)
sets both with BC_REQUIRE_BUILT=1, where a missing artifact is a failure; a source-only run skips with the reason.

A row's twin is the libr3 row of the same name without the `_bc` suffix. For every twin pair the semantic fields must be equal: operation, family, domain, priority, the
constraints (key, op, value) in order, the tunables (key, default, values), the capability bits, which callbacks are present (launch, scratch, operand shape, layout hooks, init,
fini, tuning check, fusion hook; the addresses are in different libraries, so presence is what can be compared), and the registry answers concurrent, chain and collective. The prose
fields (computes, shape, dtypes) are not compared. The rows registered by hand in registry.cpp are the only ones allowed to differ, and only in the listed way; the table is asserted
exactly in both directions (a deviation that vanishes fails too, so a fix cannot leave a stale entry). Rows without a twin are listed the same way.

The registries also read the environment (RADIANCE_R4D_CHAIN_SKIP, R4D_ATTN_GQ_CHAIN) and libr3 answers more for mailbox twins and gated forms: the compare qualifies the normal admitted
settings, so those variables must be unset."""
import ctypes
import os
import unittest
from pathlib import Path

from tools.tests.release.test_libr3d_bc_had_quant_rows import Constraint, Row

SO = os.environ.get("BC_LIBR3D_BC_SO")
REF = os.environ.get("BC_REFERENCE_SO")
REQUIRE = os.environ.get("BC_REQUIRE_BUILT") == "1"

# (row, field) -> (libr3d-bc value, libr3 value, reason). Nothing else may differ.
DEVIATIONS = {
    ("hc_read_e4m3_bc", "constraints"): (  # (key, op, int value, string value): only in libr3d-bc's row; only in libr3's row (the shared ones are equal and in the same order)
        [(b"n", 0, 2048, None), (b"hc", 0, 4, None), (b"inject", 0, 1, None)],
        [(b"n", 3, 512, None), (b"n", 1, 7552, None), (b"hc", 2, 2, None), (b"hc", 1, 4, None), (b"inject", 1, 1, None)],
                                         "deliberate: n 2048 / hc 4 / inject gains present, the Qwen4 geometry the gfx1100 register cap was measured for (registry.cpp); other shapes stay on libr3"),
    ("logits_gemm_i8_bc", "priority"): (50, 60, "upstream libr3d's row (R3D_PRIO_ONLY); the only logits row in this plugin, so the value orders nothing"),
    ("logits_gemm_i8_bc", "chain"): (0, 2, "libr3d's r3d_logits_gemm_i8 has no chained kernel form, libr3's libr4d row has"),
    ("logits_gemm_i8_bc", "cb_unrelayout"): (False, True, "tool-only hook (rad_abi.h RadUnrelayoutFn: lets a tool check a kernel against a dense oracle); nothing in serving calls it, and upstream libr3d's logits row registers none; the tools report such a row by name"),
}
# Every row the plugin registers, by name: the "exactly these rows" gate. A row added to or dropped from libr3d-bc is an edit of this list in the same change.
EXPECTED_ROWS = frozenset({
    "gemm_nt_q_iq8r_halo_tiled_bc", "had_quant_act_fp8_bc", "hc_read_e4m3_bc", "logits_gemm_i8_bc", "gemm_i8a8_nt_m16_bc", "gemm_i8a8_multi_m16_bc", "gemm_i8a8_tiled_bc",
    "gemm_i8a8_row_bc", "gemm_iq8r_nt_m16_bc", "gemm_iq8r_tiled_bc", "gemm_i8a8_rb8_tiled_bc", "gemm_i8a8_rb32_tiled_bc", "gemm_fp8a8_nt_m16_bc", "gemm_fp8a8_tiled_bc",
    "moe_gemm_iqr_bc", "moe_gemm_iqr_mod4_bc", "moe_gemm_w4a8i8_bc", "moe_gemm_w4a8i8_mod4_bc", "moe_gemm_w4a8_bc", "gated_had_quant_fp8_bc", "gemm_mxfp4a8_decode_bc", "gemm_mxfp4a8_gemv_bc", "gemm_mxfp4a8_tiled_bc", "quant_act_fp8_bc", "rmsnorm_had_quant_i8g_bc",
    "attn_prefill_h256_gqa6_i8_bc", "attn_prefill_h256_gqa6_fp8kv_bc",
    "attn_prefill_h256_gqa6_fp8_qk8_bc", "attn_prefill_h256_gqa6_fp8_pv8_bc", "attn_prefill_h256_gqa6_fp8_qk8pv8_bc", "attn_prefill_h256_gqa6_fp8v4_qk8_bc",
    "attn_prefill_h256_gqa6_fp8v4_pv8_bc", "attn_prefill_h256_gqa6_fp8v4_qk8pv8_bc", "attn_prefill_h256_gqa6_k6v4_qk8_bc", "attn_prefill_h256_gqa6_k6v4_pv8_bc",
    "attn_prefill_h256_gqa6_k6v4_qk8pv8_bc", "attn_prefill_h256_gqa6_bf16kv_bc", "attn_prefill_h256_gqa8_bs4_bf16kv_bc", "attn_decode_h256_gqa8_bs4_bf16kv_bc",
    "attn_decode_gq_h256_gqa8_bs4_bf16kv_bc", "attn_decode_ghq_h256_gqa8_bs4_bf16kv_bc", "attn_prefill_h256_gqa8_bs4_i8_bc", "attn_decode_h256_gqa8_bs4_i8_bc",
    "attn_decode_gq_h256_gqa8_bs4_i8_bc", "attn_decode_ghq_h256_gqa8_bs4_i8_bc", "attn_prefill_h256_gqa8_bs4_i4r_bc", "attn_decode_h256_gqa8_bs4_i4r_bc",
    "attn_decode_gq_h256_gqa8_bs4_i4r_bc", "attn_decode_ghq_h256_gqa8_bs4_i4r_bc", "attn_prefill_h256_gqa8_bs4_i6r_bc", "attn_decode_h256_gqa8_bs4_i6r_bc",
    "attn_decode_gq_h256_gqa8_bs4_i6r_bc", "attn_decode_ghq_h256_gqa8_bs4_i6r_bc", "attn_prefill_h256_gqa6_b16f8_bc", "attn_decode_h256_gqa6_b16f8_bc",
    "attn_prefill_h256_gqa6_b16i8_bc", "attn_decode_h256_gqa6_b16i8_bc", "attn_prefill_h256_gqa6_fp8v4_bc", "attn_decode_h256_gqa6_fp8v4_bc",
    "attn_prefill_h256_gqa6_k6v4_bc", "attn_decode_h256_gqa6_k6v4_bc", "attn_decode_h128_gqa4_fp8kv_bc", "attn_decode_h256_gqa6_fp8kv_bc", "attn_decode_h256_gqa6_i8_bc",
    "attn_decode_h256_gqa6_bf16kv_bc", "attn_tree_decode_h256_gqa6_i8_bc", "attn_tree_decode_h256_gqa6_bf16kv_bc", "attn_decode_h128_gqa4_i8_bc",
    "attn_decode_h128_gqa4_bf16kv_bc", "attn_decode_h256_gqa2_i8_bc", "attn_decode_h256_gqa2_bf16kv_bc", "attn_decode_h128_gqa2w_i8_bc",
    "attn_decode_h128_gqa2w_bf16kv_bc", "attn_decode_h128_gqa8w_i8_bc", "attn_decode_h128_gqa8w_bf16kv_bc", "attn_qrow_decode_h256_gqa2_i8_bc",
    "attn_qrow_decode_h256_gqa2_bf16kv_bc", "attn_qrow_tree_decode_h256_gqa2_i8_bc", "attn_qrow_tree_decode_h256_gqa2_bf16kv_bc", "attn_qrow_h128_gqa8_i8_bc",
    "attn_qrow_h128_gqa8_bf16kv_bc",
    "attn_prefill_h256_gqa12_fp8kv_bc", "attn_decode_h256_gqa12_fp8kv_bc", "attn_decode_gq_h256_gqa12_fp8kv_bc",
    "attn_vit_h72_bf16_bc", "quant_act_i8g_bc", "had_quant_act_i8g_bc", "had_quant_act_iq8r_bc",
    "kv_store_fp8_bc", "kv_store_page16_b16i8_bc", "qk_norm_rope_gate_kv_store_page16_b16i8_bc",
    "ar_gather_2rank_host", "ar_oneshot_2rank_exact_host", "ar_oneshot_2rank_wht6_host", "ar_oneshot_2rank_wht6_lane_host", "ar_rmsnorm_had_quant_iq8r_host", "ar_hc_write_host", "ar_gather_hc_write_host", "ar_gather_3rank_host", "ar_oneshot_3rank_exact_host", "ar_twoshot_3rank_exact_host", "ar_twoshot_8rank_exact_host",
    "gate_had_quant_i8g_bc", "gate_had_quant_iq8r_bc", "gate_quant_fp8_bc", "gated_had_quant_i8g_bc", "gated_had_quant_iq8r_bc", "gated_quant_fp8_bc", "rmsnorm_had_quant_iq8r_bc",
    "hc_enter_bf16_bc", "hc_write_bf16_bc", "mtp_enter_e4m3_bc", "hc_read_bf16_bc", "hc_write_read_e4m3_bc", "hc_read_e4m3_general_bc",
    "router_gemm_topk_scatter_bf16_bc", "moe_scatter_i32_bc", "moe_gemm_bf16_bc", "moe_gather_bf16_bc",
    "gdn_kkt_solve_k128_c64_bf16_bc", "gdn_chunk_scan_k128_v128_c64_bf16_bc", "gdn_recurrent_update_k128_v128_bf16_fp32state_bc", "gdn_conv_recurrent_update_k128_v128_bf16_bc", "gdn_conv_recurrent_update_had_k128_v128_bf16_bc", "gemm_bf16_nt_bias_tiled_bc", "gemm_bf16_nt_m16_bc", "gemm_bf16_nt_m64_bc", "gemm_bf16_nt_tiled_bc", "gemm_w2a8_nt_bc", "qsa_score_bf16_bc", "prefetch_bc",
})
NO_TWIN = {"gemm_nt_q_iq8r_halo_tiled_bc"}
# A row whose libr3 twin has another name: compared with that row, field for field, like every other twin pair (no deviation is listed for it: the general row is libr3's descriptor
# and launcher; the tuned hc_read_e4m3_bc keeps its deliberate constraint narrowing, above).
TWIN_OF = {"hc_read_e4m3_general_bc": "hc_read_e4m3"}


def twin_name(name):
    return TWIN_OF.get(name) or (name[:-3] if name.endswith("_bc") else name)
CALLBACKS = ("tune_valid", "init", "fini", "launch", "scratch", "layout", "relayout", "opd_shape", "unrelayout", "replaces")


class Tunable(ctypes.Structure):
    _fields_ = [("key", ctypes.c_char_p), ("values", ctypes.POINTER(ctypes.c_longlong)), ("n_values", ctypes.c_int),
                ("default_value", ctypes.c_longlong), ("doc", ctypes.c_char_p)]


def _load(path):
    lib = ctypes.CDLL(path)
    lib.rad_kernel_count.restype = ctypes.c_int
    lib.rad_kernel_at.restype = ctypes.POINTER(Row)
    lib.rad_kernel_at.argtypes = [ctypes.c_int]
    for f in ("rad_kernel_concurrent", "rad_kernel_chain", "rad_kernel_collective"):
        getattr(lib, f).restype = ctypes.c_int
        getattr(lib, f).argtypes = [ctypes.c_int]
    return lib


def describe(lib, i):
    """The semantic fields of row i of lib, as plain values."""
    r = lib.rad_kernel_at(i)[0]
    cons = tuple((r.constraints[k].key, r.constraints[k].op, r.constraints[k].ival, r.constraints[k].sval) for k in range(r.n_constraints))
    tun = ()
    if r.n_tunables:
        arr = ctypes.cast(r.tunables, ctypes.POINTER(Tunable))
        tun = tuple((arr[k].key, arr[k].default_value, tuple(arr[k].values[j] for j in range(arr[k].n_values))) for k in range(r.n_tunables))
    return {"op": r.op, "family": r.family, "domain": r.domain, "priority": r.priority, "constraints": cons, "tunables": tun,
            "capabilities": r.capabilities, **{"cb_" + c: bool(getattr(r, c)) for c in CALLBACKS},
            "concurrent": lib.rad_kernel_concurrent(i), "chain": lib.rad_kernel_chain(i), "collective": lib.rad_kernel_collective(i)}


class CtestList(unittest.TestCase):
    """Offline: libr3d-bc's CTest target runs every release test that reads a built artifact; a new such test must be added to the list in CMakeLists.txt."""

    def test_every_test_that_reads_a_built_artifact_is_in_the_ctest_list(self):
        here = Path(__file__).parent
        cm = (here.parents[2] / "engines" / "radiance" / "components" / "libr3d-bc" / "CMakeLists.txt").read_text(encoding="utf-8")
        listed = set(cm.split("set(bc_built_tests")[1].split(")")[0].split())
        reading = {p.stem for p in here.glob("test_*.py") if any(v in p.read_text(encoding="utf-8") for v in ("BC_LIBR3D_BC_SO", "BC_LIBR3D_BC_BUILD", "BC_REFERENCE_SO"))}
        self.assertEqual(sorted(reading - listed), [], "tests that read a built libr3d-bc / libr3 but are not in bc_built_tests (CMakeLists.txt)")
        self.assertEqual(sorted(n for n in listed if not (here / (n + ".py")).is_file()), [], "listed test modules that do not exist")

    def test_the_path_filter_lists_exactly_the_files_the_ctest_run_reads(self):
        """The lane runs on the radiance path filter: every module in the CTest list, the runner, the shared helper and
        the fixtures must be filter entries, spelled out (no glob), so editing one triggers the gate."""
        here = Path(__file__).parent
        root = here.parents[2]
        cm = (root / "engines" / "radiance" / "components" / "libr3d-bc" / "CMakeLists.txt").read_text(encoding="utf-8")
        listed = cm.split("set(bc_built_tests")[1].split(")")[0].split()
        want = {f"tools/tests/release/{n}.py" for n in listed}
        want |= {"tools/tests/release/libr4d_rows.py", "tools/tests/release/run_libr3d_bc_built_plugin_tests.py"}
        want |= {"tools/tests/release/libr3_row_disposition.py", "tools/tests/release/fixtures/libr3_row_disposition.json"}
        want |= {"tools/tests/release/shipped_graph_selections.py", "tools/tests/release/fixtures/shipped_graph_selections.json", "tools/tests/release/fixtures/shipped_helper_selections.json", "tools/tests/release/fixtures/libr3d_bc_own_rows.json",
                 "tools/tests/release/own_rows_output_compare.py", "tools/tests/release/fixtures/libr3d_bc_own_rows_expected.json"}
        want |= {f"tools/tests/release/fixtures/{p.name}" for p in (here / "fixtures").glob("libr4d_*.json")}
        for name in (".github/workflows/pr-ci.yml", ".github/workflows/radiance-build.yml"):
            text = (root / name).read_text(encoding="utf-8")
            if name.endswith("pr-ci.yml"):   # only the radiance check's block, not the other areas' filters
                text = text.split("- id: radiance", 1)[1].split("<<'PATTERNS'\n", 1)[1].split("PATTERNS\n", 1)[0]
            entries = {line.strip().lstrip("- ").strip("'") for line in text.splitlines()}
            self.assertEqual(sorted(want - entries), [], f"{name}: filter entries missing for the libr3d-bc built-plugin tests")
            ours = {e for e in entries if e.startswith("tools/tests/release/")}
            self.assertEqual(sorted(ours - want), [], f"{name}: filter lists release test files the libr3d-bc CTest run does not read")


def _usable(path):
    return bool(path) and Path(path).is_file()


@unittest.skipUnless(REQUIRE or (_usable(SO) and _usable(REF)), "needs BC_LIBR3D_BC_SO and BC_REFERENCE_SO (the built libr3d-bc.so and libr3.so of the same pin)")
class ReferenceRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for var in ("RADIANCE_R4D_CHAIN_SKIP", "R4D_ATTN_GQ_CHAIN"):
            assert var not in os.environ, f"{var} changes the reference registry's answers; unset it for the qualification run"
        assert _usable(SO), "BC_LIBR3D_BC_SO is not a built libr3d-bc.so"
        assert _usable(REF), "BC_REFERENCE_SO is not a built libr3.so"
        cls.bc, cls.ref = _load(SO), _load(REF)
        cls.bc_rows = {cls.bc.rad_kernel_at(i)[0].name.decode(): i for i in range(cls.bc.rad_kernel_count())}
        cls.ref_rows = {cls.ref.rad_kernel_at(i)[0].name.decode(): i for i in range(cls.ref.rad_kernel_count())}

    def test_rows_without_a_twin_are_exactly_the_listed_ones(self):
        alone = {n for n in self.bc_rows if twin_name(n) not in self.ref_rows}
        self.assertEqual(alone, NO_TWIN)

    def test_every_twin_pair_is_equal_except_the_listed_deviations(self):
        found = {}
        for name, i in self.bc_rows.items():
            twin = twin_name(name)
            if twin not in self.ref_rows:
                continue
            a, b = describe(self.bc, i), describe(self.ref, self.ref_rows[twin])
            for field in a:
                if a[field] != b[field]:
                    found[(name, field)] = (a[field], b[field])
        listed = set(DEVIATIONS)
        extra = sorted(set(found) - listed)
        gone = sorted(listed - set(found))
        self.assertEqual(extra, [], "rows differ from the libr3 row they replace (values: " + "; ".join(f"{k}: {found[k]}" for k in extra) + ")")
        self.assertEqual(gone, [], "a listed deviation no longer exists: remove it from DEVIATIONS")
        for (row, field), (mine, theirs, _why) in DEVIATIONS.items():
            if field == "constraints":
                got_mine, got_theirs = found[(row, field)]
                self.assertEqual(([c for c in got_mine if c not in got_theirs], [c for c in got_theirs if c not in got_mine]),
                                 (mine, theirs), f"{row}: the constraints that differ")
                self.assertEqual([c for c in got_mine if c in got_theirs], [c for c in got_theirs if c in got_mine],
                                 f"{row}: the shared constraints keep their order")
            else:
                self.assertEqual(found[(row, field)], (mine, theirs), f"{row}: {field}")

    def test_the_plugin_registers_exactly_the_expected_rows(self):
        self.assertEqual(len(self.bc_rows), self.bc.rad_kernel_count(), "a row name is registered twice")
        self.assertEqual(sorted(set(self.bc_rows) - EXPECTED_ROWS), [], "registered but not in EXPECTED_ROWS")
        self.assertEqual(sorted(EXPECTED_ROWS - set(self.bc_rows)), [], "in EXPECTED_ROWS but not registered")

if __name__ == "__main__":
    unittest.main()
