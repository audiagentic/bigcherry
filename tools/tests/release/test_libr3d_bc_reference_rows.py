"""RCS29: every row the BUILT libr3d-bc registers, held to fixtures/libr3d_bc_row_answers.json: operation, family, domain, priority, constraints and
tunables in order, capability bits, which callbacks are present, and the registry answers concurrent, chain and collective. The fixture was recorded from the
build that was compared row by row with libr3 before libr3 left the tree (tag rcs29-libr3-restore); re-record only for a deliberate change:

  BC_LIBR3D_BC_SO=<built libr3d-bc.so> python -m tools.tests.release.test_libr3d_bc_reference_rows --refresh

Needs BC_LIBR3D_BC_SO. libr3d-bc's CTest target sets it with BC_REQUIRE_BUILT=1, where a missing artifact is a failure; a source-only run skips. The registry also
reads RADIANCE_R4D_CHAIN_SKIP and R4D_ATTN_GQ_CHAIN, so those must be unset."""
import ctypes
import json
import os
import sys
import unittest
from pathlib import Path

from tools.tests.release.test_libr3d_bc_had_quant_rows import Constraint, Row

SO = os.environ.get("BC_LIBR3D_BC_SO")
REQUIRE = os.environ.get("BC_REQUIRE_BUILT") == "1"
ANSWERS = Path(__file__).parent / "fixtures" / "libr3d_bc_row_answers.json"

# Every row the plugin registers, by name: the "exactly these rows" gate. A row added to or dropped from libr3d-bc is an edit of this list in the same change.
EXPECTED_ROWS = frozenset({
    "gemm_nt_q_iq8r_halo_tiled_bc", "had_quant_act_fp8_bc", "hc_read_e4m3_bc", "logits_gemm_i8_bc", "gemm_i8a8_nt_m16_bc", "gemm_i8a8_multi_m16_bc", "gemm_i8a8_tiled_bc",
    "gemm_i8a8_row_bc", "gemm_iq8r_nt_m16_bc", "gemm_iq8r_tiled_bc", "gemm_i8a8_rb8_tiled_bc", "gemm_i8a8_rb32_tiled_bc", "gemm_fp8a8_nt_m16_bc", "gemm_fp8a8_tiled_bc",
    "moe_gemm_i8a8_bc", "moe_gemm_i8a8_mod4_bc", "moe_gemm_iqr_bc", "moe_gemm_iqr_mod4_bc", "moe_gemm_w4a8i8_bc", "moe_gemm_w4a8i8_mod4_bc", "moe_gemm_w4a8_bc", "gated_had_quant_fp8_bc", "gemm_mxfp4a8_decode_bc", "gemm_mxfp4a8_gemv_bc", "gemm_mxfp4a8_tiled_bc", "quant_act_fp8_bc", "rmsnorm_had_quant_i8g_bc",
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
    # RUM22: libr4d's DeepSeek rows (ds41_rows.cpp), under their "_bc" names.
    "ds41_attn_sparse_sink_d512_bf16_bc", "ds41_index_candidates_bc", "ds41_index_score_d128_bf16_bc", "ds41_index_topk_bc", "ds41_pack3x3_bf16_bc",
    "ds41_rope_rows_bf16_bc", "ds41_span_rows_bf16_bc", "ds41_vit_rope2d_bf16_bc", "embed_lookup_ggml_qk256_bc", "embed_lookup_ggml_qk32_bc",
    "embed_lookup_planes_bf16_bc", "entry_store_bf16_bc", "gemm_nt_ggml_qk256_gemv_bc", "gemm_nt_ggml_qk256_tiled_bc", "gemm_nt_ggml_qk32_gemv_bc",
    "gemm_nt_ggml_qk32_tiled_bc", "logits_gemm_ggml_qk256_gemv_bc", "logits_gemm_ggml_qk256_tiled_bc", "logits_gemm_ggml_qk32_gemv_bc", "logits_gemm_ggml_qk32_tiled_bc",
    "mhc_collapse_bf16_bc", "mhc_collapse_rmsnorm_bf16_bc", "mhc_mix_bf16_bc", "mhc_post_collapse_rmsnorm_bf16_bc", "moe_gemm_ggml_qk256_gemv_bc",
    "moe_gemm_ggml_qk256_tiled_bc", "moe_gemm_ggml_qk32_gemv_bc", "moe_gemm_ggml_qk32_tiled_bc", "quant_roundtrip_fp4_bf16_bc", "quant_roundtrip_fp8_bf16_bc",
    "rmsnorm_rope_roundtrip_fp4_bf16_bc", "rmsnorm_rope_roundtrip_fp8_bf16_bc", "rope_rows_roundtrip_fp4_bf16_bc", "rope_rows_roundtrip_fp8_bf16_bc", "router_scored_topk_f32_bc",
    "router_scored_topk_vl_f32_bc", "softmax_pool_bf16_bc", "stream_gate_add_bf16_bc", "token_map_i32_bc",
})
NO_TWIN = {"gemm_nt_q_iq8r_halo_tiled_bc"}
# A row whose libr3 row had another name (the disposition table maps rows to their libr3 names).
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
        reading = {p.stem for p in here.glob("test_*.py") if any(v in p.read_text(encoding="utf-8") for v in ("BC_LIBR3D_BC_SO", "BC_LIBR3D_BC_BUILD"))}
        self.assertEqual(sorted(reading - listed), [], "tests that read a built libr3d-bc but are not in bc_built_tests (CMakeLists.txt)")
        self.assertEqual(sorted(n for n in listed if not (here / (n + ".py")).is_file()), [], "listed test modules that do not exist")

    def test_the_path_filter_lists_exactly_the_files_the_ctest_run_reads(self):
        """The lane runs on the radiance path filter: every module in the CTest list, the runner, the shared helper and
        the fixtures must be filter entries, spelled out (no glob), so editing one triggers the gate."""
        here = Path(__file__).parent
        root = here.parents[2]
        cm = (root / "engines" / "radiance" / "components" / "libr3d-bc" / "CMakeLists.txt").read_text(encoding="utf-8")
        listed = cm.split("set(bc_built_tests")[1].split(")")[0].split()
        want = {f"tools/tests/release/{n}.py" for n in listed}
        want |= {"tools/tests/release/libr4d_rows.py", "tools/tests/release/run_libr3d_bc_built_plugin_tests.py", "tools/tests/release/built_rows.py"}
        want |= {"tools/tests/release/shipped_graph_selections.py", "tools/tests/release/fixtures/shipped_graph_selections.json", "tools/tests/release/fixtures/shipped_helper_selections.json", "tools/tests/release/fixtures/libr3d_bc_own_rows.json",
                 "tools/tests/release/own_rows_output_compare.py", "tools/tests/release/fixtures/libr3d_bc_own_rows_expected.json",
                 "tools/tests/release/fixtures/libr3d_bc_row_answers.json"}
        want |= {f"tools/tests/release/fixtures/{p.name}" for p in (here / "fixtures").glob("libr4d_*.json")}
        for name in (".github/workflows/pr-ci.yml", ".github/workflows/radiance-build.yml"):
            text = (root / name).read_text(encoding="utf-8")
            if name.endswith("pr-ci.yml"):   # only the radiance check's block, not the other areas' filters
                text = text.split("- id: radiance", 1)[1].split("<<'PATTERNS'\n", 1)[1].split("PATTERNS\n", 1)[0]
            entries = {line.strip().lstrip("- ").strip("'") for line in text.splitlines()}
            self.assertEqual(sorted(want - entries), [], f"{name}: filter entries missing for the libr3d-bc built-plugin tests")
            ours = {e for e in entries if e.startswith("tools/tests/release/")}
            self.assertEqual(sorted(ours - want), [], f"{name}: filter lists release test files the libr3d-bc CTest run does not read")


def answers(path):
    """{row name: its fields}, in JSON's own types."""
    lib = _load(path)
    rows = {lib.rad_kernel_at(i)[0].name.decode(): describe(lib, i) for i in range(lib.rad_kernel_count())}
    assert len(rows) == lib.rad_kernel_count(), "a row name is registered twice"
    return json.loads(json.dumps(rows, default=lambda b: b.decode()))


@unittest.skipUnless(REQUIRE or (SO and Path(SO).is_file()), "needs BC_LIBR3D_BC_SO (the built libr3d-bc.so)")
class PinnedRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for var in ("RADIANCE_R4D_CHAIN_SKIP", "R4D_ATTN_GQ_CHAIN"):
            assert var not in os.environ, f"{var} changes the registry's answers; unset it for the qualification run"
        assert SO and Path(SO).is_file(), "BC_LIBR3D_BC_SO is not a built libr3d-bc.so"
        cls.rows = answers(SO)

    def test_the_plugin_registers_exactly_the_expected_rows(self):
        self.assertEqual(sorted(set(self.rows) - EXPECTED_ROWS), [], "registered but not in EXPECTED_ROWS")
        self.assertEqual(sorted(EXPECTED_ROWS - set(self.rows)), [], "in EXPECTED_ROWS but not registered")

    def test_every_row_answers_as_pinned(self):
        pinned = json.loads(ANSWERS.read_text(encoding="utf-8"))
        self.assertEqual(sorted(self.rows), sorted(pinned))
        different = {f"{row}.{k}": (v, pinned[row].get(k)) for row, fields in self.rows.items() for k, v in fields.items() if pinned[row].get(k) != v}
        self.assertEqual(different, {}, "(built, pinned)")


if __name__ == "__main__":
    if sys.argv[1:] == ["--refresh"]:
        ANSWERS.write_text("{\n" + ",\n".join(f'"{n}": {json.dumps(r, sort_keys=True)}' for n, r in sorted(answers(SO).items())) + "\n}\n", encoding="utf-8")
        print(f"wrote {ANSWERS}")
    else:
        unittest.main()
