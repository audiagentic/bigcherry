# RCS29 S08a: paged-prefill attention rows (int8 and bf16 cache) in libr3d-bc

Model: none for the card-free proof. Served check (2026-12-08, Qwen4 IQR-V4 tp2, gpu0+gpu1, 5 starts): see 'Reach' below.
A: libr3's build of r4d_attn_paged_h256_gqa6 against the current patched tree (all managed patches of main applied), gfx1100, <work-root>/sources/b28e32b507756a5c4ab93ecf96c613f0 (upstream 63965a4e); libr3 configured with R3_TARGETS=gfx1100
B: libr3d-bc's units/attn.hip: the same libr4d text through the shim, bc_attn_native.h, bc_gfx11_attn.h and the six launch-site blocks of native/r4d_attn_paged_h256_gqa6.hip.rw

The tree used by earlier slices (e8722b29...) predates #2366 and #2370 and has no BC_LIBR3_NATIVE form in rad0051's headers; this slice's baseline is a fresh tree.

Device code, per kernel (123 kernels each, labels and cuid normalised):

| | identical | differ |
|---|---|---|
| bf16 cache prefill kernels (KVP 1, plain, native, split, split native) | all | 0 |
| int8 cache prefill kernels (the O_I8-bit instantiations, plain and native) | all | 0 |
| E4M3-layout prefill kernels (KVP 0 with a layout 0, 1 or 3) | 0 | all |
| decode kernels (S08b) | 0 | all |

The kernels that differ read E4M3 through fp8x8_to_16x4w, which libr3 rewrites (native/r4d_dt16.h.rw: direct E4M3 to f16 conversion, include of r3_e4m3_f16.h) and this component does not carry; the decode kernels differ for the same reason and because the decode half is S08b. Those rows (attn_prefill_h256_gqa6_fp8kv and the opt-in qk8/pv8 rows) are not registered here and stay served by libr3.

Host code (346 functions): 341 identical after normalising symbol visibility and section names (the plugin builds with hidden visibility and function sections); the other five are the module constructor, destructor, fat-binary wrapper, the cuid, and the settings accessor's inline instance. That includes every prefill_launch instantiation (both settings' launch variants, the split launch with its CHK() and prefill_combine() call, grid computation) and every entry point.

Exports: 11 rad_* symbols (nm -D), --no-undefined and the version script unchanged; the decode half's undefined calls (other decode units, r4d_cfg_split) are reachable only from unregistered rows and collected at link (--gc-sections), r4d_cfg_split is r4d_cfg.cpp.
Row table: 2 rows, concurrent 1, chain 0 (libr4d answers); all 23 descriptor fields equal libr4d's after macro expansion.
Option bit: O_R3NATIVE = 8388608 equals libr3's and collides with no other prefill option bit (the decode unit's O_V8 has the same value in its own option space).

## Reach (corrected)

Qwen4's attention rows (debug-graph of the arm with this change) are attn_prefill_h256_gqa8_bs4_i8 and attn_decode_h256_gqa8_bs4_i8, gqa 8, block size 4, served by libr3. None of this slice's rows (gqa 6, page 16) is selected on Qwen4, and no other shipped config lists libr3d-bc ahead of libr3 on a gqa-6 model, so the rows are reachable in no shipped configuration until the plugin order changes (RCS29 S13/S14). The served run (arms: main build, this change, this change with attn-native false, main again, this change again; 8 prompts x 48 tokens each) shows one text sha256 (2af374029209) in all five arms; it proves that the new plugin loads and the rows it did not move still serve, not the moved rows or the settings accessor. The accessor and rows are covered by the identical device and host code above and by the built-plugin test (tools/tests/release/test_attn_prefill_built_so.py); a served check of the rows follows when a configuration selects them.
