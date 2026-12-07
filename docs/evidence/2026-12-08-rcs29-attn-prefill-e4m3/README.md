# RCS29 S08b: E4M3 and opt-in prefill attention rows in libr3d-bc, dt16 conversion as a dispatcher

Model: none (build and asm comparison only; no shipped configuration selects these gqa-6 rows with libr3d-bc ahead of libr3 yet, see the S08a evidence; the served rehearsal is an S13 item)
A: libr3's build of r4d_attn_paged_h256_gqa6 against the current patched tree (<work-root>/sources/b28e32b507756a5c4ab93ecf96c613f0, upstream 63965a4e), gfx1100, with native/r4d_dt16.h.rw and r3_e4m3_f16.h
B: libr3d-bc's units/attn.hip: the same libr4d text through the shim, bc_attn_native.h, bc_gfx11_attn.h, the S08a launch-site blocks and shim/bc_attn_fp8_f16.h (dispatcher over the unchanged r4d_dt16.h)

Device code, 123 kernels each side (prefill, decode, chains; labels and cuid normalised): body 123 identical, descriptors 123 identical, metadata 123 identical. S08a's int8/bf16 kernels were identical and the E4M3-layout and decode kernels were not; the only cause was the dt16 rewrite, now supplied by the dispatcher.
Host code, 346 functions: 341 identical after normalising visibility and section names; the five others are module constructor, destructor, fat-binary wrapper, cuid and the inline settings accessor.
Rows: 12 (i8, fp8kv, fp8 qk8/pv8/qk8pv8, fp8v4 qk8/pv8/qk8pv8, k6v4 qk8/pv8/qk8pv8, bf16kv), 23 descriptor fields each equal to libr4d's after macro expansion, 12 mutation classes; built plugin: every row registered with its callbacks, no decode row exposed.
Gain of the direct conversion: RAD53 (docs/evidence/2026-11-15-rad53-fp8-prefill-attention), measured together with the O_KLATE drop that rad0051 carries: fp8 prefill kernel at 100k keys 25.4/53.5/119.6 ms to 10.2/20.3/55.7 ms (512/1024/2048 rows), fp8 TTFT at 100k -30.3 percent. The identical code carries it; no new A/B.
Exactness: the direct conversion equals the upstream route for every code; the NaN code S.1111.111 gives 0x7e00 | sign in both. bcg_e4m3_f16_test (all 256 codes, every packed pair, NaN exact bits) runs in the release suite.
