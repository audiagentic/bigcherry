// RCS29 S08a: the two defines that switch libr4d's paged attention unit (r4d_attn_paged_h256_gqa6) to the gfx11 native form, in one place.
//
// Owner: patch rad0051_b16_kv_kernels, whose bc_b16_prefill_impl.h and bc_b16_decode_impl.h carry the native implementation behind
// BC_LIBR3_NATIVE and read the option bit O_R3NATIVE. A unit that includes this header compiles that implementation; the launch sites then
// choose between the native and the original instantiation (native/r4d_attn_paged_h256_gqa6.hip.rw, by the attn_native engine setting).
// Proposal for the patch: define both in rad0051's own header so every consumer shares one authority and this file goes.
//
// Included first by the unit's wrapper only (translation-unit local); libr3 defines BC_LIBR3_NATIVE for its whole component instead.
// O_R3NATIVE is an option bit beside libr4d's other O_ bits (tools/tests/release/test_attn_prefill_in_libr3d_bc.py checks it collides with none).
#pragma once

#define BC_LIBR3_NATIVE 1
#define O_R3NATIVE 8388608

// GLM11 order-preserving variants of the native form (see bc_b16_prefill_impl.h, R3ADD / R3KEY). They reuse two option bits that only the decode
// kernels read (O_KRAW, O_QLD); the prefill implementation never looks at them, and a variant bit is only ever set together with O_R3NATIVE.
#define O_R3ADD 16777216
#define O_R3KEY 134217728
#define O_R3PERM 268435456   // also O_KVREP, which the prefill implementation does not read
