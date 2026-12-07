// The E4M3 to f16 conversion of the gfx11 attention kernels, as a dispatcher over libr4d's unchanged r4d_dt16.h (RCS29 S08b).
//
// libr4d's fp8x8_to_16x4w<D> widens eight E4M3 codes to four f16 (or bf16) fragment words through the f32 conversion builtin, which gfx11 lacks. For the f16
// instantiation (DT16<1>) every E4M3 value is exactly a binary16 value, so bcg_e4m3_f16.h converts the bits directly, two codes a dword, no branches
// (RAD53: the fp8 prefill kernel 25.4 -> 10.2 ms at 512 rows, 100k keys, together with the O_KLATE drop that rad0051 carries). The bf16 instantiation keeps
// the upstream body.
//
// Exactness: the direct form equals the upstream path for every code, including signed zeros and subnormals. The only code where two routes could differ
// is the NaN code S.1111.111: upstream gives the f32 qNaN 0x7fc00000 with the sign, v_cvt_pkrtz_f16_f32 turns it into f16 0x7e00 | sign, and the direct
// form gives 0x7e00 | sign too. tools/tests/release/test_attn_fp8_f16.py runs the exhaustive host test over all 256 codes and every packed pair,
// the NaN codes with exact bits.
//
// How it is wired: the upstream template is renamed out of the way while r4d_dt16.h is included, then the dispatcher takes its name. It must see the same
// r4d_dt16.h the unit includes (the build's r4d-src copy, reached through the include directory that holds r4d-src/), else #pragma once sees two files
// and every r4d_common.h function is defined twice. A moved header fails as 'file not found', the other copy as a redefinition, a renamed or re-signed
// upstream template as a collision or an unresolved call: all compile errors. The CMake configure step also checks that the unit includes r4d_dt16.h
// and that it defines the template.
#pragma once
#include <type_traits>

#define fp8x8_to_16x4w bcg_upstream_fp8x8_to_16x4w
#include "r4d-src/r4d_dt16.h"
#undef fp8x8_to_16x4w
#include "bcg_e4m3_f16.h"

template<class D>
__device__ __forceinline__ void fp8x8_to_16x4w(uint2 raw, uint32_t* w4) {
    if constexpr (std::is_same<D, DT16<1>>::value) r3_e4m3x8_to_f16x4w(raw.x, raw.y, w4);
    else bcg_upstream_fp8x8_to_16x4w<D>(raw, w4);
}
