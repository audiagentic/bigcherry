#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

// Shared Runner/native W4NL64 arithmetic. Inputs are rotated E4M3 codes,
// f32 scales per 128 K, row nibble weights and E4M3 scales per 64 K.
// FP16 is exact staging of those codes; it is not another activation quantizer.
namespace bc_w4nl {
using h2v = _Float16 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float e4m3(uint32_t b) {
    return __uint_as_float(((b << 20) & 0x07F00000u) | ((b << 24) & 0x80000000u)) * 0x1p120f;
}
__device__ __forceinline__ void w4nl_to_h2x2(uint32_t nib, h2v* p01, h2v* p23) {   /* four codes, one a byte (bits 0..3) */
    /* f16 of the levels 1.125 3.25 5.5 8 11 14 18 22: low bytes 80 80 80 00 80 00 80 80, high bytes 3C 42 45 48 49 4B 4C 4D */
    const uint32_t idx = nib & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(0x80800080u, 0x00808080u, idx);   /* selector s < 4 reads src1, 4..7 src0 */
    const uint32_t hi = __builtin_amdgcn_perm(0x4D4C4B49u, 0x4845423Cu, idx);
    const uint32_t sg = __builtin_amdgcn_perm(0u, nib & 0x08080808u, 0x010C000Cu) << 4;   /* sign bits 3 -> 15 and 31 */
    const uint32_t sg2 = __builtin_amdgcn_perm(0u, nib & 0x08080808u, 0x030C020Cu) << 4;
    *p01 = __builtin_bit_cast(h2v, __builtin_amdgcn_perm(hi, lo, 0x05010400u) | sg);
    *p23 = __builtin_bit_cast(h2v, __builtin_amdgcn_perm(hi, lo, 0x07030602u) | sg2);
}
__device__ __forceinline__ void rows(
    const uint8_t* aq, const float* as, const uint8_t* codes, const uint8_t* scales,
    uint16_t* out, unsigned char* gemv_lds, uint32_t r, uint32_t arow,
    uint32_t N, uint32_t K, uint32_t n_base, uint32_t a_stride, uint32_t as_stride,
    uint32_t code_stride, uint32_t scale_stride, uint32_t out_stride, uint32_t part_pitch) {
    uint16_t* a = reinterpret_cast<uint16_t*>(gemv_lds);
    float* asc = reinterpret_cast<float*>(gemv_lds + (uint64_t)K * sizeof(uint16_t));
    const uint8_t* ar = aq + (uint64_t)arow * a_stride;
    const float* asr = as + (uint64_t)arow * as_stride;
    for (uint32_t k = threadIdx.x; k < K; k += blockDim.x) {
        const uint32_t h = (((uint32_t)ar[k] & 0x7Fu) << 7) | (((uint32_t)ar[k] & 0x80u) << 8);
        a[k] = __builtin_bit_cast(uint16_t, (_Float16)(__builtin_bit_cast(_Float16, (uint16_t)h) * (_Float16)256.0f));
    }
    for (uint32_t g = threadIdx.x; g < K / 128u; g += blockDim.x) asc[g] = asr[g];
    __syncthreads();

    if (!codes || !scales) return;
    const uint32_t lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize, waves = blockDim.x / warpSize;
    const uint32_t k32 = K / 32u;                 /* sixteen-byte groups of 32 codes in a row */
    constexpr uint32_t U = 4;
    const uint4* a4 = reinterpret_cast<const uint4*>(a);   /* eight f16 activations a uint4 */
    for (uint32_t j = wave; j < 64u; j += waves) {
        const uint32_t n = n_base + j;
        if (n >= N) break;
        const uint4* crow = reinterpret_cast<const uint4*>(codes + (uint64_t)n * code_stride);
        const uint8_t* srow = scales + (uint64_t)n * scale_stride;
        float acc = 0.0f;
        for (uint32_t d0 = lane; d0 < k32; d0 += U * warpSize) {
            uint4 v[U];
#pragma unroll
            for (uint32_t u = 0; u < U; ++u) {
                const uint32_t d = d0 + u * warpSize;
                v[u] = d < k32 ? crow[d] : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (uint32_t u = 0; u < U; ++u) {
                const uint32_t d = d0 + u * warpSize;
                if (d >= k32) break;
                const uint32_t ws[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
                float part = 0.0f;
#pragma unroll
                for (uint32_t q = 0; q < 4; ++q) {        /* dword q: elements 32d + 8q .. +7 */
                    const uint4 x = a4[4u * d + q];       /* activations e0..e7 as four half2 */
                    h2v w01, w23, w45, w67;
                    w4nl_to_h2x2(ws[q] & 0x0F0F0F0Fu, &w01, &w23);
                    w4nl_to_h2x2((ws[q] >> 4) & 0x0F0F0F0Fu, &w45, &w67);
                    part = __builtin_amdgcn_fdot2(w01, __builtin_bit_cast(h2v, x.x), part, false);
                    part = __builtin_amdgcn_fdot2(w23, __builtin_bit_cast(h2v, x.y), part, false);
                    part = __builtin_amdgcn_fdot2(w45, __builtin_bit_cast(h2v, x.z), part, false);
                    part = __builtin_amdgcn_fdot2(w67, __builtin_bit_cast(h2v, x.w), part, false);
                }
                // The legacy HIP build contracts this update. Spell out FMA because
                // native providers compile with -ffp-contract=off.
                acc = __builtin_fmaf(part, e4m3(srow[(32u * d) / 64u]) * asc[(32u * d) / 128u], acc);
            }
        }
        for (uint32_t o = warpSize / 2; o; o >>= 1) acc += __shfl_down(acc, o);
        if (lane == 0) {
            uint32_t u = __float_as_uint(acc * 0x1p-13f);
            u += 0x7fffu + ((u >> 16) & 1u);
            const uint32_t col = part_pitch && n >= N / 2 ? n - N / 2 + part_pitch : n;
            out[(uint64_t)r * out_stride + col] = (uint16_t)(u >> 16);
        }
    }
}
}
