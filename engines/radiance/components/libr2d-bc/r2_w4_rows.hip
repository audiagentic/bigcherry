// libr2's W4NL64 E4M3 many-row moe_gemm_q row (gfx1030). The two row kernels were the remote-MoE helper's private ones, moved
// here unchanged: one block an (expert, column tile) that walks all of the expert's routed rows. The row adds the op's zero
// fill around them and takes libr4d's moe_gemm_w4a8 row's layout, relayout and scratch, so its stored weights are the same.
#include <atomic>
#include <cstdio>

#include "r2_w4_rows.h"

#include "r2_w4_rows_contract.h"
#include "../moe-remote/moe_w4_decode.h"
#include "rad_row_macros.h"

#include <hip/hip_runtime.h>

namespace r3_moe_gpu {

/* RAD46 output-owned-lane experiment. Host dispatch restricts this kernel to the validated W4
 * geometry; launches outside it go to libr2's grouped row. One thread owns one output column,
 * reusing its decoded weights over RB rows. Packed weights are loaded cooperatively along K,
 * then transposed in LDS so output lanes read adjacent columns. The padded column pitch avoids
 * the worst transpose bank conflicts. Activation and weight tiles are double-buffered.
 *
 * Arithmetic is the group-fold experiment's: two independently reset dot8 values form each
 * dot16, four dot16 values accumulate sequentially per 64 K, then two weighted groups fold
 * under one activation scale per 128 K. No cross-lane arithmetic and no final reduction.
 * This preserves group-fold's operation order; it does not claim libr2 equivalence on all inputs. */
constexpr uint32_t kOutputLaneN = 128, kOutputLaneK = 128, kOutputLaneRB = 8;
template <bool TOKEN, uint32_t RB>
__global__ __launch_bounds__(128) void lane_moe_rows_w4_outputlane(
    const uint8_t* aq, const float* as, const int32_t* sorted, const int32_t* off, uint32_t top_k,
    void* const* code0, void* const* scale0, void* const* code1, void* const* scale1,
    uint32_t n0, uint32_t n1, uint32_t k0, uint32_t k1, uint32_t a_stride, uint32_t out_stride,
    uint16_t* out, uint32_t part_pitch) {
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
    static_assert(RB > 0 && RB <= 16, "output-lane row batch must fit the staging geometry");
    const uint32_t e = blockIdx.x, tid = threadIdx.x;
    const uint32_t rs = (uint32_t)off[e], re = (uint32_t)off[e + 1];
    if (rs >= re) return;
    const uint32_t cls = e & 1u, ix = e >> 1;
    const uint32_t N = cls ? n1 : n0, K = cls ? k1 : k0;
    const uint32_t n_base = blockIdx.y * kOutputLaneN, n = n_base + tid;
    if (n_base >= N) return;
    const uint8_t* codes = static_cast<const uint8_t*>(cls ? code1[ix] : code0[ix]);
    const uint8_t* scales = static_cast<const uint8_t*>(cls ? scale1[ix] : scale0[ix]);
    if (!codes || !scales) return;
    constexpr uint32_t words = kOutputLaneK / 8;
    __shared__ uint32_t weight[2][words][kOutputLaneN + 1];
    __shared__ uint4 activation[2][RB][words];
    __shared__ float activation_scale[2][RB];
    __shared__ uint32_t arow[RB];
    __shared__ float lut[16];
    if (tid < 16) lut[tid] = kGemvW4nl[tid];
    auto pack = [](_Float16 x, _Float16 y) {
        return (uint32_t)__builtin_bit_cast(uint16_t, x) |
               ((uint32_t)__builtin_bit_cast(uint16_t, y) << 16);
    };
    auto decode = [&](uint32_t w) {
        // Packed dword order: low nibbles are K0..3, high nibbles are K4..7.
        return make_uint4(
            pack((_Float16)lut[w & 15u], (_Float16)lut[(w >> 8) & 15u]),
            pack((_Float16)lut[(w >> 16) & 15u], (_Float16)lut[(w >> 24) & 15u]),
            pack((_Float16)lut[(w >> 4) & 15u], (_Float16)lut[(w >> 12) & 15u]),
            pack((_Float16)lut[(w >> 20) & 15u], (_Float16)lut[(w >> 28) & 15u]));
    };
    auto dot8 = [](uint4 x, uint4 w) {
        float s = 0.0f;
        asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(s) : "v"(x.x), "v"(w.x));
        asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(s) : "v"(x.y), "v"(w.y));
        asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(s) : "v"(x.z), "v"(w.z));
        asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(s) : "v"(x.w), "v"(w.w));
        return s;
    };
    for (uint32_t r0 = rs; r0 < re; r0 += RB) {
        const uint32_t nr = re - r0 < RB ? re - r0 : RB;
        if (tid < nr) arow[tid] = TOKEN ? (uint32_t)sorted[r0 + tid] / top_k : r0 + tid;
        float acc[RB];
#pragma unroll
        for (uint32_t r = 0; r < RB; ++r) acc[r] = 0.0f;
        uint32_t prefetched[words];
        uint16_t prefetched_scales;
        auto fetch = [&](uint32_t kc) {
            // A half wave reads sixteen consecutive packed words from one output row.
#pragma unroll
            for (uint32_t p = 0; p < words; ++p) {
                const uint32_t i = tid + p * kOutputLaneN, col = i / words, kw = i % words;
                const uint32_t wn = n_base + col;
                prefetched[p] = wn < N ? reinterpret_cast<const uint32_t*>(
                    codes + (uint64_t)wn * (K / 2u))[kc / 8u + kw] : 0u;
            }
            // Both 64-K scales of this thread's column, already in K order.
            prefetched_scales = n < N ? reinterpret_cast<const uint16_t*>(
                scales + (uint64_t)n * (K / 64u))[kc / kOutputLaneK] : (uint16_t)0;
        };
        auto stage = [&](uint32_t kc, uint32_t buf) {
#pragma unroll
            for (uint32_t p = 0; p < words; ++p) {
                const uint32_t i = tid + p * kOutputLaneN;
                weight[buf][i % words][i / words] = prefetched[p];
            }
            if (tid < nr)
                activation_scale[buf][tid] = as[(uint64_t)arow[tid] * (a_stride / 128u) + kc / 128u];
            for (uint32_t i = tid; i < RB * (kOutputLaneK / 16u); i += kOutputLaneN) {
                const uint32_t r = i / (kOutputLaneK / 16u), p16 = i % (kOutputLaneK / 16u);
                if (r >= nr) continue;
                const uint4 q = *reinterpret_cast<const uint4*>(
                    aq + (uint64_t)arow[r] * a_stride + kc + 16u * p16);
                const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
                uint32_t hw[8];
#pragma unroll
                for (uint32_t j = 0; j < 4; ++j) {
                    hw[2 * j] = pack((_Float16)gemv_e4m3(qw[j] & 255u),
                                     (_Float16)gemv_e4m3((qw[j] >> 8) & 255u));
                    hw[2 * j + 1] = pack((_Float16)gemv_e4m3((qw[j] >> 16) & 255u),
                                         (_Float16)gemv_e4m3(qw[j] >> 24));
                }
                activation[buf][r][2 * p16] = make_uint4(hw[0], hw[1], hw[2], hw[3]);
                activation[buf][r][2 * p16 + 1] = make_uint4(hw[4], hw[5], hw[6], hw[7]);
            }
        };
        fetch(0);
        __syncthreads(); // row map, LUT, and the preceding row batch's shared reads
        stage(0, 0);
        __syncthreads();
        uint32_t cur = 0;
        // Deliberately leave K rolled; each chunk's two groups/four partials are fixed-size.
        for (uint32_t kc = 0; kc < K; kc += kOutputLaneK, cur ^= 1u) {
            const uint16_t ws = prefetched_scales;
            const float ws0 = gemv_e4m3(ws & 255u) * 0x1p-13f;
            const float ws1 = gemv_e4m3(ws >> 8) * 0x1p-13f;
            if (kc + kOutputLaneK < K) fetch(kc + kOutputLaneK);
            float first_weighted[RB];
#pragma unroll
            for (uint32_t group = 0; group < 2; ++group) {
                float raw[RB];
#pragma unroll
                for (uint32_t pair = 0; pair < 4; ++pair) {
                    const uint32_t kw = group * 8u + pair * 2u;
                    const uint4 w0 = decode(weight[cur][kw][tid]);
                    const uint4 w1 = decode(weight[cur][kw + 1u][tid]);
#pragma unroll
                    for (uint32_t r = 0; r < RB; ++r) {
                        if (r >= nr) continue;
                        const float lo = dot8(activation[cur][r][kw], w0);
                        const float hi = dot8(activation[cur][r][kw + 1u], w1);
                        const float partial = lo + hi;
                        if (pair == 0) raw[r] = partial;
                        else raw[r] += partial;
                    }
                }
#pragma unroll
                for (uint32_t r = 0; r < RB; ++r) {
                    if (r >= nr) continue;
                    if (group == 0) first_weighted[r] = raw[r] * ws0;
                    else {
                        const float second_weighted = raw[r] * ws1;
                        const float folded = first_weighted[r] + second_weighted;
                        acc[r] += folded * activation_scale[cur][r];
                    }
                }
            }
            if (kc + kOutputLaneK < K) stage(kc + kOutputLaneK, cur ^ 1u);
            __syncthreads();
        }
        if (n < N) {
            const uint32_t col = TOKEN && part_pitch && n >= N / 2 ? n - N / 2 + part_pitch : n;
#pragma unroll
            for (uint32_t r = 0; r < RB; ++r) {
                if (r >= nr) continue;
                uint32_t u = __float_as_uint(acc[r]);
                u += 0x7fffu + ((u >> 16) & 1u);
                out[(uint64_t)(r0 + r) * out_stride + col] = (uint16_t)(u >> 16);
            }
        }
    }
}

/* RAD46 quad-DPP experiment: four adjacent lanes own one output column. Each
 * computes one dot16 in a K64 group. Only quad lane zero's ordered DPP fold is
 * used; other lanes must remain active as DPP sources, including padded rows.
 * Dot8 resets, dot16 additions, K64 ordering and the K128 scale fold match the
 * output-lane experiment. This is not a claim of universal libr2 equivalence.
 * Host dispatch admits only complete K128 groups and complete N32 tiles. */
constexpr uint32_t kQuadDppN = 32, kQuadDppRB = 16;
// RAD49 (TK01/TK02): W4 levels decode with the register byte-permute decoder (w4nl_to_h2x2, the GEMV's) -- the exact f16
// bits of the same levels in the same element order as the former LDS table -- and each quad broadcast is folded into its
// add (v_add_f32_dpp): the same operands in swapped order, exact for an fp32 add. Bit-identical to the RAD46 form on 40
// captured tail requests (runs/rad49-tail-quadopt), 9% less GEMM time on gfx1030.
template <bool TOKEN, uint32_t RB>
__global__ __launch_bounds__(128) void lane_moe_rows_w4_quaddpp(
    const uint8_t* aq, const float* as, const int32_t* sorted, const int32_t* off, uint32_t top_k,
    void* const* code0, void* const* scale0, void* const* code1, void* const* scale1,
    uint32_t n0, uint32_t n1, uint32_t k0, uint32_t k1, uint32_t a_stride, uint32_t out_stride,
    uint16_t* out, uint32_t part_pitch) {
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
    static_assert(RB > 0 && RB <= 16, "quad-DPP row batch exceeds staging geometry");
    const uint32_t e = blockIdx.x, tid = threadIdx.x, qlane = tid & 3u;
    const uint32_t rs = (uint32_t)off[e], re = (uint32_t)off[e + 1];
    if (rs >= re) return;
    const uint32_t cls = e & 1u, ix = e >> 1;
    const uint32_t N = cls ? n1 : n0, K = cls ? k1 : k0;
    const uint32_t n_base = blockIdx.y * kQuadDppN, n = n_base + tid / 4u;
    if (n_base >= N) return;
    const uint8_t* codes = static_cast<const uint8_t*>(cls ? code1[ix] : code0[ix]);
    const uint8_t* scales = static_cast<const uint8_t*>(cls ? scale1[ix] : scale0[ix]);
    if (!codes || !scales) return;
    __shared__ uint4 activation[2][RB][16];
    __shared__ float activation_scale[2][RB];
    __shared__ uint32_t arow[RB];
    auto pack = [](_Float16 x, _Float16 y) {
        return (uint32_t)__builtin_bit_cast(uint16_t, x) |
               ((uint32_t)__builtin_bit_cast(uint16_t, y) << 16);
    };
    auto decode = [](uint32_t w) {
        h2v a01, a23, b01, b23;
        w4nl_to_h2x2(w & 0x0F0F0F0Fu, &a01, &a23);
        w4nl_to_h2x2((w >> 4) & 0x0F0F0F0Fu, &b01, &b23);
        return make_uint4(__builtin_bit_cast(uint32_t, a01), __builtin_bit_cast(uint32_t, a23),
                          __builtin_bit_cast(uint32_t, b01), __builtin_bit_cast(uint32_t, b23));
    };
    auto dot8 = [](uint4 x, uint4 w) {
        float s = 0.0f;
        asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(s) : "v"(x.x), "v"(w.x));
        asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(s) : "v"(x.y), "v"(w.y));
        asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(s) : "v"(x.z), "v"(w.z));
        asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(s) : "v"(x.w), "v"(w.w));
        return s;
    };
    auto quad_sum = [](float partial) {
        // One asm block keeps each DPP add next to its source; LLVM cannot hoist broadcasts across next-tile staging. Lane q
        // sums partial[q] + partial[1], + partial[2], + partial[3] in that order (the DPP operand is src0, the running sum
        // src1: fp32 add is commutative, so the order of operations matches the former mov+add form bit for bit). The
        // early-clobber keeps the sum off the source register. All four source lanes stay active.
        float sum;
        asm("v_add_f32_dpp %0, %1, %1 quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp %0, %1, %0 quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp %0, %1, %0 quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf"
            : "=&v"(sum) : "v"(partial));
        return sum;
    };
    for (uint32_t r0 = rs; r0 < re; r0 += RB) {
        const uint32_t nr = re - r0 < RB ? re - r0 : RB;
        if (tid < RB)
            arow[tid] = tid < nr ? (TOKEN ? (uint32_t)sorted[r0 + tid] / top_k : r0 + tid) : 0u;
        float acc[RB];
#pragma unroll
        for (uint32_t r = 0; r < RB; ++r) acc[r] = 0.0f;
        uint2 prefetched[2];
        uint16_t prefetched_scales;
        auto fetch = [&](uint32_t kc) {
#pragma unroll
            for (uint32_t group = 0; group < 2; ++group)
                prefetched[group] = *reinterpret_cast<const uint2*>(
                    codes + (uint64_t)n * (K / 2u) + kc / 2u + group * 32u + qlane * 8u);
            prefetched_scales = reinterpret_cast<const uint16_t*>(
                scales + (uint64_t)n * (K / 64u))[kc / 128u];
        };
        auto stage = [&](uint32_t kc, uint32_t buf) {
            if (tid < RB)
                activation_scale[buf][tid] = tid < nr ?
                    as[(uint64_t)arow[tid] * (a_stride / 128u) + kc / 128u] : 0.0f;
            for (uint32_t i = tid; i < RB * 8u; i += 128u) {
                const uint32_t r = i / 8u, p16 = i % 8u;
                // Zero every invalid row, so the hot arithmetic has no row predicates.
                const uint4 q = r < nr ? *reinterpret_cast<const uint4*>(
                    aq + (uint64_t)arow[r] * a_stride + kc + p16 * 16u) : make_uint4(0, 0, 0, 0);
                const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
                uint32_t hw[8];
#pragma unroll
                for (uint32_t j = 0; j < 4; ++j) {
                    // RAD49 TK04: exact E4M3 -> fp16, two codes a lane op. The seven magnitude bits placed as an fp16 exponent
                    // and mantissa read as 2^(e-15)(1+m/8) (the denormal m/8 2^-14 for e = 0); times 2^8 both are the code's
                    // value (bias 7, subnormal m 2^-9), and the sign moves to bit 15. All 256 codes match gemv_e4m3 bit for bit.
                    // Relies on fp16 denormal inputs being preserved by v_pk_mul_f16 (the AMDGPU default; the codes 1..7 pass through
                    // an fp16 denormal), and matches this file's gemv_e4m3 reading of 0x7F/0xFF as finite values, not other E4M3
                    // encodings' NaN codes. Repeat the 256-code check before reusing it on another architecture or FP mode.
                    const uint32_t t01 = (qw[j] & 0xFFu) | ((qw[j] << 8) & 0x00FF0000u);
                    const uint32_t t23 = ((qw[j] >> 16) & 0xFFu) | ((qw[j] >> 8) & 0x00FF0000u);
                    const h2v k256 = {(_Float16)256.0f, (_Float16)256.0f};
                    const uint32_t b01 = ((t01 & 0x007F007Fu) << 7) | ((t01 & 0x00800080u) << 8);
                    const uint32_t b23 = ((t23 & 0x007F007Fu) << 7) | ((t23 & 0x00800080u) << 8);
                    hw[2 * j] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2v, b01) * k256);
                    hw[2 * j + 1] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2v, b23) * k256);
                }
                activation[buf][r][2 * p16] = make_uint4(hw[0], hw[1], hw[2], hw[3]);
                activation[buf][r][2 * p16 + 1] = make_uint4(hw[4], hw[5], hw[6], hw[7]);
            }
        };
        fetch(0);
        __syncthreads();
        stage(0, 0);
        __syncthreads();
        uint32_t cur = 0;
        for (uint32_t kc = 0; kc < K; kc += 128u, cur ^= 1u) {
            const uint2 current[2] = {prefetched[0], prefetched[1]};
            const uint16_t ws = prefetched_scales;
            const float ws0 = gemv_e4m3(ws & 255u) * 0x1p-13f;
            const float ws1 = gemv_e4m3(ws >> 8) * 0x1p-13f;
            if (kc + 128u < K) fetch(kc + 128u);
            float first_weighted[RB];
#pragma unroll
            for (uint32_t group = 0; group < 2; ++group) {
                const uint4 w0 = decode(current[group].x), w1 = decode(current[group].y);
                const uint32_t kw = group * 8u + qlane * 2u;
#pragma unroll
                for (uint32_t r = 0; r < RB; ++r) {
                    const float lo = dot8(activation[cur][r][kw], w0);
                    const float hi = dot8(activation[cur][r][kw + 1u], w1);
                    const float raw = quad_sum(lo + hi);
                    if (group == 0) first_weighted[r] = raw * ws0;
                    else {
                        const float second_weighted = raw * ws1;
                        const float folded = first_weighted[r] + second_weighted;
                        acc[r] += folded * activation_scale[cur][r];
                    }
                }
            }
            if (kc + 128u < K) stage(kc + 128u, cur ^ 1u);
            __syncthreads();
        }
        if (qlane == 0) {
            const uint32_t col = TOKEN && part_pitch && n >= N / 2 ? n - N / 2 + part_pitch : n;
#pragma unroll
            for (uint32_t r = 0; r < RB; ++r) {
                if (r >= nr) continue;
                uint32_t u = __float_as_uint(acc[r]);
                u += 0x7fffu + ((u >> 16) & 1u);
                out[(uint64_t)(r0 + r) * out_stride + col] = (uint16_t)(u >> 16);
            }
        }
    }
}

/* The op's zero rows around the two kernels, which write only the routed rows' own class columns: every column of a row past
 * off[n_expert] (a dropped slot), and in a routed row of the narrower class the columns after each part's. A block takes
 * kZeroRows rows: most rows have nothing to zero, and a block a row costs 1% of the GEMM in dispatch. */
/* The streaming small-M form (RUM26 S3a), the helper's lane_moe_gemv_w4h2 moved here with its arithmetic unchanged: the same operands and
 * stored weights as the row kernels below, one block a (routed row, 64 outputs), so its output is bit for bit the helper's. */
/* E4M3 to f32 without a branch (RAD14): the seven magnitude bits placed in the float's exponent and mantissa fields read as 2^(e-127) (1+m/8) for a
 * normal code and as the denormal (m/8) 2^-126 for e = 0; times 2^120 both become the code's value (bias 7, subnormal m 2^-9). The sign moves to bit 31. */
__device__ __forceinline__ float w4_gemv_e4m3_fast(uint32_t b) {
    return __uint_as_float(((b << 20) & 0x07F00000u) | ((b << 24) & 0x80000000u)) * 0x1p120f;
}
constexpr uint32_t kRowsGemvTile = 64;        /* outputs a block */
/* PACKED-FP16 W4 DECODE GEMV (RAD14, Flash-Next). lane_moe_gemv<TOKEN> rebuilt: one block a (routed
 * row, 64 outputs), one wave an output, sixteen-byte weight loads (32 codes) four in flight a lane, and the dot product on v_dot2_f32_f16.
 * A nonlinear level (1.125 .. 22) and an E4M3 activation are both exact in f16 and so is their product, so nothing rounds before the f32
 * accumulation; the per-64 E4M3 weight scale (times 2^-13) and the activation's per-128 scale are applied to each 32-element partial sum.
 * The level lookup is two byte permutes over the f16 table held in registers, not a per-lane load from a constant table.
 * The weight layout is the relayout's (moew4_permute): in a dword, byte b holds element b in its low nibble and element b+4 in its high
 * nibble, so a dword is elements 0..7 and the low nibbles are 0..3. The activation row is staged as f16 in element order, so a dword's
 * eight activations are one sixteen-byte LDS read. K must be a multiple of 64. */
template <bool TOKEN>
__global__ __launch_bounds__(256) void lane_moe_rows_w4_gemv(
    const uint8_t* aq, const float* as, const int32_t* sorted, const int32_t* off, uint32_t top_k,
    void* const* code0, void* const* scale0, void* const* code1, void* const* scale1,
    uint32_t n0, uint32_t n1, uint32_t k0, uint32_t k1, uint32_t a_stride, uint32_t out_stride, uint16_t* out,
    uint32_t part_pitch, uint32_t n_expert) {
    const uint32_t r = blockIdx.x;
    if (r >= (uint32_t)off[n_expert]) return;
    extern __shared__ __align__(16) unsigned char gemv_lds[];
    __shared__ uint32_t sh_e;
    if (threadIdx.x == 0) {
        uint32_t lo = 0, hi = n_expert;
        while (hi - lo > 1) { const uint32_t mid = (lo + hi) / 2; if ((uint32_t)off[mid] <= r) lo = mid; else hi = mid; }
        sh_e = lo;
    }
    __syncthreads();
    const uint32_t e = sh_e, cls = e & 1u, ix = e >> 1;
    const uint32_t N = cls ? n1 : n0, K = cls ? k1 : k0;
    const uint32_t n_base = blockIdx.y * kRowsGemvTile;
    if (n_base >= N || (K & 63u)) return;
    uint16_t* a = reinterpret_cast<uint16_t*>(gemv_lds);
    float* asc = reinterpret_cast<float*>(gemv_lds + (uint64_t)K * sizeof(uint16_t));
    const uint32_t arow = TOKEN ? (uint32_t)sorted[r] / top_k : r;
    const uint8_t* ar = aq + (uint64_t)arow * a_stride;
    const float* asr = as + (uint64_t)arow * (a_stride / 128u);
    for (uint32_t k = threadIdx.x; k < K; k += blockDim.x) {
        const uint32_t h = (((uint32_t)ar[k] & 0x7Fu) << 7) | (((uint32_t)ar[k] & 0x80u) << 8);
        a[k] = __builtin_bit_cast(uint16_t, (_Float16)(__builtin_bit_cast(_Float16, (uint16_t)h) * (_Float16)256.0f));
    }
    for (uint32_t g = threadIdx.x; g < K / 128u; g += blockDim.x) asc[g] = asr[g];
    __syncthreads();

    const uint8_t* codes = static_cast<const uint8_t*>(cls ? code1[ix] : code0[ix]);
    const uint8_t* scales = static_cast<const uint8_t*>(cls ? scale1[ix] : scale0[ix]);
    if (!codes || !scales) return;
    const uint32_t lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize, waves = blockDim.x / warpSize;
    const uint32_t k32 = K / 32u;                 /* sixteen-byte groups of 32 codes in a row */
    constexpr uint32_t U = 4;
    const uint4* a4 = reinterpret_cast<const uint4*>(a);   /* eight f16 activations a uint4 */
    for (uint32_t j = wave; j < kRowsGemvTile; j += waves) {
        const uint32_t n = n_base + j;
        if (n >= N) break;
        const uint4* crow = reinterpret_cast<const uint4*>(codes + (uint64_t)n * (K / 2u));
        const uint8_t* srow = scales + (uint64_t)n * (K / 64u);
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
                acc += part * (w4_gemv_e4m3_fast(srow[(32u * d) / 64u]) * asc[(32u * d) / 128u]);
            }
        }
        for (uint32_t o = warpSize / 2; o; o >>= 1) acc += __shfl_down(acc, o);
        if (lane == 0) {
            uint32_t u = __float_as_uint(acc * 0x1p-13f);
            u += 0x7fffu + ((u >> 16) & 1u);
            const uint32_t col = TOKEN && part_pitch && n >= N / 2 ? n - N / 2 + part_pitch : n;
            out[(uint64_t)r * out_stride + col] = (uint16_t)(u >> 16);
        }
    }
}

constexpr uint32_t kZeroRows = 16;

__global__ __launch_bounds__(256) void r2_w4_zero_fill(const int32_t* off, uint32_t n_expert, uint32_t n0, uint32_t n1,
                                                       uint32_t parts, uint32_t out_stride, uint32_t out_rows, uint16_t* out) {
    const uint32_t nmax = n0 > n1 ? n0 : n1, routed = (uint32_t)off[n_expert];
    const uint32_t first = blockIdx.x * kZeroRows, end = first + kZeroRows < out_rows ? first + kZeroRows : out_rows;
    for (uint32_t r = first; r < end; ++r) {
        uint32_t pitch = nmax, from = 0u;   /* zero [p * pitch + from, (p + 1) * pitch) of every part p */
        if (r < routed) {
            if (n0 == n1) continue;
            uint32_t lo = 0, hi = n_expert;
            while (hi - lo > 1u) {
                const uint32_t mid = (lo + hi) / 2u;
                if ((uint32_t)off[mid] <= r) lo = mid; else hi = mid;
            }
            pitch = nmax / parts;
            from = ((lo & 1u) ? n1 : n0) / parts;
        }
        uint16_t* row = out + (uint64_t)r * out_stride;
        for (uint32_t base = from; base < nmax; base += pitch)
            for (uint32_t col = base + threadIdx.x; col < base + pitch - from; col += blockDim.x) row[col] = 0u;
    }
}

}  // namespace r3_moe_gpu

namespace r2_w4 {

namespace {

const RadKernelInfo* grouped = nullptr;   /* libr4d's moe_gemm_w4a8: what this row does not take goes to it */

template <bool TOKEN>
void launch_rows(const RadArgs* a, const Geometry& g, hipStream_t stream) {
    using namespace r3_moe_gpu;
    const RadTensor* t = a->t;
    const uint32_t experts = (uint32_t)g.n_expert, nmax = (uint32_t)g.Nmax;
    const uint32_t part_pitch = g.parts == kGuParts ? nmax / kGuParts : 0u;
    auto run = [&](auto kernel, uint32_t tile, uint32_t block) {
        hipLaunchKernelGGL(kernel, dim3(experts, nmax / tile), dim3(block), 0, stream,
                           static_cast<const uint8_t*>(t[0].data), static_cast<const float*>(t[1].data),
                           static_cast<const int32_t*>(t[4].data), static_cast<const int32_t*>(t[5].data),
                           (uint32_t)g.top_k,
                           static_cast<void* const*>(t[2].data), static_cast<void* const*>(t[3].data),
                           static_cast<void* const*>(t[6].data), static_cast<void* const*>(t[7].data),
                           (uint32_t)g.N, (uint32_t)g.N_odd, (uint32_t)g.K, (uint32_t)g.K_odd,
                           (uint32_t)g.a_pitch, (uint32_t)g.y_pitch, static_cast<uint16_t*>(t[8].data), part_pitch);
    };
    if (g.form == W4Form::Gemv) {
        hipLaunchKernelGGL(lane_moe_rows_w4_gemv<TOKEN>, dim3((uint32_t)g.y_rows, (nmax + kRowsGemvTile - 1) / kRowsGemvTile), dim3(256),
                           (uint32_t)gemv_lds_bytes(g.Kmax), stream,
                           static_cast<const uint8_t*>(t[0].data), static_cast<const float*>(t[1].data),
                           static_cast<const int32_t*>(t[4].data), static_cast<const int32_t*>(t[5].data), (uint32_t)g.top_k,
                           static_cast<void* const*>(t[2].data), static_cast<void* const*>(t[3].data),
                           static_cast<void* const*>(t[6].data), static_cast<void* const*>(t[7].data),
                           (uint32_t)g.N, (uint32_t)g.N_odd, (uint32_t)g.K, (uint32_t)g.K_odd,
                           (uint32_t)g.a_pitch, (uint32_t)g.y_pitch, static_cast<uint16_t*>(t[8].data), part_pitch,
                           (uint32_t)g.n_expert);
    } else if (g.form == W4Form::OutputLane)
        run(lane_moe_rows_w4_outputlane<TOKEN, kOutputLaneRB>, kOutputLaneN, kOutputLaneN);
    else
        run(lane_moe_rows_w4_quaddpp<TOKEN, kQuadDppRB>, kQuadDppN, 128u);
}

}  // namespace

bool takes(const RadArgs* a, Geometry* g) {
    if (validate(a, g) != RAD_OK) return false;
    /* the kernels read the weights through pointer tables and the activation's scales at the activation's own pitch */
    for (int i : {2, 3, 6, 7})
        if (a->t[i].stride[0] != 0) return false;
    const RadTensor& as = a->t[1];
    return as.stride[as.rank - 2] * kGroup == g->a_pitch;
}

int launch(const RadArgs* a, RadStream stream) {
    Geometry g;
    if (!takes(a, &g)) {
        static std::atomic_flag told = ATOMIC_FLAG_INIT;
        if (!told.test_and_set()) {
            Geometry why;
            std::fprintf(stderr, "libr2: %s: operand form not taken (validate=%d), using %s\n", kRowName,
                         validate(a, &why), grouped->name);
        }
        return grouped->launch(a, stream);
    }
    auto s = reinterpret_cast<hipStream_t>(stream);
    if (g.cls == W4Class::Gu) launch_rows<true>(a, g, s);
    else launch_rows<false>(a, g, s);
    hipLaunchKernelGGL(r3_moe_gpu::r2_w4_zero_fill, dim3(((uint32_t)g.y_rows + r3_moe_gpu::kZeroRows - 1) / r3_moe_gpu::kZeroRows), dim3(256), 0, s,
                       static_cast<const int32_t*>(a->t[5].data), (uint32_t)g.n_expert, (uint32_t)g.N, (uint32_t)g.N_odd,
                       (uint32_t)g.parts, (uint32_t)g.y_pitch, (uint32_t)g.y_rows, static_cast<uint16_t*>(a->t[8].data));
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

const RadKernelInfo* row(const RadKernelInfo* base) {
    grouped = base;
    static const RadConstraint constraints[] = {
        C_GE("M", 1), C_LE("M", kMaxM), C_DIV("N", kNDiv), C_DIV("K", kKDiv), C_GE("n_expert", 1),
        C_LE("n_expert", kMaxExpert), C_GE("top_k", 1), C_LE("top_k", kMaxTopK), C_EQ("group", kGroup),
        C_IN("dtype", "w4nl64a8h"),
    };
    static RadKernelInfo info;
    info = *base;
    info.name = kRowName;
    info.computes = "w4nl64a8h many-row prefill: one block an (expert, column tile) over all of its routed rows";
    info.shape = "N a multiple of 256, K of 128, group 128, M <= 4096; other operand forms go to moe_gemm_w4a8";
    info.dtypes = "w4nl64a8h";
    info.priority = base->priority + 1;
    info.constraints = constraints;
    info.n_constraints = (int)(sizeof constraints / sizeof constraints[0]);
    info.launch = launch;
    return &info;
}

}  // namespace r2_w4
