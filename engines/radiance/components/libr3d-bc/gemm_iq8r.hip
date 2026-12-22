// IQ8R gemm_nt_q on gfx1100 (GLM11): int8 A and int8 W with one scale per row per 256 of K, bf16 C, for 33 to 64 rows of A; every other shape goes to the
// int8 GEMM unit's launcher. Native gfx11: wave32, the iu8 16x16x16 WMMA over 16-byte rows, sums kept in the instruction's own accumulator layout across a
// scale group. The weight is read in the frag64 layout the row's layout hook writes (half of each 16-column row in a lane, the other half in lane ^ 16).
//
// A block owns 16 weight rows (output columns); its four waves take the K scale groups g = wave, wave + 4, ...; then wave j adds the four partial sums of
// token tile j in wave order and stores it. NT is the number of 16-row token tiles.
#include <hip/hip_runtime.h>

#include "r4d_emit.h"        // the launch helper every int8 row uses (host)
#include "r4d_quant_args.h"  // operand checks of the int8 GEMM family (host)

namespace {

typedef int   i2 __attribute__((ext_vector_type(2)));
typedef int   i4 __attribute__((ext_vector_type(4)));
typedef int   i8x __attribute__((ext_vector_type(8)));
typedef uint  u4 __attribute__((ext_vector_type(4)));
typedef uint  u4a8 __attribute__((ext_vector_type(4), aligned(8)));

constexpr uint32_t kWave = 32, kKW = 4, kGroup = 256, kUnitBytes = 2048, kLaneBytes = 32, kCliffWaves = 2048, kCliffWindow = 32;

__device__ __forceinline__ uint32_t other_half(uint32_t v) {   // the value lane ^ 16 holds
    return (uint32_t)__builtin_amdgcn_permlanex16((int)v, (int)v, 0x76543210u, 0xFEDCBA98u, false, false);
}

// A operand: this lane holds bytes 0-3 and 8-11 (lower half) or 4-7 and 12-15 (upper half) of its row; the WMMA takes all sixteen.
__device__ __forceinline__ i4 row_a(uint32_t lo, uint32_t hi_, bool upper) {
    const int from = (int)((((uint32_t)__builtin_amdgcn_mbcnt_lo(~0u, 0u)) ^ 16u) << 2);   // this exchange through the LDS permute unit
    const int p0 = __builtin_amdgcn_ds_bpermute(from, (int)lo), p1 = __builtin_amdgcn_ds_bpermute(from, (int)hi_);
    i4 r;
    r.x = upper ? p0 : (int)lo;
    r.y = upper ? (int)lo : p0;
    r.z = upper ? p1 : (int)hi_;
    r.w = upper ? (int)hi_ : p1;
    return r;
}

// B operands of one token tile for one 128-K unit: a lane loads the 16-byte rows of its half's steps (four loads, 32 bytes apart) and takes the other
// half's from lane ^ 16; each row is reordered to the k order row_a gives (0-3, 8-11, 4-7, 12-15).
__device__ __forceinline__ void rows_b(const u4 (&v)[4], bool upper, i4 (&b)[8]) {
#pragma unroll
    for (uint32_t p = 0; p < 4u; ++p) {
        const i4 own = { (int)v[p][0], (int)v[p][2], (int)v[p][1], (int)v[p][3] };
        const i4 oth = { (int)other_half(v[p][0]), (int)other_half(v[p][2]), (int)other_half(v[p][1]), (int)other_half(v[p][3]) };
        b[2 * p] = upper ? oth : own;
        b[2 * p + 1] = upper ? own : oth;
    }
}

// The accumulator's eight slots in row order of this lane's eight weight rows: slot j is row (lane >> 4) * 8 + j after this exchange.
__device__ __forceinline__ void by_row(i8x acc, bool upper, uint32_t (&out)[8]) {
    uint32_t got[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) got[i] = other_half((uint32_t)(upper ? acc[i] : acc[4 + i]));
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int h = e >> 1;
        out[e] = upper ? ((e & 1) ? (uint32_t)acc[4 + h] : got[h]) : ((e & 1) ? got[h] : (uint32_t)acc[h]);
    }
}

__device__ __forceinline__ void lds_fence_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Round to bf16, nearest even, as the upper half of the word.
__device__ __forceinline__ uint32_t bf16_hi(float f) {
    const uint32_t u = __float_as_uint(f);
    return u + 0x7fffu + ((u >> 16) & 1u);
}
__device__ __forceinline__ uint32_t bf16_pair(float lo, float hi_) { return __builtin_amdgcn_perm(bf16_hi(hi_), bf16_hi(lo), 0x07060302u); }

template <uint32_t NT>
__global__ __launch_bounds__(kKW * kWave) __attribute__((amdgpu_waves_per_eu(1, (NT == 3u ? 8 : 7))))
void bc_gemm_iq8r_kpar_kernel(const uint8_t* __restrict__ W, const uint16_t* __restrict__ Sw, const int8_t* __restrict__ A, const float* __restrict__ Sa,
                              uint16_t* __restrict__ C, uint32_t n, uint32_t k, uint32_t m, uint32_t a_ld, uint32_t sa_ld) {
    if (blockIdx.x >= (n >> 4)) return;   // cliff padding
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1u);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    const uint32_t col = lane & 15u, half = lane >> 4, rt = blockIdx.x, ngrp = k / kGroup;
    const bool upper = half != 0u;
    __shared__ float4 s_red[kKW - 1u][NT][2][kWave];

    uint32_t xoff[NT], xsoff[NT];   // token tile j is rows 16 j .. 16 j + 15; a column past m reads row m - 1
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
        const uint32_t tok = min(j * 16u + col, m - 1u);
        xoff[j] = tok * a_ld + half * 16u;
        xsoff[j] = tok * sa_ld * (uint32_t)sizeof(float);
    }
    // this block's weight rows: 2048 bytes a 128-K unit, two 1024-byte supertiles of 32 bytes a lane
    const uint8_t* const wbase = W + (size_t)rt * (k / 128u) * kUnitBytes + lane * kLaneBytes;
    const uint16_t* const swbase = Sw + (size_t)rt * ngrp * 16u;
    const uint32_t swoff = half * 8u * (uint32_t)sizeof(uint16_t);

    auto load_sw = [&](uint32_t g) { return *(const u4*)((const uint8_t*)(swbase + (size_t)g * 16u) + swoff); };
    auto load_sa = [&](uint32_t g, float (&s)[NT]) {
        const uint8_t* const at = (const uint8_t*)(Sa + g);
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) s[j] = *(const float*)(at + xsoff[j]);
    };
    auto load_b = [&](uint32_t j, uint32_t u, u4 (&v)[4]) {
        const uint8_t* const base = (const uint8_t*)A + (size_t)u * 128u + xoff[j];
#pragma unroll
        for (uint32_t p = 0; p < 4u; ++p) v[p] = *(const u4a8*)(base + p * 32u);
    };

    float out[NT][8];
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j)
#pragma unroll
        for (uint32_t t = 0; t < 8u; ++t) out[j][t] = 0.0f;

    u4 sw, sw_next;
    float sa[NT], sa_next[NT];
    if (wave < ngrp) {
        sw = load_sw(wave);
        load_sa(wave, sa);
    }
    for (uint32_t g = wave; g < ngrp; g += kKW) {
        i8x acc[NT];
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) acc[j] = i8x{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
        for (uint32_t h = 0; h < kGroup / 128u; ++h) {
            const uint32_t u = g * (kGroup / 128u) + h;
            u4 wa[4];   // the unit's weight bytes of this lane: two supertiles, two 16-byte loads each
#pragma unroll
            for (uint32_t s = 0; s < 2u; ++s) {
                const uint8_t* const src = wbase + (size_t)u * kUnitBytes + (size_t)s * (kUnitBytes / 2u);
                wa[2 * s] = __builtin_nontemporal_load((const u4*)src);
                wa[2 * s + 1] = __builtin_nontemporal_load((const u4*)(src + 16));
            }
            u4 bq[2][4];
            load_b(0u, u, bq[0]);
#pragma unroll
            for (uint32_t j = 0; j < NT; ++j) {
                if (j + 1u < NT) load_b(j + 1u, u, bq[(j + 1u) & 1u]);
                if (j == NT - 2u && h + 1u == kGroup / 128u && g + kKW < ngrp) {
                    sw_next = load_sw(g + kKW);
                    load_sa(g + kKW, sa_next);
                }
                i4 b[8];
                rows_b(bq[j & 1u], upper, b);
#pragma unroll
                for (uint32_t ks = 0; ks < 8u; ++ks) {
                    const uint32_t frag = ks & 3u;   // 8 bytes a k step, four steps a supertile: dwords (0,1) or (2,3) of one of its two loads
                    const u4& src = wa[((ks >> 2) << 1) + (frag >> 1)];
                    const uint32_t lo = (frag & 1u) ? src[2] : src[0], hi_ = (frag & 1u) ? src[3] : src[1];
                    acc[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, row_a(lo, hi_, upper), true, b[ks], acc[j], false);
                }
            }
        }
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) {
            uint32_t v[8];
            by_row(acc[j], upper, v);
#pragma unroll
            for (uint32_t t = 0; t < 4u; ++t) {
                out[j][2 * t] = __builtin_fmaf((float)(int)v[2 * t], __uint_as_float(sw[t] << 16) * sa[j], out[j][2 * t]);
                out[j][2 * t + 1] = __builtin_fmaf((float)(int)v[2 * t + 1], __uint_as_float(sw[t] & 0xFFFF0000u) * sa[j], out[j][2 * t + 1]);
            }
        }
        sw = sw_next;
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) sa[j] = sa_next[j];
    }

#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
        if (wave != j) {
            const uint32_t slot = (wave < j) ? wave : (wave - 1u);
            s_red[slot][j][0][lane] = make_float4(out[j][0], out[j][1], out[j][2], out[j][3]);
            s_red[slot][j][1][lane] = make_float4(out[j][4], out[j][5], out[j][6], out[j][7]);
        }
    }
    lds_fence_barrier();
    if (wave >= NT) return;
    float mine[8], sum[8];
#pragma unroll
    for (uint32_t t = 0; t < 8u; ++t) {
        mine[t] = out[0][t];
#pragma unroll
        for (uint32_t j = 1; j < NT; ++j)
            if (wave == j) mine[t] = out[j][t];
        sum[t] = 0.0f;
    }
#pragma unroll
    for (uint32_t w = 0; w < kKW; ++w) {   // ascending wave order
        float4 lo4, hi4;
        if (w == wave) {
            lo4 = make_float4(mine[0], mine[1], mine[2], mine[3]);
            hi4 = make_float4(mine[4], mine[5], mine[6], mine[7]);
        } else {
            const uint32_t slot = (w < wave) ? w : (w - 1u);
            lo4 = s_red[slot][wave][0][lane];
            hi4 = s_red[slot][wave][1][lane];
        }
        sum[0] += lo4.x; sum[1] += lo4.y; sum[2] += lo4.z; sum[3] += lo4.w;
        sum[4] += hi4.x; sum[5] += hi4.y; sum[6] += hi4.z; sum[7] += hi4.w;
    }
    const uint32_t tok = wave * 16u + col;
    if (tok < m)
        *(uint4*)(C + (size_t)tok * n + rt * 16u + half * 8u) =
            make_uint4(bf16_pair(sum[0], sum[1]), bf16_pair(sum[2], sum[3]), bf16_pair(sum[4], sum[5]), bf16_pair(sum[6], sum[7]));
}

// The block count to launch: past the next multiple of the card's wave slots' slow window (the int8 unit's rule), the kernel returning at once beyond `rows`.
uint32_t padded_blocks(uint32_t rows) {
    for (uint32_t i = 0, r = rows; i < 64u; ++i, ++r) {
        const uint64_t w = (uint64_t)r * kKW % kCliffWaves;
        if (w != 0 && w <= kCliffWaves - kCliffWindow) return r;
    }
    return rows;
}

}  // namespace

extern "C" int r4d_rad_gemm_i8a8_m16(const RadArgs* a, RadStream stream);

extern "C" int bc_rad_gemm_iq8r_m16(const RadArgs* a, RadStream stream) {
    I8GemmOps g;
    const int rc = i8_gemm_ops(a, &g);
    if (rc != RAD_OK) return rc;
    const bool mine = g.group == (long long)kGroup && g.M > 32 && g.M <= 64 && g.a->dtype == RAD_I8 && g.K % kGroup == 0 && g.K / kGroup >= kKW &&
                      g.N % 16 == 0 && (((uintptr_t)g.y->data) & 15u) == 0 && (((uintptr_t)g.a->data) & 7u) == 0 && (g.a_ld & 7) == 0;
    if (!mine) return r4d_rad_gemm_i8a8_m16(a, stream);
    const uint32_t blocks = padded_blocks((uint32_t)(g.N / 16));
    const uint32_t k = (uint32_t)g.K, a_ld = g.a_ld ? (uint32_t)g.a_ld : k, sa_ld = g.sa_ld ? (uint32_t)g.sa_ld : k / kGroup;
    const auto emit = [&](auto kernel) {
        return r4d_emit(stream, kernel, dim3(blocks), dim3(kKW * kWave), 0u, (const uint8_t*)g.b->data, (const uint16_t*)g.bscale->data,
                        (const int8_t*)g.a->data, (const float*)g.ascale->data, (uint16_t*)g.y->data, (uint32_t)g.N, k, (uint32_t)g.M, a_ld, sa_ld);
    };
    const int e = g.M <= 48 ? emit(bc_gemm_iq8r_kpar_kernel<3u>) : emit(bc_gemm_iq8r_kpar_kernel<4u>);
    return e == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_SHAPE;
}
