// The owned W4NL64 streaming Gemv form (RUM26 S3a): the remote-MoE helper's lane_moe_gemv_w4h2 moved here with its arithmetic
// unchanged, so the owned moe_gemm_q rows of the libraries that carry it (libr2d-bc today) launch it for the small row counts
// where it was measured faster than the arm they would otherwise run (w4_gemv_bands.h). Device code only; the host contract
// is libr2d-bc's r2_w4_rows_contract.
#pragma once

#include <hip/hip_runtime.h>

#include "moe_w4_decode.h"

namespace r3_moe_gpu {

/* One block a (routed row, 64 outputs) over the same operands and stored weights as the many-row kernels, so its output is bit for bit the
 * helper's. */
/* E4M3 to f32 without a branch (RAD14): the seven magnitude bits placed in the float's exponent and mantissa fields read as 2^(e-127) (1+m/8) for a
 * normal code and as the denormal (m/8) 2^-126 for e = 0; times 2^120 both become the code's value (bias 7, subnormal m 2^-9). The sign moves to bit 31. */
__device__ __forceinline__ float w4_gemv_e4m3_fast(uint32_t b) {
    return __uint_as_float(((b << 20) & 0x07F00000u) | ((b << 24) & 0x80000000u)) * 0x1p120f;
}
constexpr uint32_t kRowsGemvTile = 64;        /* outputs a block */
constexpr uint32_t kRowsGemvThreads = 256;   /* current launch bound */

/* PACKED-FP16 W4 DECODE GEMV (RAD14, Flash-Next). lane_moe_gemv<TOKEN> rebuilt: one block a (routed
 * row, 64 outputs), one wave an output, sixteen-byte weight loads (32 codes) four in flight a lane, and the dot product on v_dot2_f32_f16.
 * A nonlinear level (1.125 .. 22) and an E4M3 activation are both exact in f16 and so is their product, so nothing rounds before the f32
 * accumulation; the per-64 E4M3 weight scale (times 2^-13) and the activation's per-128 scale are applied to each 32-element partial sum.
 * The level lookup is two byte permutes over the f16 table held in registers, not a per-lane load from a constant table.
 * The weight layout is the relayout's (moew4_permute): in a dword, byte b holds element b in its low nibble and element b+4 in its high
 * nibble, so a dword is elements 0..7 and the low nibbles are 0..3. The activation row is staged as f16 in element order, so a dword's
 * eight activations are one sixteen-byte LDS read. K must be a multiple of 64. */
// Only the lab bench opts into these schedules. FIXED_K uses a full block
// and specifies K for both classes. CONCURRENT needs equal class shapes
// so staging can use n0 and k0 before the lookup finishes.
template <bool TOKEN, uint32_t FIXED_K = 0, bool CONCURRENT = false>
__global__ __launch_bounds__(kRowsGemvThreads) void lane_moe_rows_w4_gemv(
    const uint8_t* aq, const float* as, const int32_t* sorted, const int32_t* off, uint32_t top_k,
    void* const* code0, void* const* scale0, void* const* code1, void* const* scale1,
    uint32_t n0, uint32_t n1, uint32_t k0, uint32_t k1, uint32_t a_stride, uint32_t out_stride, uint16_t* out,
    uint32_t part_pitch, uint32_t n_expert) {
    // The helper's kernel this one replaces was built with the toolchain default, which contracts a multiply and an add into an FMA. The plugins that carry this kernel as an owned row build with
    // -ffp-contract=off (rad_hipify), which would round the epilogue differently: a bf16 output a unit in the last place away on a few elements. The pragma keeps the kernel's own arithmetic what it
    // was whatever the including library's flag is; tools/tests/release/test_w4_gemv_contract_isa.py compares the code with and without the flag.
#pragma clang fp contract(fast)
    static_assert(FIXED_K % 64u == 0);
    /* Blocks are dispatched in linear order, x fastest. Taking the grid as (row, tile) with the row slowest puts every block of a routed
     * row ahead of every block of an unrouted one, so a pass recorded at a larger row capacity than the step's live rows runs its live work
     * first instead of behind one dead block per row slot for each earlier column tile. Same blocks, same arithmetic, a different map. */
    const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x, tiles = gridDim.y;
    const uint32_t r = lin / tiles, tile = lin - r * tiles;
    if (r >= (uint32_t)off[n_expert]) {
        /* A slot no route filled. With one output width this kernel writes the op's zero rows itself (finish_zero_fill
         * launches nothing then): a decode step pays no second dispatch for them. */
        const uint32_t n = tile * kRowsGemvTile + threadIdx.x;
        if (n0 == n1 && threadIdx.x < kRowsGemvTile && n < n0) out[(uint64_t)r * out_stride + n] = 0u;
        return;
    }
    extern __shared__ __align__(16) unsigned char gemv_lds[];
    __shared__ uint32_t sh_e;
    __shared__ const uint8_t *sh_codes, *sh_scales;
    if (threadIdx.x == 0) {
        uint32_t lo = 0, hi = n_expert;
        while (hi - lo > 1) { const uint32_t mid = (lo + hi) / 2; if ((uint32_t)off[mid] <= r) lo = mid; else hi = mid; }
        if constexpr (CONCURRENT) {
            const uint32_t ix = lo >> 1;
            sh_codes = static_cast<const uint8_t*>((lo & 1u) ? code1[ix] : code0[ix]);
            sh_scales = static_cast<const uint8_t*>((lo & 1u) ? scale1[ix] : scale0[ix]);
        } else {
            sh_e = lo;
        }
    }
    if constexpr (!CONCURRENT) __syncthreads();
    const uint32_t e = CONCURRENT ? 0 : sh_e, cls = e & 1u, ix = e >> 1;
    const uint32_t N = cls ? n1 : n0, K = FIXED_K ? FIXED_K : (cls ? k1 : k0);
    const uint32_t n_base = tile * kRowsGemvTile;
    if (n_base >= N || (K & 63u)) return;
    uint16_t* a = reinterpret_cast<uint16_t*>(gemv_lds);
    float* asc = reinterpret_cast<float*>(gemv_lds + (uint64_t)K * sizeof(uint16_t));
    // In the concurrent arm the first wave looks up both pointers while
    // the other waves stage the entire row, including the activation scales.
    const uint32_t reserved = CONCURRENT ? warpSize : 0;
    if (!CONCURRENT || threadIdx.x >= reserved) {
        const uint32_t first = threadIdx.x - reserved;
        const uint32_t fixed_stride = kRowsGemvThreads - reserved;
        const uint32_t arow = TOKEN ? (uint32_t)sorted[r] / top_k : r;
        const uint8_t* ar = aq + (uint64_t)arow * a_stride;
        const float* asr = as + (uint64_t)arow * (a_stride / 128u);
        auto stage = [&](uint32_t k) {
            const uint32_t h = (((uint32_t)ar[k] & 0x7Fu) << 7) | (((uint32_t)ar[k] & 0x80u) << 8);
            a[k] = __builtin_bit_cast(uint16_t, (_Float16)(__builtin_bit_cast(_Float16, (uint16_t)h) * (_Float16)256.0f));
        };
        if constexpr (FIXED_K) {
#pragma unroll
            for (uint32_t base = 0; base < K; base += fixed_stride) {
                if (base + fixed_stride <= K || base + first < K) stage(base + first);
            }
        } else {
            for (uint32_t k = first; k < K; k += blockDim.x - reserved) stage(k);
        }
        for (uint32_t g = first; g < K / 128u; g += FIXED_K ? fixed_stride : blockDim.x - reserved) asc[g] = asr[g];
    }
    __syncthreads();

    const uint8_t* codes = CONCURRENT ? sh_codes : static_cast<const uint8_t*>(cls ? code1[ix] : code0[ix]);
    const uint8_t* scales = CONCURRENT ? sh_scales : static_cast<const uint8_t*>(cls ? scale1[ix] : scale0[ix]);
    if (!codes || !scales) return;
    const uint32_t lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize, waves = blockDim.x / warpSize;
    const uint32_t k32 = K / 32u;                 /* sixteen-byte groups of 32 codes in a row */
    constexpr uint32_t U = 4;
    // HIP folds warpSize for each device image. Trim the unrolled batch to
    // the fixed row's wave rounds; only its last round can have inactive lanes.
    const uint32_t rounds = FIXED_K ? (k32 + warpSize - 1u) / warpSize : U;
    const uint32_t batch = rounds < U ? rounds : U;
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
            for (uint32_t u = 0; u < batch; ++u) {
                const uint32_t d = d0 + u * warpSize;
                v[u] = d < k32 ? crow[d] : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (uint32_t u = 0; u < batch; ++u) {
                const uint32_t d = d0 + u * warpSize;
                if (d >= k32) break;
                // Keep the prefetched weights in flight, but limit live decode
                // temporaries to one round. This constrains scheduling only.
                if (FIXED_K && u != 0) __builtin_amdgcn_sched_barrier(0);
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

/* The op's zero fill around the row kernels: the columns a narrower class leaves unwritten, and the rows past the routed count. */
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
