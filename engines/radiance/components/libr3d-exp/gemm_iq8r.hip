// IQ8R gemm_nt_q on gfx1100 (GLM11): int8 A and int8 W with one scale per row per 256 of K, bf16 C, for 17 to 64 rows of A; every other shape goes to the
// int8 GEMM unit's launcher. Native gfx11: wave32, the iu8 16x16x16 WMMA over 16-byte rows, sums kept in the instruction's own accumulator layout across a
// scale group. The weight is read in the frag64 layout the row's layout hook writes (half of each 16-column row in a lane, the other half in lane ^ 16).
//
// A block owns 16 weight rows (output columns); its four waves take the K scale groups g = wave, wave + 4, ...; then wave j adds the four partial sums of
// token tile j in wave order and stores it. NT is the number of 16-row token tiles.
#include <hip/hip_runtime.h>

#include "r4d_chain.h"
#include "r4d_common.h"      // preserve the existing launch padding
#include "r4d_emit.h"        // the launch helper every int8 row uses (host)
#include "r4d_quant_args.h"  // operand checks of the int8 GEMM family (host)

namespace {

typedef int   i2 __attribute__((ext_vector_type(2)));
typedef int   i4 __attribute__((ext_vector_type(4)));
typedef int   i8x __attribute__((ext_vector_type(8)));
typedef uint  u4 __attribute__((ext_vector_type(4)));
typedef uint  u4a8 __attribute__((ext_vector_type(4), aligned(8)));

constexpr uint32_t kWave = 32, kKW = 4, kGroup = 256, kUnitBytes = 2048, kLaneBytes = 32;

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

// Include the same body directly in both kernels. A separate device helper
// changes instruction scheduling in the three- and four-tile kernels.
template <uint32_t NT>
__global__ __launch_bounds__(kKW * kWave) __attribute__((amdgpu_waves_per_eu(1, (NT == 3u ? 8 : 7))))
void bc_gemm_iq8r_kpar_kernel(const uint8_t* __restrict__ W, const uint16_t* __restrict__ Sw, const int8_t* __restrict__ A, const float* __restrict__ Sa,
                              uint16_t* __restrict__ C, uint32_t n, uint32_t k, uint32_t m, uint32_t a_ld, uint32_t sa_ld) {
    if (blockIdx.x >= (n >> 4)) return;   // cliff padding
    constexpr bool Chain = false;
#include "gemm_iq8r.inc"
}

template <class CH>
__global__ __launch_bounds__(kKW * kWave) __attribute__((amdgpu_waves_per_eu(1, 8)))
void bc_gemm_iq8r_two_kernel(const uint8_t* __restrict__ W, const uint16_t* __restrict__ Sw, const int8_t* __restrict__ A, const float* __restrict__ Sa,
                              uint16_t* __restrict__ C, uint32_t n, uint32_t k, uint32_t m, uint32_t a_ld, uint32_t sa_ld) {
    if constexpr (!CH::on) {
        if (blockIdx.x >= (n >> 4)) return;
    }
    constexpr uint32_t NT = 2;
    constexpr bool Chain = CH::on;
#include "gemm_iq8r.inc"
    // The two non-storing waves also participate in the completion barrier.
    if constexpr (CH::on) r4d_chain_done();
}

}  // namespace

extern "C" int r4d_rad_gemm_i8a8_m16(const RadArgs* a, RadStream stream);

extern "C" int bc_rad_gemm_iq8r_m16(const RadArgs* a, RadStream stream) {
    I8GemmOps g;
    const int rc = i8_gemm_ops(a, &g);
    if (rc != RAD_OK) return rc;
    const bool mine = g.group == (long long)kGroup && g.M >= 17 && g.M <= 64 && g.a->dtype == RAD_I8 && g.K % kGroup == 0 && g.K / kGroup >= kKW &&
                      g.N % 16 == 0 && g.w_ld == g.K && g.sw_ld == g.nkb &&
                      ((uintptr_t)g.b->data & 15u) == 0 && ((uintptr_t)g.bscale->data & 15u) == 0 && (((uintptr_t)g.y->data) & 15u) == 0 && (((uintptr_t)g.a->data) & 7u) == 0 && (g.a_ld & 7) == 0;
    if (!mine) return r4d_rad_gemm_i8a8_m16(a, stream);
    const bool chain = g.M <= 32 && r4d_chain_rows_ok(g.M) && r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t blocks = chain ? (uint32_t)(g.N / 16) : r4d_cliff_rows((uint32_t)(g.N / 16), 1u, kKW);
    const uint32_t k = (uint32_t)g.K, a_ld = g.a_ld ? (uint32_t)g.a_ld : k, sa_ld = g.sa_ld ? (uint32_t)g.sa_ld : k / kGroup;
    const auto emit = [&](auto kernel) {
        return r4d_emit(stream, kernel, dim3(blocks), dim3(kKW * kWave), 0u, (const uint8_t*)g.b->data, (const uint16_t*)g.bscale->data,
                        (const int8_t*)g.a->data, (const float*)g.ascale->data, (uint16_t*)g.y->data, (uint32_t)g.N, k, (uint32_t)g.M, a_ld, sa_ld);
    };
    const int e = g.M > 32 ? (g.M <= 48 ? emit(bc_gemm_iq8r_kpar_kernel<3u>) : emit(bc_gemm_iq8r_kpar_kernel<4u>)) :
                  chain ? emit(bc_gemm_iq8r_two_kernel<r4dchain>) : emit(bc_gemm_iq8r_two_kernel<R4dUnchained>);
    return e == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_SHAPE;
}
