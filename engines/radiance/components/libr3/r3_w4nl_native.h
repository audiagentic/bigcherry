#pragma once
// Included in the provider's namespace after MoeCls and the native chain helpers.
#include "r3_w4nl_rows.h"
#define BC_W4NL_PARAMS \
    const uint8_t* Aq, const float* As, const MoeCls ce, const MoeCls co, \
    const MoeCls c2, const MoeCls c3, const int32_t* sorted, const int32_t* off, \
    uint16_t* Y, uint32_t T, uint32_t N, uint32_t n_expert, uint32_t top_k, \
    uint32_t a_ld, uint32_t as_ld, uint32_t y_ld, uint32_t mode
__device__ __forceinline__ void bc_moe_w4nl_rows_body(BC_W4NL_PARAMS) {
    const uint32_t r = blockIdx.x, n0 = blockIdx.y * 64u;
    if (r >= T) return;
    if (r >= (uint32_t)off[n_expert]) {
        if (threadIdx.x < 64 && n0 + threadIdx.x < N)
            Y[(size_t)r * y_ld + n0 + threadIdx.x] = 0;
        return;
    }
    __shared__ uint32_t expert;
    if (threadIdx.x == 0) {
        uint32_t lo = 0, hi = n_expert;
        while (lo + 1 < hi) {
            uint32_t mid = (lo + hi) / 2;
            if ((uint32_t)off[mid] <= r) lo = mid; else hi = mid;
        }
        expert = lo;
    }
    __syncthreads();
    const uint32_t shift = (mode >> 1) & 3u, parts = mode >> 8;
    const uint32_t cls = expert & ((1u << shift) - 1u);
    const MoeCls& C = cls == 0 ? ce : cls == 1 ? co : cls == 2 ? c2 : c3;
    const uint32_t fy = N / parts, fc = C.n / parts;
    const uint32_t part = n0 / fy, j0 = n0 % fy;
    if (j0 >= fc) {
        if (threadIdx.x < 64) Y[(size_t)r * y_ld + n0 + threadIdx.x] = 0;
        return;
    }
    extern __shared__ __align__(16) unsigned char gemv_lds[];
    bc_w4nl::rows(Aq, As, wtab_at(C.w, C.w_s0, expert >> shift),
        wtab_at(C.s, C.s_s0, expert >> shift), Y, gemv_lds, r,
        (mode & 1u) ? r : (uint32_t)sorted[r] / top_k,
        C.n, C.k, part * fc + j0, a_ld, as_ld, C.w_ld, 2u * C.s_ld,
        y_ld, parts == 2 ? fy : 0u);
}
template <class CH>
__global__ __launch_bounds__(256) void bc_moe_w4nl_rows_kernel(BC_W4NL_PARAMS) {
    if (CH::on) r4d_chain_wait();
    bc_moe_w4nl_rows_body(Aq, As, ce, co, c2, c3, sorted, off, Y, T, N, n_expert, top_k, a_ld, as_ld, y_ld, mode);
    if (CH::on) r4d_chain_done();
}
#undef BC_W4NL_PARAMS
