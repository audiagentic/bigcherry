/* KSR12: upstream's RDNA2 IQR expert GEMM (libr2d/r2d_moe_iqr.hip) with a launch grid bounded by the rows.
 *
 * Upstream launches (ceil(T / MT) + n_expert + 1) * ceil(N / 32) workgroups, T = rows * top_k, so that every expert may
 * hold one part-filled segment. At decode T is 8 to 136 and n_expert 256: nearly every group is empty, and each walks
 * the offsets of up to 256 experts (moe_tile_of) to learn it. This unit includes upstream's kernel unchanged and changes
 * three things around it:
 *
 *   1. the grid: T groups along x when a segment is one row (each row is one tile), otherwise
 *      ceil(T / MT) + min(n_expert, T) + 1 (at most one part-filled segment per non-empty run, the tail included);
 *   2. with one-row segments, a group past the last row leaves after reading off[0] alone;
 *   3. with one-row segments, the expert of a row is found by binary search over the offsets, 9 reads for 256 experts.
 *      Taller segments (more routed rows than experts, T > n_expert) keep upstream's walk; point 1 bounds their grid.
 *
 * Every tile maps to the same (expert, first row, end) as upstream's walk, so every output is written by the same
 * arithmetic: the output bytes are upstream's. Point 3 relies on the offsets being non-decreasing, which they are by the
 * operand's definition (the run partition of the sorted rows); point 1's bound holds for any offsets.
 */
#include "libr2d/r2d_args.h"
#include "libr2d/r2d_common.h"

/* Upstream's run map, kept under its own namespace so that the kernel below resolves r2d_moe::moe_tile_of to the one
 * defined here. Its include guard stays set, so the kernel unit's own include of it adds nothing. */
namespace r2d_up {
#include "libr2d/r2d_moe.h"
}

namespace r2d_moe {
using r2d_up::r2d_moe::moe_wtab_at;

__device__ __forceinline__ bool moe_tile_of(uint32_t j, const int32_t* __restrict__ off, uint32_t n_expert, uint32_t T,
                                            uint32_t MT, uint32_t* e_out, uint32_t* r0_out, uint32_t* re_out) {
    /* Taller segments keep upstream's walk: their grid is bounded by point 1, and a test here adds scalar spills. */
    if (MT != 1u) return r2d_up::r2d_moe::moe_tile_of(j, off, n_expert, T, MT, e_out, r0_out, re_out);
    /* Point 2: one-row tiles are the rows from off[0] on. */
    const int64_t raw0 = (int64_t)off[0];
    const uint32_t lo = raw0 < 0 ? 0u : (raw0 > (int64_t)T ? T : (uint32_t)raw0);
    if (j >= T - lo) return false;
    /* Point 3. Row i is expert e's for the first e with off[e + 1] > i; none is the tail. */
    const uint32_t i = lo + j;
    uint32_t a = 0, b = n_expert;
    while (a < b) {
        const uint32_t m = (a + b) >> 1;
        if ((int64_t)off[m + 1] > (int64_t)i) b = m;
        else a = m + 1;
    }
    *r0_out = i;
    if (a == n_expert) {
        *e_out = UINT32_MAX;
        *re_out = T;
    } else {
        const int64_t hi = (int64_t)off[a + 1];
        *e_out = a;
        *re_out = hi > (int64_t)T ? T : (uint32_t)hi;
    }
    return true;
}
}  /* namespace r2d_moe */

#include "libr2d/r2d_moe_iqr.hip"

#include "moe_iqr_bounded.h"

/* The launch: upstream's checks, operand by operand, then the bounded grid. */
extern "C" int bc_moe_gemm_iqr_bounded(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const char* dt = r2d_gets(a, "dtype");
    if (!dt || std::strcmp(dt, "i8a8h") != 0) return R2D_NO(RAD_E_DTYPE);
    if (r2d_geti_or(a, "group", 0) != kGRP) return R2D_NO(RAD_E_UNSUPPORTED);

    const RadTensor* A = r2d_opt(a, 0);
    const RadTensor* As = r2d_opt(a, 1);
    const RadTensor* ST = r2d_opt(a, 4);
    const RadTensor* OF = r2d_opt(a, 5);
    const RadTensor* Y = r2d_opt(a, 8);
    const RadTensor* Wt[2] = { r2d_opt(a, 2), r2d_opt(a, 6) };
    const RadTensor* Sc[2] = { r2d_opt(a, 3), r2d_opt(a, 7) };
    if (!A || !Wt[0] || !Sc[0] || !ST || !OF || !Wt[1] || !Sc[1] || !Y) return R2D_NO(RAD_E_INVAL);
    if (r2d_opt(a, 9)) return R2D_NO(RAD_E_UNSUPPORTED);
    if (A->dtype != RAD_I8 || !r2d_is_bf16(Y) || ST->dtype != RAD_I32 || OF->dtype != RAD_I32)
        return R2D_NO(RAD_E_DTYPE);
    if (As && As->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);

    if (!rad_gpu_iqr::is_weight_dtype(Wt[0]->dtype)) return R2D_NO(RAD_E_DTYPE);
    const uint32_t word = Wt[0]->dtype & rad_gpu_iqr::kWordMask;
    if (!r2d_iqr::moe_built(word)) return R2D_NO(RAD_E_DTYPE);
    const rad_gpu_iqr::Form fm = rad_gpu_iqr::form(word);
    const long long run = 1ll << fm.lrun;
    const uint32_t run_tiles = 1u << (fm.lrun - 4u);

    const long long Nq[2] = { r2d_geti_or(a, "N", 0), r2d_geti_or(a, "N_odd", r2d_geti_or(a, "N", 0)) };
    const long long Kq[2] = { r2d_geti_or(a, "K", 0), r2d_geti_or(a, "K_odd", r2d_geti_or(a, "K", 0)) };
    const long long parts = r2d_geti_or(a, "parts", 1);
    const long long n_expert = r2d_geti_or(a, "n_expert", 0);
    const long long top_k = r2d_geti_or(a, "top_k", 1);
    const long long ag = r2d_geti_or(a, "a_group", kGRP);
    if (Nq[0] < 1 || Kq[0] < 1 || Nq[1] < 1 || Kq[1] < 1 || parts < 1 || n_expert < 1 || top_k < 1)
        return R2D_NO(RAD_E_SHAPE);
    if (ag != kGRP && ag != 2 * kGRP) return R2D_NO(RAD_E_UNSUPPORTED);
    if (n_expert > 512) return R2D_NO(RAD_E_UNSUPPORTED);
    const long long N = Nq[0] > Nq[1] ? Nq[0] : Nq[1];
    const long long K = Kq[0] > Kq[1] ? Kq[0] : Kq[1];
    if (N > 0x7fffffffLL || K > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    for (int q = 0; q < 2; ++q)
        if (Kq[q] % kGRP || Kq[q] % ag || Nq[q] % 16 || Nq[q] % run || Nq[q] % parts) return R2D_NO(RAD_E_SHAPE);
    if (N % parts) return R2D_NO(RAD_E_SHAPE);

    long long T = 0;
    const long long y_ld = r2d_rows_pitch(Y, N, &T);
    if (y_ld < N || T < 1) return R2D_NO(RAD_E_STRIDE);
    if (T > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(ST) < T || r2d_numel(OF) < n_expert + 1) return R2D_NO(RAD_E_SHAPE);

    int a_sorted = 0;
    const char* ord = r2d_gets(a, "a_order");
    if (ord && *ord) {
        if (!std::strcmp(ord, "sorted")) a_sorted = 1;
        else if (std::strcmp(ord, "token")) return R2D_NO(RAD_E_UNSUPPORTED);
    }
    if (T % top_k) return R2D_NO(RAD_E_SHAPE);
    const long long AR = a_sorted ? T : T / top_k;
    long long arows = 0;
    const long long a_ld = r2d_rows_pitch(A, K, &arows);
    if (a_ld < K || arows < AR) return R2D_NO(RAD_E_STRIDE);
    const long long nga = (K + ag - 1) / ag;
    const long long as_ld = As ? r2d_scale_pitch(As, nga) : 0;
    if (as_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (As) {
        long long srows = 0;
        const long long p = r2d_rows_pitch(As, nga, &srows);
        if (p < nga || srows < AR) return R2D_NO(RAD_E_STRIDE);
    }

    MoeIqrCls cls[2] = { MoeIqrCls{}, MoeIqrCls{} };
    const long long cnt[2] = { (n_expert + 1) / 2, n_expert / 2 };
    for (int q = 0; q < 2; ++q) {
        if (cnt[q] <= 0) continue;
        const int rc = moe_iqr_cls_of(Wt[q], Sc[q], cnt[q], Nq[q], Kq[q], word, &cls[q]);
        if (rc < 0) return rc;
    }
    if (!r2d_aligned(cls[0].w, 8) || (cnt[1] > 0 && !r2d_aligned(cls[1].w, 8))) return R2D_NO(RAD_E_STRIDE);
    const bool aligned16 = r2d_aligned(r2d_p(A), 16) && ((a_ld % 16) == 0);

    /* The segment height, as upstream picks it: the mean run rounded up to a power of two, on the compiled ladder. */
    long long avg = (T + n_expert - 1) / n_expert;
    if (avg < 1) avg = 1;
    int mtk = 1;
    while (mtk < avg && mtk < 16) mtk <<= 1;
    if (mtk > 1 && mtk < 4) mtk = 4;
    if (mtk > 4) mtk = 16;

    /* Point 1. With one-row segments every row is one tile. Otherwise a run of n rows is ceil(n / MT) tiles, at most
     * n / MT + 1, and at most min(n_expert, T) runs and the tail are not empty. */
    const long long runs = n_expert < T ? n_expert : T;
    const long long nx = mtk == 1 ? T : (T + mtk - 1) / mtk + runs + 1;
    const long long ny = (N + kSlots - 1) / kSlots;
    if (ny > 65535LL || nx > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)nx, (unsigned)ny);
    const dim3 block((unsigned)kSegThreads);
    const hipStream_t st = (hipStream_t)stream;
    const uint32_t fy = (uint32_t)(N / parts);
    const int32_t a_shift = (ag == 2 * kGRP) ? 1 : 0;

#define BC_IQR_GO(b, l, MTV, AL)                                                                                     \
    moe_iqr_seg_kernel<FormT<b, l>, MTV, AL><<<grid, block, 0, st>>>(                                                \
        (const int8_t*)r2d_p(A), (const float*)(As ? r2d_p(As) : nullptr), (int32_t)(As != nullptr),                 \
        (const int32_t*)r2d_p(ST), (const int32_t*)r2d_p(OF), (uint16_t*)r2d_wp(Y), (int32_t)T, (int32_t)N,          \
        (int32_t)n_expert, (int32_t)top_k, a_sorted, (int32_t)AR, (int32_t)a_ld, (int32_t)as_ld, (int32_t)y_ld,      \
        (uint32_t)parts, fy, a_shift, run_tiles, cls[0], cls[1])
#define BC_IQR_MT(b, l, AL)                                                                                          \
    do {                                                                                                             \
        if (mtk <= 1) BC_IQR_GO(b, l, 1, AL);                                                                        \
        else if (mtk <= 4) BC_IQR_GO(b, l, 4, AL);                                                                   \
        else BC_IQR_GO(b, l, 16, AL);                                                                                \
    } while (0)
#define BC_IQR_CASE(b, l)                                                                                            \
    if (fm.bits == (uint32_t)(b) && fm.L == (uint32_t)(l)) {                                                         \
        if (aligned16) BC_IQR_MT(b, l, true);                                                                        \
        else BC_IQR_MT(b, l, false);                                                                                 \
        return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);                                      \
    }
    R2D_IQR_MOE_FORMS(BC_IQR_CASE)
#undef BC_IQR_CASE
#undef BC_IQR_MT
#undef BC_IQR_GO
    return R2D_NO(RAD_E_DTYPE);
}
