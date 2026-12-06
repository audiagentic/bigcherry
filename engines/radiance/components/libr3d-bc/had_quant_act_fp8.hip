// Compile upstream's single-group gfx11 Hadamard kernel unchanged.
// Each contiguous 128-wide group is one launch row: blockIdx.x indexes
// the matching x, q and scale group without a DPP group loop.
#include <r3d_had_quant.hip>

#include <cstdint>
#include <limits>

extern "C" __attribute__((visibility("hidden")))
int r3d_bc_had_quant_act_fp8(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return R3D_NO(RAD_E_INVAL);
    const RadTensor* x = r3d_opt(a, 0);
    const RadTensor* q = r3d_opt(a, 1);
    const RadTensor* sc = r3d_opt(a, 2);
    if (!r3d_p(x) || !r3d_wp(q) || !r3d_wp(sc)) return R3D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || q->dtype != RAD_F8E4M3 || sc->dtype != RAD_F32)
        return R3D_NO(RAD_E_DTYPE);
    if (!r3d_contig(x)) return R3D_NO(RAD_E_STRIDE);

    long long M = 0, n = 0;
    if (r3d_rows_of_n(x, a, &M, &n) != 0) return R3D_NO(RAD_E_INVAL);
    const long long group = R3D_FP8_BLOCK;
    if (M <= 0 || n <= 0 || n % group || r3d_geti_or(a, "group", group) != group)
        return R3D_NO(RAD_E_SHAPE);
    const long long groups_per_row = n / group;
    // Check grid and output sizes before multiplying.
    if (M > std::numeric_limits<uint32_t>::max() / groups_per_row)
        return R3D_NO(RAD_E_SHAPE);
    if (r3d_numel(q) < M * n || r3d_numel(sc) < M * groups_per_row)
        return R3D_NO(RAD_E_SHAPE);

    dim3 grid((unsigned)(M * groups_per_row)), block(kThreads);
    R3D_KLAUNCH(R3D_KNAME((had_quant_single_kernel<HadOutFmt::Fp8, HadGateMode::None, 0>)),
                grid, block, (hipStream_t)stream, (const uint16_t*)r3d_p(x),
                (uint16_t*)nullptr, (uint8_t*)r3d_wp(q),
                (float*)r3d_wp(sc), (uint32_t)group, (uint32_t)group, 0u);
    return (int)hipGetLastError();
}
