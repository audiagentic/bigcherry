// Flash-Next helper input. A wave owns one complete 128-column rotation.
#include <hip/hip_runtime.h>
#include "r4d_quant_args.h"
#include "r4d_emit.h"
#include "r4d_chain.h"

namespace {
// A clamped magnitude below 2^-6 has step 2^-9. For normal codes, round
// the discarded 20 mantissa bits to even before removing the bias difference.
__device__ unsigned e4m3(float x) {
    unsigned bits = __float_as_uint(x);
    unsigned mag = bits & 0x7fffffffu;
    unsigned normal = ((mag + 0x7ffffu + ((mag >> 20) & 1u)) >> 20) - 960u;
    unsigned tiny = (unsigned)rintf(fabsf(x) * 512.f);
    return ((bits >> 24) & 128u) | (mag < 0x3c800000u ? tiny : normal);
}

template <unsigned Group, bool Chain, bool PowerOfTwo>
__global__ void quantize(const uint16_t *x, uint8_t *out, float *scales, unsigned rows, unsigned groups, size_t xs,
                         size_t qs, size_t ss) {
    if constexpr (Chain)
        r4d_chain_wait_vec();
    constexpr unsigned lanes = Group / 4;
    unsigned lane = threadIdx.x % lanes;
    unsigned g = blockIdx.x * (128 / lanes) + threadIdx.x / lanes;
    for (unsigned row = blockIdx.y; row < rows; row += gridDim.y) {
        if (g < groups) {
            unsigned col = g * Group + lane * 4;
            const uint16_t *p = x + row * xs + col;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                v[i] = __uint_as_float(unsigned(p[i]) << 16);
            if constexpr (Group == 128) {
                float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
                v[0] = a + c;
                v[1] = b + d;
                v[2] = a - c;
                v[3] = b - d;
#pragma unroll
                for (unsigned mask = 1; mask < 32; mask *= 2) {
#pragma unroll
                    for (float &f : v) {
                        float peer = __shfl_xor(f, mask, 32);
                        f = peer + ((lane & mask) ? -f : f);
                    }
                }
            }
            float peak = 0;
#pragma unroll
            for (float f : v)
                peak = fmaxf(peak, fabsf(f));
#pragma unroll
            for (int delta = lanes / 2; delta; delta >>= 1)
                peak = fmaxf(peak, __shfl_xor(peak, delta, lanes));
            float scale = peak > 0 ? peak * (1.f / 448.f) : 1.f;
            // MXFP8 uses the next power of two, bounded by the normal f32 exponent range.
            if constexpr (PowerOfTwo) {
                unsigned raw = __float_as_uint(fmaxf(scale, 0x1p-126f));
                scale = __uint_as_float(min((raw + 0x7fffffu) & 0x7f800000u, 0x7f000000u));
            }
            if (!lane)
                scales[row * ss + g] = scale;
            unsigned pack = 0;
            float inv = 1.f / scale;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                pack |= e4m3(fminf(448.f, fmaxf(-448.f, v[i] * inv))) << (8 * i);
            __builtin_memcpy(out + row * qs + col, &pack, sizeof(pack));
        }
    }
    if constexpr (Chain)
        r4d_chain_done();
}
} // namespace

extern "C" int r4d_quant_act_fp8_group() { return 128; }

template <unsigned Group, bool PowerOfTwo> static int launch(const RadArgs *args, RadStream stream) {
    auto x = r4d_opt(args, QF_X), q = r4d_opt(args, QF_Q), s = r4d_opt(args, QF_S);
    if (!x || !q || !s)
        return R4D_NO(RAD_E_INVAL);
    if (x->rank < 2 || q->rank != 2 || s->rank != 2)
        return R4D_NO(RAD_E_SHAPE);
    auto m = x->shape[0];
    auto k = m > 0 ? r4d_numel(x) / m : 0;
    if (m <= 0 || k <= 0 || k % Group || r4d_geti_or(args, "group", 128) != Group ||
        (Group == 128 && r4d_geti_or(args, "ue8m0", 0)) || q->shape[0] != m || s->shape[0] != m || q->shape[1] != k ||
        s->shape[1] != k / Group)
        return R4D_NO(RAD_E_SHAPE);
    auto xs = r4d_row_pitch(x), qs = r4d_row_pitch(q), ss = r4d_row_pitch(s);
    if (xs < 0 || qs < 0 || ss < 0)
        return R4D_NO(RAD_E_STRIDE);
    // RX 6900 XT (80 CUs x 2 SIMDs x 16 waves) stalls near full occupancy.
    // The delay recurs at 2540/2560 and 5100/5120 waves. Cross the boundary with idle rows.
    unsigned blocks = (k + 511) / 512;
    unsigned height = m > 65535 ? 65535 : m;
    constexpr unsigned waveSlots = 80 * 2 * 16;
    const uint64_t waves = uint64_t(height) * blocks * 4;
    const unsigned remaining = (waveSlots - waves % waveSlots) % waveSlots;
    if (remaining < 32) {
        unsigned padded = height + remaining / (blocks * 4) + 1;
        if (padded <= 65535)
            height = padded;
    }
    auto send = [&](auto kernel) {
        return R4D_EMIT(stream, kernel, dim3(blocks, height), dim3(128), 0, (const uint16_t *)r4d_addr(x),
                        (uint8_t *)r4d_addr(q), (float *)r4d_addr(s), unsigned(m), unsigned(k / Group), size_t(xs ? xs : k),
                        size_t(qs ? qs : k), size_t(ss ? ss : k / Group));
    };
    int rc = m <= 512 && r4d_geti_or(args, "chain", 0) ? send(quantize<Group, true, PowerOfTwo>)
                                                       : send(quantize<Group, false, PowerOfTwo>);
    return rc == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_SHAPE;
}

extern "C" int r4d_quant_act_fp8_bc(const RadArgs *args, RadStream stream) { return launch<128, false>(args, stream); }

#ifdef BC_NCK_MX
extern "C" int r4d_rad_quant_act_fp8(const RadArgs *args, RadStream stream) {
    return r4d_geti_or(args, "ue8m0", 0) ? launch<32, true>(args, stream) : launch<32, false>(args, stream);
}
#endif
