// GLM11. One gfx1100 wave rotates two halves independently and shares their scale.
#include "gen_chain.h"
#include "gen_common.h"
#include "r3dh_fp8_args.h"
#include "gated_grid.h"
#include <cmath>
#include <cstring>

namespace {
template <int Mask> __device__ __forceinline__ float xor_lane(float x) { return __shfl_xor(x, Mask, 32); }
#define RAD_GPU_FWHT_XOR xor_lane
#include "rad_gpu_fwht_gfx11.h"
#undef RAD_GPU_FWHT_XOR

// Retain the control's exact rounding, including its treatment of NaN payloads.
__device__ __forceinline__ uint16_t round_product(float v) {
    const unsigned u = __float_as_uint(v);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

struct Gate {
    const uint16_t *gu;
    uint16_t *y;
    int8_t *codes;
    float *scales;
    unsigned rows, width, groups, gu_ld, y_ld, q_ld, s_ld;
    float gate_cap, up_cap;
};

template <int Mode> __device__ __forceinline__ float product(float g, float u, const Gate &a) {
    if constexpr (Mode == 3) {
        const float gate = a.gate_cap > 0 ? a.gate_cap * tanhf(g / a.gate_cap) : g;
        const float up = a.up_cap > 0 ? a.up_cap * tanhf(u / a.up_cap) : u;
        return gate * (1.f / (1.f + expf(-g))) * up;
    }
    return ((Mode == 0 ? g : 1.f) / (1.f + expf(-g))) * u;
}

template <int Mode, class Chain> __global__ __launch_bounds__(1024) void gated_iq8r(Gate a) {
    if constexpr (Chain::on)
        gen_chain_wait_vec();
    const unsigned waves = blockDim.x / 32, lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const unsigned packed = waves > a.groups ? waves / a.groups : 1;
    const unsigned row = blockIdx.x * packed + wave / a.groups;
    // Tail waves must still reach the chain completion barrier.
    if (row < a.rows) {
        const auto *gu = a.gu + size_t(row) * a.gu_ld;
        for (unsigned group = wave % a.groups; group < a.groups; group += waves) {
            const unsigned col = group * 256 + lane * 4;
            float v[2][4], peak = 0;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned i = col + 128 * h;
                uint16_t g[4], u[4], y[4];
                __builtin_memcpy(g, gu + i, sizeof g);
                __builtin_memcpy(u, gu + a.width + i, sizeof u);
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    y[j] = round_product(product<Mode>(bf16_to_f32(g[j]), bf16_to_f32(u[j]), a));
                    v[h][j] = bf16_to_f32(y[j]);
                }
                if (a.y)
                    __builtin_memcpy(a.y + size_t(row) * a.y_ld + i, y, sizeof y);
                rad_gpu_fwht_wave<128>(v[h], lane);
#pragma unroll
                for (unsigned j = 0; j < 4; ++j)
                    peak = fmaxf(peak, fabsf(v[h][j]));
            }
            peak = gen_wave_max32(peak);
            const float scale = peak > 0 ? peak * (1.f / 127.f) : 1.f;
            if (!lane)
                a.scales[size_t(row) * a.s_ld + group] = scale;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const auto q = gen_q8_pack4_i8(v[h][0], v[h][1], v[h][2], v[h][3], 1.f / scale);
                __builtin_memcpy(a.codes + size_t(row) * a.q_ld + col + 128 * h, &q, sizeof q);
            }
        }
    }
    if constexpr (Chain::on)
        gen_chain_done();
}

template <int Mode> int launch(Gate a, RadStream stream, bool chain) {
    const auto grid = bc::quant::gated_grid(a.rows, a.width, chain);
    const auto fn = grid.chained ? gated_iq8r<Mode, r4dchain> : gated_iq8r<Mode, GenUnchained>;
    return gen_emit(stream, fn, dim3(grid.blocks), dim3(grid.threads), 0, a);
}
} // namespace

extern "C" int bc_native_gated_iq8r(const RadArgs *args, RadStream stream) {
    if (!args)
        return RAD_E_INVAL;
    const auto *gu = gen_opt(args, GQ_GU), *q = gen_opt(args, GQ_Q), *s = gen_opt(args, GQ_S),
               *y = gen_opt(args, GQ_Y);
    if (!gu || !q || !s)
        return RAD_E_INVAL;
    if (gu->dtype != RAD_BF16 || q->dtype != RAD_I8 || s->dtype != RAD_F32 || (y && y->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    if (gu->rank != 2 || q->rank != 2 || s->rank != 2 || (y && y->rank != 2))
        return RAD_E_SHAPE;
    const auto m = gu->shape[0], n = q->shape[1];
    if (m <= 0 || m > INT32_MAX || n <= 0 || n > INT32_MAX / 2 || n % 256 ||
        gen_geti_or(args, "group", 0) != 256 || gu->shape[1] != 2 * n || q->shape[0] != m ||
        s->shape[0] != m || s->shape[1] != n / 256 || (y && (y->shape[0] != m || y->shape[1] != n)))
        return RAD_E_SHAPE;
    auto pitch = [](const RadTensor *t) -> unsigned {
        const auto p = gen_row_pitch(t);
        return p < t->shape[1] || p > UINT32_MAX ? 0 : unsigned(p);
    };
    Gate a{(const uint16_t *)gu->data,
           y ? (uint16_t *)y->data : nullptr,
           (int8_t *)q->data,
           (float *)s->data,
           unsigned(m),
           unsigned(n),
           unsigned(n / 256),
           pitch(gu),
           y ? pitch(y) : 0,
           pitch(q),
           pitch(s),
           float(gen_getf(args, "gate_cap", 0)),
           float(gen_getf(args, "up_cap", 0))};
    if (!a.gu_ld || !a.q_ld || !a.s_ld || (y && !a.y_ld))
        return RAD_E_STRIDE;
    if (!std::isfinite(a.gate_cap) || !std::isfinite(a.up_cap) || a.gate_cap < 0 || a.up_cap < 0)
        return RAD_E_INVAL;
    const char *act = gen_gets(args, "act");
    const auto mode = !act                           ? gen_geti_or(args, "mode", 0)
                      : !std::strcmp(act, "silu")    ? 0
                      : !std::strcmp(act, "sigmoid") ? 1
                      : !std::strcmp(act, "situ")    ? 3
                                                     : -1;
    const bool chain = gen_geti_or(args, "chain", 0) != 0;
    if (mode == 3)
        return launch<3>(a, stream, chain);
    if (a.gate_cap || a.up_cap)
        return RAD_E_UNSUPPORTED;
    if (mode == 0)
        return launch<0>(a, stream, chain);
    if (mode == 1)
        return launch<1>(a, stream, chain);
    return RAD_E_UNSUPPORTED;
}
