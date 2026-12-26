// Local epilogue only. The all-reduce has already finished.
#include "gen_chain.h"
#include "gen_common.h"
#include "junction.h"

template <int Mask> __device__ __forceinline__ float exchange(float value) {
    return __shfl_xor(value, Mask, 32);
}
#define RAD_GPU_FWHT_XOR exchange
#include "rad_gpu_fwht_gfx11.h"
#undef RAD_GPU_FWHT_XOR

template <unsigned Threads>
__device__ __forceinline__ float inverse_rms(const uint16_t *row, unsigned n, float eps, float *waves) {
    float ss = gen_lanes_sumsq(row, n, [](uint16_t b) { return bf16_to_f32(b); });
    ss = gen_wave_sum32(ss);
    if (!(threadIdx.x % 32))
        waves[threadIdx.x / 32] = ss;
    __syncthreads();
    float sum = 0;
#pragma unroll
    for (unsigned i = 0; i < Threads / 32; ++i)
        sum += waves[i];
    return rsqrtf(sum / float(n) + eps);
}

template <bool Float> __device__ __forceinline__ float gain(const void *w, unsigned i) {
    if constexpr (Float)
        return static_cast<const float *>(w)[i];
    return bf16_to_f32(static_cast<const uint16_t *>(w)[i]);
}

template <unsigned Threads, bool Float, class Chain>
__global__ __launch_bounds__(Threads) void rmsnorm_post_had_quant_i8g(Junction a) {
    if constexpr (Chain::on)
        gen_chain_wait();
    extern __shared__ uint16_t row[];
    __shared__ float waves[Threads / 32];
    const unsigned t = threadIdx.x, lane = t % 32;
    for (size_t m = blockIdx.x; m < a.rows; m += gridDim.x) {
        for (unsigned i = t; i < a.n; i += Threads)
            row[i] = a.x[m * a.x_ld + i];
        __syncthreads();
        const float post = inverse_rms<Threads>(row, a.n, a.post_eps, waves);
        __syncthreads(); // All waves finished reading both the row and partials.
        for (unsigned i = t; i < a.n; i += Threads) {
            const auto p =
                f32_to_bf16(bf16_to_f32(row[i]) * post * (gain<Float>(a.post_weight, i) + a.wadd));
            auto &r = a.residual[m * a.r_ld + i];
            row[i] = r = f32_to_bf16(bf16_to_f32(r) + bf16_to_f32(p));
        }
        __syncthreads();
        const float pre = inverse_rms<Threads>(row, a.n, a.eps, waves);
        for (unsigned g = t / 32; g < a.n / 256; g += Threads / 32) {
            float v[2][4], peak = 0;
            const unsigned base = 256 * g + lane * 4;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    const unsigned i = base + 128 * h + j;
                    const auto y =
                        f32_to_bf16(bf16_to_f32(row[i]) * pre * (gain<Float>(a.weight, i) + a.wadd));
                    if (a.out)
                        a.out[m * a.out_ld + i] = y;
                    v[h][j] = bf16_to_f32(y);
                }
                rad_gpu_fwht_wave<128>(v[h], lane);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    peak = fmaxf(peak, fabsf(v[h][j]));
            }
            peak = gen_wave_max32(peak);
            const float scale = peak > 0 ? peak * (1.f / 127.f) : 1.f;
            if (!lane)
                a.scales[m * a.s_ld + g] = scale;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const auto q = gen_q8_pack4_i8(v[h][0], v[h][1], v[h][2], v[h][3], 1.f / scale);
                __builtin_memcpy(a.codes + m * a.q_ld + base + 128 * h, &q, sizeof q);
            }
        }
        __syncthreads(); // No reader can race the next row in the capped grid.
    }
    if constexpr (Chain::on)
        gen_chain_done();
}

template <unsigned Threads, bool Float>
static int emit(const Junction &a, RadStream stream, bool chain) {
    auto fn = chain ? rmsnorm_post_had_quant_i8g<Threads, Float, r4dchain>
                    : rmsnorm_post_had_quant_i8g<Threads, Float, GenUnchained>;
    return gen_emit(stream, fn, dim3(a.rows < 256 ? a.rows : 256), dim3(Threads), a.n * sizeof(uint16_t),
                    a);
}

extern "C" int junction_chain() { return 2; }
extern "C" int junction_launch(const Junction *args, RadStream stream, bool chain) {
    if (!args)
        return RAD_E_INVAL;
    const auto &a = *args;
    if (!a.rows || !a.n || a.n % 256 || a.n > 31744)
        return RAD_E_SHAPE;
    if (!a.x || !a.residual || !a.post_weight || !a.weight || !a.codes || !a.scales ||
        a.x == a.residual || a.out == a.residual)
        return RAD_E_INVAL;
    if (a.x_ld < a.n || a.r_ld < a.n || (a.out && a.out_ld < a.n) || a.q_ld < a.n ||
        a.s_ld < a.n / 256 || (a.out == a.x && a.out_ld != a.x_ld))
        return RAD_E_STRIDE;
    const int threads = gen_act_threads(a.rows, a.n);
    if (threads == 1024)
        return (a.fp32 ? emit<1024, true> : emit<1024, false>)(a, stream, chain);
    if (threads == 512)
        return (a.fp32 ? emit<512, true> : emit<512, false>)(a, stream, chain);
    return (a.fp32 ? emit<256, true> : emit<256, false>)(a, stream, chain);
}
