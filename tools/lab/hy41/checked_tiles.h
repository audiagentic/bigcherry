#pragma once
// Reference is populated from host-side bindings, independently of the
// table read by each wave. Only a matching pointer may feed a product.
struct Guard {
    void *args[9];
    void *weight[4][86];
    unsigned routes, width;
    unsigned error;
};
static_assert(local_experts == 172);
using HalfFragment = _Float16 __attribute__((ext_vector_type(16)));
using HalfPair = _Float16 __attribute__((ext_vector_type(2)));
using DotFragment = float __attribute__((ext_vector_type(8)));

// Standalone arithmetic isolation only. Keep the wave, tables, bounds
// and output unchanged. Build with -ffp-contract=off to match the plugin.
#ifndef HY_MATH_STEP
#define HY_MATH_STEP 0
#endif
static_assert(HY_MATH_STEP >= 0 && HY_MATH_STEP <= 4);
constexpr bool separate_add = HY_MATH_STEP >= 1;
constexpr bool shim_order = HY_MATH_STEP >= 2;
constexpr bool restore_exponent = HY_MATH_STEP >= 3;
constexpr bool use_bfloat = HY_MATH_STEP >= 4;

__device__ inline DotFragment checked_product(HalfFragment a, HalfFragment b, DotFragment sum) {
    // K groups 0,2,1,3. Both operands get the same permutation.
    if constexpr (shim_order) {
        a = __builtin_shufflevector(a, a, 0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15);
        b = __builtin_shufflevector(b, b, 0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15);
    }
    if constexpr (restore_exponent)
        a *= (_Float16)256;
    if constexpr (use_bfloat) {
        using BF = __bf16 __attribute__((ext_vector_type(16)));
        // Both source grids are exact in BF16. Take the high FP32 bits
        // explicitly because gfx1100 has no direct half to BF16 cast.
        using Bits = unsigned short __attribute__((ext_vector_type(16)));
        Bits x, y;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            x[i] = __float_as_uint(float(a[i])) >> 16;
            y[i] = __float_as_uint(float(b[i])) >> 16;
        }
        return sum + __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            __builtin_bit_cast(BF, x), __builtin_bit_cast(BF, y), DotFragment{});
    }
    if constexpr (separate_add)
        return sum + __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, DotFragment{});
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, sum);
}

__device__ inline HalfFragment activations(uint4 data) {
    const unsigned words[] = {data.x, data.y, data.z, data.w};
    union {
        unsigned bits[8];
        HalfFragment v;
    } a;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // E4M3 shifted into half without rebiasing. The 8 exponent
        // steps are restored in the scale, once per 128 products.
        const unsigned w = words[i];
        const unsigned high = ((w >> 1) & 0x3f3f3f3fu) | (w & 0x80808080u);
        const unsigned low = (w << 7) & 0x80808080u;
        a.bits[2 * i] = __builtin_amdgcn_perm(high, low, 0x05010400u);
        a.bits[2 * i + 1] = __builtin_amdgcn_perm(high, low, 0x07030602u);
    }
    return a.v;
}

__device__ inline HalfFragment weights4(unsigned lo, unsigned hi) {
    const unsigned words[] = {lo, hi};
    union {
        HalfPair pair[8];
        HalfFragment v;
    } b;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            // Bias signed nibbles by eight. With a high byte of 0x64
            // each half holds 1024 plus the biased integer exactly.
            unsigned bytes = ((words[i] >> (4 * j)) & 0x0f0f0f0fu) ^ 0x08080808u;
            unsigned left = __builtin_amdgcn_perm(0x64646464u, bytes, 0x04010400u);
            unsigned right = __builtin_amdgcn_perm(0x64646464u, bytes, 0x04030402u);
            b.pair[i * 4 + 2 * j] = __builtin_bit_cast(HalfPair, left) - (_Float16)1032;
            b.pair[i * 4 + 2 * j + 1] = __builtin_bit_cast(HalfPair, right) - (_Float16)1032;
        }
    }
    return b.v;
}

// Diagnostic replacement for the quarantined kernel. Validate the launch
// packet against a separate record before reading any route or table.
// Keep the device-side report in the private stream, never a global.

__device__ inline void report(Guard *g, unsigned code) {
    if (threadIdx.x == 0)
        atomicCAS(&g->error, 0u, code);
}
__global__ void checked_tiles(const unsigned *x, const float *scale, Planes even, Planes odd,
                              const int *offsets, unsigned short *y, unsigned width, bool down,
                              const int *sorted, unsigned routes, Guard *g, unsigned long long complement) {
    if (!g || (~(unsigned long long)g) != complement)
        return;
    if ((width != 1536 && width != 3072) || down != (width == 1536) || g->width != width || routes <= 128 ||
        routes > 16384 || routes % 16 || routes != g->routes || blockDim.x != 32 || gridDim.x != width / 32 ||
        gridDim.y != routes / 16 + 172 || x != g->args[0] || scale != g->args[1] || even.codes != g->args[2] ||
        even.scales != g->args[3] || sorted != g->args[4] || offsets != g->args[5] || odd.codes != g->args[6] ||
        odd.scales != g->args[7] || y != g->args[8]) {
        report(g, 1);
        return;
    }
    const unsigned group = blockIdx.y;
    unsigned id = 0;
#pragma unroll
    for (unsigned bit = 128; bit; bit >>= 1) {
        const unsigned next = id + bit;
        if (next <= 172 && next + unsigned(offsets[next]) / 16 <= group)
            id = next;
    }
    const unsigned begin = offsets[id], end = id == 172 ? routes : unsigned(offsets[id + 1]);
    if (begin > end || end > routes || group < id + begin / 16) {
        report(g, 2);
        return;
    }
    const unsigned row = begin + 16 * (group - id - begin / 16);
    if (row >= end)
        return;
    const unsigned lane = threadIdx.x, index = lane & 15;
    const unsigned col = blockIdx.x * 32 + index;
    if (id == 172) {
        for (unsigned r = row; r < end && r < row + 16; ++r)
            y[r * width + blockIdx.x * 32 + lane] = 0;
        return;
    }
    const unsigned src = row + index < end ? row + index : row;
    const unsigned ar = down ? src : unsigned(sorted[src]) / 16;
    if (__any(ar >= (down ? routes : routes / 16))) {
        report(g, 3);
        return;
    }
    const unsigned parity = id & 1u, slot = id / 2;
    const Planes p = parity ? odd : even;
    const uint4 *data = p.codes[slot];
    const unsigned short *coeff = p.scales[slot];
    if (!data || !coeff || data != g->weight[2 * parity][slot] || coeff != g->weight[2 * parity + 1][slot]) {
        report(g, 256 + id);
        return;
    }
    const auto *codes = data + blockIdx.x * 1536 + index;
    const auto *scales = coeff + col * 12;
    const auto *input = reinterpret_cast<const uint4 *>(x + ar * 384);
    DotFragment sum[2] = {};
#pragma unroll 2
    for (int g = 0; g < 12; ++g) {
        const float s = scale[ar * 12 + g] * (restore_exponent ? 1.f : 256.f);
        DotFragment dot[2] = {};
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const uint4 *w = codes + (2 * g + b) * 32;
            const uint4 lo[] = {w[0], w[768]}, hi[] = {w[16], w[784]};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const auto a = activations(input[g * 8 + b * 4 + j]);
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    unsigned l[] = {lo[k].x, lo[k].y, lo[k].z, lo[k].w};
                    unsigned h[] = {hi[k].x, hi[k].y, hi[k].z, hi[k].w};
                    dot[k] = checked_product(a, weights4(l[j], h[j]), dot[k]);
                }
            }
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float ws = __uint_as_float(unsigned(scales[k * 192 + g]) << 16);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                sum[k][j] += dot[k][j] * __shfl(s, 2 * j + (lane >> 4), 16) * ws;
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned r = row + 2 * j + (lane >> 4);
        if (r < end) {
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                unsigned v = __float_as_uint(sum[k][j]);
                y[r * width + col + 16 * k] = (v + 0x7fff + ((v >> 16) & 1)) >> 16;
            }
        }
    }
}
