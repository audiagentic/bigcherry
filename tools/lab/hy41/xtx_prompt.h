#pragma once
#error "ENG39: xtx_prompt is quarantined after GPU page faults, including fixed residency"
// Private Hy4.1 gfx1100 path. Each wave owns 16 sorted routes of one
// expert. Each half wave needs all 16 K values, including the other
// half's eight values in the stored RDNA4 fragment.
static_assert(local_experts == 172);
using HalfFragment = _Float16 __attribute__((ext_vector_type(16)));
using HalfPair = _Float16 __attribute__((ext_vector_type(2)));
using DotFragment = float __attribute__((ext_vector_type(8)));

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

constexpr unsigned xtx_columns = 32;
__global__ void xtx_prompt(const unsigned *x, const float *scale, Planes even, Planes odd, const int *offsets,
                           unsigned short *y, unsigned width, bool down, const int *sorted, unsigned routes) {
    // The starts floor(offset/16) + expert reserve enough blocks for
    // each partial tile, with at most one unused block per expert.
    const unsigned group = blockIdx.y;
    unsigned id = 0;
#pragma unroll
    for (unsigned bit = 128; bit; bit >>= 1) {
        const unsigned next = id + bit;
        if (next <= local_experts && next + unsigned(offsets[next]) / 16 <= group)
            id = next;
    }
    const unsigned begin = offsets[id];
    const unsigned row = begin + (group - id - begin / 16) * 16;
    const unsigned end = id == local_experts ? routes : unsigned(offsets[id + 1]);
    if (row >= end)
        return;
    const unsigned lane = threadIdx.x, index = lane & 15;
    const unsigned col = blockIdx.x * xtx_columns + index;
    if (id == local_experts) {
        for (unsigned r = row; r < end && r < row + 16; ++r)
            y[r * width + blockIdx.x * xtx_columns + lane] = 0;
        return;
    }
    const Planes p = id & 1 ? odd : even;
    const auto *codes = p.codes[id / 2] + blockIdx.x * 2 * 24 * 32 + index;
    const auto *scales = p.scales[id / 2] + col * 12;
    const unsigned src = row + index < end ? row + index : row;
    const unsigned ar = down ? src : unsigned(sorted[src]) / 16;
    const auto *input = reinterpret_cast<const uint4 *>(x + ar * 384);
    DotFragment sum[2] = {};
#pragma unroll 2
    for (int g = 0; g < 12; ++g) {
        const float s = scale[ar * 12 + g] * 256.f;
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
                    dot[k] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, weights4(l[j], h[j]), dot[k]);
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
