// HY01, one token or a short verification pass. Consume the existing signed I4 fragment tiles in place.
// A wave computes 16 output channels. Two half waves cover alternate eight
// values of each group of 16, then add across the wave before rounding.
#include <hip/hip_runtime.h>
#include "r4d_plugin.h"
#include "r4d_args.h"
#include "r4d_emit.h"
#include <cstring>

// Full helper table by default. A TP rank instead sees a compact, even
// number of experts split between two alternating pointer tables.
#ifndef HY41_LOCAL_EXPERTS
#define HY41_LOCAL_EXPERTS 512
#endif
namespace {
#ifndef HY41_RUNTIME_WIDTH
constexpr int local_experts = HY41_LOCAL_EXPERTS;
static_assert(local_experts == 512 || local_experts == 212 || local_experts == 204 || local_experts == 192 || local_experts == 184 || local_experts == 172 || local_experts == 164);
#endif
struct Planes {
    const uint4* const* codes;
    const unsigned short* const* scales;
};
__device__ __forceinline__ float e4(unsigned v) {
    // Interpret the E4M3 payload with half's bias and compensate by 256.
    unsigned short bits = ((v & 127) << 7) | ((v & 128) << 8);
    return float(__builtin_bit_cast(_Float16, bits)) * 256.f;
}
__device__ __forceinline__ float hy_dot(const unsigned* x, const float* scale, const uint4* w,
                                         const unsigned short* ws, unsigned ar, unsigned lane) {
    float sum = 0;
#pragma unroll 3
    for (unsigned g = 0; g < 12; ++g) {
        float dot = 0;
#pragma unroll
        for (unsigned b = 0; b < 2; ++b) {
            const uint4 words = w[(2 * g + b) * 32];
            const unsigned packed[] = {words.x, words.y, words.z, words.w};
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                unsigned base = ar * 384 + g * 32 + b * 16 + j * 4 + (lane / 16) * 2;
                const unsigned a = x[base], c = x[base + 1];
#pragma unroll
                for (unsigned i = 0; i < 4; ++i) {
                    unsigned q = packed[j] >> (8*i);
                    dot += e4(a >> (8*i)) * float(int((q & 15) ^ 8) - 8);
                    dot += e4(c >> (8*i)) * float(int(((q >> 4) & 15) ^ 8) - 8);
                }
            }
        }
        sum += dot * scale[ar * 12 + g] * __uint_as_float(unsigned(ws[g]) << 16);
    }
    sum += __shfl_xor(sum, 16, 32);
    return sum;
}
__global__ void direct(const unsigned* x, const float* scale, Planes even, Planes odd, const int* offsets,
                       unsigned short* y, unsigned width, bool down, const int* sorted, unsigned count) {
    const unsigned row = blockIdx.y, lane = threadIdx.x;
    const unsigned tile = blockIdx.x;
    const unsigned col = tile * 16 + (lane % 16);
    if (row >= unsigned(offsets[count])) {
        if (lane < 16) y[row * width + col] = 0;
        return;
    }
    unsigned lo = 0;
#pragma unroll
    for (unsigned bit = 256; bit; bit >>= 1)
        if (lo + bit < count && unsigned(offsets[lo + bit]) <= row) lo += bit;
    const Planes p = (lo & 1) ? odd : even;
    const uint4* w = p.codes[lo / 2] + tile * 24 * 32 + lane;
    const unsigned short* ws = p.scales[lo / 2] + col * 12;
    const unsigned ar = down ? row : (gridDim.y == 16 ? 0 : unsigned(sorted[row]) / 16);
    const float sum = hy_dot(x, scale, w, ws, ar, lane);
    if (lane < 16) {
        unsigned v = __float_as_uint(sum);
        y[row * width + col] = (v + 0x7fff + ((v >> 16) & 1)) >> 16;
    }
}

#ifdef HY41_XTX_PROMPT
#include "xtx_prompt.h"
#endif
}

#ifndef HY_CHECK
#ifdef HY41_DUAL
extern "C" int hy_w4_212(const RadArgs*, RadStream);
#endif
extern "C" int hy_w4(const RadArgs* a, RadStream stream) {
    auto get = [&](const char* key) { return r4d_geti_or(a, key, -1); };
#ifdef HY41_DUAL
    if (get("n_expert") == 212) return hy_w4_212(a, stream);
#endif
#ifdef HY41_RUNTIME_WIDTH
    const auto local_experts = get("n_expert");
    if (local_experts < 96 || local_experts > 256 || local_experts % 4)
        return r4d_rad_moe_gemm_w4a8(a, stream);
#endif
    const auto* t = a->t;
    const unsigned n = get("N");
    const bool down = n == 1536;
    const char* dt = r4d_gets(a, "dtype");
    const char* order = r4d_gets(a, "a_order");
    bool ok = dt && !strcmp(dt, "w4a8") && get("K") == 1536 &&
              (n == 3072 || down) && get("n_expert") == local_experts && get("top_k") == 16 &&
              get("group") == 128 && order && !strcmp(order, down ? "sorted" : "token") &&
              a->n_t >= 9 && t[0].dtype == RAD_F8E4M3 && t[1].dtype == RAD_F32 &&
              t[5].dtype == RAD_I32 && t[8].dtype == RAD_BF16 &&
              get("N_odd") == n && get("K_odd") == 1536 &&
              get("parts") == (down ? 1 : 2) && r4d_numel(&t[5]) >= local_experts + 1;
    long long rows = 0, routes = 0;
    ok = ok && r4d_rows_pitch(&t[8], n, &routes) == n &&
         (routes >= 16 && routes <= 16384 && routes % 16 == 0) &&
         t[4].dtype == RAD_I32 && r4d_numel(&t[4]) >= routes &&
         rad_tensor_is_contiguous(&t[4]) && rad_tensor_is_contiguous(&t[5]) &&
         r4d_rows_pitch(&t[0], 1536, &rows) == 1536 && rows == (down ? routes : routes / 16) &&
         r4d_rows_pitch(&t[1], 12, &rows) == 12 && rows == (down ? routes : routes / 16);
    for (int i = 0; ok && i < 9; ++i) ok = t[i].data != nullptr;
    for (int i : {2, 3, 6, 7}) {
        const bool scales = i & 1;
        const int width = scales ? 12 : 1536;
        ok = ok && t[i].rank == 3 && t[i].dtype == (scales ? unsigned(RAD_BF16) : unsigned(R4D_DT_MOEW4)) &&
             t[i].shape[0] >= local_experts / 2 && t[i].shape[1] >= n && t[i].shape[2] >= width &&
             t[i].stride[0] == 0 && t[i].stride[1] == width && t[i].stride[2] == 1;
    }
#ifndef HY41_XTX_PROMPT
    ok = ok && routes <= 128;
#endif
    if (!ok) return r4d_rad_moe_gemm_w4a8(a, stream);
    auto planes = [&](int i) { return Planes{(const uint4* const*)t[i].data, (const unsigned short* const*)t[i+1].data}; };

#ifdef HY41_XTX_PROMPT
    if (routes > 128) {
        static thread_local bool called[2]{};
        if (!called[down]) {
            called[down] = true;
            fprintf(stderr, "HY01 prompt WMMA N=%u rows=%lld\n", n, routes/16);
        }
        return R4D_EMIT(stream, xtx_prompt, dim3(n/xtx_columns, unsigned(routes/16) + local_experts),
                        dim3(32), 0, (const unsigned*)t[0].data, (const float*)t[1].data, planes(2),
                        planes(6), (const int*)t[5].data, (unsigned short*)t[8].data, n, down,
                        (const int*)t[4].data, unsigned(routes));
    }
#endif
    static thread_local bool seen[9][2]{};
    if (!seen[routes/16][down]) {
        seen[routes/16][down] = true;
        fprintf(stderr, "HY01 direct W4 N=%u rows=%lld\n", n, routes/16);
    }
    return R4D_EMIT(stream, direct, dim3(n / 16, unsigned(routes)), dim3(32), 0,
                    (const unsigned*)t[0].data, (const float*)t[1].data, planes(2), planes(6),
                    (const int*)t[5].data, (unsigned short*)t[8].data, n, down, (const int*)t[4].data, unsigned(local_experts));
}
#endif
