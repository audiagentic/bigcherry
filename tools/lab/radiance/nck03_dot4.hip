// Decode projection probe, one wave per output. Run under the exclusive GPU lease.
// Inputs are a RAD file, the byte offset reported by rad-info for expert 0's up
// projection, and the HIP device number. This fixture expects ten consecutive
// 4096x768 up / 768x4096 down pairs, each with its E8M0 plane after the codes.
// Optionally pass 16 as a fourth argument to rotate through 16 sets of ten.
#include <hip/hip_runtime.h>
#include "rad_plugin.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <vector>

static void ok(hipError_t rc) {
    if (rc != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(rc));
        std::exit(2);
    }
}

// Four independent nibbles. Select the signed magnitude table with the sign bit.
// Keep the activation's even and odd elements in separate packed dwords.
__device__ inline unsigned expand4(unsigned x) {
    const unsigned idx = x & 0x07070707u;
    const unsigned pos = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, idx);
    const unsigned neg = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, idx);
    const unsigned sign = ((x >> 3) & 0x01010101u) * 255u;
    return (pos & ~sign) | (neg & sign);
}

__device__ inline int dot(unsigned x, unsigned w, int sum) {
#if defined(__gfx1030__)
    return __builtin_amdgcn_sdot4(x, w, sum, false);
#else
    return __builtin_amdgcn_sudot4(true, x, true, w, sum, false);
#endif
}

// Same wave layout, E4M3 activations, no second rounding. Place exponent and
// mantissa directly into half fields, then compensate the two bias differences
// (15-1 and 15-7) in FP32. This requires preserved FP16 subnormals.
using Pair = __fp16 __attribute__((ext_vector_type(2)));
__device__ inline float float_dot(unsigned w, unsigned a0, unsigned a1, float acc) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned wb = w >> (8 * i);
        unsigned ab = (i < 2 ? a0 : a1) >> (16 * (i % 2));
        wb = (wb & 15u) | ((wb & 240u) << 12);
        ab = (ab & 255u) | ((ab & 65280u) << 8);
        unsigned wh = ((wb & 0x70007u) << 9) | ((wb & 0x80008u) << 12);
        unsigned ah = ((ab & 0x7f007fu) << 7) | ((ab & 0x800080u) << 8);
        acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(Pair, wh), __builtin_bit_cast(Pair, ah), acc, false);
    }
    return acc;
}
enum Path { Expanded, Packed, E4M3 };
template <Path path>
__global__ void gemv(const unsigned *weights, const unsigned char *scales, const unsigned *a,
                     const float *act_scale, float *y, int n, int groups, bool down) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= 10 * n)
        return;
    const int lane = threadIdx.x % 32;
    float sum = 0;
    for (int j = lane; j < groups; j += 32) {
        const int g = row * groups + j;
        const int x = (down ? row / n * groups : 0) + j;
        int partial = 0;
        float fp = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = g * 4 + i;
            if constexpr (path == E4M3) {
                fp = float_dot(weights[p], a[x * 8 + i * 2], a[x * 8 + i * 2 + 1], fp);
                continue;
            }
            const unsigned lo = path == Packed ? expand4(weights[p]) : weights[p * 2];
            const unsigned hi = path == Packed ? expand4(weights[p] >> 4) : weights[p * 2 + 1];
            partial = dot(a[x * 8 + i * 2], lo, partial);
            partial = dot(a[x * 8 + i * 2 + 1], hi, partial);
        }
        const unsigned e = scales[g];
        const float sw = __uint_as_float(e == 255 ? 0x7fc00000u : e ? e << 23 : 0x00400000u);
        sum += ((path == E4M3 ? fp * 0x1p22f : float(partial) * 0.5f) * act_scale[x]) * sw;
    }
    for (int i = 16; i; i /= 2)
        sum += __shfl_down(sum, i, 32);
    if (!lane)
        y[row] = sum;
}

template <class T> static T *upload(const std::vector<T> &h) {
    T *d;
    ok(hipMalloc(&d, h.size() * sizeof(T)));
    ok(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    return d;
}

static int run(std::ifstream &model, std::streamoff offset, bool down, int sets) {
    const int k = down ? 4096 : 768, n = down ? 768 : 4096;
    const int groups = k / 32, rows = 10 * n, inputs = down ? 10 * k : k;
    const int bytes = n * k / 2 + n * groups;
    std::vector<unsigned char> w(sets * rows * k / 2), s(sets * rows * groups), wide(sets * rows * k),
        a(inputs);
    for (int e = 0; e < sets * 10; ++e) {
        model.seekg(offset + (2 * e + int(down)) * bytes);
        model.read((char *)w.data() + e * n * k / 2, n * k / 2);
        model.read((char *)s.data() + e * n * groups, n * groups);
        if (!model)
            return 2;
    }
    if (*std::max_element(s.begin(), s.end()) == 255)
        return 2;
    std::mt19937 rng(20261221);
    std::normal_distribution<float> normal;
    std::vector<float> bf(inputs), qa(inputs), fp8(inputs), ax(inputs / 32);
    for (int i = 0; i < inputs; ++i) {
        float v = normal(rng);
        if (down)
            v = v > 0 ? v * v : 0;
        bf[i] = rad_bf16_to_f32(rad_f32_to_bf16(v));
        ax[i / 32] = std::max(ax[i / 32], std::abs(bf[i]));
    }
    std::vector<float> e4scale(ax.size());
    for (size_t i = 0; i < ax.size(); ++i) {
        e4scale[i] = ax[i] ? std::exp2(std::ceil(std::log2(ax[i] / 448.f))) : 1.f;
        ax[i] = ax[i] ? ax[i] / 127.f : 1.f;
    }
    std::vector<unsigned char> e4codes(inputs);
    auto perm = [](int i) { return (i & ~7) + (i % 2) * 4 + (i % 8) / 2; };
    for (int i = 0; i < inputs; ++i) {
        const float scale = ax[i / 32];
        const int code = scale ? int(std::nearbyint(bf[i] / scale)) : 0;
        a[perm(i)] = (unsigned char)code;
        qa[i] = code * scale;
        const float f = e4scale[i / 32];
        e4codes[i] = rad_f32_to_fp8e4m3(bf[i] / f);
        fp8[i] = rad_fp8e4m3_to_f32(e4codes[i]) * f;
    }
    std::vector<float> y(rows), integer(rows), e4ref(rows);
    double error = 0, fp8_error = 0, norm = 0;
    for (int r = 0; r < rows; ++r) {
        double exact = 0, quant = 0, e4 = 0;
        for (int j = 0; j < k; ++j) {
            const int idx = r * k + j, x = (down ? r / n * k : 0) + j;
            const float value = rad_fp4e2m1_to_f32((w[idx / 2] >> (4 * (j % 2))) & 15);
            wide[perm(idx)] = (unsigned char)(int)(value * 2);
            const double weight = value * rad_e8m0_to_f32(s[idx / 32]);
            exact += weight * bf[x];
            quant += weight * qa[x];
            e4 += weight * fp8[x];
        }
        integer[r] = float(quant);
        e4ref[r] = float(e4);
        norm += exact * exact;
        fp8_error += (e4 - exact) * (e4 - exact);
        error += (quant - exact) * (quant - exact);
    }
    for (int idx = rows * k; idx < sets * rows * k; ++idx) {
        const float value = rad_fp4e2m1_to_f32((w[idx / 2] >> (4 * (idx % 2))) & 15);
        wide[perm(idx)] = (unsigned char)(int)(value * 2);
    }
    auto dw = upload(w), di = upload(wide), ds = upload(s), da = upload(a);
    auto dx = upload(ax), dy = upload(y);
    auto def = upload(e4codes);
    auto dscale = upload(e4scale);
    hipEvent_t begin, end;
    ok(hipEventCreate(&begin));
    ok(hipEventCreate(&end));
    int failed = 0;
    for (Path path : {Packed, Expanded, E4M3, E4M3, Expanded, Packed}) {
        auto launch = [&](int iter) {
            const int r = (iter % sets) * rows;
            const dim3 grid((rows + 7) / 8);
            if (path == E4M3)
                gemv<E4M3><<<grid, 256>>>((unsigned *)(dw + r * k / 2), ds + r * groups, (unsigned *)def,
                                          dscale, dy, n, groups, down);
            else if (path == Packed)
                gemv<Packed><<<grid, 256>>>((unsigned *)(dw + r * k / 2), ds + r * groups, (unsigned *)da, dx,
                                            dy, n, groups, down);
            else
                gemv<Expanded><<<grid, 256>>>((unsigned *)(di + r * k), ds + r * groups, (unsigned *)da, dx,
                                              dy, n, groups, down);
        };
        for (int i = 0; i < 10; ++i)
            launch(i);
        ok(hipEventRecord(begin));
        for (int i = 0; i < 200; ++i)
            launch(i);
        ok(hipEventRecord(end));
        ok(hipEventSynchronize(end));
        float ms;
        ok(hipEventElapsedTime(&ms, begin, end));
        launch(0); // Check the same reference even after rotating through more experts.
        ok(hipMemcpy(y.data(), dy, rows * sizeof(float), hipMemcpyDeviceToHost));
        double sq = 0;
        for (int r = 0; r < rows; ++r)
            sq += std::pow(double(y[r]) - (path == E4M3 ? e4ref[r] : integer[r]), 2);
        std::printf("K=%d N=%d path=%s us=%.3f numeric_rel=%.3g activation_rel=%.3g e4m3_rel=%.3g\n", k, n,
                    path == E4M3     ? "e4m3"
                    : path == Packed ? "packed"
                                     : "expanded",
                    ms * 5, std::sqrt(sq / norm), std::sqrt(error / norm), std::sqrt(fp8_error / norm));
        failed |= !(norm > 0 && sq / norm < 1e-10);
    }
    ok(hipEventDestroy(begin));
    ok(hipEventDestroy(end));
    for (auto p : {dw, di, ds, da, def})
        ok(hipFree(p));
    ok(hipFree(dscale));
    ok(hipFree(dx));
    ok(hipFree(dy));
    return failed;
}

int main(int argc, char **argv) {
    if (argc != 4 && argc != 5)
        return 2;
    const int sets = argc == 5 ? std::stoi(argv[4]) : 1;
    if (sets != 1 && sets != 16)
        return 2;
    const int id = std::atoi(argv[3]);
    ok(hipSetDevice(id));
    hipDeviceProp_t prop{};
    ok(hipGetDeviceProperties(&prop, id));
    std::printf("device=%d arch=%s sets=%d\n", id, prop.gcnArchName, sets);
    std::ifstream f(argv[1], std::ios::binary);
    const auto offset = std::stoll(argv[2]);
    int result = run(f, offset, false, sets);
    return result | run(f, offset, true, sets);
}
