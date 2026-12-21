// NCK03. Link one patched libr3d translation unit against the matching libref and libr4d.
// Run under the GPU lease. Pass RAD path and expert offset for M=1 timings, omit both for synthetic checks.
#include <hip/hip_runtime.h>
#include "r3d_plugin.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <fstream>
#include <random>

extern "C" int r4d_rad_moe_mxfp4(const RadArgs *, RadStream);
using Kernel = int (*)(const RadArgs *, RadStream);

extern "C" int ref_moe_gemm_q(const RadArgs *, RadStream);

static void check(hipError_t rc) {
    if (rc != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(rc));
        std::exit(2);
    }
}

static int compare(int m, bool down, int group, Kernel kernel, std::ifstream &model, std::streamoff offset) {
    constexpr int experts = 10;
    const int k = down ? 4096 : 768, n = down ? 768 : 4096;
    const int rows = m * experts, ar = down ? rows : m;
    RadTensor cpu[10]{}, gpu[10]{};
    std::vector<unsigned char> host[9];
    auto tensor = [&](int i, unsigned dtype, int bits, std::initializer_list<int> dims) {
        RadTensor &t = cpu[i];
        t.dtype = dtype;
        t.rank = dims.size();
        int64_t count = 1;
        for (int d = int(t.rank) - 1; d >= 0; --d) {
            t.stride[d] = count;
            t.shape[d] = dims.begin()[d];
            count *= t.shape[d];
        }
        host[i].resize(count * bits / 8);
        t.data = host[i].data();
    };
    tensor(0, RAD_F8E4M3, 8, {ar, k});
    tensor(1, RAD_F32, 32, {ar, k / group});
    tensor(4, RAD_I32, 32, {rows});
    tensor(5, RAD_I32, 32, {experts + 1});
    tensor(8, RAD_BF16, 16, {rows, n});
    for (int i : {2, 6}) {
        tensor(i, RAD_FP4E2M1, 4, {experts / 2, n, k});
        tensor(i + 1, RAD_E8M0, 8, {experts / 2, n, k / 32});
        for (size_t j = 0; j < host[i].size(); ++j)
            host[i][j] = (j * 37 + j / 43 + i) & 255;
        for (size_t j = 0; j < host[i + 1].size(); ++j)
            host[i + 1][j] = 125 + (j + i) % 5;
    }
    for (size_t j = 0; j < host[0].size(); ++j)
        host[0][j] = 40 + (j * 7 + j / 17) % 24;
    for (int j = 0; j < ar * (k / group); ++j)
        static_cast<float *>(cpu[1].data)[j] = (1 + j % 7) * 0.125f;
    if (model.is_open()) {
        // Split consecutive expert pairs into even and odd tables for the production API.
        const int payload = n * k / 2, scales = n * k / 32;
        for (int e = 0; e < experts; ++e) {
            model.seekg(offset + (2 * e + int(down)) * (payload + scales));
            const int slot = e % 2 ? 6 : 2;
            model.read((char *)host[slot].data() + (e / 2) * payload, payload);
            model.read((char *)host[slot + 1].data() + (e / 2) * scales, scales);
            if (!model)
                std::exit(2);
        }
        std::mt19937 rng(20261221);
        std::normal_distribution<float> normal;
        for (int i = 0; i < ar * k; i += 32) {
            float values[32], peak = 0;
            for (float &v : values) {
                v = normal(rng);
                if (down)
                    v = v > 0 ? v * v : 0;
                v = rad_bf16_to_f32(rad_f32_to_bf16(v));
                peak = std::max(peak, std::abs(v));
            }
            float scale = peak ? std::exp2(std::ceil(std::log2(peak / 448.f))) : 1.f;
            static_cast<float *>(cpu[1].data)[i / 32] = scale;
            for (int j = 0; j < 32; ++j)
                host[0][i + j] = rad_f32_to_fp8e4m3(values[j] / scale);
        }
    }
    for (int i = 0; i < rows; ++i)
        static_cast<int *>(cpu[4].data)[i] = (i % m) * experts + i / m;
    for (int e = 0; e <= experts; ++e)
        static_cast<int *>(cpu[5].data)[e] = e * m;
    for (int i = 0; i < 9; ++i) {
        gpu[i] = cpu[i];
        check(hipMalloc(&gpu[i].data, host[i].size()));
        check(hipMemcpy(gpu[i].data, cpu[i].data, host[i].size(), hipMemcpyHostToDevice));
    }
    RadParam p[] = {RAD_INT("M", rows),
                    RAD_INT("N", n),
                    RAD_INT("K", k),
                    RAD_INT("n_expert", experts),
                    RAD_INT("top_k", experts),
                    RAD_INT("group", 128),
                    RAD_STR("dtype", "mxfp4a8"),
                    RAD_STR("a_order", down ? "sorted" : "token"),
                    RAD_INT("a_group", group)};
    RadArgs a{cpu, 10, p, group == 128 ? 8 : 9, nullptr, 0, nullptr, 0, 1};
    const int ref = ref_moe_gemm_q(&a, nullptr);
    a.t = gpu;
    const int dev = kernel(&a, nullptr);
    if (model.is_open() && !dev) {
        hipEvent_t begin, end;
        check(hipEventCreate(&begin));
        check(hipEventCreate(&end));
        for (int trial = 0; trial < 2; ++trial) {
            for (int i = 0; i < 10; ++i)
                if (kernel(&a, nullptr))
                    std::exit(2);
            check(hipEventRecord(begin));
            for (int i = 0; i < 200; ++i)
                if (kernel(&a, nullptr))
                    std::exit(2);
            check(hipEventRecord(end));
            check(hipEventSynchronize(end));
            float ms;
            check(hipEventElapsedTime(&ms, begin, end));
            std::printf("native K=%d N=%d us=%.3f\n", k, n, ms * 5);
        }
        check(hipEventDestroy(begin));
        check(hipEventDestroy(end));
    }
    std::vector<uint16_t> result(rows * n);
    check(hipMemcpy(result.data(), gpu[8].data, host[8].size(), hipMemcpyDeviceToHost));
    for (int i = 0; i < 9; ++i)
        check(hipFree(gpu[i].data));
    int mismatches = 0;
    double sq = 0, norm = 0, peak = 0;
    auto decode = [](uint16_t bits) {
        const uint32_t word = uint32_t(bits) << 16;
        float value;
        std::memcpy(&value, &word, sizeof(value));
        return double(value);
    };
    for (int i = 0; i < rows * n; ++i) {
        const auto want = static_cast<uint16_t *>(cpu[8].data)[i];
        const double diff = decode(result[i]) - decode(want);
        if (result[i] != want && ++mismatches == 1)
            std::printf("first mismatch [%d] ref=%04x device=%04x ", i, want, result[i]);
        peak = std::max(peak, std::abs(diff));
        sq += diff * diff;
        norm += decode(want) * decode(want);
    }
    std::printf("M=%d K=%d N=%d group=%d ref=%d device=%d mismatches=%d/%d max_abs=%g rel_l2=%g\n", m, k, n,
                group, ref, dev, mismatches, rows * n, peak, std::sqrt(sq / norm));
    return ref || dev || mismatches;
}

int main(int argc, char **argv) {
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    Kernel kernel = nullptr;
    if (!std::strncmp(prop.gcnArchName, "gfx1100", 7))
        kernel = r3d_rad_moe_gemm_mxfp4a8;
    if (!std::strncmp(prop.gcnArchName, "gfx1201", 7))
        kernel = r4d_rad_moe_mxfp4;
    if (!kernel || (argc != 1 && argc != 3))
        return 2;
    std::printf("arch=%s\n", prop.gcnArchName);
    std::ifstream model;
    if (argc == 3) {
        model.open(argv[1], std::ios::binary);
        if (!model)
            return 2;
    }
    int errors = 0;
    for (int group : {32, 128})
        for (int m : {1, 4, 16})
            for (bool down : {false, true}) {
                if (argc == 3 && (m != 1 || group != 32))
                    continue;
                errors += compare(m, down, group, kernel, model, argc == 3 ? std::stoll(argv[2]) : 0);
            }
    return errors != 0;
}
