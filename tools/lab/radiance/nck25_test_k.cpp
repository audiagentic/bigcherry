// NCK25 test K: the packed 16/8 sparse reader against the BF16 reader on the same rounded values, bit for bit, and the
// packed store against the stated rounding rule. Synthetic data, one leased gfx1201 device, no model files.
//   nck25_test_k <libr4d.so built with nck04-sparse-i8> <libref.so of the same build>
// Exit 0 only when every case is exact. A mutated build (wrong scale group, or a load site left unpacked) must exit 1.
// Outside the engine a chained launch waits on nothing: the chained cases test its code, not its ordering (test M does).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <hip/hip_runtime.h>
#include <rad_abi.h>
#include <random>
#include <string>
#include <vector>

#define CK(x)                                                                                                        \
    do {                                                                                                             \
        auto e_ = (x);                                                                                               \
        if (e_ != hipSuccess) {                                                                                      \
            fprintf(stderr, "line %d: %s\n", __LINE__, hipGetErrorString(e_));                                       \
            exit(2);                                                                                                 \
        }                                                                                                            \
    } while (0)

namespace {

constexpr int kD = 256, kHeads = 16, kPage = 16, kGroup = 32;
constexpr int kBf16Row = 2 * kD;                             // elements: K then V
constexpr int kPackedRow = 2 * kD + kD + 2 * (kD / kGroup);  // bytes: BF16 K, INT8 V codes, FP16 scales
static_assert(kPackedRow == 784, "rad0056 row");
constexpr int kQ = kHeads * kD;
constexpr int kPlane = kQ + 2 * kD;  // the block's sdsa.qkv row: q, then K, then V, in columns of one plane

const RadKernelInfo *row(const char *path, const char *name) {
    void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        fprintf(stderr, "%s\n", dlerror());
        exit(2);
    }
    auto count = reinterpret_cast<decltype(&rad_kernel_count)>(dlsym(lib, "rad_kernel_count"));
    auto at = reinterpret_cast<decltype(&rad_kernel_at)>(dlsym(lib, "rad_kernel_at"));
    if (!count || !at) exit(2);
    for (int i = 0; i < count(); ++i)
        if (at(i) && at(i)->name && !strcmp(at(i)->name, name) && at(i)->launch) return at(i);
    fprintf(stderr, "%s has no row %s\n", path, name);
    exit(2);
}

// The same rounding as the kernels' f32_to_bf16.
uint16_t to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float from_bf16(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// The store rule of r4d_b16_kv.h: FP16 scale = largest magnitude / 127, rounded up and clamped; codes clamp to +-127.
void pack_values(const uint16_t *v, uint8_t *packed) {
    for (int g = 0; g < kD / kGroup; ++g) {
        float amax = 0.0f;
        for (int i = 0; i < kGroup; ++i) amax = fmaxf(amax, fabsf(from_bf16(v[g * kGroup + i])));
        const _Float16 nearest = static_cast<_Float16>(fminf(amax / 127.0f, 515.5f));
        uint16_t bits;
        memcpy(&bits, &nearest, 2);
        uint32_t b = bits;
        b += static_cast<float>(nearest) * 127.0f < amax ? 1u : 0u;
        b = b < 0x0400u ? 0x0400u : b > 0x6007u ? 0x6007u : b;
        const uint16_t scale_bits = amax > 0.0f ? static_cast<uint16_t>(b) : 0;
        _Float16 scale;
        memcpy(&scale, &scale_bits, 2);
        memcpy(packed + 2 * kD + kD + 2 * g, &scale_bits, 2);
        for (int i = 0; i < kGroup; ++i) {
            const float s = static_cast<float>(scale);
            const float r = s > 0.0f ? rintf(from_bf16(v[g * kGroup + i]) / s) : 0.0f;
            packed[2 * kD + g * kGroup + i] = static_cast<uint8_t>(static_cast<int>(fminf(fmaxf(r, -127.0f), 127.0f)));
        }
    }
}

void unpack_values(const uint8_t *packed, uint16_t *v) {
    for (int d = 0; d < kD; ++d) {
        _Float16 scale;
        memcpy(&scale, packed + 2 * kD + kD + 2 * (d / kGroup), 2);
        v[d] = to_bf16(static_cast<float>(static_cast<int8_t>(packed[2 * kD + d])) * static_cast<float>(scale));
    }
}

enum class Data { Random, Outlier, ZeroGroup, Subnormal, Huge };

uint16_t value(std::mt19937 &gen, Data data, int d) {
    std::normal_distribution<float> n(0.0f, 1.0f);
    float x = n(gen);
    if (data == Data::Outlier && d % kGroup == 3) x *= 4000.0f;
    if (data == Data::ZeroGroup && (d / kGroup) % 2 == 0) x = 0.0f;
    if (data == Data::Subnormal) x = ldexpf(x, -24);  // scales below FP16's normal range
    if (data == Data::Huge) x *= 60000.0f;            // past 65,468, where the FP16 scale stops growing
    return to_bf16(x);
}

struct Table {  // one paged cache; `gap` elements between pages makes the table non-contiguous
    int pages, gap, row;
    std::vector<uint8_t> bytes;
    size_t esize;
    Table(int pages, int gap, int row, size_t esize, uint8_t fill)
        : pages(pages), gap(gap), row(row), bytes((size_t)pages * (kPage * row + gap) * esize, fill), esize(esize) {}
    size_t at(int slot) const { return ((size_t)(slot / kPage) * (kPage * row + gap) + (slot % kPage) * row) * esize; }
    RadTensor tensor(void *data, uint32_t dtype) const {
        return {data, dtype, 4, {pages, 1, kPage, row}, {kPage * row + gap, kPage * row, row, 1}};
    }
};

template <class T> struct Device {
    T *p = nullptr;
    size_t n;
    explicit Device(const std::vector<T> &v) : n(v.size()) {
        CK(hipMalloc(&p, n * sizeof(T)));
        CK(hipMemcpy(p, v.data(), n * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> get() const {
        std::vector<T> v(n);
        CK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
        return v;
    }
    ~Device() { CK(hipFree(p)); }
    Device(const Device &) = delete;
};

void launch(const RadKernelInfo *k, RadArgs a, bool device) {
    void *scratch = nullptr;
    if (device && k->scratch) {
        a.scratch_bytes = k->scratch(&a);
        if (a.scratch_bytes > 0) CK(hipMalloc(&scratch, a.scratch_bytes));
        a.scratch = scratch;
    }
    const int rc = k->launch(&a, nullptr);
    if (rc != RAD_OK) {
        fprintf(stderr, "row %s refused the call: %d\n", k->name, rc);
        exit(2);
    }
    if (device) {
        CK(hipGetLastError());
        CK(hipDeviceSynchronize());
    }
    if (scratch) CK(hipFree(scratch));
}

struct Rows {
    const RadKernelInfo *store, *packed, *bf16, *ref;
};

struct Case {
    const char *name;
    int M, sel;      // query rows, selected slots a row
    int stored;      // tokens written; the last page is partial when not a multiple of 16
    int mask = -1;   // 0..15: positions of every group of four set to -1
    Data data = Data::Random;
    bool paged = false, reversed = false, chain = false, ragged = false, rewrite = false;
    int group = 0;       // 128 or 256: also write the fused int8 codes and FP32 scales of this group size
    bool plane = false;  // q, K and V as the engine lays them out, at the plane's row pitch
};

int run(const Rows &r, const Case &c, uint32_t seed) {
    std::mt19937 gen(seed);
    const int pages = (std::max(c.stored, c.sel) + kPage - 1) / kPage + 1;
    const int tokens = c.stored;

    // Store through the GPU row into a cache that already holds other bytes (a reused page).
    std::vector<uint16_t> k((size_t)tokens * kD), v((size_t)tokens * kD);
    std::vector<int32_t> store_slots(tokens);
    for (int t = 0; t < tokens; ++t) {
        store_slots[t] = c.reversed ? (pages - 1 - t / kPage) * kPage + t % kPage : t;
        for (int d = 0; d < kD; ++d) {
            k[(size_t)t * kD + d] = value(gen, Data::Random, d);
            v[(size_t)t * kD + d] = value(gen, c.data, d);
        }
    }
    // The store row writes a contiguous table only; a paged case spreads the stored pages out afterwards.
    Table s168(pages, 0, kPackedRow, 1, 0xa7), t168(pages, c.paged ? 32 : 0, kPackedRow, 1, 0xa7);
    Device<uint8_t> d168(s168.bytes);
    Device<int32_t> dslots(store_slots);
    auto store = [&] {
        const long pitch = c.plane ? kPlane : 2 * kD, key = c.plane ? kQ : 0;
        std::vector<uint16_t> kv((size_t)tokens * pitch, 0x3c00);
        for (int t = 0; t < tokens; ++t) {
            memcpy(&kv[(size_t)t * pitch + key], &k[(size_t)t * kD], 2 * kD);
            memcpy(&kv[(size_t)t * pitch + key + kD], &v[(size_t)t * kD], 2 * kD);
        }
        Device<uint16_t> dkv(kv);
        RadTensor t[4] = {{dkv.p + key, RAD_BF16, 2, {tokens, kD}, {pitch, 1}},
                          {dkv.p + key + kD, RAD_BF16, 2, {tokens, kD}, {pitch, 1}},
                          {dslots.p, RAD_I32, 1, {tokens}, {1}},
                          s168.tensor(d168.p, RAD_U8)};
        const RadParam p[] = {RAD_INT("head_dim", kD), RAD_INT("block_size", kPage), RAD_INT("n_head_kv", 1),
                              RAD_STR("kv_dtype", "bf16_i8")};
        RadArgs a{};
        a.t = t, a.n_t = 4, a.p = p, a.n_p = 4;
        launch(r.store, a, true);
    };
    store();
    if (c.rewrite) {  // a rejected draft: the same slots are written again with other values
        for (auto &x : v) x = value(gen, c.data, 0);
        store();
    }

    // The expected bytes, the same values as BF16 (exp), and the unrounded ones (orig).
    Table exp(pages, c.paged ? 16 : 0, kBf16Row, 2, 0x3c), orig = exp;
    for (int t = 0; t < tokens; ++t) {
        uint8_t *packed = &s168.bytes[s168.at(store_slots[t])];
        memcpy(packed, &k[(size_t)t * kD], 2 * kD);
        pack_values(&v[(size_t)t * kD], packed);
        uint16_t rounded[kD];
        unpack_values(packed, rounded);
        const size_t e = exp.at(store_slots[t]);
        memcpy(&exp.bytes[e], &k[(size_t)t * kD], 2 * kD);
        memcpy(&exp.bytes[e + 2 * kD], rounded, 2 * kD);
        memcpy(&orig.bytes[e], &k[(size_t)t * kD], 2 * kD);
        memcpy(&orig.bytes[e + 2 * kD], &v[(size_t)t * kD], 2 * kD);
    }
    const std::vector<uint8_t> stored = d168.get();
    const bool stored_exactly = stored == s168.bytes;
    for (int page = 0; page < pages; ++page)
        memcpy(&t168.bytes[t168.at(page * kPage)], &stored[s168.at(page * kPage)], (size_t)kPage * kPackedRow);
    Device<uint8_t> dpaged(t168.bytes);

    // Selected slots: sorted, with gaps when the cache holds more than the selection.
    std::vector<int32_t> slots((size_t)c.M * c.sel, -1), len(c.M);
    for (int m = 0; m < c.M; ++m) {
        len[m] = c.ragged ? std::max(1, c.sel - m) : c.sel;
        std::vector<int> pick(tokens);
        for (int i = 0; i < tokens; ++i) pick[i] = i;
        std::shuffle(pick.begin(), pick.end(), gen);
        pick.resize(std::min(tokens, len[m]));
        std::sort(pick.begin(), pick.end());
        for (int i = 0; i < (int)pick.size(); ++i)
            if (c.mask < 0 || !(c.mask >> (i % 4) & 1)) slots[(size_t)m * c.sel + i] = store_slots[pick[i]];
    }
    const long q_pitch = c.plane ? kPlane : kQ;
    std::vector<uint16_t> q((size_t)c.M * q_pitch);
    for (size_t i = 0; i < q.size(); ++i) q[i] = value(gen, Data::Random, (int)(i % kD));

    const RadParam p[] = {RAD_INT("M", c.M), RAD_INT("heads", kHeads), RAD_INT("head_dim", kD),
                          RAD_INT("block_size", kPage), RAD_F64("scale", 1.0 / 16), RAD_STR("dtype", "bf16"),
                          RAD_STR("kv_dtype", "bf16_i8"), RAD_INT("chain", c.chain)};
    RadParam pb[8];
    std::copy(p, p + 8, pb);
    pb[6] = RAD_STR("kv_dtype", "bf16");
    const size_t out_n = (size_t)c.M * kQ;
    const int scales = c.group ? kD / c.group * kHeads : 0;
    struct Out {
        std::vector<uint16_t> x;
        std::vector<int8_t> codes;
        std::vector<float> scale;
        bool same(const Out &o) const {
            return x == o.x && codes == o.codes &&
                   (scale.empty() || !memcmp(scale.data(), o.scale.data(), scale.size() * sizeof(float)));
        }
        bool nan() const {
            bool n = false;
            for (uint16_t h : x) n |= std::isnan(from_bf16(h));
            for (float s : scale) n |= std::isnan(s);
            return n;
        }
    };
    // Buffers start with a NaN output and, per arm, different code and scale bytes: an unwritten value cannot pass.
    auto blank = [&](uint8_t fill) {
        Out o;
        if (!c.group) fill = 0;  // no fused output: the unused buffers must not differ between the arms
        o.x.assign(out_n, 0x7fc1);
        o.codes.assign(c.group ? out_n : 1, (int8_t)fill);
        o.scale.assign(c.group ? (size_t)c.M * scales : 1, 0.0f);
        memset(o.scale.data(), fill, o.scale.size() * sizeof(float));
        return o;
    };
    auto call = [&](const RadKernelInfo *row_, const Table &table, void *kv, uint32_t dtype, const RadParam *params,
                    void *qp, void *sp, void *lp, void *op, void *cp, void *fp, bool device) {
        RadTensor t[7] = {{qp, RAD_BF16, 2, {c.M, kQ}, {q_pitch, 1}},
                          table.tensor(kv, dtype),
                          {sp, RAD_I32, 2, {c.M, c.sel}, {c.sel, 1}},
                          {lp, RAD_I32, 1, {c.M}, {1}},
                          {op, RAD_BF16, 2, {c.M, kQ}, {kQ, 1}},
                          {cp, RAD_I8, 2, {c.M, kQ}, {kQ, 1}},
                          {fp, RAD_F32, 2, {c.M, scales}, {scales, 1}}};
        RadArgs a{};
        a.t = t, a.n_t = c.group ? 7 : 5, a.p = params, a.n_p = 8;
        launch(row_, a, device);
    };
    Device<uint16_t> dq(q);
    Device<int32_t> ds(slots), dl(len);
    auto gpu = [&](const RadKernelInfo *row_, const Table &table, void *kv, uint32_t dtype, const RadParam *params,
                   uint8_t fill) {
        Out o = blank(fill);
        Device<uint16_t> x(o.x);
        Device<int8_t> codes(o.codes);
        Device<float> sc(o.scale);
        call(row_, table, kv, dtype, params, dq.p, ds.p, dl.p, x.p, codes.p, sc.p, true);
        o.x = x.get(), o.codes = codes.get(), o.scale = sc.get();
        return o;
    };
    Device<uint8_t> dexp(exp.bytes), dorig(orig.bytes);
    const Out A = gpu(r.packed, t168, dpaged.p, RAD_U8, p, 0x5a);
    const Out B = gpu(r.bf16, exp, dexp.p, RAD_BF16, pb, 0xa5);
    const Out D = gpu(r.bf16, orig, dorig.p, RAD_BF16, pb, 0x33);

    size_t unequal = 0;
    for (size_t i = 0; i < out_n; ++i) unequal += A.x[i] != B.x[i];
    double format = 0;
    for (size_t i = 0; i < out_n; ++i) format = fmax(format, fabs(from_bf16(A.x[i]) - from_bf16(D.x[i])));

    // libref, where the CPU cost allows: exactly equal to itself on the two forms. Its distance from the GPU is reported.
    const char *ref = "skipped";
    double ref_gap = 0;
    if ((long)c.M * c.sel <= 1 << 16) {
        auto cpu = [&](const Table &table, const uint8_t *kv, uint32_t dtype, const RadParam *params, uint8_t fill) {
            Out o = blank(fill);
            call(r.ref, table, (void *)kv, dtype, params, q.data(), slots.data(), len.data(), o.x.data(), o.codes.data(),
                 o.scale.data(), false);
            return o;
        };
        const Out C = cpu(t168, t168.bytes.data(), RAD_U8, p, 0x5a);
        const Out Bref = cpu(exp, exp.bytes.data(), RAD_BF16, pb, 0xa5);
        ref = C.same(Bref) && !C.nan() ? "exact" : "DIFFERS";
        for (size_t i = 0; i < out_n; ++i) ref_gap = fmax(ref_gap, fabs(from_bf16(A.x[i]) - from_bf16(C.x[i])));
    }
    const bool same = A.same(B), nan = A.nan();
    const bool ok = stored_exactly && same && !nan && strcmp(ref, "DIFFERS");
    printf("%s %s M %d sel %d stored %d mask %d group %d: store %s, packed %s BF16 (%zu of %zu outputs differ), "
           "libref %s (gap to GPU %.3g), format %.3g%s\n",
           ok ? "ok  " : "FAIL", c.name, c.M, c.sel, c.stored, c.mask, c.group, stored_exactly ? "exact" : "DIFFERS",
           same ? "==" : "!=", unequal, out_n, ref, ref_gap, format, nan ? ", NaN" : "");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    const Rows rows{row(argv[1], "kv_store_page16_b16i8"), row(argv[1], "mqa_attn_sparse_h256_b16i8"),
                    row(argv[1], "mqa_attn_sparse_h256_bf16"), row(argv[2], "ref_mqa_attn_sparse")};
    std::vector<Case> cases;
    for (int M : {1, 2, 65, 1024, 2048}) cases.push_back({"prefill", M, 256, 2048});
    for (int n : {1, 3, 4, 5, 15, 16, 17, 2047, 2048}) cases.push_back({"prefill-length", 2, n, n});
    cases.push_back({"prefill-selected", 65, 2048, 5000});
    cases.push_back({"last-row", 1, 2048, 2048});
    for (int M : {1, 4, 8}) cases.push_back({"decode", M, 2048, 3001, -1, Data::Random, false, false, false, true});
    for (int M : {4, 8, 16, 32})
        for (bool chain : {false, true})
            cases.push_back({chain ? "verify-chained" : "verify", M, 257, 600, -1, Data::Random, false, false, chain});
    for (int M : {8, 2048}) cases.push_back({"rejected", M, 256, 512, -1, Data::Random, false, false, false, false, true});
    // The four load sites are contiguous or paged, full or masked groups; every mask runs on both table forms.
    for (bool paged : {false, true}) {
        for (int mask = 0; mask < 16; ++mask)
            for (int M : {1, 65}) cases.push_back({paged ? "paged-mask" : "flat-mask", M, 64, 333, mask, Data::Random, paged});
        for (int tail = 1; tail <= 15; ++tail) cases.push_back({"partial-page", 2, 48, 32 + tail, -1, Data::Random, paged});
        cases.push_back({"reversed", 8, 512, 1024, -1, Data::Random, paged, true});
        for (Data data : {Data::Outlier, Data::ZeroGroup, Data::Subnormal}) {
            const char *name = data == Data::Outlier ? "outlier" : data == Data::ZeroGroup ? "zero-group" : "subnormal";
            cases.push_back({name, 4, 128, 256, -1, data, paged});
        }
    }
    // The outputs the engine fuses into the attention row when the next layer takes int8.
    for (int group : {128, 256})
        for (int M : {1, 8, 65, 2048})
            cases.push_back({"fused", M, 256, 600, -1, Data::Random, false, false, false, false, false, group});
    // The engine's plane layout, for the store and the read.
    for (bool paged : {false, true}) {
        cases.push_back({"plane", 8, 257, 600, -1, Data::Random, paged, false, false, false, false, 0, true});
        cases.push_back({"plane-fused", 65, 256, 600, -1, Data::Random, paged, false, false, false, false, 128, true});
        cases.push_back({"scale-limit", 4, 128, 256, -1, Data::Huge, paged});
    }
    int failed = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        failed += run(rows, cases[i], 25 + (uint32_t)i);
        fflush(stdout);
    }
    printf("cases %zu failed %d\n", cases.size(), failed);
    return failed ? 1 : 0;
}
