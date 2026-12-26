// Run only under a card lease. No op registration or engine changes.
#include "device/aql.h"
#include "device/device.h"
#include "junction.h"
#include "rad_device.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

static void require(bool ok, const char *what) {
    if (!ok) {
        std::fprintf(stderr, "failed: %s\n", what);
        std::exit(1);
    }
}
#define CHECK(x) require((x) == RAD_OK, #x)
static RadStream stream;
static std::FILE *bytes_out;
static void *library(const std::string &path) {
    auto lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        std::fprintf(stderr, "%s\n", dlerror());
        std::exit(1);
    }
    return lib;
}
template <class T> T symbol(void *lib, const char *name) {
    auto fn = reinterpret_cast<T>(dlsym(lib, name));
    require(fn != nullptr, name);
    return fn;
}
using Row = const RadKernelInfo *;
static Row find(void *lib, const char *name) {
    auto at = symbol<Row (*)(int)>(lib, "rad_kernel_at");
    auto chain = symbol<int (*)(int)>(lib, "rad_kernel_chain");
    int count = symbol<int (*)()>(lib, "rad_kernel_count")();
    for (int i = 0; i < count; ++i) {
        Row row = at(i);
        if (row && !std::strcmp(row->name, name)) {
            std::printf("row=%s chain=%d\n", name, chain(i));
            require(row->launch && chain(i) == 2, name);
            return row;
        }
    }
    require(false, name);
    return nullptr;
}

struct Buffer {
    void *ptr;
    size_t size;
    explicit Buffer(size_t bytes) : ptr(rad_dev_alloc(bytes, RAD_MEM_DEVICE)), size(bytes) {
        require(ptr, "device allocation");
    }
    Buffer(const Buffer &) = delete;
    ~Buffer() { rad_dev_free(ptr, RAD_MEM_DEVICE); }
    void fill(unsigned value) { CHECK(rad_memset_async(ptr, value, size, stream)); }
    void upload(const void *data) {
        CHECK(rad_memcpy_async(ptr, data, size, stream));
        CHECK(rad_stream_sync(stream));
    }
    void append(std::vector<unsigned char> &data) {
        auto offset = data.size();
        data.resize(offset + size);
        CHECK(rad_memcpy_async(data.data() + offset, ptr, size, stream));
        CHECK(rad_stream_sync(stream));
    }
};

static RadTensor matrix(Buffer &b, int type, unsigned m, unsigned n, unsigned ld = 0) {
    RadTensor t{};
    t.data = b.ptr;
    t.dtype = type;
    t.rank = 2;
    t.shape[0] = m;
    t.shape[1] = n;
    t.stride[0] = ld ? ld : n;
    t.stride[1] = 1;
    return t;
}

struct Op {
    Row row;
    std::vector<RadTensor> tensors;
    std::vector<RadParam> params;
    RadArgs a{};
    Op(Row r, std::vector<RadTensor> t, std::vector<RadParam> p, bool chain)
        : row(r), tensors(std::move(t)), params(std::move(p)) {
        params.push_back(RAD_INT("chain", chain));
        a.world_size = 1;
        a.t = tensors.data();
        a.n_t = tensors.size();
        a.p = params.data();
        a.n_p = params.size();
        if (row->scratch) {
            auto bytes = row->scratch(&a);
            require(bytes >= 0, "scratch size");
            if (bytes) {
                a.scratch_bytes = bytes;
                a.scratch = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
                require(a.scratch, "scratch");
            }
        }
    }
    Op(const Op &) = delete;
    ~Op() {
        if (a.scratch)
            rad_dev_free(a.scratch, RAD_MEM_DEVICE);
    }
    void operator()() {
        int rc = row->launch(&a, stream);
        if (rc) {
            std::fprintf(stderr, "%s rc=%d\n", row->name, rc);
            std::exit(1);
        }
    }
};

struct Linear {
    Buffer weight, scales;
    Op op;
    Linear(Row row, unsigned m, unsigned k, unsigned n, Buffer &x, Buffer &xs, Buffer &y, bool chain)
        : weight(k * n), scales(2 * k * n / 256), op(row,
                                                     {matrix(x, RAD_I8, m, k),
                                                      matrix(xs, RAD_F32, m, k / 256),
                                                      matrix(weight, RAD_I8, n, k),
                                                      matrix(scales, RAD_BF16, n, k / 256),
                                                      matrix(y, RAD_BF16, m, n),
                                                      {},
                                                      {}},
                                                     {RAD_INT("M", m), RAD_INT("N", n), RAD_INT("K", k),
                                                      RAD_INT("group", 256), RAD_STR("dtype", "i8a8h")},
                                                     chain) {
        // Synthetic packed bytes. Every physical scale has the same valid BF16 value.
        weight.fill(1);
        std::vector<uint16_t> scale(scales.size / 2, 0x3c00);
        scales.upload(scale.data());
    }
};

struct Rows {
    Row norm, add, quant, gemm;
    Launch fused;
};
static uint16_t bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return (u + 32767 + ((u >> 16) & 1)) >> 16;
}

static void run(const Rows &ops, unsigned m, unsigned n, unsigned pad, bool fp32, bool output,
                bool chain, unsigned k = 0, unsigned next = 0) {
    const unsigned ld = n + pad, sd = n / 256 + pad;
    const size_t bytes = 2 * m * ld;
    Buffer x(bytes), r(bytes), saved(bytes), tmp(bytes), out(bytes), q(m * ld), sc(4 * m * sd);
    Buffer w(n * (fp32 ? 4 : 2)), wp(w.size);
    std::vector<uint16_t> input(m * ld), residual(m * ld);
    std::vector<float> gf(n);
    std::vector<uint16_t> gb(n);
    for (unsigned i = 0; i < n; ++i) {
        gf[i] = float(int(i % 17) - 8) / 32.f;
        gb[i] = bf(gf[i]);
    }
    auto upload = [&](Buffer &b) {
        if (fp32)
            b.upload(gf.data());
        else
            b.upload(gb.data());
    };
    // For width 256 the post gain is exactly one. The first row then
    // adds half a BF16 ulp to 1, alternating even and odd low bits.
    upload(w);
    std::reverse(gf.begin(), gf.end());
    std::reverse(gb.begin(), gb.end());
    if (n == 256) {
        std::fill(gf.begin(), gf.end(), 0);
        std::fill(gb.begin(), gb.end(), 0);
    }
    upload(wp);
    for (unsigned i = 0; i < m; ++i) {
        if (i % 7 == 6)
            continue; // zero row
        for (unsigned j = n > 256 ? 256 : 0; j < n; ++j) {
            input[i * ld + j] = bf(float(int((i * 7 + j * 13) % 127) - 63) / 64.f);
            residual[i * ld + j] = bf(float(int((i + j * 17) % 51) - 25) / 32.f);
        }
    }
    if (n == 256) {
        for (unsigned j = 0; j < n; ++j) {
            input[j] = bf(1.f);
            residual[j] = bf((j % 2 ? 3.f : 1.f) / 256.f);
        }
    }
    x.upload(input.data());
    saved.upload(residual.data());
    // In serving the completed sum, post-norm and unrotated output share h.
    Buffer &post = k ? x : tmp, &norm_out = k ? x : out;
    Junction a{(uint16_t *)x.ptr,
               (uint16_t *)r.ptr,
               output ? (uint16_t *)norm_out.ptr : nullptr,
               wp.ptr,
               w.ptr,
               (int8_t *)q.ptr,
               (float *)sc.ptr,
               m,
               n,
               ld,
               ld,
               ld,
               ld,
               sd,
               1e-8f,
               1e-5f,
               1.f,
               fp32};
    auto mat = [&](Buffer &b) { return matrix(b, RAD_BF16, m, n, ld); };
    int wt = fp32 ? RAD_F32 : RAD_BF16;
    Op norm(ops.norm, {mat(x), matrix(wp, wt, 1, n), mat(post)},
            {RAD_INT("n", n), RAD_F64("eps", a.post_eps), RAD_F64("wadd", a.wadd)}, chain);
    Op add(ops.add, {mat(r), mat(post), mat(r)}, {RAD_INT("n", n)}, chain);
    Op quant(ops.quant,
             {mat(r),
              {},
              matrix(w, wt, 1, n),
              matrix(q, RAD_I8, m, n, ld),
              matrix(sc, RAD_F32, m, n / 256, sd),
              output ? mat(norm_out) : RadTensor{}},
             {RAD_INT("n", n), RAD_INT("group", 256), RAD_F64("eps", a.eps), RAD_F64("wadd", a.wadd)},
             chain);
    auto reset = [&] {
        CHECK(rad_memcpy_async(r.ptr, saved.ptr, bytes, stream));
        q.fill(0xa5);
        sc.fill(0xa5);
        out.fill(0xa5);
        CHECK(rad_stream_sync(stream));
    };
    auto middle = [&](bool fused) {
        if (fused)
            CHECK(ops.fused(&a, stream, chain));
        else {
            norm();
            add();
            quant();
        }
    };
    auto snapshot = [&] {
        CHECK(rad_stream_sync(stream));
        std::vector<unsigned char> v;
        r.append(v);
        norm_out.append(v);
        q.append(v);
        sc.append(v);
        return v;
    };
    std::printf("m=%u n=%u pad=%u fp32=%d output=%d chain=%d k=%u next=%u\n", m, n, pad, fp32, output,
                chain, k, next);
    if (!k) {
        auto invalid = a;
        invalid.rows = 0;
        require(ops.fused(&invalid, stream, chain) == RAD_E_SHAPE, "zero rows");
        invalid = a;
        --invalid.n;
        require(ops.fused(&invalid, stream, chain) == RAD_E_SHAPE, "partial group");
        invalid = a;
        invalid.s_ld = a.n / 256 - 1;
        require(ops.fused(&invalid, stream, chain) == RAD_E_STRIDE, "scale pitch");
        reset();
        middle(false);
        auto ref = snapshot();
        reset();
        middle(true);
        auto test = snapshot();
        require(ref == test, "residual/output/codes/scales or padding");
        require(std::fwrite(test.data(), 1, test.size(), bytes_out) == test.size(), "byte dump");
        auto padding = [&](size_t offset, unsigned width, unsigned stride, unsigned unit) {
            for (unsigned i = 0; i < m; ++i)
                for (unsigned j = width * unit; j < stride * unit; ++j)
                    require(test[offset + i * stride * unit + j] == 0xa5, "changed padding");
        };
        padding(bytes, output ? n : 0, ld, 2);
        padding(2 * bytes, n, ld, 1);
        padding(2 * bytes + q.size, n / 256, sd, 4);
        if (n == 256) {
            uint16_t words[2];
            std::memcpy(words, test.data(), sizeof words);
            require(words[0] == bf(1.f) && words[1] == bf(1.f + 2.f / 128.f), "tie rounding");
        }
        return;
    }

    Buffer in(m * k), is(4 * m * k / 256), y(2 * m * next);
    in.fill(1);
    std::vector<float> ones(m * k / 256, 1.f / 64);
    is.upload(ones.data());
    Linear before(ops.gemm, m, k, n, in, is, x, chain), after(ops.gemm, m, n, next, q, sc, y, chain);
    auto issue = [&](bool fused) {
        before.op();
        middle(fused);
        after.op();
    };
    reset();
    issue(false);
    auto ref = snapshot();
    y.append(ref);
    reset();
    issue(true);
    auto test = snapshot();
    y.append(test);
    require(test == ref, "whole chain bytes");
    RadEvent start, end;
    CHECK(rad_event_create(&start));
    CHECK(rad_event_create(&end));
    for (unsigned pass = 0; pass < 12; ++pass) {
        bool fused = (pass % 4 == 1 || pass % 4 == 2);
        reset();
        CHECK(rad_event_record(start, stream));
        for (unsigned i = 0; i < 64; ++i)
            issue(fused);
        CHECK(rad_event_record(end, stream));
        CHECK(rad_event_sync(end));
        float ms = 0;
        CHECK(rad_event_elapsed_ms(start, end, &ms));
        require(ms > 0, "device timer");
        std::printf("pass=%u arm=%c us=%.5f\n", pass, fused ? 'B' : 'A', ms * 1000 / 64);
    }
    rad_event_destroy(start);
    rad_event_destroy(end);
}

int main(int argc, char **argv) {
    require(argc == 4 || argc == 5, "bench KERNEL_DIR JUNCTION_SO gfx1100|gfx1201 DUMP");
    const bool xtx = !std::strcmp(argv[3], "gfx1100");
    require(xtx || !std::strcmp(argv[3], "gfx1201"), "arch");
    const std::string dir = std::string(argv[1]) + "/";
    auto gen = library(dir + (xtx ? "libgeneric_gfx11.so" : "libgeneric.so"));
    auto bc = library(dir + (xtx ? "libr3d-bc.so" : "libr4d-bc.so"));
    Rows ops{find(gen, "rmsnorm_bf16"), find(gen, "add_bf16"),
             find(xtx ? bc : library(dir + "libr4d.so"),
                  xtx ? "rmsnorm_had_quant_iq8r_bc" : "rmsnorm_had_quant_iq8r"),
             find(bc, "gemm_iq8r_nt_m16_bc"), nullptr};
    if (!std::strcmp(argv[2], "--rows"))
        return 0;
    require(argc == 5, "supply a new path for the byte dump");
    bytes_out = std::fopen(argv[4], "wbx");
    require(bytes_out, "open new byte dump");
    auto candidate = library(argv[2]);
    require(symbol<int (*)()>(candidate, "junction_chain")() == 2, "chain 2");
    ops.fused = symbol<Launch>(candidate, "junction_launch");
    CHECK(rad_dev_set(0));
    RadDeviceProps p{};
    CHECK(rad_dev_props(0, &p));
    require(!p.is_host_backend && !std::strcmp(argv[3], p.arch), "wrong card");
    rad::aql::set_profiling_enabled(true);
    rad_dev_chain_infer(2);
    CHECK(rad_stream_create(&stream, 0));
    require(rad::aql::chains(stream), "AQL chains unavailable");
    for (unsigned m = 1; m <= 65; ++m)
        for (unsigned n : {256, 6656})
            for (bool f : {false, true})
                for (bool y : {false, true})
                    run(ops, m == 65 ? 2048 : m, n, f ? 8 : 0, f, y, m <= 64);
    require(std::fclose(bytes_out) == 0, "close byte dump");
    for (bool chain : {true, false}) {
        rad_dev_chain_infer(chain ? 2 : 0);
        require(bool(rad::aql::chains(stream)) == chain, "chain mode");
        for (unsigned m : {1, 8, 32, 64}) {
            run(ops, m, 6656, 0, true, true, chain, xtx ? 1024 : 2048, xtx ? 14848 : 10240);
            run(ops, m, 6656, 0, true, true, chain, xtx ? 7424 : 5120, xtx ? 1024 : 2048);
        }
    }
    rad_stream_destroy(stream);
}
