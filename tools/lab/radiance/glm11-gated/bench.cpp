// Run only under a card lease. No op registration or engine changes.
#include "device/aql.h"
#include "device/device.h"
#include "rad_plugin.h"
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
static uint16_t bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return (u + 32767 + ((u >> 16) & 1)) >> 16;
}
static void run(Row control, Row candidate, unsigned m, unsigned n, unsigned pad, bool out, int mode,
                bool chain, bool timing) {
    const unsigned ld = n + pad, sd = n / 256 + pad, gd = 2 * n + pad;
    Buffer gu(2 * m * gd), codes(m * ld), scales(4 * m * sd), y(2 * m * ld);
    std::vector<uint16_t> input(m * gd);
    for (unsigned i = 0; i < m; ++i)
        for (unsigned j = 0; j < 2 * n; ++j)
            input[i * gd + j] = bf(i % 11 == 1 ? 0.f : float(int((j * 113 + i * 137) % 1009) - 504) / 128.f);
    gu.upload(input.data());
    std::vector<RadTensor> ts{matrix(gu, RAD_BF16, m, 2 * n, gd), matrix(codes, RAD_I8, m, n, ld),
                              matrix(scales, RAD_F32, m, n / 256, sd),
                              out ? matrix(y, RAD_BF16, m, n, ld) : RadTensor{}};
    std::vector<RadParam> ps{RAD_INT("group", 256), RAD_INT("mode", mode), RAD_INT("n", n)};
    if (mode == 3) {
        ps.push_back(RAD_F64("gate_cap", 2.5));
        ps.push_back(RAD_F64("up_cap", 3.25));
    }
    Op a(control, ts, ps, chain), b(candidate, ts, ps, chain);
    auto bytes = [&](Op &op) {
        codes.fill(0xa5);
        scales.fill(0xa5);
        y.fill(0xa5);
        op();
        std::vector<unsigned char> v;
        codes.append(v);
        scales.append(v);
        y.append(v);
        auto padding = [&](size_t off, unsigned width, unsigned stride, unsigned unit) {
            for (unsigned i = 0; i < m; ++i)
                for (unsigned j = width * unit; j < stride * unit; ++j)
                    require(v[off + i * stride * unit + j] == 0xa5, "padding");
        };
        padding(0, n, ld, 1);
        padding(codes.size, n / 256, sd, 4);
        padding(codes.size + scales.size, out ? n : 0, ld, 2);
        return v;
    };
    std::printf("case m=%u n=%u pad=%u mode=%d y=%d chain=%d\n", m, n, pad, mode, out, chain);
    if (!timing) {
        b.tensors[0].shape[0] = 0;
        require(candidate->launch(&b.a, stream) == RAD_E_SHAPE, "zero rows");
        b.tensors[0].shape[0] = m;
        require(bytes(a) == bytes(b), "output mismatch");
        return;
    }
    RadEvent start, end;
    CHECK(rad_event_create(&start));
    CHECK(rad_event_create(&end));
    for (unsigned pass = 0; pass < 16; ++pass) {
        bool test = (pass % 4 == 1 || pass % 4 == 2);
        Op &op = test ? b : a;
        CHECK(rad_event_record(start, stream));
        for (unsigned i = 0; i < 32; ++i)
            op();
        CHECK(rad_event_record(end, stream));
        CHECK(rad_event_sync(end));
        float ms = 0;
        CHECK(rad_event_elapsed_ms(start, end, &ms));
        require(ms > 0, "timer");
        std::printf("pass=%u arm=%c us=%.5f\n", pass, test ? 'B' : 'A', ms * 1000 / 32);
    }
    rad_event_destroy(start);
    rad_event_destroy(end);
}
int main(int argc, char **argv) {
    require(argc == 4, "bench control.so experiment.so --rows|--run");
    auto a = find(library(argv[1]), "gated_had_quant_iq8r_bc");
    auto b = find(library(argv[2]), "gated_had_quant_iq8r_xtx");
    if (!std::strcmp(argv[3], "--rows"))
        return 0;
    require(!std::strcmp(argv[3], "--run"), "expected --run");
    CHECK(rad_dev_set(0));
    RadDeviceProps p{};
    CHECK(rad_dev_props(0, &p));
    require(!p.is_host_backend && !std::strcmp(p.arch, "gfx1100"), "expected gfx1100");
    rad::aql::set_profiling_enabled(true);
    CHECK(rad_stream_create(&stream, 0));
    for (bool timing : {false, true})
        for (bool chain : {false, true}) {
            rad_dev_chain_infer(chain ? 2 : 0);
            require(bool(rad::aql::chains(stream)) == chain, "chain mode");
            for (unsigned m :
                 {1, 2, 4, 5, 8, 16, 32, 33, 64, 65, 72, 73, 120, 121, 128, 255, 256, 257, 512, 1024, 2048}) {
                if (timing) {
                    if (m == 1 || m == 8 || m == 16 || m == 32 || m == 64 || m == 128 || m == 256 ||
                        m == 512 || m == 1024 || m == 2048)
                        for (unsigned n : {5120, 7424, 9984})
                            run(a, b, m, n, 0, false, 0, chain, true);
                } else
                    for (unsigned n : {256, 512, 2048, 4096, 5120, 7424, 8192, 9984})
                        for (int mode : {0, 1, 3})
                            for (bool output : {false, true})
                                for (unsigned pad : {0u, 4u})
                                    run(a, b, m, n, pad, output, mode, chain, false);
            }
        }
    rad_stream_destroy(stream);
    std::puts("PASS");
}
