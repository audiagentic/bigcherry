// Standalone HIP check. Use a four-card lease with R9700 first and RDNA2 last.
#include "fourth.hip"
#include <random>

using namespace fourth;

// Test the exact integer instruction path and signed packing against a
// scalar reference. Both projection widths use the same fragment addressing.
template <bool Down> void scalar() {
    constexpr int n = Down ? hidden : 2 * hidden;
    auto work = std::make_unique<Work>();
    auto *w = alloc<Work>();
    auto *dst = alloc<unsigned char>(expert_bytes);
    std::vector<unsigned char> bytes(expert_bytes);
    std::mt19937 rng(13);
    auto *a = (signed char *)(Down ? work->q[0] : work->in[0].q);
    auto *scale = Down ? work->s[0] : work->in[0].s;
    auto *codes = bytes.data() + (Down ? gate_bytes : 0);
    auto *ws = reinterpret_cast<uint16_t *>(codes + n * hidden / 2);
    for (int j = 0; j < hidden; ++j)
        a[j] = int(rng() % 255) - 127;
    for (int g = 0; g < 12; ++g)
        scale[g] = 1.f / 128;
    std::vector<uint16_t> expected(n);
    for (int c = 0; c < n; ++c) {
        int dot = 0;
        for (int g = 0; g < 12; ++g)
            ws[c * 12 + g] = 0x3f80;
        for (int j = 0; j < hidden; ++j) {
            const int v = int(rng() % 16) - 8;
            unsigned idx =
                (c / 16 * 24 + j / 64) * 512 + (c % 16 + j % 16 / 8 * 16) * 16 + j % 64 / 16 * 4 + j % 4;
            codes[idx] |= (v & 15) << (j % 8 / 4 * 4);
            dot += a[j] * v;
        }
        float f = dot / 128.f;
        uint32_t u;
        std::memcpy(&u, &f, 4);
        expected[c] = (u + 0x7fff + ((u >> 16) & 1)) >> 16;
    }
    check(hipMemcpy(dst, bytes.data(), bytes.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(w, work.get(), sizeof(Work), hipMemcpyHostToDevice));
    project<Down, true><<<dim3(n / 64, 1), 128>>>(dst, w);
    check(hipGetLastError());
    check(hipMemcpy(work.get(), w, sizeof(Work), hipMemcpyDeviceToHost));
    const uint16_t *y = Down ? work->out[0] : work->gu[0];
    if (!std::equal(expected.begin(), expected.end(), y))
        fail("INT8 signed dot");
    std::printf("INT8 scalar N=%d exact\n", n);
    check(hipFree(w));
    check(hipFree(dst));
}

template <bool I8> void speed(int n) {
    hipEvent_t start, stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    for (int i = 0; i < 20; i++)
        ex.compute<I8>(n);
    check(hipEventRecord(start, ex.stream));
    for (int i = 0; i < 300; i++)
        ex.compute<I8>(n);
    check(hipEventRecord(stop, ex.stream));
    check(hipEventSynchronize(stop));
    float ms = 0;
    check(hipEventElapsedTime(&ms, start, stop));
    std::printf("%s routes=%d device_us=%.2f\n", I8 ? "int8" : "fp8", n, ms * 1000 / 300);
    check(hipEventDestroy(start));
    check(hipEventDestroy(stop));
}

int main(int argc, char **argv) {
    const int lanes = argc == 1 ? 0 : std::atoi(argv[1]);
    if (lanes < 0 || lanes > 2)
        fail("expect 0, 1 or 2 lanes");
    static_assert(partition(3, 4) == 3 && partition(4, 4) == 2 && partition(5, 4) == 3 &&
                  partition(128, 0) == 128);
    check(hipSetDevice(3));
    hipDeviceProp_t p{};
    check(hipGetDeviceProperties(&p, 3));
    if (std::strncmp(p.gcnArchName, "gfx1030", 7))
        fail("expected gfx1030");
    scalar<true>();
    scalar<false>();
    ex.aux = 3;
    ex.primary = 0;
    ex.w = alloc<Work>();
    ex.weights = alloc<unsigned char>(expert_bytes * copies);
    check(hipMemset(ex.weights, 0x31, expert_bytes * copies));
    check(hipStreamCreateWithFlags(&ex.stream, hipStreamNonBlocking));
    auto work = std::make_unique<Work>();
    for (int i = 0; i < 16; i++) {
        work->in[i].weight = i;
        for (auto &x : work->in[i].q)
            x = 0x44213221;
        for (auto &x : work->in[i].s)
            x = 0.01f;
    }
    check(hipMemcpy(ex.w, work.get(), sizeof(Work), hipMemcpyHostToDevice));
    for (int n : {1, 4, 8, 16}) {
        speed<false>(n);
        speed<true>(n);
    }
    check(hipSetDevice(0));
    check(hipGetDeviceProperties(&p, 0));
    if (std::strncmp(p.gcnArchName, "gfx1201", 7))
        fail("expected gfx1201");
    hipStream_t stream;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    check(hipHostMalloc(&ex.h, sizeof(Channel),
                        hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable));
    std::memset(ex.h, 0, sizeof(*ex.h));
    Device init{};
    for (int i = 0; i < local; i++)
        init.order[1][i] = i;
    init.i8 = true;
    init.split_at = lanes == 2 ? 4 : 0;
    check(hipDeviceGetAttribute(&ex.primary_khz, hipDeviceAttributeWallClockRate, 0));
    init.step = 96;
    init.floor = 0;
    ex.d = alloc<Device>();
    check(hipMemcpy(ex.d, &init, sizeof(init), hipMemcpyHostToDevice));
    auto *ids = alloc<int>(max_routes);
    auto *q = alloc<unsigned>(batch * hidden / 4);
    auto *s = alloc<float>(batch * 12);
    auto *pos = alloc<int>();
    auto *out = alloc<uint16_t>(hidden * max_routes);
    // FP8 448 converts to signed 127. Exercise the actual primary packing
    // and the return path with a nonzero vector, including on graph replay.
    check(hipMemsetAsync(q, 0x7e, batch * hidden, stream));
    check(hipStreamSynchronize(stream));
    float scales[batch * 12];
    for (int i = 0; i < batch * 12; ++i)
        scales[i] = (1 + i / 12) / 512.f;
    check(hipMemcpy(s, scales, sizeof(scales), hipMemcpyHostToDevice));
    check(hipSetDevice(3));
    ex.i8 = true;
    ex.capture(true);
    for (int n = 1; n <= Executor::cached; ++n) {
        ex.h->in[0].weight = 0;
        std::memcpy(ex.h->in, work->in, n * sizeof(Input));
        check(hipMemsetAsync(ex.w, 0, sizeof(Work), ex.stream));
        ex.enqueue(n);
        check(hipStreamSynchronize(ex.stream));
        std::vector<uint16_t> ref(n * hidden);
        std::memcpy(ref.data(), ex.h->out, n * hidden * 2);
        std::memset(ex.h->out, 0, n * hidden * 2);
        check(hipMemsetAsync(ex.w, 0, sizeof(Work), ex.stream));
        check(hipGraphLaunch(ex.sequence[n], ex.stream));
        check(hipStreamSynchronize(ex.stream));
        if (std::memcmp(ref.data(), ex.h->out, n * hidden * 2) ||
            std::all_of(ref.begin(), ref.end(), [](auto x) { return x == 0; })) {
            std::fprintf(stderr, "n=%d ref=%u replay=%u\n", n, ref[0], ex.h->out[0][0]);
            fail("graph replay");
        }
        for (bool replay : {false, true}) {
            auto t = std::chrono::steady_clock::now();
            for (int i = 0; i < 300; i++) {
                if (replay)
                    check(hipGraphLaunch(ex.sequence[n], ex.stream));
                else
                    ex.enqueue(n);
                check(hipStreamSynchronize(ex.stream));
            }
            double us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count();
            std::printf("int8 routes=%d replay=%d transfer_compute_us=%.2f\n", n, int(replay), us / 300);
        }
    }
    for (int row = 0; row < batch; ++row) {
        auto &in = ex.h->in[row];
        in.weight = row;
        for (unsigned &x : in.q)
            x = 0x7f7f7f7f;
        for (float &x : in.s)
            x = scales[12 * row] * (448.f / 127.f);
    }
    ex.enqueue(batch);
    check(hipStreamSynchronize(ex.stream));
    uint16_t reference[batch][hidden];
    std::memcpy(reference, ex.h->out, sizeof(reference));
    if (!reference[0][0] || reference[0][0] == reference[1][0])
        fail("channel reference");
    if (lanes)
        ex.arm(lanes);
    else
        ex.thread = std::thread(&Executor::serve, &ex);
    check(hipSetDevice(0));
    std::vector<uint16_t> actual(max_routes * hidden);
    for (int i = 0; i < 1000; ++i) {
        // Exercise zero, odd and even counts, both maps and multi-tile
        // continuation up to all 128 top-k slots. Each row differs.
        int before[max_routes] = {}, after[max_routes] = {};
        int rows = i % batch + 1, width = i % 17, held = width * 96;
        int n = rows * width, base = rows * top - n;
        for (int j = 0; j < rows * top; ++j)
            before[j] = j % top;
        check(hipMemcpyAsync(ids, before, sizeof(before), hipMemcpyHostToDevice, stream));
        check(hipMemcpyAsync(pos, &held, 4, hipMemcpyHostToDevice, stream));
        send<<<1, 256, 0, stream>>>(ex.d, ex.h, ids, q, s, pos, rows, 1);
        check(hipMemsetAsync(ids, 0xff, sizeof(before), stream));
        const bool inverse = (i / 136) % 2;
        join<<<1, 256, 0, stream>>>(ex.d, ex.h, out, ids, rows, inverse);
        check(hipMemcpyAsync(after, ids, sizeof(after), hipMemcpyDeviceToHost, stream));
        if (n)
            check(hipMemcpyAsync(actual.data(), out + base * hidden, n * hidden * 2, hipMemcpyDeviceToHost,
                                 stream));
        check(hipStreamSynchronize(stream));
        for (int j = 0; j < n; j++) {
            if (std::memcmp(reference[j / width], actual.data() + j * hidden, hidden * 2) ||
                ex.h->in[j].weight != j % width || ex.h->in[j].q[0] != 0x7f7f7f7f)
                fail("channel data");
        }
        for (int j = 0; j < rows * top; j++) {
            int expected = -1;
            if (inverse && j % top < width)
                expected = base + (j / top) * width + j % top;
            if (!inverse && j >= base)
                expected = ((j - base) / width) * top + (j - base) % width;
            if (after[j] != expected)
                fail("route join");
        }
        if (i == 480)
            std::this_thread::sleep_for(std::chrono::milliseconds(60));
    }
    if (lanes) {
        ex.stop.store(true);
        for (int i = 0; i < lanes; ++i)
            ex.queues[i].drain();
        auto &first = ex.queues[0];
        if (!first.early || (lanes == 2 && (!first.splits || first.splits != ex.queues[1].calls)))
            fail("missing prequeue or split");
        std::printf("PASS queued=%d calls=%llu early=%llu splits=%llu\n", lanes, first.calls, first.early,
                    first.splits);

        check(hipSetDevice(0));
    }
    check(hipStreamDestroy(stream));
    check(hipFree(ids));
    check(hipFree(q));
    check(hipFree(s));
    check(hipFree(pos));
    check(hipFree(out));
    std::puts("PASS 1000 changing pressure batches");
}
