// Standalone HIP check. Expose tensor ranks first and the expert-only device last.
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
            // Start at the file boundary, before the loader deals codes to lanes.
            codes[(c * hidden + j) / 2] |= (v & 15) << (4 * (j % 2));
            dot += a[j] * v;
        }
        float f = dot / 128.f;
        uint32_t u;
        std::memcpy(&u, &f, 4);
        expected[c] = (u + 0x7fff + ((u >> 16) & 1)) >> 16;
    }
    pack_expert(bytes.data());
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
    auto &ex = executors[0];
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
    auto &ex = executors[0];
    const bool paired = argc > 1 && std::strcmp(argv[1], "sync") == 0;
    const int lanes = argc == 1 ? 0 : paired ? 1 : std::atoi(argv[1]);
    const bool sum = argc > 2 && std::strcmp(argv[2], "sum") == 0;
    int rank = argc > 3 ? std::atoi(argv[3]) : 0;
    if (rank < 0 || rank >= owners || (argc > 2 && (!sum || !lanes)))
        fail("expected queued sum and optional TP rank");
    if (lanes < 0 || lanes > 2)
        fail("expect 0, 1 or 2 lanes");
    static_assert(partition(3, 4) == 3 && partition(4, 4) == 2 && partition(5, 4) == 3 &&
                  partition(128, 0) == 128);
    int count = 0;
    check(hipGetDeviceCount(&count));
    if (count != owners + 1)
        fail("expected the tensor group and one expert-only device");
    ex.aux = owners;
    check(hipSetDevice(ex.aux));
    hipDeviceProp_t p{};
    check(hipGetDeviceProperties(&p, ex.aux));
    std::printf("expert %s\n", p.gcnArchName);
    scalar<true>();
    scalar<false>();
    ex.primary = rank;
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
    check(hipSetDevice(rank));
    check(hipGetDeviceProperties(&p, rank));
    std::printf("producer %d %s\n", rank, p.gcnArchName);
    hipStream_t stream;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    check(hipHostMalloc(&ex.h, sizeof(Channel),
                        hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable));
    std::memset(ex.h, 0, sizeof(*ex.h));
    Device init{};
    for (int i = 0; i < local; i++)
        init.order[1][i] = i;
    init.i8 = true;
    if (!hy41_split::current().valid()) fail("set HY41_EXPERT_COUNTS for the check");
    init.owner = rank;
    init.first_expert = base(rank);
    init.end_expert = base(rank + 1);
    init.capacity = copies;
    init.sum = sum;
    init.split_at = lanes == 2 ? 4 : 0;
    check(hipDeviceGetAttribute(&ex.primary_khz, hipDeviceAttributeWallClockRate, rank));
    init.step = 96;
    init.floor = 0;
    ex.d = alloc<Device>();
    check(hipMemcpy(ex.d, &init, sizeof(init), hipMemcpyHostToDevice));
    auto *ids = alloc<int>(max_routes);
    auto *q = alloc<unsigned>(batch * hidden / 4);
    auto *s = alloc<float>(batch * 12);
    auto *scores = alloc<float>(max_routes);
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
    check(hipSetDevice(ex.aux));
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
    // Different down codes for each expert expose score/slot swaps.
    for (int i = 0; i < top; ++i)
        check(hipMemsetAsync(ex.weights + size_t(i) * expert_bytes + gate_bytes, 0x31 + i,
                             hidden * hidden / 2, ex.stream));
    for (int slot = 0; slot < max_routes; ++slot) {
        int row = slot / top;
        auto &in = ex.h->in[slot];
        in.weight = slot % top;
        for (unsigned &x : in.q)
            x = 0x7f7f7f7f;
        for (float &x : in.s)
            x = scales[12 * row] * (448.f / 127.f);
    }
    ex.enqueue(max_routes);
    check(hipStreamSynchronize(ex.stream));
    uint16_t reference[max_routes][hidden];
    std::memcpy(reference, ex.h->out, sizeof(reference));
    if (!reference[0][0] || reference[0][0] == reference[1][0] || reference[0][0] == reference[top][0])
        fail("channel reference");
    if constexpr (row_limit > batch) {
        // Independent reference above uses the original uncaptured INT8
        // executor. Compare every channel output and every diverted slot.
        ex.prompt.start(rank, ex.aux, ex.weights, ex.stop);
        check(hipSetDevice(rank));
        constexpr int n = row_limit * top;
        auto *pi = alloc<int>(n), *pm = alloc<int>(n);
        auto *pq = alloc<unsigned>(row_limit * hidden / 4);
        auto *ps = alloc<float>(row_limit * 12);
        auto *py = alloc<uint16_t>(n * hidden);
        std::vector<float> sf(row_limit * 12);
        for (int i = 0; i < row_limit * 12; ++i)
            sf[i] = scales[i % (batch * 12)];
        check(hipMemsetAsync(pq, 0x7e, row_limit * hidden, stream));
        check(hipMemcpyAsync(ps, sf.data(), sf.size() * 4, hipMemcpyHostToDevice, stream));
        RadTensor src[4]{}, dst[2]{};
        src[0].data = pi;
        src[1].data = pq;
        src[2].data = ps;
        src[3].data = pos;
        dst[0].data = py;
        dst[1].data = pm;
        for (bool inverse : {true, false})
            for (int rows : {9, 127, 512, 1024})
                for (int width : {0, 2, 16}) {
                    const int nr = rows * top, count = std::min(prompt_capacity, rows * width),
                              held = width * 96;
                    std::vector<int> before(nr), after(nr), map(nr);
                    for (int j = 0; j < nr; ++j)
                        before[j] = fourth::base(rank) + j % top;
                    check(hipMemcpyAsync(pi, before.data(), nr * 4, hipMemcpyHostToDevice, stream));
                    check(hipMemcpyAsync(pos, &held, 4, hipMemcpyHostToDevice, stream));
                    check(hipMemsetAsync(pm, 0xff, nr * 4, stream));
                    if (ex.prompt.send(ex.d, src, rows, 1, stream) != RAD_OK ||
                        ex.prompt.join(dst, nr, inverse, stream) != RAD_OK)
                        fail("prompt launch");
                    check(hipMemcpyAsync(after.data(), pi, nr * 4, hipMemcpyDeviceToHost, stream));
                    check(hipMemcpyAsync(map.data(), pm, nr * 4, hipMemcpyDeviceToHost, stream));
                    std::vector<uint16_t> y(count * hidden);
                    if (count)
                        check(hipMemcpyAsync(y.data(), py + (nr - count) * hidden, y.size() * 2,
                                             hipMemcpyDeviceToHost, stream));
                    check(hipStreamSynchronize(stream));
                    std::vector<bool> seen(nr);
                    int moved = 0;
                    for (int j = 0; j < nr; ++j) {
                        if (map[j] < 0)
                            continue;
                        const int slot = inverse ? j : map[j], target = inverse ? map[j] : j;
                        if (slot >= nr || target < nr - count || target >= nr || seen[slot] ||
                            after[slot] != -1 || slot % top >= width ||
                            std::memcmp(reference[slot % max_routes],
                                        y.data() + (target - nr + count) * hidden, hidden * 2))
                            fail("prompt gather");
                        seen[slot] = true;
                        ++moved;
                    }
                    if (moved != count)
                        fail("prompt count");
                    for (int j = 0; j < nr; ++j)
                        if (!seen[j] && after[j] != before[j])
                            fail("prompt fallback");
                }
        check(hipFree(pi));
        check(hipFree(pm));
        check(hipFree(pq));
        check(hipFree(ps));
        check(hipFree(py));
        std::puts("PASS prompt gather, spill and inverse");
    }
    if (lanes)
        ex.arm(lanes, copies, paired);
    else
        ex.thread = std::thread(&Executor::serve, &ex);
    check(hipSetDevice(rank));
    std::vector<uint16_t> actual(max_routes * hidden);
    for (int i = 0; i < 1000; ++i) {
        // Exercise zero, odd and even counts, both maps and multi-tile
        // continuation up to every top-k slot. Each row differs.
        int before[max_routes] = {}, after[max_routes] = {};
        int rows = i % batch + 1, width = i % 17, held = width * 96;
        int n = rows * width;
        float weight[max_routes] = {}, observed[max_routes] = {};
        for (int j = 0; j < rows * top; ++j) {
            before[j] = fourth::base(rank) + j % top;
            weight[j] = (j % 11 + 1) / 64.f;
        }
        check(hipMemcpyAsync(scores, weight, sizeof(weight), hipMemcpyHostToDevice, stream));
        check(hipMemcpyAsync(ids, before, sizeof(before), hipMemcpyHostToDevice, stream));
        check(hipMemcpyAsync(pos, &held, 4, hipMemcpyHostToDevice, stream));
        send<<<1, 256, 0, stream>>>(ex.d, ex.h, ids, q, s, pos, scores, rows, 1);
        check(hipMemsetAsync(ids, 0xff, sizeof(before), stream));
        const bool inverse = (i / 136) % 2;
        join<<<1, 256, 0, stream>>>(ex.d, ex.h, out, ids, scores, rows, inverse);
        check(hipMemcpyAsync(observed, scores, sizeof(observed), hipMemcpyDeviceToHost, stream));
        check(hipMemcpyAsync(after, ids, sizeof(after), hipMemcpyDeviceToHost, stream));
        if (n)
            check(hipMemcpyAsync(actual.data(), out, rows * top * hidden * 2, hipMemcpyDeviceToHost, stream));
        check(hipStreamSynchronize(stream));
        // Derive independent group boundaries from the two lane lengths,
        // tile size and number of selected experts per token.
        int first = lanes == 2 && n >= 4 ? (n + 1) / 2 : n;
        std::vector<std::pair<int, int>> groups;
        for (int j = 0; j < n;) {
            int start = j < first ? 0 : first;
            int end = j < first ? first : n;
            int size = sum ? std::min({end - j, 4 - (j - start) % 4, width - j % width}) : 1;
            groups.emplace_back(j, size);
            j += size;
        }
        std::array<int, max_routes> expected;
        expected.fill(-1);
        int dest = rows * top - int(groups.size());
        for (auto [j, size] : groups) {
            int row = j / width, slot = row * top + j % width;
            expected[inverse ? slot : dest] = inverse ? dest : slot;
            for (int c = 0; c < hidden; ++c) {
                uint16_t ref = reference[slot][c];
                if (size > 1) {
                    uint32_t bits;
                    float v, acc = 0;
                    for (int k = 0; k < size; ++k) {
                        bits = uint32_t(reference[slot + k][c]) << 16;
                        std::memcpy(&v, &bits, 4);
                        acc = std::fma(v, weight[slot + k], acc);
                    }
                    std::memcpy(&bits, &acc, 4);
                    ref = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
                }
                if (actual[dest * hidden + c] != ref)
                    fail("weighted return");
            }
            if (size > 1)
                weight[slot] = 1.f;
            ++dest;
        }
        if (std::memcmp(expected.data(), after, sizeof(after)) ||
            std::memcmp(weight, observed, sizeof(weight)))
            fail("route or score join");
        for (int j = 0; j < n; j++)
            if (ex.h->in[j].weight != j % width || ex.h->in[j].slot != (j / width) * top + j % width ||
                ex.h->in[j].q[0] != 0x7f7f7f7f)
                fail("channel data");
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

        check(hipSetDevice(rank));
    }
    check(hipStreamDestroy(stream));
    check(hipFree(ids));
    check(hipFree(q));
    check(hipFree(s));
    check(hipFree(scores));
    check(hipFree(pos));
    check(hipFree(out));
    std::puts("PASS 1000 changing pressure batches");
}
