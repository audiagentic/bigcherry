#pragma once
// Included inside namespace fourth. A queue holds a fixed-size device
// graph. Its front waits for a publication for a bounded time. An empty
// graph never changes a completion flag. A layer can't be recycled until
// the primary has seen every participating lane complete.
constexpr int max_tile = 8;

__global__ void receive(Channel *h, Work *w, int lane, int tile, long long timeout) {
    const int t = threadIdx.x;
    auto &info = h->lane[lane];
    __shared__ int count, start;
    if (!t) {
        auto begin = wall_clock64();
        int spins = 0;
        while (lane_load_sys_acq(&info.state) != 1u) {
            if (++spins >= 50000 || ((spins & 15) == 0 && wall_clock64() - begin >= timeout)) {
                count = 0;
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
        if (lane_load_sys_acq(&info.state) == 1u) {
            int lo = lane ? h->first : 0, end = lane ? h->count : h->first;
            if (lo < 0 || end > max_routes || lo >= end || w->cursor < 0 || w->cursor >= end - lo)
                __builtin_trap();
            if (!w->cursor) {
                w->started = wall_clock64();
                w->early = spins > 0;
            }
            start = lo + w->cursor;
            count = min(tile, end - start);
        } else
            count = 0;
        w->rows = count;
    }
    __syncthreads();
    if (!count)
        return;
    for (int i = t; i < count * int(sizeof(Input) / 16); i += blockDim.x)
        reinterpret_cast<uint4 *>(w->in)[i] = reinterpret_cast<const uint4 *>(h->in + start)[i];
    __syncthreads();
    if (t < count && (unsigned)w->in[t].weight >= layers * copies)
        __builtin_trap();
}

__global__ void finish(Channel *h, Work *w, int lane) {
    int t = threadIdx.x, n = w->rows;
    auto &info = h->lane[lane];
    if (!t)
        info.total = 0;
    if (!n)
        return;
    int lo = lane ? h->first : 0, end = lane ? h->count : h->first;
    int start = lo + w->cursor;
    for (int i = t; i < n * (hidden / 8); i += blockDim.x)
        reinterpret_cast<uint4 *>(h->out + start)[i] = reinterpret_cast<const uint4 *>(w->out)[i];
    __threadfence_system();
    __syncthreads();
    if (!t) {
        w->cursor += n;
        if (start + n != end)
            return;
        w->cursor = 0;
        info.ticks = wall_clock64() - w->started;
        info.prior = h->prior;
        info.early = w->early;
        info.width = h->width;
        info.held = h->held;
        info.routes = end - lo;
        info.total = h->count;
        lane_store_sys_rel(&info.state, 2u);
    }
}

// No host round trip between the router publishing and the primary
// gathering a single tile. Re-arm on the CPU with one graph outstanding
// per lane. A stopped lane can always drain without a dummy request.
struct Queue {
    hipStream_t stream{};
    hipGraphExec_t graph{};
    Work *work = nullptr;
    std::thread runner;
    // One immutable weight bank for this engine lifetime. Pressure changes
    // the selected IDs, never the allocation a queued graph reads.
    r3::native_prequeue::Claim claim;
    int aux = -1;
    unsigned long long calls = 0, routes = 0, early = 0, splits = 0, tiles = 0, ticks = 0;
    void start(int index, int device, int primary_khz, std::atomic<bool> &stop, const unsigned char *weights,
               Channel *h, int tile) {
        aux = device;
        check(hipSetDevice(aux));
        int khz = 0;
        check(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, aux));
        if (khz <= 0 || primary_khz <= 0 || tile <= 0 || tile > max_tile)
            fail("queue clock or tile");
        if (!claim.arm(0, 1, weights != nullptr, r3::worker_tables::valid_generation(0)))
            fail("prequeue weight claim");
        work = alloc<Work>();
        check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        check(hipMemsetAsync(work, 0, sizeof(Work), stream));
        check(hipStreamSynchronize(stream));
        hipGraph_t g = nullptr;
        check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        receive<<<1, 256, 0, stream>>>(h, work, index, tile, khz / 2);
        project<false, true, true><<<dim3(48, tile), 128, 0, stream>>>(weights, work);
        gate<true, true><<<tile, 384, 0, stream>>>(work);
        project<true, true, true><<<dim3(24, tile), 128, 0, stream>>>(weights, work);
        finish<<<1, 256, 0, stream>>>(h, work, index);
        check(hipGetLastError());
        check(hipStreamEndCapture(stream, &g));
        check(hipGraphInstantiate(&graph, g, nullptr, nullptr, 0));
        check(hipGraphDestroy(g));
        runner = std::thread([this, h, index, tile, khz, primary_khz, &stop] {
            check(hipSetDevice(aux));
            int prev = -1;
            uint32_t sequence = 0;
            auto last = std::chrono::steady_clock::now();
            auto &info = h->lane[index];
            while (!stop.load(std::memory_order_relaxed)) {
                if (std::chrono::steady_clock::now() - last > std::chrono::milliseconds(40) &&
                    __atomic_load_n(&info.state, __ATOMIC_ACQUIRE) != 1) {
                    std::this_thread::sleep_for(std::chrono::microseconds(40));
                    continue;
                }
                if (!claim.enqueue(++sequence))
                    fail("prequeue submission");
                check(hipGraphLaunch(graph, stream));
                check(hipStreamSynchronize(stream));
                if (!info.total)
                    continue;
                last = std::chrono::steady_clock::now();
                ++calls;
                routes += info.routes;
                splits += info.routes != info.total;
                early += info.early;
                ticks += info.ticks;
                tiles += (info.routes + tile - 1) / tile;
                if (prev != info.width || calls % 512 == 0) {
                    std::fprintf(stderr,
                                 "HY01 queue lane=%d width=%d held=%d calls=%llu routes=%llu early=%llu "
                                 "split=%llu tiles=%llu device_us=%.3f\n",
                                 index, info.width, info.held, calls, routes, early, splits, tiles,
                                 1000. * ticks / khz / calls);
                    if (!index)
                        report_primary(info.prior, primary_khz, calls - 1);
                    prev = info.width;
                }
            }
        });
    }
    void drain() {
        if (!runner.joinable())
            return;
        runner.join();
        check(hipSetDevice(aux));
        check(hipStreamSynchronize(stream));
        claim.stream_drained();
        if (!claim.release())
            fail("prequeue drain");
        check(hipGraphExecDestroy(graph));
        check(hipStreamDestroy(stream));
        check(hipFree(work));
    }
};
