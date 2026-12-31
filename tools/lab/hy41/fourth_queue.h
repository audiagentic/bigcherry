#pragma once
// Included inside namespace fourth. A queue holds a fixed-size device
// graph. Its front waits for a publication for a bounded time. An empty
// graph never changes a completion flag. A layer can't be recycled until
// the primary has seen every participating lane complete.

__global__ void receive(Channel *h, Work *w, int lane, int tile, int weight_count, long long timeout) {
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
    if (t < count && (unsigned)w->in[t].weight >= unsigned(weight_count))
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
    // Singletons take the original vector copy. Only repeated routes
    // for one token in this tile use a weighted FP32 reduction.
    int returned = 0;
    for (int r = 0; r < n;) {
        const int span = w->in[r].span;
        if (span < 1 || span > n - r)
            __builtin_trap();
        if (span == 1) {
            if (t < hidden / 8)
                reinterpret_cast<uint4 *>(h->out[start + r])[t] =
                    reinterpret_cast<const uint4 *>(w->out[r])[t];
        } else {
            for (int c = t; c < hidden; c += blockDim.x) {
                float x = 0;
                for (int j = r; j < r + span; ++j)
                    x = fmaf(bf16_to_f32(w->out[j][c]), w->in[j].score, x);
                h->out[start + r][c] = f32_to_bf16(x);
            }
        }
        r += span;
        ++returned;
    }
    __threadfence_system();
    __syncthreads();
    if (!t) {
        info.returned = (w->cursor ? info.returned : 0) + returned;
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
    unsigned long long calls = 0, routes = 0, early = 0, splits = 0, tiles = 0, ticks = 0, returns = 0;
    template <int Offset> void projections(hipStream_t queue, const unsigned char *weights) {
        project<false, true, true, Offset><<<dim3(48, tile_size), 128, 0, queue>>>(weights, work);
        gate<true, true, Offset><<<tile_size, 384, 0, queue>>>(work);
        project<true, true, true, Offset><<<dim3(24, tile_size), 128, 0, queue>>>(weights, work);
    }
    void start(int index, int device, int primary_khz, std::atomic<bool> &stop, const unsigned char *weights,
               Channel *h, int weight_count, int owner, bool paired) {
        aux = device;
        check(hipSetDevice(aux));
        int khz = 0;
        check(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, aux));
        if (khz <= 0 || primary_khz <= 0 || weight_count <= 0 || weight_count > layers * copies)
            fail("queue clock or weight count");
        if (!claim.arm(0, 1, weights != nullptr, r3::worker_tables::valid_generation(0)))
            fail("prequeue weight claim");
        work = alloc<Work>();
        check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        check(hipMemsetAsync(work, 0, sizeof(Work), stream));
        check(hipStreamSynchronize(stream));
        hipGraph_t g = nullptr;
        // Two disjoint four-row projections can share one receive and
        // one completion. Capture both dependencies in the same graph so
        // no second CPU runner or additional polling channel is needed.
        const int tile = paired ? 2 * tile_size : tile_size;
        hipStream_t sibling{};
        hipEvent_t ready{}, done{};
        if (paired) {
            check(hipStreamCreateWithFlags(&sibling, hipStreamNonBlocking));
            check(hipEventCreateWithFlags(&ready, hipEventDisableTiming));
            check(hipEventCreateWithFlags(&done, hipEventDisableTiming));
        }
        check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        receive<<<1, 256, 0, stream>>>(h, work, index, tile, weight_count, khz / 2);
        if (paired) {
            check(hipEventRecord(ready, stream));
            check(hipStreamWaitEvent(sibling, ready, 0));
            projections<tile_size>(sibling, weights);
            check(hipEventRecord(done, sibling));
        }
        projections<0>(stream, weights);
        if (paired)
            check(hipStreamWaitEvent(stream, done, 0));
        finish<<<1, 256, 0, stream>>>(h, work, index);
        check(hipGetLastError());
        check(hipStreamEndCapture(stream, &g));
        check(hipGraphInstantiate(&graph, g, nullptr, nullptr, 0));
        check(hipGraphDestroy(g));
        if (paired) {
            check(hipEventDestroy(done));
            check(hipEventDestroy(ready));
            check(hipStreamDestroy(sibling));
        }
        runner = std::thread([this, h, index, tile, khz, primary_khz, owner, &stop] {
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
                returns += info.returned;
                splits += info.routes != info.total;
                early += info.early;
                ticks += info.ticks;
                tiles += (info.routes + tile - 1) / tile;
                if (prev != info.width || calls % 512 == 0) {
                    std::fprintf(stderr,
                                 "HY01 queue lane=%d width=%d held=%d calls=%llu routes=%llu early=%llu "
                                 "split=%llu tiles=%llu device_us=%.3f owner=%d returns=%llu\n",
                                 index, info.width, info.held, calls, routes, early, splits, tiles,
                                 1000. * ticks / khz / calls, owner, returns);
                    if (!index)
                        report_primary(info.prior, primary_khz, calls - 1, owner);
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
