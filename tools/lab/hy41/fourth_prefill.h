#pragma once
// Inside namespace fourth. A prompt and the next decode share weights, never
// queue state. One outstanding prompt per owner, including during graph replay.
constexpr int prompt_capacity = 4096, prompt_chunk = 1024;
struct PromptIndex {
    int count, slots[prompt_capacity], weights[prompt_capacity];
};
struct alignas(64) PromptChannel {
    unsigned state;
    unsigned long long wait_ticks;
    int count;
    Input in[prompt_capacity];
    uint16_t out[prompt_capacity][hidden];
};

// Bucket by expert to keep adjacent work on the same weights. Only slots
// with a reservation are removed from the native scatter. An unusually
// skewed batch keeps its overflow on the original owner.
__global__ void bucket(const Device *d, PromptIndex *p, int *ids, const int *held, int nr, int layer) {
    __shared__ int offsets[copies];
    int t = threadIdx.x, start = base(d->owner);
    int width = min(d->capacity, active(*held, d->floor, d->step));
    if (t < copies)
        offsets[t] = 0;
    __syncthreads();
    for (int i = t; i < nr; i += blockDim.x) {
        int id = ids[i];
        if (id >= start && id < base(d->owner + 1)) {
            int index = d->order[layer][id - start];
            if (eligible(index, width))
                atomicAdd(offsets + index, 1);
        }
    }
    __syncthreads();
    if (!t) {
        int n = 0;
        for (int i = 0; i < width; ++i) {
            int count = offsets[i];
            offsets[i] = n;
            n += count;
        }
        p->count = min(n, prompt_capacity);
    }
    __syncthreads();
    for (int i = t; i < nr; i += blockDim.x) {
        int id = ids[i];
        if (id < start || id >= base(d->owner + 1))
            continue;
        int index = d->order[layer][id - start];
        if (!eligible(index, width))
            continue;
        int j = atomicAdd(offsets + index, 1);
        if (j >= prompt_capacity)
            continue;
        p->weights[j] = (layer - 1) * d->capacity + index;
        p->slots[j] = i;
        ids[i] = -1;
    }
}
__global__ void pack_prompt(const PromptIndex *p, PromptChannel *h, const unsigned *q, const float *s) {
    int t = threadIdx.x;
    for (int j = blockIdx.x; j < p->count; j += gridDim.x) {
        int row = p->slots[j] / top;
        auto &in = h->in[j];
        if (!t)
            in.weight = p->weights[j];
        if (t < 12)
            in.s[t] = s[row * 12 + t] * (448.f / 127.f);
        for (int c = t; c < hidden / 4; c += blockDim.x) {
            auto a = q[row * (hidden / 4) + c];
            in.q[c] = gen_q8_pack4_i8(e4(a), e4(a >> 8), e4(a >> 16), e4(a >> 24), 127.f / 448.f);
        }
    }
    __threadfence_system();
}
__global__ void publish_prompt(const PromptIndex *p, PromptChannel *h) {
    if (!p->count)
        return;
    h->count = p->count;
    lane_store_sys_rel(&h->state, 1u);
}
__global__ void await_prompt(const PromptIndex *p, PromptChannel *h) {
    if (!p->count)
        return;
    auto begin = wall_clock64();
    unsigned spins = 0;
    while (lane_load_sys_acq(&h->state) != 2u) {
        if (++spins == 20000000u)
            __builtin_trap();
        __builtin_amdgcn_s_sleep(1);
    }
    h->wait_ticks += wall_clock64() - begin;
    // The next publication is ordered after the gather on this stream.
    lane_store_sys_rel(&h->state, 0u);
}
__global__ void unpack_prompt(const PromptIndex *p, const PromptChannel *h, uint16_t *y, int *map, int nr,
                              bool inverse) {
    int t = threadIdx.x;
    for (int j = blockIdx.x; j < p->count; j += gridDim.x) {
        int target = nr - p->count + j, slot = p->slots[j];
        if (!t)
            map[inverse ? slot : target] = inverse ? target : slot;
        reinterpret_cast<uint4 *>(y + target * hidden)[t] = reinterpret_cast<const uint4 *>(h->out[j])[t];
    }
}

struct Prefill {
    PromptIndex *p = nullptr;
    PromptChannel *h = nullptr;
    std::thread runner;
    int rank = -1;
    void start(int owner, int aux, const unsigned char *weights, std::atomic<bool> &stop) {
        rank = owner;
        check(hipSetDevice(owner));
        int khz = 0;
        check(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, owner));
        if (khz <= 0)
            fail("prompt clock");
        p = alloc<PromptIndex>();
        check(hipHostMalloc(&h, sizeof(*h),
                            hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable));
        std::memset(h, 0, sizeof(*h));
        check(hipSetDevice(aux));
        auto *w = alloc<Scratch<prompt_chunk>>();
        runner = std::thread([this, w, weights, aux, khz, &stop] {
            check(hipSetDevice(aux));
            hipStream_t stream{};
            long long calls = 0, routes = 0, us = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                if (__atomic_load_n(&h->state, __ATOMIC_ACQUIRE) != 1) {
                    std::this_thread::sleep_for(std::chrono::microseconds(20));
                    continue;
                }
                // Start the three decode lanes before issuing
                // the first prompt. Prompt and decode share the same pool
                // of hardware queues on the expert device.
                if (!stream)
                    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
                int n = h->count;
                if (n <= 0 || n > prompt_capacity)
                    fail("prompt count");
                // A serving exit may bypass plugin teardown. Snapshot before
                // dispatch, while the owner's previous wait is stable.
                if (calls && calls % 128 == 0)
                    std::fprintf(
                        stderr,
                        "HY01 prompt sample owner=%d calls=%lld routes=%lld service_us=%lld wait_us=%.0f\n",
                        rank, calls, routes, us, 1000. * h->wait_ticks / khz);
                auto begin = std::chrono::steady_clock::now();
                for (int i = 0; i < n; i += prompt_chunk) {
                    const int rows = std::min(n - i, prompt_chunk);
                    check(hipMemcpyAsync(w->in, h->in + i, sizeof(Input) * rows, hipMemcpyHostToDevice,
                                         stream));
                    project<false, true><<<dim3(48, rows), 128, 0, stream>>>(weights, w);
                    gate<true><<<rows, 384, 0, stream>>>(w);
                    project<true, true><<<dim3(24, rows), 128, 0, stream>>>(weights, w);
                    check(hipGetLastError());
                    check(hipMemcpyAsync(h->out + i, w->out, sizeof(w->out[0]) * rows, hipMemcpyDeviceToHost,
                                         stream));
                }
                check(hipStreamSynchronize(stream));
                us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() -
                                                                            begin)
                          .count();
                ++calls;
                routes += n;
                __atomic_store_n(&h->state, 2u, __ATOMIC_RELEASE);
            }
            std::fprintf(stderr, "HY01 prompt owner=%d calls=%lld routes=%lld service_us=%lld\n", rank, calls,
                         routes, us);
            if (stream)
                check(hipStreamDestroy(stream));
            check(hipFree(w));
        });
    }
    void close() {
        if (!runner.joinable())
            return;
        runner.join();
        check(hipSetDevice(rank));
        check(hipFree(p));
        check(hipHostFree(h));
    }
    int send(Device *d, const RadTensor *t, int rows, int layer, hipStream_t s) {
        bucket<<<1, 256, 0, s>>>(d, p, (int *)t[0].data, (const int *)t[3].data, rows * top, layer);
        pack_prompt<<<256, 128, 0, s>>>(p, h, (const unsigned *)t[1].data, (const float *)t[2].data);
        publish_prompt<<<1, 1, 0, s>>>(p, h);
        return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    int join(const RadTensor *t, int nr, bool inverse, hipStream_t s) {
        await_prompt<<<1, 1, 0, s>>>(p, h);
        unpack_prompt<<<256, hidden / 8, 0, s>>>(p, h, (uint16_t *)t[0].data, (int *)t[1].data, nr, inverse);
        return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    }
};
