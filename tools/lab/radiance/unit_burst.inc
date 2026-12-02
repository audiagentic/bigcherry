static const RadKernelInfo* find(const Plugin&, const char*);
/* Burst, optional PCIe DMA and miniature in-order step coverage.
 * The normal steady hammer remains a separate, unchanged code path. */
struct UHStep {
    const RadKernelInfo* row = nullptr;
    std::vector<RadTensor> tensors;
    std::vector<RadParam> params;
    RadArgs args{};
    size_t output_index = 0, output_bytes = 0;
    unsigned long long baseline = 0;
    void* initial_state = nullptr;
    size_t state_bytes = 0;
};
static std::vector<uint8_t> uh_step_read(UHStep& step) {
    std::vector<uint8_t> data(step.output_bytes);
    st_memcpy(data.data(), step.tensors[step.output_index].data,
              step.output_bytes, hipMemcpyDeviceToHost);
    return data;
}
static bool uh_step_add(const Plugin& pl, std::vector<std::unique_ptr<UHStep>>& steps,
                        const char* name, std::vector<RadTensor> tensors,
                        std::vector<RadParam> params, size_t output_index) {
    auto step = std::make_unique<UHStep>();
    step->row = find(pl, name);
    if (!step->row) return false;
    step->tensors = std::move(tensors);
    step->params = std::move(params);
    step->output_index = output_index;
    if (output_index >= step->tensors.size()) return false;
    for (auto& t : step->tensors) {
        if (!t.data && t.rank) {
            t.data = alloc_for(t);
            if (!t.data) return false;
            size_t n = esz(t.dtype);
            for (uint32_t i = 0; i < t.rank; ++i) n *= (size_t)t.shape[i];
            // Nonzero bounded fixtures exercise real arithmetic, rather than
            // masking recurrent or norm faults behind all-zero operands.
            if (t.dtype == RAD_BF16) {
                std::vector<uint16_t> h(n/2);
                for (size_t k=0;k<h.size();++k)
                    h[k] = (uint16_t)(0x3e80u + (k*17u)%128u);
                st_memcpy(t.data,h.data(),n,hipMemcpyHostToDevice);
            } else if (t.dtype == RAD_F32) {
                std::vector<float> h(n/4);
                for (size_t k=0;k<h.size();++k) h[k] = 0.003f * float(1+k%11);
                st_memcpy(t.data,h.data(),n,hipMemcpyHostToDevice);
            } else if (hipMemset(t.data,0,n) != hipSuccess) return false;
        }
    }
    size_t n = esz(step->tensors[output_index].dtype);
    for (uint32_t i = 0; i < step->tensors[output_index].rank; ++i)
        n *= (size_t)step->tensors[output_index].shape[i];
    step->output_bytes = n;
    // The recurrent kernel writes into persistent state. Reset it to the
    // first invocation's snapshot on each replay, or hashes are meaningless.
    if (std::strcmp(name, "gdn_recurrent_update_k128_v128_bf16_fp32state") == 0) {
        const RadTensor& st = step->tensors[7];
        size_t sb = esz(st.dtype);
        for (uint32_t i=0;i<st.rank;++i) sb *= (size_t)st.shape[i];
        step->initial_state = dalloc(sb);
        if (!step->initial_state) return false;
        st_memcpy(step->initial_state,st.data,sb,hipMemcpyDeviceToDevice);
        step->state_bytes=sb;
    }
    step->args.t = step->tensors.data(); step->args.n_t = (int)step->tensors.size();
    step->args.p = step->params.data(); step->args.n_p = (int)step->params.size();
    step->args.world_size = 1;
    if (step->row->scratch) {
        const int64_t need = step->row->scratch(&step->args);
        if (need < 0) return false;
        if (need > 0) {
            step->args.scratch = dalloc((size_t)need);
            step->args.scratch_bytes = need;
            if (!step->args.scratch) return false;
        }
    }
    steps.push_back(std::move(step));
    return true;
}
static bool uh_step_fixtures(const Plugin& pl, std::vector<std::unique_ptr<UHStep>>& s) {
    /* Shapes and operand ordering are taken from the shipped row selftests.
     * These are independent buffers: this reproduces order/stream pressure,
     * NOT the cross-layer dataflow or full TP3 KV footprint. */
    if (!uh_step_add(pl, s, "rmsnorm_bf16",
        {T(nullptr, RAD_BF16, {3, 1024}), T(nullptr, RAD_BF16, {1024}),
         T(nullptr, RAD_BF16, {3, 1024})},
        {PI("M", 3), PI("n", 1024), PF("eps", 1e-6), PS("dtype", "bf16"),
         PF("mult", 0.5)}, 2)) return false;
    if (!uh_step_add(pl, s, "gdn_chunk_scan_k128_v128_c64_bf16",
        {T(nullptr, RAD_BF16, {128, 2, 128}), T(nullptr, RAD_BF16, {128, 2, 128}),
         T(nullptr, RAD_BF16, {128, 4, 128}), T(nullptr, RAD_BF16, {128, 4, 64}),
         T(nullptr, RAD_F32, {128, 4}), T(nullptr, RAD_F32, {128, 4}),
         T(nullptr, RAD_F32, {2, 4, 128, 128}), TI32({3}, cu_even(2,128)),
         T(nullptr, RAD_BF16, {128, 4, 128}), T(nullptr, RAD_F32, {2, 4, 128, 128})},
        {PI("M",128), PI("head_k",128), PI("head_v",128), PI("chunk",64),
         PF("scale",0.088388)}, 8)) return false;
    /* KV store uses the selftest's device-resident mirror case, including the
     * ring residency map; it is not the host-mapped KV-store variant. */
    if (!uh_step_add(pl, s, "kv_store_streamed_i8",
        {T(nullptr,RAD_BF16,{3,2,4}), T(nullptr,RAD_BF16,{3,2,4}),
         TI32({3},{1,3,6}), T(nullptr,RAD_I8,{2,2,2,rad_kv_row_elems(RAD_I8,4)}),
         TI32({4},{-1,0,-1,-1}), T(nullptr,RAD_U8,{4,2*2*rad_kv_row_elems(RAD_I8,4)})},
        {PI("M",3), PI("head_dim",4), PI("n_head_kv",2),
         PI("block_size",2), PS("kv_dtype","i8")}, 5)) return false;
    if (!uh_step_add(pl, s, "gdn_recurrent_update_k128_v128_bf16_fp32state",
        {T(nullptr,RAD_BF16,{2,2,128}), T(nullptr,RAD_BF16,{2,2,128}),
         T(nullptr,RAD_BF16,{2,4,128}), T(nullptr,RAD_BF16,{2,4}),
         T(nullptr,RAD_BF16,{2,4}), T(nullptr,RAD_F32,{4}),
         T(nullptr,RAD_F32,{4}), T(nullptr,RAD_F32,{2,4,128,128}),
         TI32({2},iota_i32(2)), TI32({2},rep_i32(2,1)),
         TI32({3},cu_even(2,2)), T(nullptr,RAD_BF16,{2,4,128}),
         T(nullptr,RAD_F32,{128}), T(nullptr,RAD_BF16,{2,4,128}),
         T(nullptr,RAD_F8E4M3,{2,4*128}), T(nullptr,RAD_F32,{2,4})},
        {PI("q_len",1), PI("head_k",128), PI("head_v",128),
         PF("scale",1.0), PF("eps",1e-6), PS("act","silu")}, 13)) return false;
    if (!uh_step_add(pl, s, "sample_argmax_f32",
        {T(nullptr,RAD_F32,{5,24578}), T(nullptr,RAD_F32,{16}),
         T(nullptr,RAD_I32,{5})},
        {PI("M",5),PI("n_vocab",24578)},2)) return false;
    return true;
}
static int uh_hammer_dispatch(const Plugin& pl, const RadKernelInfo* row,
                              RadArgs* args, void* out, size_t bytes) {
    const bool burst = std::getenv("UH_HAMMER_BURST_DUTY") != nullptr;
    const bool coverage = std::getenv("UH_HAMMER_COVERAGE") != nullptr;
    const bool dma = std::getenv("UH_HAMMER_DMA_BYTES") != nullptr;
    if (!burst && !coverage && !dma) return uh_hammer(row, args, out, bytes);
    const double seconds = uh_hammer_real("UH_HAMMER_SECONDS");
    const double duty = uh_hammer_real("UH_HAMMER_BURST_DUTY");
    const double period_ms = uh_hammer_real("UH_HAMMER_BURST_PERIOD_MS");
    const long long calib = uh_hammer_integer("UH_HAMMER_CALIB_ITERS");
    const long long dma_bytes = dma ? uh_hammer_integer("UH_HAMMER_DMA_BYTES") : 0;
    if (!burst || !(seconds > 0 && duty > 0 && duty < 1 && period_ms > 0 &&
                    std::isfinite(period_ms * 1000.) && calib > 0 &&
                    calib <= std::numeric_limits<int>::max() &&
                    (!dma || dma_bytes > 0) && bytes > 0 && out)) {
        std::printf("HAMMERFAIL %s invalid burst parameters\n", row->name);
        return 1;
    }
    std::vector<std::unique_ptr<UHStep>> steps;
    if (coverage && !uh_step_fixtures(pl, steps)) {
        std::printf("HAMMERFAIL %s missing/invalid coverage fixture\n", row->name);
        return 1;
    }
    void* hsrc = nullptr; void* hdst = nullptr; void* dsrc = nullptr; void* ddst = nullptr;
    hipStream_t copy_stream = nullptr;
    if (dma) {
        const size_t n = (size_t)dma_bytes;
        if (hipHostMalloc(&hsrc,n) != hipSuccess || hipHostMalloc(&hdst,n) != hipSuccess ||
            hipMalloc(&dsrc,n) != hipSuccess || hipMalloc(&ddst,n) != hipSuccess ||
            hipStreamCreateWithFlags(&copy_stream, hipStreamNonBlocking) != hipSuccess ||
            hipMemset(dsrc,0,n) != hipSuccess) {
            std::printf("HAMMERFAIL %s DMA allocation\n",row->name);
            return 1;
        }
        std::memset(hsrc,0,n);
    }
    auto launch_fixture = [&](UHStep& step) -> bool {
        if (step.initial_state &&
            hipMemcpyAsync(step.tensors[7].data,step.initial_state,step.state_bytes,
                           hipMemcpyDeviceToDevice,nullptr) != hipSuccess) return false;
        return step.row->launch(&step.args,nullptr) == RAD_OK;
    };
    auto launch_step = [&]() -> bool {
        /* Default stream, ordered. The recurrent state is reset per replay. */
        if (coverage) for (size_t i=0;i<2;++i)
            if (!launch_fixture(*steps[i])) return false;
        if (row->launch(args,nullptr) != RAD_OK) return false;
        if (coverage) for (size_t i=2;i<steps.size();++i)
            if (!launch_fixture(*steps[i])) return false;
        return true;
    };
    /* Calibrate the complete ordered fixture step, including state replay. */
    const double us = st_time_us([&](int) { (void)launch_step(); },
                                 (int)calib, nullptr);
    const double depth_d = std::ceil(period_ms * duty * 1000. / us);
    if (!(std::isfinite(us) && us > 0 && depth_d >= 1 &&
          depth_d <= (double)std::numeric_limits<int>::max())) {
        std::printf("HAMMERFAIL %s invalid burst calibration\n", row->name);
        return 1;
    }
    const int depth = (int)depth_d;
    if (!launch_step() || st_stream_sync(nullptr) != hipSuccess) {
        std::printf("HAMMERFAIL %s baseline step\n",row->name);
        return 1;
    }
    std::vector<uint8_t> readback(bytes);
    st_memcpy(readback.data(),out,bytes,hipMemcpyDeviceToHost);
    const auto first = uh_hammer_digest(readback);
    for (auto& step:steps) {
        step->baseline = uh_hammer_digest(uh_step_read(*step));
        std::printf("HAMMERCOVERAGEBASE %s %s %016llx\n",
                    row->name,step->row->name,step->baseline);
    }
    std::printf("HAMMERBASE %s %016llx\n",row->name,first);
    std::printf("HAMMERBURST %s %.9g %.9g\n",row->name,duty,period_ms);
    if (dma) std::printf("HAMMERDMA %s %lld\n",row->name,dma_bytes);
    if (coverage) {
        std::printf("HAMMERCOVERAGE %s",row->name);
        for (auto& step:steps) std::printf(" %s",step->row->name);
        std::printf("\n");
    }
    std::fflush(stdout);
    const auto began=std::chrono::steady_clock::now();
    long long launches=0, checks=0, overruns=0;
    int failed=0;
    while (std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count() < seconds) {
        const auto step_begin=std::chrono::steady_clock::now();
        if (dma && (hipMemcpyAsync(ddst,hsrc,(size_t)dma_bytes,
                                   hipMemcpyHostToDevice,copy_stream) != hipSuccess ||
                    hipMemcpyAsync(hdst,dsrc,(size_t)dma_bytes,
                                   hipMemcpyDeviceToHost,copy_stream) != hipSuccess)) {
            failed=1; break;
        }
        for (int i=0;i<depth;++i) {
            if (!launch_step()) { failed=1; break; }
            ++launches;
        }
        if (st_stream_sync(nullptr) != hipSuccess) failed=1;
        if (dma && hipStreamSynchronize(copy_stream) != hipSuccess) failed=1;
        if (failed) break;
        st_memcpy(readback.data(),out,bytes,hipMemcpyDeviceToHost);
        const auto hash=uh_hammer_digest(readback);
        ++checks;
        const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count();
        std::printf("HAMMERCHECK %s %lld %.6f %016llx\n",row->name,launches,elapsed,hash);
        if (hash != first) failed=1;
        for (auto& step:steps) {
            const auto digest=uh_hammer_digest(uh_step_read(*step));
            if (digest != step->baseline) {
                std::printf("HAMMERCOVERAGEFAIL %s %s %.6f %016llx %016llx\n",
                            row->name,step->row->name,elapsed,digest,step->baseline);
                failed=1;
            }
        }
        std::fflush(stdout);
        if (failed) break;
        const auto deadline=step_begin+std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double,std::milli>(period_ms));
        if (std::chrono::steady_clock::now() >= deadline) ++overruns;
        else std::this_thread::sleep_until(deadline);
    }
    const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count();
    std::printf("HAMMERBURSTEND %s %lld %lld\n",row->name,overruns,checks);
    std::printf("HAMMERDONE %s %d %lld %lld %.6f %d %.6f\n",
                row->name,failed,launches,checks,us,depth,elapsed);
    std::fflush(stdout);
    if (copy_stream) (void)hipStreamDestroy(copy_stream);
    if (hsrc) (void)hipHostFree(hsrc);
    if (hdst) (void)hipHostFree(hdst);
    if (dsrc) (void)hipFree(dsrc);
    if (ddst) (void)hipFree(ddst);
    return failed;
}
