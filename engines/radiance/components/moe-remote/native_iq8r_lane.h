// Runner's IQ8R request path. Included inside Runner so storage and loading stay
// with their existing owner; only native Ctx/MoeQ executes the expert program.
bool prepare_native_lane(uint32_t lane, uint32_t cap) {
    if (native_lanes_.size() < lane_.size()) native_lanes_.resize(lane_.size());
    auto n = std::make_unique<NativeLane>();
    rad::arch::Geom g{};
    g.n_layer = 1; g.n_embd = shape_.hidden;
    g.n_ff = g.n_ff_all = shape_.intermediate;
    g.max_tok = g.max_seqs = cap; g.max_ctx = 1;
    g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.world = 1;
    rad::arch::MoeQ::Config config{};
    config.n_expert = config.n_expert_all = experts();
    config.top_k = shape_.top_k; config.n_ff_exp = shape_.intermediate;
    config.rows = cap; config.expert_i8 = config.expert_rot = 1;
    auto source = [&](const std::string& name, const rad::Program&, rad::WeightSource* out) {
        const bool down = name.find("down") != std::string::npos;
        const auto* entry = model_.weight(0, 0, down ? 1 : 0);
        if (!entry) return RAD_E_INVAL;
        out->rank = entry->rank;
        for (uint32_t i = 0; i < entry->rank; ++i) out->shape[i] = entry->shape[i];
        out->enc = *model_.encoding(entry);
        return RAD_OK;
    };
    int rc = n->executor.declare(native_registry_, g, config, source);
    for (const auto& error : n->executor.errors()) std::fprintf(stderr, "r3_moe_worker: IQ8R %s\n", error.c_str());
    if (rc == RAD_OK) rc = n->executor.bind((RadStream)lane_[lane].stream, 0);
    if (rc != RAD_OK) {
        std::fprintf(stderr, "r3_moe_worker: native IQ8R lane %u init rc=%d\n", lane, rc);
        return false;
    }
    n->ids.resize(size_t(cap) * shape_.top_k, -1);
    n->weights.resize(n->ids.size());
    native_lanes_[lane] = std::move(n);
    return true;
}

int enqueue_native_lane(void* host_map, void* device_map, uint32_t lane,
                        uint32_t sequence, uint32_t rows, bool sample) {
    using namespace r3::moe_shm;
    if (!host_map || !device_map || lane >= lane_.size() || !sequence || !rows ||
        rows > lane_[lane].cap_rows || lane >= native_lanes_.size() || !native_lanes_[lane]) return -EINVAL;
    auto* h = static_cast<Header*>(host_map);
    const uint32_t rank = lane % lane_shape_.slots;
    // IQ8R lanes issue after the host observes publication. The harness also
    // publishes before enqueue. Never inspect a speculative ring entry.
    if (seq_after(sequence, load(&h->lane[lane].request_sequence))) return -EAGAIN;
    auto* q = lane_request(host_map, lane, sequence);
    if (!q || q->sequence != sequence || q->layer >= model_.layers || q->rows > rows ||
        q->hidden != shape_.hidden || !q->route_count || q->route_count > rows * shape_.top_k ||
        !request_lane_identity_valid(q->slot, q->world, q->layer, rank, lane_shape_.world, lane_shape_.slots) ||
        !r3::worker_tables::valid_generation(q->generation_slot)) return -EINVAL;
    rows = q->rows;
    auto& w = lane_[lane];
    auto& n = *native_lanes_[lane];
    const auto& views = native_views_[r3::worker_tables::table_index(q->generation_slot, q->layer, model_.layers)];
    if (views.size() != experts()) return -EINVAL;
    std::fill(n.ids.begin(), n.ids.end(), -1);
    std::fill(n.weights.begin(), n.weights.end(), 0);
    const auto* route = ptr<Route>(host_map, h->route_offset[rank]);
    for (uint32_t i = 0; i < q->route_count; ++i) {
        const auto& r = route[i];
        if (r.token < 0 || uint32_t(r.token) >= rows || r.expert < 0 || uint32_t(r.expert) >= experts() ||
            r.slot >= shape_.top_k || !views[r.expert].live) return -EINVAL;
        const size_t at = size_t(r.token) * shape_.top_k + r.slot;
        if (n.ids[at] >= 0) return -EINVAL;
        n.ids[at] = r.expert; n.weights[at] = r.weight_bf16;
    }
    const Expert* inert = nullptr;
    for (const auto& view : views) if (view.live) { inert = &view; break; }
    if (!inert) return -EINVAL;
    // Native tables validate every entry, including experts with zero routes.
    // Pad those unreachable entries with a borrowed view of matching geometry;
    // the route check above forbids selecting an unowned expert.
    n.executor.select_weights([&](int e, bool down, bool scale) -> void* {
        const auto& view = views[e].live ? views[e] : *inert;
        const auto& weight = down ? view.dn : view.gu;
        return scale ? weight.scale : weight.code;
    });
    auto dev_at = [&](const void* p) -> void* {
        return static_cast<uint8_t*>(device_map) +
               (static_cast<const uint8_t*>(p) - static_cast<const uint8_t*>(host_map));
    };
    auto* dq = static_cast<Request*>(dev_at(q));
    if (sample && !w.sample_pending) {
        if (!(rad_event_record((RadEvent)w.sample_start, (RadStream)w.stream) == RAD_OK)) return -EIO;
        w.sample_sequence = sequence; w.sample_pending = true;
    }
    // Keep the common status, activation copy and accounting kernel. It copies
    // bytes; IQ8R's signed activation type is owned by the declared native graph.
    hipLaunchKernelGGL(lane_prepare_activation_v,
        dim3((uint64_t(rows) * shape_.hidden / 16 + 255) / 256), dim3(256), 0, w.stream,
        dq, static_cast<const uint4*>(dev_at(ptr<uint8_t>(host_map, h->activation_offset[rank] + seg_activation_q_off(h)))),
        static_cast<const uint4*>(dev_at(ptr<float>(host_map, h->activation_offset[rank] + seg_activation_scale_off(h)))),
        static_cast<uint4*>(w.d_aq.p), static_cast<uint4*>(w.d_as.p),
        rank, sequence, rows, model_.layers, static_cast<uint64_t*>(w.d_stats.p), lane_shape_);
    if (!hip_ok(hipGetLastError(), "native lane input")) return -EIO;
    const bool sampling = sample && w.sample_pending && w.sample_sequence == sequence;
    if (sampling && !(rad_event_record((RadEvent)w.stage[0], (RadStream)w.stream) == RAD_OK)) return -EIO;
    // rad_memcpy_async resolves a registered host pointer to its device alias.
    // Passing the alias would translate a locked mapping twice on non-SVM hosts.
    auto* dst = ptr<uint16_t>(host_map,
        h->result_offset[result_index(rank, slot_consumer(rank, h->rank_count))]);
    r3::NativeHelperExecutor::Request request{int(rows), sequence, n.ids.data(), n.weights.data(),
        static_cast<const uint8_t*>(w.d_aq.p), static_cast<const float*>(w.d_as.p), dst};
    const int rc = n.executor.enqueue(request);
    if (rc != RAD_OK) return rc;
    if (!hip_ok(hipMemcpyAsync(w.d_counts.p, n.executor.buf_ptr(n.executor.wire().ecnt),
        experts() * sizeof(uint32_t), hipMemcpyDeviceToDevice, w.stream), "native counts")) return -EIO;
    // Whole-program timing: do not pretend the native chain has Runner's stage boundaries.
    if (sampling)
        for (int i = 1; i < LaneWork::kStages; ++i)
            if (!(rad_event_record((RadEvent)w.stage[i], (RadStream)w.stream) == RAD_OK)) return -EIO;
    if (chunk_helper_ < kCombineMaskBits && !lane_is_small(lane, lane_shape_.slots)) {
        if (!hip_ok(hipMemsetAsync(w.d_chunk_cnt.p, 0,
            r3::worker_footprint::chunk_counter_bytes(w.cap_rows), w.stream), "native chunk counts")) return -EIO;
        LaneChunks chunks{static_cast<uint32_t*>(w.d_chunk_cnt.p),
            static_cast<uint32_t*>(dev_at(&h->chunks[slot_consumer(rank, h->rank_count)].seq[chunk_helper_][0])), sequence};
        hipLaunchKernelGGL(lane_native_chunks, dim3(rows), dim3(1), 0, w.stream, chunks, rows);
    }
    if (sampling && !(rad_event_record((RadEvent)w.sample_stop, (RadStream)w.stream) == RAD_OK)) return -EIO;
    hipLaunchKernelGGL(lane_publish_done, dim3(1), dim3(1), 0, w.stream, dq,
        static_cast<uint32_t*>(dev_at(&h->lane[lane].done_sequence)), sequence,
        static_cast<const uint32_t*>(w.d_publish_limit.p));
    return hip_ok(hipGetLastError(), "native completion") ? 0 : -EIO;
}
