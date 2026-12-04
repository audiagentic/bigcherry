#pragma once
#include "build/rad_build.h"
#include "runtime/ctx.h"
#include <arch/rad_block_moe_q.h>

namespace r3 {
// Request-bound native expert program. Weight storage belongs to the helper;
// this object owns only its declared scratch and stream context.
class NativeHelperExecutor : public rad::Ctx {
    class Views : public rad::ResidencyTable {
    public:
        std::vector<rad::WeightSlot> slots;
        std::vector<rad_weight> changed;
        uint64_t version = 1;
        const rad::WeightSlot* lookup(rad_weight w) const override { return &slots.at(w); }
        uint64_t epoch() const override { return version; }
        const std::vector<rad_weight>& changes() const override { return changed; }
        void clear_changes() override { changed.clear(); }
    } views_;
public:
    int declare(rad::Registry& registry, const rad::arch::Geom& geometry,
                rad::arch::MoeQ::Config config, rad::WeightSourceFn sources, int domain = RAD_DOMAIN_DEVICE) {
        using namespace rad;
        using namespace rad::arch;
        auto g = geometry;
        config.ext_router = 1;
        config.n_ff_shared = 0;
        RadModelMeta meta{};
        meta.arch_id = "native_helper";
        meta.name = "native_helper";
        meta.n_layers = 1;
        meta.n_embd = g.n_embd;
        meta.n_expert = config.n_expert;
        RadBuildCtx desc{};
        desc.rank = g.rank;
        desc.world_size = g.world;
        desc.max_tok = g.max_tok;
        desc.max_seqs = g.max_seqs;
        desc.max_ctx = g.max_ctx;
        desc.scope = "";
        Builder b(registry, meta, desc);
        b.set_sources(std::move(sources));
        Names nm;
        auto buffer = [&](const char* name, uint32_t type,
                          std::initializer_list<int64_t> shape) {
            return decl_b(&b, nm.f("helper.%s", name), type, shape, RAD_BUF_PERSIST);
        };
        const int64_t m = g.max_tok, n = config.rows, k = config.top_k;
        const int64_t d = g.n_embd, f = config.n_ff_exp, e = config.n_expert;
        MoeQ::Wire w{};
        w.h.x = buffer("result", RAD_BF16, {m, d});
        w.h.q = buffer("input.q", RAD_F8E4M3, {m, d});
        w.h.s = buffer("input.s", RAD_F32, {m, d / rad::arch::RAD_SCALE_GROUP});
        // The engine publishes this native rotated INT8 pair without conversion.
        w.hr.q8 = buffer("input.i8", RAD_I8, {m, d});
        w.hr.s8 = w.h.s;
        w.hr.q8_fed = w.hr.q8_rot = true;
        block_.hr_in = true;
        w.ids = buffer("ids", RAD_I32, {m, k});
        w.ew = buffer("weights", RAD_BF16, {m, k});
        w.eoff = buffer("offsets", RAD_I32, {e + 1});
        w.ecnt = buffer("counts", RAD_I32, {e});
        w.sorted = buffer("sorted", RAD_I32, {n * k});
        w.egu = buffer("gate_up", RAD_BF16, {n * k, 2 * f});
        w.eff.x = buffer("gated", RAD_BF16, {n * k, f});
        w.eff.q8 = buffer("gated.q", RAD_I8, {n * k, f});
        w.eff.s8 = buffer("gated.s", RAD_F32, {n * k, f / RAD_SCALE_GROUP});
        w.eff.q8_fed = w.eff.q8_rot = true;
        w.edn = buffer("down", RAD_BF16, {n * k, d});
        MoeQ::Src src{};
        src.cfg = config;
        src.experts = "helper";
        int rc = block_.declare(&b, nm, g, 0, w, src, false, false, kArNone, false);
        if (rc == RAD_OK) rc = b.finish();
        for (const auto& error : b.errors()) errors_.push_back(error);
        if (rc != RAD_OK) return rc;
        // A host row is not an executable device declaration. Refuse before
        // reserving the native arena if any required band lacks a device row.
        for (size_t op = 1; op < b.program().ops.size(); ++op) {
            const auto& info = b.program().ops[op];
            for (const auto& band : info.bands) {
                const auto& row = band.dom[domain];
                if (!row.row || !row.row->info)
                    errors_.push_back(info.op + " M<=" + std::to_string(band.hi) + ": " +
                                      band.miss[domain]);
            }
        }
        if (!errors_.empty()) return RAD_E_NOKERNEL;
        program_ = std::move(b.program());
        registry_ = &registry;
        return RAD_OK;
    }
    // Bind the helper's already laid-out, device-resident weight views. The
    // callback receives native view metadata, including source and selectors.
    int bind(RadStream stream, int device) {
        views_.slots.resize(program_.weights.size());
        rad::CtxDesc d{};
        d.program = &program_;
        d.registry = registry_;
        d.stream = stream;
        d.device = device;
        d.residency = &views_;
        d.arch_step = step;
        d.record_passes = false;
        int rc = rad::Ctx::init(d);
        for (size_t op = 1; rc == RAD_OK && op < program_.ops.size(); ++op)
            rc = set_op_domain((rad_op)op, RAD_DOMAIN_DEVICE);
        return rc;
    }
    // The caller holds the request's immutable generation until stream completion.
    // The caller supplies dense table padding for unreachable unowned entries.
    // Route validation forbids selecting those experts.
    void select_weights(const std::function<void*(int, bool, bool)>& view) {
        for (int e = 0; e < block_.c.n_expert; ++e)
            for (int down = 0; down < 2; ++down)
                for (int scale = 0; scale < 2; ++scale) {
                    const rad_weight h = down ? (scale ? block_.w_dns[e] : block_.w_dn[e])
                                              : (scale ? block_.w_gus[e] : block_.w_gu[e]);
                    auto& slot = views_.slots[h];
                    void* p = view(e, down, scale);
                    if (slot.ptr != p) {
                        slot.ptr = p;
                        ++slot.generation;
                        views_.changed.push_back(h);
                        ++views_.version;
                    }
                }
    }
    struct Request {
        int rows;
        uint64_t sequence;
        const int32_t* ids;
        const uint16_t* weights;
        const uint8_t* activations;
        const float* scales;
        uint16_t* result;
    };
    // Enqueue native copies and expert work on the native stream. Request
    // storage and borrowed weights live through the stream completion event.
    int enqueue(const Request& request) {
        const int bound = bind_thread();
        if (bound != RAD_OK) return bound;
        const auto& w = block_.w;
        if (request.rows <= 0 || request.rows > block_.g.max_tok ||
            !request.ids || !request.weights || !request.activations ||
            !request.scales || !request.result) return RAD_E_INVAL;
        auto copy = [&](rad_buf b, const void* src, int64_t bytes) {
            return rad_memcpy_async(buf_ptr(b), src, bytes, stream());
        };
        const int64_t m = request.rows, d = block_.g.n_embd;
        int rc = copy(w.ids, request.ids, m * block_.c.top_k * sizeof(int32_t));
        if (rc == RAD_OK) rc = copy(w.ew, request.weights, m * block_.c.top_k * sizeof(uint16_t));
        if (rc == RAD_OK) rc = copy(w.hr.q8, request.activations, m * d);
        if (rc == RAD_OK) rc = copy(w.hr.s8, request.scales, m * (d / rad::arch::RAD_SCALE_GROUP) * sizeof(float));
        if (rc != RAD_OK) return rc;
        RadBatch batch{};
        batch.n_tok = request.rows;
        batch.n_seq = 1;
        batch.step = request.sequence;
        batch.phase = request.rows == 1 ? RAD_PHASE_DECODE : RAD_PHASE_PREFILL;
        rc = run_step(&batch);
        if (rc != RAD_OK) return rc;
        return rad_memcpy_async(request.result, buf_ptr(w.h.x), m * d * sizeof(uint16_t), stream());
    }
    const rad::arch::MoeQ::Wire& wire() const { return block_.w; }
    const rad::Program& program() const { return program_; }
    const std::vector<std::string>& errors() const { return errors_; }
private:
    static void step(RadCtx* c, const RadBatch* batch) {
        auto* self = static_cast<NativeHelperExecutor*>(static_cast<rad::Ctx*>(c));
        self->block_.step(c, batch);
    }
    rad::Registry* registry_ = nullptr;
    rad::arch::MoeQ block_;
    rad::Program program_;
    std::vector<std::string> errors_;
};
}
