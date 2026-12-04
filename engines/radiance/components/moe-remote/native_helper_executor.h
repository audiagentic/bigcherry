#pragma once
#include "build/rad_build.h"
#include "runtime/ctx.h"
#include "runtime/residency.h"
#include <arch/rad_block_moe_q.h>

namespace r3 {
// Request-bound native expert program. Weight storage belongs to the helper;
// this object owns only its declared scratch and stream context.
class NativeHelperExecutor : public rad::Ctx, private rad::ResidencyTable {
public:
    ~NativeHelperExecutor() { shutdown(); }
    int declare(rad::Registry& registry, const rad::arch::Geom& geometry,
                rad::arch::MoeQ::Config config, rad::WeightSourceFn sources) {
        using namespace rad;
        using namespace rad::arch;
        auto g = geometry;
        g.w_bf16 = true;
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
        w.ids = buffer("ids", RAD_I32, {m, k});
        w.ew = buffer("weights", RAD_BF16, {m, k});
        w.eoff = buffer("offsets", RAD_I32, {e + 1});
        w.ecnt = buffer("counts", RAD_I32, {e});
        w.sorted = buffer("sorted", RAD_I32, {n * k});
        w.egu = buffer("gate_up", RAD_BF16, {n * k, 2 * f});
        w.eff.x = buffer("gated", RAD_BF16, {n * k, f});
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
                const auto& row = band.dom[RAD_DOMAIN_DEVICE];
                if (!row.row || !row.row->info)
                    errors_.push_back(info.op + " M<=" + std::to_string(band.hi) + ": " +
                                      band.miss[RAD_DOMAIN_DEVICE]);
            }
        }
        if (!errors_.empty()) return RAD_E_NOKERNEL;
        program_ = std::move(b.program());
        registry_ = &registry;
        return RAD_OK;
    }
    // Bind the helper's already laid-out, device-resident weight views. The
    // callback receives native view metadata, including source and selectors.
    int bind(const std::function<void*(const rad::WeightInfo&)>& weights,
             RadStream stream, int device) {
        for (size_t i = 1; i < program_.weights.size(); ++i) {
            auto& w = program_.weights[i];
            w.ptr = weights(w);
            if (!w.ptr) return RAD_E_INVAL;
        }
        rad::CtxDesc d{};
        d.program = &program_;
        d.registry = registry_;
        d.stream = stream;
        d.device = device;
        d.arch_step = step;
        d.residency = this;
        d.record_passes = false;

        slots_.resize(program_.weights.size());
        return rad::Ctx::init(d);
    }
    struct Request {
        int rows;
        uint64_t sequence;
        const int32_t* ids;
        const uint16_t* weights;
        const uint16_t* activations;
        uint16_t* result;
    };
    // Enqueue native copies and expert work on the native stream. Request
    // storage and borrowed weights live through the stream completion event.
    int enqueue(const Request& request) {
        const auto& w = block_.w;
        if (request.rows <= 0 || request.rows > block_.g.max_tok ||
            !request.ids || !request.weights || !request.activations ||
            !request.result) return RAD_E_INVAL;
        auto copy = [&](rad_buf b, const void* src, int64_t bytes) {
            return rad_memcpy_async(buf_ptr(b), src, bytes, stream());
        };
        const int64_t m = request.rows, d = block_.g.n_embd;
        int rc = copy(w.ids, request.ids, m * block_.c.top_k * sizeof(int32_t));
        if (rc == RAD_OK) rc = copy(w.ew, request.weights, m * block_.c.top_k * sizeof(uint16_t));
        if (rc == RAD_OK) rc = copy(w.h.x, request.activations, m * d * sizeof(uint16_t));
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
    // Called only after this lane's preceding request completed. The native
    // residency seam patches its existing tables; it never reloads a weight.
    int rebind(const std::function<void*(const rad::WeightInfo&)>& weights) {
        changes_.clear();
        for (size_t i = 1; i < program_.weights.size(); ++i) {
            void* p = weights(program_.weights[i]);
            if (!p) return RAD_E_INVAL;
            if (slots_[i].ptr != p) {
                slots_[i] = {p, nullptr, uint32_t(++epoch_)};
                changes_.push_back(rad_weight(i));
            }
        }
        return RAD_OK;
    }
    const rad::arch::MoeQ::Wire& wire() const { return block_.w; }
    const rad::Program& program() const { return program_; }
    const std::vector<std::string>& errors() const { return errors_; }
private:
    const rad::WeightSlot* lookup(rad_weight w) const override {
        return w < slots_.size() && slots_[w].ptr ? &slots_[w] : nullptr;
    }
    uint64_t epoch() const override { return epoch_; }
    const std::vector<rad_weight>& changes() const override { return changes_; }
    void clear_changes() override { changes_.clear(); }
    std::vector<rad::WeightSlot> slots_;
    std::vector<rad_weight> changes_;
    uint64_t epoch_ = 0;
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
