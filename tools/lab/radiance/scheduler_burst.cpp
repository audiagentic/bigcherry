// Host-only workload fixture; reuse the exact upstream scheduler and fakes.
#include "sched_test.cpp"

namespace {
struct BurstResult {
    int steps = 0, decode_steps = 0, decode_rows = 0;
    int peak_decode = 0, outputs = 0;
    int64_t prefill_rows = 0;
};

BurstResult burst(int streams, int prompt, int output, int interleave, int target) {
    Fixture f;
    f.build(8192, 64, 2048, 8192);
    f.cfg.max_seqs = streams;
    f.cfg.checkpoint_interval = 4096;
    f.cfg.prefix_cache = false;
    f.cfg.n_spec = 3;
    f.cfg.prefill_interleave = interleave;
    f.cfg.prefill_interleave_share = 1.0;
    f.cfg.mixed_step_target_ms = target;
    CHECK_OK(f.start());
    std::vector<uint64_t> ids;
    for (int i = 0; i < streams; ++i) {
        auto r = f.request(prompt, output);
        // Distinct inputs: no prefix sharing can mask work.
        for (auto& tok : r->prompt) tok += i * 8192;
        ids.push_back(f.add(std::move(r)));
        CHECK(ids.back() != 0);
    }
    BurstResult out;
    constexpr int32_t draft[] = {21, 22, 23};
    for (int step = 0; step < 4096; ++step) {
        if (!f.sch.step()) break;
        const auto& plan = f.sch.plan();
        ++out.steps;
        int dec = 0, pf = 0;
        for (const auto& e : plan.e) {
            if (e.is_prefill) pf += e.n_tokens;
            else ++dec;
        }
        out.prefill_rows += pf;
        if (dec) {
            ++out.decode_steps;
            out.decode_rows += dec;
            out.peak_decode = std::max(out.peak_decode, dec);
        }
        // Synthetic cost curve in the observed ballpark; not a hardware prediction.
        const double seconds = 0.025 + pf * 0.00045;
        f.sch.note_step_cost(pf != 0, seconds);
        f.sch.note_mixed_step_cost(static_cast<int64_t>(seconds * 1e9));
        CHECK_OK(f.commit(7, 0, [](const StepEntry& e) {
            return std::min(2, e.n_spec);
        }));
        for (auto id : ids) {
            const auto* r = f.sch.find(id);
            if (r && r->state == ReqState::Running && !r->output.empty())
                CHECK_OK(f.sch.set_draft(id, draft, 3));
        }
    }
    for (auto id : ids) {
        const auto* r = f.sch.find(id);
        CHECK(r != nullptr);
        if (!r) continue;
        CHECK_EQ((int)r->state, (int)ReqState::Finished);
        CHECK_EQ((int)r->output.size(), output);
        out.outputs += r->output.size();
    }
    CHECK_EQ(f.sch.metrics().preemptions, 0);
    CHECK_EQ(out.prefill_rows, (int64_t)streams * prompt);
    printf("BC_BURST streams=%d prompt=%d output=%d interleave=%d target=%d steps=%d decode_steps=%d decode_rows=%d peak=%d outputs=%d\n",
           streams, prompt, output, interleave, target, out.steps,
           out.decode_steps, out.decode_rows, out.peak_decode, out.outputs);
    return out;
}
}

TEST(bc_burst_prompt_boundary_contract) {
    for (int prompt : {127, 128, 129, 2047, 2048, 2049, 4095, 4096, 4097, 6144})
        for (int n : {1, 4, 8}) {
            burst(n, prompt, 128, -1, 0);
            burst(n, prompt, 128, 0, 250);
        }
}

TEST(bc_burst_detects_decode_overlap_loss) {
    const auto a = burst(8, 4096, 128, -1, 0);
    const auto b = burst(8, 4096, 128, 0, 250);
    CHECK_EQ(a.outputs, b.outputs);
    CHECK(a.decode_steps > b.decode_steps);
    CHECK(b.peak_decode >= a.peak_decode);
}

/* RSC18 (rad0073): only a full pool is pressure for a running request. */
namespace {
struct GrowthFailure {
    server::Sink older, newer;
    Fixture f;
    uint64_t a = 0, b = 0;
    int evicted_before = 0;
    const RadBatch* batch = nullptr;

    // Two running requests; the older one's next KV growth returns `err` while cached prefixes could be evicted.
    explicit GrowthFailure(int err) {
        f.build(/*blocks=*/40, /*states=*/64);
        CHECK_OK(f.start());
        a = f.submit_to(&older, 16, 64);
        b = f.submit_to(&newer, 16, 64);
        for (int i = 0; i < 4 && f.sch.step(); ++i) f.commit_plain();
        CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Running);
        CHECK_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);
        CHECK(f.kv.has_sequence(a));
        CHECK(f.kv.has_sequence(b));
        f.pc.seed(64);
        f.pc.evict_frees = true;
        f.pc.evict_grant = 1 << 20;
        evicted_before = f.pc.evict_calls;
        f.kv.ensure_fail_id = a;
        f.kv.ensure_error = err;
        batch = f.sch.step();
        CHECK_EQ((int)f.sch.find(a)->state, (int)ReqState::Failed);
        CHECK(older.done());
        CHECK(!f.kv.has_sequence(a));
    }
};
}

TEST(bc_rsc18_a_growth_error_fails_only_its_request_with_that_status) {
    for (int err : { (int)RAD_E_DEVICE, (int)RAD_E_NOMEM }) {
        GrowthFailure g(err);
        CHECK_EQ(g.older.status(), err);
        CHECK_EQ(g.f.pc.evict_calls, g.evicted_before);
        CHECK_EQ((int)g.f.sch.find(g.b)->state, (int)ReqState::Running);
        CHECK(g.f.kv.has_sequence(g.b));
        REQUIRE(g.batch != nullptr);                    /* the healthy request's step is still built */
        g.f.commit_plain();
        CHECK(g.f.sch.step() != nullptr);
        CHECK_EQ((int)g.f.sch.find(g.b)->state, (int)ReqState::Running);
    }
}

TEST(bc_rsc18_a_full_pool_still_evicts_and_preempts) {
    GrowthFailure g(RAD_E_FULL);
    CHECK_EQ(g.older.status(), (int)RAD_E_FULL);
    CHECK(g.f.pc.evict_calls > g.evicted_before);
    CHECK_EQ((int)g.f.sch.find(g.b)->state, (int)ReqState::Preempted);
}
