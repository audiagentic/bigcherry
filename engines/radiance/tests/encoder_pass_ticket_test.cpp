// RUM37, card-free: an encoder pass (b->enc) runs without an admitted ticket; every token-stream pass still needs one.
// The two lines under test are the PATCHED lines of core/runtime/ctx.cpp (Ctx::run_step) and core/engine.cpp (the rank
// thread), cut out of the applied tree by the Python test and included verbatim (step_line.inc, issue_line.inc); the
// generation, the bridge and the admission semantics are the generated extension code with a fake helper plugin whose
// before_pass is as strict as the real one (a zero or retired ticket is refused; arming a ticket is counted).
#include "bc_moe_remote_engine.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <set>


static uint64_t seq = 0;
static std::set<uint64_t> live;     // admitted and not retired
static int arms = 0, before_calls = 0;
static int plugin_admit(void*, BcMoeRemoteTicket* out, int, int) {
    *out = BcMoeRemoteTicket{7, 1, {}, ++seq};
    live.insert(seq);
    return 0;
}
static int plugin_bind(void*, BcMoeRemoteTicket, int64_t) { return 0; }
static int plugin_cancel(void*, BcMoeRemoteTicket t) { live.erase(t.ticket_id); return 0; }
static int plugin_before_pass(void*, int, BcMoeRemoteTicket t, void*) {
    ++before_calls;
    if (!t.ticket_id || !live.count(t.ticket_id)) return RAD_E_STATE;   // the ledger refuses a zero or retired ticket
    ++arms;
    return 0;
}
static int plugin_open(const BcMoeRemoteOpenArgs*, BcMoeRemotePlugin* out) {
    BcMoeRemotePlugin p{};
    p.struct_size = sizeof p;
    p.self = &seq;
    p.admit = plugin_admit; p.bind = plugin_bind; p.cancel = plugin_cancel; p.before_pass = plugin_before_pass;
    *out = p;
    return 0;
}
extern "C" int bc_serving_remote_settings(int64_t* rows, uint32_t* skip, uint32_t* shadow, uint32_t* mask) {
    *rows = 4; *skip = *shadow = *mask = 0;
    return 0;
}

struct Batch { int64_t step = 40; int enc = 0; int n_mm_rows = 0; };
struct Scheduler {
    Batch batch;
    const Batch* step(int* = nullptr) { return &batch; }
    void promote_next() {}
};

static int run_pass_calls = 0, run_pass_result = RAD_OK;
struct Ctx {
    BcMoeRemoteGeneration* bc_remote_ = nullptr;
    BcMoeRemoteTicket bc_remote_ticket_{};
    int rank_ = 0;
    void* stream_ = (void*)uintptr_t(1);
    int step_status_ = RAD_OK;
    void bc_moe_remote_issue(BcMoeRemoteGeneration* g, BcMoeRemoteTicket t) { bc_remote_ = g; bc_remote_ticket_ = t; }
    int run_pass(const Batch*) { ++run_pass_calls; return run_pass_result; }
    int run_step(const Batch* b) {
#include "step_line.inc"
        if (rc < 0 && step_status_ >= 0) step_status_ = rc;
        return step_status_;
    }
};
struct Rank { Ctx ctx; };

static BcMoeRemoteAdmission bc_remote_admission_;

// the rank thread's line, as patched: what the rank's Ctx is given for this pass
static void rank_thread_issue(Rank& r, const Batch* b) {
#include "issue_line.inc"
}

struct Result { int rc, passes, before, arms_added; };
static Result go(Ctx& c, const Batch& b, int pass_result = RAD_OK) {
    run_pass_calls = 0; run_pass_result = pass_result; before_calls = 0;
    const int arms0 = arms;
    c.step_status_ = RAD_OK;
    const int rc = c.run_step(&b);
    return {rc, run_pass_calls, before_calls, arms - arms0};
}

int main() {
    Scheduler sched;
    assert(bc_remote_admission_.open_with(plugin_open, 6, 1, 9) == 0);
    const Batch* b0 = nullptr;
    assert(bc_remote_admission_.step(false, b0, sched, 1) == 0 && bc_remote_admission_.issued_ticket().ticket_id == 1);
    Batch text, enc, mm;
    enc.enc = 1;
    mm.n_mm_rows = 3;   // a multimodal TEXT prefill: enc == 0, it consumes image rows and runs the MoE layers
    Rank r;

    // text + the parent's valid ticket: runs, armed once
    rank_thread_issue(r, &text);
    Result x = go(r.ctx, text);
    assert(x.rc == RAD_OK && x.passes == 1 && x.before == 1 && x.arms_added == 1);
    // multimodal text prefill still requires admission: valid runs; the empty ticket is refused and nothing runs
    rank_thread_issue(r, &mm);
    x = go(r.ctx, mm);
    assert(x.rc == RAD_OK && x.passes == 1 && x.before == 1);
    Ctx empty = r.ctx; empty.bc_remote_ticket_ = {};
    x = go(empty, mm);
    assert(x.rc == RAD_E_STATE && x.passes == 0 && x.before == 1);
    x = go(empty, text);
    assert(x.rc == RAD_E_STATE && x.passes == 0);

    // an encoder pass while the earlier parent is still pending: the rank thread publishes the EMPTY ticket
    rank_thread_issue(r, &enc);
    assert(r.ctx.bc_remote_ticket_.ticket_id == 0 && r.ctx.bc_remote_ == bc_remote_admission_.generation());
    const size_t live_before = live.size();
    x = go(r.ctx, enc);
    assert(x.rc == RAD_OK && x.passes == 1 && x.before == 0 && x.arms_added == 0 && live.size() == live_before);
    // the next token-stream pass gets its parent's ticket again (the empty one was this pass's only)
    rank_thread_issue(r, &text);
    assert(r.ctx.bc_remote_ticket_.ticket_id == 1);
    x = go(r.ctx, text);
    assert(x.rc == RAD_OK && x.before == 1 && x.arms_added == 1);

    // the parent retires; a stale ticket: text is refused, an encoder pass runs without re-arming anything
    live.erase(1);
    Ctx stale = r.ctx;                                   // still carries ticket 1
    x = go(stale, text);
    assert(x.rc == RAD_E_STATE && x.passes == 0);
    x = go(stale, enc);
    assert(x.rc == RAD_OK && x.passes == 1 && x.before == 0 && x.arms_added == 0 && live.empty());
    // an encoder pass after a retired parent, through the rank thread's own issue
    rank_thread_issue(r, &enc);
    x = go(r.ctx, enc);
    assert(x.rc == RAD_OK && x.before == 0 && live.empty());

    // an encoder failure propagates
    x = go(r.ctx, enc, -5);
    assert(x.rc == -5 && x.passes == 1 && r.ctx.step_status_ == -5);

    // no hand-off for this engine: everything runs unchanged
    Ctx none; 
    x = go(none, text);
    assert(x.rc == RAD_OK && x.passes == 1);
    x = go(none, enc);
    assert(x.rc == RAD_OK && x.passes == 1);
    std::puts("ok");
    return 0;
}
