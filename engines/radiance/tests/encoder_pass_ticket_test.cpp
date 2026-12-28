// RUM37, card-free: an encoder pass (b->enc) runs without an admitted ticket; every token-stream pass still needs one.
// The rank dispatch comes directly from the composed engine.cpp. The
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
    void* stream() const { return (void*)uintptr_t(1); }
    int run_step(const Batch*) { ++run_pass_calls; return run_pass_result; }
};
struct Rank { Ctx ctx; };
enum Issue { kIssueModel, kIssueSampler };
static BcMoeRemoteAdmission bc_remote_admission_;

struct Result { int rc, passes, before, arms_added; };
static Result go(const Batch& batch, Issue what = kIssueModel, int pass_result = RAD_OK) {
    Rank r;
    const Batch* b = &batch;
    const int index = 0;
    run_pass_calls = 0; run_pass_result = pass_result; before_calls = 0;
    const int arms0 = arms;
#include "issue_line.inc"
    return {s, run_pass_calls, before_calls, arms - arms0};
}

int main() {
    Scheduler sched;
    assert(bc_remote_admission_.open_with(plugin_open, 6, 1, 9) == 0);
    Batch text, enc, mm;
    enc.enc = 1;
    mm.n_mm_rows = 3;
    for (auto b : {text, mm}) {
        const auto empty = go(b);
        assert(empty.rc == RAD_E_STATE && empty.passes == 0 && empty.before == 1);
    }
    const Batch* b0 = nullptr;
    assert(bc_remote_admission_.step(false, b0, sched, 1) == 0 && bc_remote_admission_.issued_ticket().ticket_id == 1);
    for (auto b : {text, mm}) {
        const auto x = go(b);
        assert(x.rc == RAD_OK && x.passes == 1 && x.before == 1 && x.arms_added == 1);
    }
    const auto sampler = go(text, kIssueSampler);
    assert(sampler.rc == RAD_OK && sampler.passes == 0 && !sampler.before && !sampler.arms_added);
    const auto encoder = go(enc);
    assert(encoder.rc == RAD_OK && encoder.passes == 1 && !encoder.before && !encoder.arms_added && live.count(1));
    assert(go(text).arms_added == 1);
    live.erase(1);
    const auto stale = go(text);
    assert(stale.rc == RAD_E_STATE && stale.passes == 0 && !stale.arms_added);
    assert(go(enc).before == 0);
    assert(go(enc, kIssueModel, -5).rc == -5);
    bc_remote_admission_.close();
    assert(go(text).rc == RAD_OK && go(enc).rc == RAD_OK);
    std::puts("ok");
    return 0;
}
