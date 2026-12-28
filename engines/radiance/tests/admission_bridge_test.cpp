// Card-free exercise of the generated scheduler/rank bridge.
#include "bc_moe_remote_engine.h"
#include <cassert>
#include <cstdlib>
#include <chrono>
#include <thread>
#include <cstdint>
#include <vector>

static uint64_t sequence = 0, cancelled = 0, host = 0;
static uint32_t epoch = 7;
static bool closed = false, finishing = false, fault = false, reject_cancel = false;
static std::vector<uint64_t> terminal;

extern "C" int bc_serving_remote_settings(int64_t* rows, uint32_t* skip, uint32_t* shadow, uint32_t* mask) {
    *rows = 4; *skip = *shadow = *mask = 0;
    return 0;
}
static int plugin_admit(void* self, BcMoeRemoteTicket* out, int try_only, int ranks) {
    assert(self == &sequence && ranks == 2);
    *out = {};
    if (fault) return -1;
    if (finishing) return 1;
    if (closed) { assert(try_only); return 1; }
    *out = BcMoeRemoteTicket{epoch, uint8_t(epoch % 2), {}, ++sequence};
    return 0;
}
static void plugin_finish_admission(void*) { finishing = true; }
static int plugin_bind(void*, BcMoeRemoteTicket t, int64_t step) {
    assert(t.ticket_id && step >= 40); // scheduler IDs are unrelated to tickets
    return 0;
}
static int plugin_cancel(void*, BcMoeRemoteTicket t) {
    if (reject_cancel) return -1;
    cancelled = t.ticket_id;
    return 0;
}
static int plugin_host_done(void*, BcMoeRemoteTicket t) { host = t.ticket_id; return 0; }
static int plugin_rank_done(void*, int rank, BcMoeRemoteTicket t, void* stream) {
    assert(rank >= 0 && rank < 2 && stream);
    terminal.push_back(t.ticket_id);
    return 0;
}
void BcMoeRemoteAdmission::stop_timeout(const char*) { std::abort(); }
static std::vector<int> bursts;
static int plugin_faults = 0, wait_result = 0;
static void plugin_fault(void*) { ++plugin_faults; }
static int plugin_wait_finished(void*, int64_t) { return wait_result; }
static int plugin_closed = 0;
static void plugin_close(void*) { ++plugin_closed; }
static int plugin_open(const BcMoeRemoteOpenArgs* a, BcMoeRemotePlugin* out) {
    assert(a->ranks == 2 && a->slot_base == 6 && a->capacity_limit == 9);
    BcMoeRemotePlugin p{};
    p.struct_size = sizeof p;
    p.self = &sequence;
    p.burst = [](void*, int active) { bursts.push_back(active); };
    p.admit = plugin_admit; p.bind = plugin_bind; p.cancel = plugin_cancel; p.host_done = plugin_host_done;
    p.rank_done = plugin_rank_done; p.finish_admission = plugin_finish_admission; p.close = plugin_close;
    p.fault = plugin_fault; p.wait_finished = plugin_wait_finished;
    p.stop_budget_ms = 4321;   // the plugin's protocol stop bound: the engine takes it from the generation, not a literal
    *out = p;
    return 0;
}
struct Batch { int64_t step = 40; };
struct Scheduler {
    Batch batch;
    int steps = 0, promotions = 0;
    bool empty = false;
    const Batch* step(int* = nullptr) { assert(sequence); ++steps; return empty ? nullptr : &batch; }
    void promote_next() { ++promotions; }
};
struct Ctx { void* stream() const { return (void*)uintptr_t(1); } };
struct Rank { int device, index; Ctx ctx; };

int main() {
    BcMoeRemoteAdmission bridge;
    assert(bridge.open_with(plugin_open, 6, 2, 9) == 0 && bridge.generation() && bc_moe_remote_lookup(6) == bridge.generation());
    Scheduler scheduler;
    const Batch* b = nullptr;
    assert(bridge.step(false, b, scheduler, 2) == 0);
    assert(b && scheduler.steps == 1 && bridge.issued_ticket().ticket_id == 1);
    assert(bridge.issued_ticket().placement_epoch == 7);
    Rank r0{0,0,{}}, r1{1,1,{}};
    std::vector<Rank*> ranks{&r0,&r1};
    assert(bridge.seal(ranks) == 0);
    assert((terminal == std::vector<uint64_t>{1,1}));

    assert(bridge.try_ahead(2));
    Batch next{41};
    assert(bridge.bind_ahead(&next) == 0);
    assert(bridge.issued_ticket().ticket_id == 2);
    assert(bridge.host_done() == 0 && host == 1); // never complete ahead here
    b = &next;
    assert(bridge.step(true, b, scheduler, 2) == 0);
    assert(scheduler.promotions == 1 && scheduler.steps == 1);
    assert(bridge.issued_ticket().ticket_id == 2);

    closed = true;
    assert(!bridge.try_ahead(2) && bridge.ahead_status() == 0);
    assert(sequence == 2); // no scheduler mutation or reservation while closed
    assert(bridge.seal(ranks) == 0);
    assert(bridge.host_done() == 0 && host == 2); // current can still retire
    closed = false;
    epoch = 8;
    assert(bridge.try_ahead(2));
    assert(bridge.bind_ahead<Batch>(nullptr) == 0 && cancelled == 3);
    assert(bridge.step(false, b, scheduler, 2) == 0);
    assert(bridge.issued_ticket().placement_epoch == 8);
    assert(bridge.issued_ticket().ticket_id == 4);
    fault = true;
    assert(!bridge.try_ahead(2) && bridge.ahead_status() < 0);
    assert(bridge.step(false, b, scheduler, 2) < 0 && scheduler.steps == 2);

    // A rejected cancellation fails closed on both paths that return a reservation.
    fault = false;
    reject_cancel = true;
    assert(bridge.try_ahead(2));
    assert(bridge.bind_ahead<Batch>(nullptr) < 0);
    scheduler.empty = true;
    assert(bridge.step(false, b, scheduler, 2) < 0);
    reject_cancel = false;
    assert(bridge.step(false, b, scheduler, 2) == 0 && bridge.issued_ticket().ticket_id == 0); // accepted cancel

    scheduler.empty = false;
    assert(bridge.step(false, b, scheduler, 2) == 0 && bridge.try_ahead(2));
    assert(bridge.bind_ahead(&next) == 0);
    const auto issued = bridge.issued_ticket().ticket_id;
    const auto steps_before_stop = scheduler.steps;
    assert(bursts == std::vector<int>{1});
    assert(bridge.finish() && bridge.finishing());
    // Do not ask a finishing plugin for another ticket, even if it would accept one.
    finishing = false;
    assert(!bridge.try_ahead(2) && bridge.ahead_status() == RAD_OK);
    finishing = true;
    assert(bridge.seal(ranks) == 0 && bridge.host_done() == 0 && host < issued);
    b = &next;
    assert(bridge.step(true, b, scheduler, 2) == 0 && bridge.issued_ticket().ticket_id == issued);
    assert(bridge.seal(ranks) == 0 && bridge.host_done() == 0 && host == issued);
    assert(bridge.step(false, b, scheduler, 2) > 0 && scheduler.steps == steps_before_stop);

    // The engine's stop budget is the plugin's, and the wait for the stepper is a condition wait (no polling literal):
    // it times out at the deadline when the stepper never finishes and returns as soon as the stepper notes it done.
    assert(bridge.stop_budget_ms() == 4321);
    assert(!bridge.stepper_finished());
    assert(!bridge.wait_stepper_finished(std::chrono::steady_clock::now() + std::chrono::milliseconds(30)));
    std::thread stepper([&] { std::this_thread::sleep_for(std::chrono::milliseconds(20)); bridge.note_stepper_finished(); });
    assert(bridge.wait_stepper_finished(std::chrono::steady_clock::now() + std::chrono::seconds(10)));
    stepper.join();
    assert(bridge.stepper_finished());

    // Stop kinds: a drain that does not prove is not clean, and the engine's fault stop reaches the plugin; a drain that
    // proves is clean and never calls the plugin's fault wake.
    assert(!bridge.clean());
    wait_result = -1;
    std::atomic<int> loop_status{RAD_OK};
    auto fail = [&] { bridge.fault(); return RAD_E_STATE; };
    assert(bridge.drain(loop_status, "fixture", fail) == RAD_E_STATE && !bridge.clean());
    assert(bursts == std::vector<int>{1});
    assert(plugin_faults == 1);
    wait_result = 0;
    assert(bridge.drain(loop_status, "fixture", fail) == RAD_OK && bridge.clean() && plugin_faults == 1);
    assert((bursts == std::vector<int>{1, 0}));

    // Closing the bridge closes the plugin once, unbinds the engine's slots, and is safe to repeat.
    bridge.close();
    assert(plugin_closed == 1 && !bridge.generation() && !bc_moe_remote_lookup(6) && !bc_moe_remote_lookup(7));
    bridge.close();
    assert(plugin_closed == 1 && !bridge.clean());
    bridge.fault();   // a closed bridge has no generation: nothing to wake
    assert(plugin_faults == 1);
    // A bridge without a generation (no hand-off): admission hands out zero tickets and every step runs locally.
    BcMoeRemoteAdmission local;
    const Batch* lb = nullptr;
    Scheduler ls;
    assert(local.step(false, lb, ls, 2) == 0 && lb && local.issued_ticket().ticket_id == 0);
    assert(local.seal(ranks) == 0 && local.host_done() == 0 && !local.finish() && local.stop_budget_ms() == 0);
}
