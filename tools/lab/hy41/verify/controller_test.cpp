// Host integration test. Link the lab core, run with HY41_VERIFY_ROW_PCT=12.
#include "sched/draft.h"
#include "price.h"
#include <cassert>

int main() {
    assert(hy_verify::price() == 12);
    rad::DraftController c;
    rad::DraftController::Params p;
    p.max_depth = 7;
    assert(c.configure(p) == RAD_E_INVAL);
    p.adapt = true;
    p.depth0 = true;
    assert(c.configure(p) == RAD_E_INVAL);
    p.depth0 = false;
    assert(c.configure(p) == RAD_OK);

    rad::DraftAdapt seq, other;
    rad::DraftAdapt* lanes[] = {&seq, &other};
    // No proposal can benefit from seeing its own target result.
    for (int i = 0; i < 64; ++i) {
        c.plan_step(lanes, 1, 1);
        int offered = c.window_for(seq);
        c.observe(offered, 0);
        c.adapt_observe(seq, offered, 0);
    }
    assert(c.reached(0) == 64 && c.reached(1) == 0);
    assert(seq.n[0] == 64 && seq.n[1] == 0);
    assert(c.plan_step(lanes, 1, 1) == 1 && c.window_for(seq) == 1);
    assert(other.depth == 0);
    // A change of text must let a shallow request grow again.
    for (int i = 0; i < 128; ++i) {
        c.plan_step(lanes, 1, 1);
        int offered = c.window_for(seq);
        assert(offered >= 1 && offered <= p.max_depth);
        c.observe(offered, offered);
        c.adapt_observe(seq, offered, offered);
    }
    assert(c.plan_step(lanes, 1, 1) == 7 && c.hits(6) > 0);
    // Other lanes keep their own limits even in a shared step.
    for (int i = 0; i < 64; ++i) {
        c.plan_step(lanes, 2, 2);
        c.adapt_observe(other, c.window_for(other), 0);
    }
    assert(c.plan_step(lanes, 2, 2) == 7);
    assert(c.window_for(seq) == 7 && c.window_for(other) == 1);
}
