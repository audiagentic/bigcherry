#include "lane_stall.h"
#include <cstdio>
#include <cstdlib>
using namespace r3::lane_stall;
static void check(bool ok, const char* why) { if (!ok) { std::fprintf(stderr, "r3_lane_stall_test: FAILED %s\n", why); std::exit(1); } }
int main() {
    Watch w;
    Seen s;
    check(!w.poll(0, 0, &s) && !w.poll(0, 10000, &s), "an idle lane says nothing");
    /* Normal use: each request is taken and finished between two looks, or within the limit. */
    for (uint32_t n = 1; n < 100; ++n) {
        const uint64_t at = n * 1500ull;
        check(!w.poll(n, at, &s), "a new request is not a stall");
        w.take(n);
        w.set(Stage::Draining);
        check(!w.poll(n, at + 100, &s), "a running request is not a stall");
        w.set(Stage::Waiting);
    }
    /* The thread stays busy after request 3 while the engine asks for 4. */
    Watch a;
    a.take(3);
    a.set(Stage::Collecting);
    check(!a.poll(4, 1000, &s), "first look starts the clock");
    check(!a.poll(4, 1000 + kStallMs - 1, &s), "not before the limit");
    check(a.poll(4, 1000 + kStallMs, &s), "reported at the limit");
    check(s.asked == 4 && s.taken == 3 && s.stage == Stage::Collecting, "numbers and stage");
    check(!a.poll(4, 100000, &s), "reported once");
    /* A request taken and not finished is reported too, and a later one is a new state. */
    a.take(4);
    a.set(Stage::Launched);
    check(!a.poll(4, 200000, &s), "new state restarts the clock");
    check(a.poll(4, 200000 + kStallMs, &s) && s.taken == 4 && s.stage == Stage::Launched, "unfinished request");
    a.set(Stage::Waiting);
    check(!a.poll(4, 300000, &s) && !a.poll(4, 400000, &s), "finished: nothing to say");
    check(!a.poll(5, 500000, &s) && a.poll(5, 500000 + kStallMs, &s) && s.stage == Stage::Waiting, "never taken while waiting");
    /* Two threads look, each with the clock it read before: the older look arrives second and changes nothing. */
    Watch o;
    o.take(1);
    o.set(Stage::Launched);
    check(!o.poll(1, 1001, &s), "first look");
    check(!o.poll(1, 1000, &s), "an older look does not wrap the clock into a report");
    check(!o.poll(2, 999, &s), "nor does its request word restart it");
    check(!o.poll(1, 1001 + kStallMs - 1, &s), "not before the limit");
    check(o.poll(1, 1001 + kStallMs, &s), "reported at the limit");
    check(!o.settled(1001 + kStallMs + kSecondLookMs - 1) && !o.settled(1000), "the second look waits");
    check(o.settled(1001 + kStallMs + kSecondLookMs), "and then may go");
    std::puts("r3_lane_stall_test: ok");
    return 0;
}
