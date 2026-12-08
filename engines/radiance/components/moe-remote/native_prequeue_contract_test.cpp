#include "native_prequeue_contract.h"
#include <cstdlib>
#include <cstdint>
#include <limits>

int main() {
    auto check = [](bool ok) { if (!ok) std::abort(); };
    using r3::native_prequeue::Claim;
    Claim off;
    check(!off.armed());
    check(!off.enqueue(1));
    check(!off.cancel(0));
    check(!off.release());
    check(!off.arm(1, 0, true, true));
    check(!off.arm(1, 12, false, true));
    check(!off.arm(1, 12, true, false));

    check(off.arm(1, 12, true, true));
    check(!off.arm(1, 12, true, true));
    check(off.matches(1, 12));
    check(!off.matches(0, 12) && !off.matches(1, 13));
    check(off.enqueue(1));
    check(off.enqueue(2));
    check(!off.enqueue(2) && !off.enqueue(1));
    check(!off.cancel(3));
    check(!off.release()); // the native Ctx table and resident generation are still borrowed

    check(off.cancel(1));
    check(off.limit() == 1);
    check(off.may_publish(1) && !off.may_publish(2));
    check(!off.enqueue(3));
    check(!off.resume()); // cancellation is not complete before GPU stream drain
    check(!off.release());
    off.stream_drained();
    check(off.resume());
    check(off.limit() == std::numeric_limits<uint32_t>::max());
    check(off.enqueue(3));
    check(off.cancel(2));
    check(!off.may_publish(3));
    check(!off.release());
    off.stream_drained();
    check(off.release());
    check(!off.matches(1, 12));
    check(!off.enqueue(4));
    check(off.arm(0, 13, true, true));
    check(off.matches(0, 13) && !off.matches(1, 12));
    check(off.enqueue(1)); // Sequence state resets only after prior drain and release.
    off.stream_drained();
    check(off.release());

    // The small-lane worker queues beyond the last published request and,
    // after park/drain, reuses those sequence numbers on the next burst.
    Claim parked;
    check(parked.arm(0, 1, true, true));
    for (uint32_t seq = 1; seq <= 7; ++seq) check(parked.enqueue(seq));
    check(parked.cancel(3));
    check(!parked.enqueue(8));
    check(!parked.resume()); // A reused sequence is forbidden until drained.
    parked.stream_drained();
    check(parked.resume());
    check(parked.enqueue(4)); // Previously queued but never published.
    check(!parked.enqueue(4));
    for (uint32_t seq = 5; seq <= 8; ++seq) check(parked.enqueue(seq));
    check(parked.cancel(6));
    parked.stream_drained();
    check(parked.resume());
    check(parked.enqueue(7)); // Repeat the same park/reopen transition.
    check(parked.cancel(7));
    parked.stream_drained();
    check(parked.release());
}
