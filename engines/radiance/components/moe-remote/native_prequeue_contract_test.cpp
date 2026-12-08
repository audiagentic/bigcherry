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
}
