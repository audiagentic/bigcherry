#pragma once
#include <cstdint>
#include <limits>

namespace r3::native_prequeue {

// A table claim is valid only for a stable resident generation. The worker
// holds the owning Runner and its resident views until the stream has drained.
class Claim {
public:
    bool arm(uint32_t bank, uint64_t epoch, bool stable, bool valid_bank) {
        if (armed_ || !stable || !valid_bank || !epoch) return false;
        bank_ = bank;
        epoch_ = epoch;
        last_queued_ = 0;
        limit_ = std::numeric_limits<uint32_t>::max();
        cancelling_ = false;
        drained_ = false;
        armed_ = true;
        return true;
    }
    bool enqueue(uint32_t sequence) {
        if (!armed_ || cancelling_ || !sequence ||
            (last_queued_ && sequence <= last_queued_)) return false;
        last_queued_ = sequence;
        drained_ = false;
        return true;
    }
    bool matches(uint32_t bank, uint64_t epoch) const {
        return armed_ && bank == bank_ && epoch == epoch_;
    }
    bool cancel(uint32_t last_published) {
        if (!armed_ || last_published > last_queued_) return false;
        cancelling_ = true;
        limit_ = last_published;
        drained_ = false;
        return true;
    }
    bool may_publish(uint32_t sequence) const {
        return armed_ && (!cancelling_ || sequence <= limit_);
    }
    void stream_drained() { drained_ = true; }
    bool resume() {
        if (!armed_ || !cancelling_ || !drained_) return false;
        // Park/drain discarded waits queued above the publication fence.
        // The worker will queue those same sequence numbers on reopen.
        last_queued_ = limit_;
        cancelling_ = false;
        limit_ = std::numeric_limits<uint32_t>::max();
        return true;
    }
    bool release() {
        if (!armed_ || !drained_) return false;
        armed_ = false;
        return true;
    }
    uint32_t limit() const { return limit_; }
    bool armed() const { return armed_; }
private:
    uint32_t bank_ = 0;
    uint64_t epoch_ = 0;
    uint32_t last_queued_ = 0;
    uint32_t limit_ = std::numeric_limits<uint32_t>::max();
    bool armed_ = false;
    bool cancelling_ = false;
    bool drained_ = false;
};
} // namespace r3::native_prequeue
