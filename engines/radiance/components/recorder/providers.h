#pragma once

#include "recorder.h"
#include "mem/kvtier.h"
#include "sched/metrics.h"

#include <functional>

namespace bc::recorder {

// Runtime provides rank-0 tier stats and a published scheduler copy.
// Callback sources make each provider testable without GPU hardware.
class HostTierProvider final : public Provider {
public:
    HostTierProvider(std::function<rad::IdleTiers::Stats()> stats,
                     std::function<bool()> host_on);
    ProviderDecl declaration() const override;
    Outcome snapshot(SnapshotWriter& writer) override;
private:
    std::function<rad::IdleTiers::Stats()> stats_;
    std::function<bool()> host_on_;
};

class SchedulerStepsProvider final : public Provider {
public:
    explicit SchedulerStepsProvider(std::function<rad::SchedMetrics()> published);
    ProviderDecl declaration() const override;
    Outcome snapshot(SnapshotWriter& writer) override;
private:
    std::function<rad::SchedMetrics()> published_;
};

} // namespace bc::recorder
