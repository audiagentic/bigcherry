#include "providers.h"

#include <array>
#include <stdexcept>
#include <utility>

namespace bc::recorder {
namespace {

using T = rad::IdleTiers::Stats;
struct HostField {
    const char* name;
    const char* unit;
    int64_t T::*member;
};
constexpr std::array<HostField, 22> kHostFields{{
    {"to_host", "entries", &T::to_host},
    {"dropped", "entries", &T::dropped},
    {"promoted", "entries", &T::promoted},
    {"host_drops", "entries", &T::host_drops},
    {"failures", "entries", &T::failures},
    {"held_back", "entries", &T::held_back},
    {"rebind_lost", "entries", &T::rebind_lost},
    {"verify_checked", "entries", &T::verify_checked},
    {"verify_failed", "entries", &T::verify_failed},
    {"host_bytes", "bytes", &T::host_bytes},
    {"host_hits", "entries", &T::host_hits},
    {"restores", "batches", &T::restores},
    {"restore_ns", "ns", &T::restore_ns},
    {"flushes", "batches", &T::flushes},
    {"flush_ns", "ns", &T::flush_ns},
    {"copy_batches", "batches", &T::copy_batches},
    {"copy_ns", "ns", &T::copy_ns},
    {"copy_ns_max", "ns", &T::copy_ns_max},
    {"copy_bytes", "bytes", &T::copy_bytes},
    {"paced_ticks", "ticks", &T::paced},
    {"front_clean", "entries", &T::front_clean},
    {"front_unclean", "entries", &T::front_unclean},
}};
constexpr std::array<const char*, 5> kIssued{{
    "issued_idle_entries", "issued_prefill_entries", "issued_decode_entries",
    "issued_unknown_entries", "issued_flush_entries",
}};

using M = rad::SchedMetrics;
struct SchedField {
    const char* name;
    const char* unit;
    int64_t M::*member;
    Kind kind;
    Phase phase;
};
constexpr std::array<SchedField, 12> kSchedulerFields{{
    {"steps", "steps", &M::steps, Kind::Counter, Phase::Other},
    {"steps_prefill", "steps", &M::steps_prefill, Kind::Counter, Phase::Prefill},
    {"steps_mixed", "steps", &M::steps_mixed, Kind::Counter, Phase::Other},
    {"steps_decode", "steps", &M::steps_decode, Kind::Counter, Phase::Decode},
    {"steps_held", "steps", &M::steps_held, Kind::Counter, Phase::Decode},
    {"steps_ahead", "steps", &M::steps_ahead, Kind::Counter, Phase::Other},
    {"step_ns", "ns", &M::step_ns, Kind::Counter, Phase::Other},
    {"step_ns_decode", "ns", &M::step_ns_decode, Kind::Counter, Phase::Decode},
    {"queue_depth", "requests", &M::queue_depth, Kind::Gauge, Phase::Other},
    {"running", "requests", &M::running, Kind::Gauge, Phase::Other},
    {"preempted_waiting", "requests", &M::preempted_waiting, Kind::Gauge, Phase::Other},
    {"prefilling", "requests", &M::prefilling, Kind::Gauge, Phase::Prefill},
}};
} // namespace

HostTierProvider::HostTierProvider(std::function<T()> stats, std::function<bool()> on)
    : stats_(std::move(stats)), host_on_(std::move(on)) {
    if (!stats_ || !host_on_) throw std::invalid_argument("missing host tier snapshot source");
}

ProviderDecl HostTierProvider::declaration() const {
    ProviderDecl d{"host_kv_tier", 1, {
        {"host_on", Type::Bool, "flag", Kind::Gauge, Phase::Other, Better::Neutral, false}
    }};
    for (const auto& f : kHostFields)
        d.fields.push_back({f.name, Type::I64, f.unit,
                            (f.member == &T::host_bytes ||
                             f.member == &T::copy_ns_max) ? Kind::Gauge : Kind::Counter,
                            Phase::Other, Better::Neutral, false});
    for (const char* name : kIssued)
        d.fields.push_back({name, Type::I64, "entries", Kind::Counter,
                            Phase::Other, Better::Neutral, false});
    return d;
}

Outcome HostTierProvider::snapshot(SnapshotWriter& w) {
    const T sampled = stats_(); // Read even when host tier is disabled.
    const bool on = host_on_();
    const T s = on ? sampled : T{};
    std::size_t i = 0;
    w.set(i++, Value{on});
    for (const auto& f : kHostFields) {
        const int64_t value = s.*(f.member);
        if (value < 0) return {Status::Error, Reason::InvalidPayload};
        w.set(i++, Value{value});
    }
    for (int64_t value : s.issued) {
        if (value < 0) return {Status::Error, Reason::InvalidPayload};
        w.set(i++, Value{value});
    }
    return {};
}

SchedulerStepsProvider::SchedulerStepsProvider(std::function<M()> published)
    : published_(std::move(published)) {
    if (!published_) throw std::invalid_argument("missing published scheduler snapshot source");
}
ProviderDecl SchedulerStepsProvider::declaration() const {
    ProviderDecl d{"scheduler_steps", 1, {}};
    for (const auto& f : kSchedulerFields)
        d.fields.push_back({f.name, Type::I64, f.unit, f.kind, f.phase,
                            Better::Neutral, false});
    return d;
}
Outcome SchedulerStepsProvider::snapshot(SnapshotWriter& w) {
    const M m = published_(); // Never metrics_locked or step-path callbacks.
    std::size_t i = 0;
    for (const auto& f : kSchedulerFields) {
        const int64_t value = m.*(f.member);
        if (value < 0) return {Status::Error, Reason::InvalidPayload};
        w.set(i++, Value{value});
    }
    return {};
}

} // namespace bc::recorder
