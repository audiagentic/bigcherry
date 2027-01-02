/* The session's operator time limits (RSC24): one table drives the x-bigcherry.limits keys, their validation, the
 * values explain prints and what the owner and the client wait for. Unset means the value in Timing. */
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

#include <nlohmann/json.hpp>

namespace bc::serving {

struct Timing {
    std::chrono::milliseconds health_timeout{std::chrono::minutes(10)};
    std::chrono::milliseconds health_interval{std::chrono::seconds(2)};
    std::chrono::milliseconds canary_timeout{std::chrono::seconds(90)};
    std::chrono::milliseconds stop_grace{std::chrono::seconds(60)};
    std::chrono::milliseconds poll{std::chrono::milliseconds(200)};
    std::chrono::milliseconds quality_timeout{std::chrono::minutes(30)};
    std::chrono::milliseconds measuring_engine_timeout{std::chrono::minutes(15)};
    // Zero: derived from the limits of the phases (start_total, stop_total).
    std::chrono::milliseconds detached_start_timeout{0};
    std::chrono::milliseconds stop_wait_timeout{0};

    // The phases that follow one another; the helpers start and load inside the engine.
    std::chrono::milliseconds measuring_total() const { return measuring_engine_timeout; }
    std::chrono::milliseconds serving_total() const { return health_timeout + canary_timeout; }
    // The engine (SIGINT, then SIGKILL, each one grace), then the card release.
    std::chrono::milliseconds stop_total() const { return stop_grace * 3; }
};

struct Limit {
    const char* key;                               // x-bigcherry.limits.KEY, whole seconds
    std::chrono::milliseconds Timing::*field;
    const char* bounds;
};

inline constexpr Limit kLimits[] = {
    {"health-s", &Timing::health_timeout, "engine start to /health"},
    {"canary-s", &Timing::canary_timeout, "the start canary"},
    {"stop-grace-s", &Timing::stop_grace, "each stop stage of the engine, and the card release"},
    {"quality-s", &Timing::quality_timeout, "a KL score or record run"},
    {"measuring-engine-s", &Timing::measuring_engine_timeout, "one measuring engine run"},
    {"detached-start-s", &Timing::detached_start_timeout, "`start` waits this long (default: the phases' sum)"},
    {"stop-wait-s", &Timing::stop_wait_timeout, "`stop` waits this long (default: the stop stages' sum)"},
};

// `section` is the validated x-bigcherry.limits mapping.
inline void apply_limits(const nlohmann::json& section, Timing& timing) {
    for (const Limit& limit : kLimits)
        if (section.contains(limit.key))
            timing.*limit.field = std::chrono::seconds(section.at(limit.key).get<std::int64_t>());
}

// One line per limit, for explain and the session log.
inline std::string describe_limits(const nlohmann::json& section) {
    Timing timing;
    apply_limits(section, timing);
    std::string out;
    for (const Limit& limit : kLimits) {
        const auto value = timing.*limit.field;
        out += std::string("limit ") + limit.key + " " +
               (value.count() ? std::to_string(value.count() / 1000) : std::string("derived")) +
               (section.contains(limit.key) ? " (x-bigcherry.limits)" : " (default)") + ": " + limit.bounds + "\n";
    }
    return out;
}

}  // namespace bc::serving
