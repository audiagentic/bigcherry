#pragma once
#include <cstdint>
#include "host_kv_setting.h"
#include <limits>
#include <string>
#include <stdexcept>
#include <vector>
#include <nlohmann/json.hpp>

namespace bc::serving {

// Refuse unrepresentable host accounting before an aggregate can wrap.
inline uint64_t host_bytes_add(uint64_t a, uint64_t b, const std::string& name) {
    if (b > std::numeric_limits<uint64_t>::max() - a)
        throw std::runtime_error("host memory plan refused: " + name + " overflow");
    return a + b;
}
inline uint64_t host_bytes_mul(uint64_t a, uint64_t b, const std::string& name) {
    if (b && a > std::numeric_limits<uint64_t>::max() / b)
        throw std::runtime_error("host memory plan refused: " + name + " overflow");
    return a * b;
}

// Contract uint ceiling: integers exactly representable by binary64.
inline constexpr int64_t kWireUintMax =
    (int64_t{1} << std::numeric_limits<double>::digits) - 1;

/* How a host consumer holds its memory, which decides the limits it counts against:
 *   pinned   driver-pinned memory a card reads (a userptr mapping): MemAvailable, every memory cgroup and the
 *            amdgpu pin cap; RLIMIT_MEMLOCK does not count it
 *   mlocked  an mlock()ed copy: MemAvailable, every memory cgroup and RLIMIT_MEMLOCK (unless CAP_IPC_LOCK)
 *   pageable ordinary memory: MemAvailable and every memory cgroup */
enum class Residence { pinned, mlocked, pageable };

struct HostConsumer {
    std::string name;
    uint64_t bytes = 0;
    Residence residence = Residence::pageable;
    std::string from;   // the function that sized it: "engine plan (rad0011: size_checkpoint_store)", ...
    std::string remedy; // what an operator can change to shrink it, named in a refusal; "" for none
};

/* The engine's checkpoint store: pinned linear-state snapshots it sizes itself at start-up from the room the plan
 * leaves (size_checkpoint_store). The ledger plans its size before the host KV tier takes the rest. */
struct CheckpointStore {
    uint64_t slot_bytes = 0, floor_slots = 0, want_slots = 0;
    std::string from;
    // calibration.checkpoint_share: "want" plans want_slots; "floor" plans floor_slots; "tier_first" gives the host KV
    // tier its calibrated target first and the store the remainder, between floor and want.
    std::string share = "want";
    std::string share_from;
};

struct LedgerInputs {
    nlohmann::json host_facts;               // detect()'s "host" object
    uint64_t reserve_mib = 0;                // memory.host_reserve_mib
    std::vector<HostConsumer> consumers;     // every planned host consumer except checkpoints and the host KV tier
    CheckpointStore checkpoints;
    bool retention_keep = true;              // service.retention: keep finished sessions in the host KV tier
    uint64_t min_tier_bytes = 0;             // below this the tier holds no complete block: it is 0
    uint64_t tier_target_bytes = 0;          // calibration.host_kv_tier.target_mib, used by share tier_first
};

struct Ledger {
    uint64_t host_kv_mib = 0;
    uint64_t checkpoint_slots = 0;
    nlohmann::json explain;                  // limits, consumers, checkpoints, reserve, tier and why
    uint64_t pinned_room_bytes = 0;           // shared by any remaining pool and the KV tier
};

/* The host RAM plan: every consumer, the checkpoint store and the reserve against each limit it counts under; the
 * host KV tier takes the room left. The store is planned at its calibrated share (want by default); when that would
 * leave the tier less than its minimum allocation it shrinks toward its floor first, and only then does the tier
 * fall to 0. Refuses (with the largest consumer named) when the consumers, the floor and the reserve do not fit. */
Ledger host_ledger(const LedgerInputs& in);

/* Evaluate a fixed amount or measured cache/session multiplier, then cap by room,
 * checkpoint-backed history and exact wire bytes. No concurrency or pool-plus-one
 * minimum; require one complete block. slot_bytes already sums every rank. */
struct HostKvDemand {
    uint64_t slot_bytes = 0, block_tokens = 0;  // the plan's host_kv_tier
    uint64_t checkpoint_slots = 0, max_context = 0;  // 0 slots: no snapshot requirement
    uint64_t pool_tokens = 0; // measured paged VRAM cache, host slot_bytes already aggregate all ranks
};
struct HostKvSize {
    uint64_t mib = 0;
    std::string why;
};
HostKvSize size_host_kv(const HostKvDemand& demand, uint64_t room_mib,
                        const nlohmann::json& setting, const std::string& auto_expression);

}  // namespace bc::serving
