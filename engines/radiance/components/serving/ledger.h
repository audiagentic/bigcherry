#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace bc::serving {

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
    uint64_t min_tier_bytes = 0;             // below this the tier holds no full session: it is 0
    uint64_t tier_target_bytes = 0;          // calibration.host_kv_tier.target_mib, used by share tier_first
};

struct Ledger {
    uint64_t host_kv_mib = 0;
    uint64_t checkpoint_slots = 0;
    nlohmann::json explain;                  // limits, consumers, checkpoints, reserve, tier and why
};

/* The host RAM plan: every consumer, the checkpoint store and the reserve against each limit it counts under; the
 * host KV tier takes the room left. The store is planned at its calibrated share (want by default); when that would
 * leave the tier less than one full-length session it shrinks toward its floor first, and only then does the tier
 * fall to 0. Refuses (with the largest consumer named) when the consumers, the floor and the reserve do not fit. */
Ledger host_ledger(const LedgerInputs& in);

/* memory.host_kv_policy = auto (RSC26): the host KV tier's size from the measured plan and the host's room.
 *
 * What the tier has to hold follows from how the engine fills it (radiance core/mem/kvtier.cpp). It copies a session
 * out while the session still sits in VRAM, and it makes room only by dropping entries that are on the host alone
 * (plan_writeback over host_lru_; relist() never lists a VRAM-resident entry). The copies of VRAM-resident entries
 * cannot be dropped, and a tier full of them stops writing back (wb_stuck_). So only what lies above the pool's own
 * content is usable for sessions VRAM has given up. Measured (docs/evidence/2026-11-30-rsc21-tier-restore): a
 * 36477 MiB tier, 762288 tokens under a pool of 937616, had dropped the conversations' copies before VRAM gave them up
 * and restored nothing.
 *
 * The size is the whole working set, service.max_sessions full-length contexts, capped by the host room left after
 * every consumer and the checkpoint store at its want. It is 0, with the reason, unless it holds what the pool holds
 * and one full-length session more. Every number comes from the configuration, the plan or the host. */
struct HostKvDemand {
    uint64_t slot_bytes = 0, block_tokens = 0, pool_tokens = 0;  // the plan's host_kv_tier
    uint64_t max_sessions = 0, max_context = 0;                  // service.*
};
struct HostKvSize {
    uint64_t mib = 0;
    std::string why;
};
HostKvSize host_kv_auto(const HostKvDemand& demand, uint64_t room_mib);

}  // namespace bc::serving
