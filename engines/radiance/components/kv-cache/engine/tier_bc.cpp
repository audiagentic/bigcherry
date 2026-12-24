/* BigCherry kv-cache component: the IdleTiers members our patch adds (rad0082), defined outside upstream's
 * core/mem/kvtier.cpp, and declared in tier_members.inc (RUM74). */
#include "mem/kvtier.h"

#include "rad_internal.h"

#include <algorithm>
#include <utility>
#include <cstdio>
#include <unordered_map>

namespace rad {

size_t IdleTiers::place_copies(std::vector<TierJob>& jobs, std::vector<TierJob>* out) {
    /* Host slots for the whole batch as runs, so each run crosses the link as one copy. A copy
     * past where the arena ran out waits. All memory is had before the first slot is taken. */
    const int64_t want = (int64_t)jobs.size();
    std::vector<int32_t> slots;
    slots.reserve((size_t)want);
    out->reserve(out->size() + jobs.size());
    while ((int64_t)slots.size() < want) {
        int32_t got = 0;
        const int32_t s = arena_.alloc_run((int32_t)(want - (int64_t)slots.size()), &got);
        if (s < 0) break;
        for (int32_t k = 0; k < got; ++k) slots.push_back(s + k);
    }
    for (size_t i = 0; i < slots.size(); ++i) {
        jobs[i].host_slot = slots[i];
        Rec& r = recs_.find(jobs[i].key)->second;
        unlist(r);
        r.pending = true;
        out->push_back(std::move(jobs[i]));
    }
    return slots.size();
}

bool IdleTiers::front_waiting(const BlockHash& key, bc::kv_cache::EntryValue* value) const {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    if (it == recs_.end() || !wants_copy(it->second)) return false;
    if (value) *value = { it->second.used_ns, it->second.depth };
    return true;
}

void IdleTiers::start_copies(const std::vector<BlockHash>& keys, std::vector<TierJob>* out) {
    std::lock_guard lk(mu_);
    std::vector<TierJob> jobs;
    jobs.reserve(keys.size());
    for (const BlockHash& key : keys) {
        TierJob j;
        j.kind = TierJob::Kind::WriteBack;
        j.key = key;
        j.bytes = cfg_.entry_bytes;
        j.blocks = recs_.at(key).blocks;
        jobs.push_back(std::move(j));
    }
    (void)place_copies(jobs, out);
}

bool IdleTiers::release_replica(const BlockHash& key) {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    if (it == recs_.end()) return false;
    Rec& r = it->second;
    /* Not while a copy is out: the slot is the job's until every rank reports. */
    if (r.doomed || r.pending || r.tier != KVTier::Device || r.host_slot < 0) return false;
    free_host(r);
    return true;
}

bool IdleTiers::has_copy(const BlockHash& key) const {
    std::lock_guard lk(mu_);
    const auto it = recs_.find(key);
    if (it == recs_.end()) return false;
    const Rec& r = it->second;
    return !r.doomed && r.tier == KVTier::Device && (r.host_slot >= 0 || r.pending);
}

int64_t IdleTiers::free_slots() const {
    std::lock_guard lk(mu_);
    return host_on() ? arena_.capacity() - arena_.used_slots() : 0;
}

int64_t IdleTiers::host_capacity() const {
    std::lock_guard lk(mu_);
    return host_on() ? arena_.capacity() : 0;
}

int64_t IdleTiers::host_only_entries() const {
    std::lock_guard lk(mu_);
    return (int64_t)host_lru_.size();
}

bool IdleTiers::host_only(const BlockHash& key) const {
    std::lock_guard lk(mu_);
    const auto it = recs_.find(key);
    return it != recs_.end() && it->second.listed;
}

bool IdleTiers::copy_out(const BlockHash& key) const {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    return it != recs_.end() && it->second.pending && it->second.tier == KVTier::Device;
}

}  // namespace rad
