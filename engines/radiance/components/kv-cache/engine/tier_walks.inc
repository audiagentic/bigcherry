/* BigCherry kv-cache component: the method's write-back cursors (rad0082). Ids are positions in `yielded`.
 * Included inside namespace rad by core/mem/kvtier.cpp, whose edited functions use them. */

/* Publication order, each record once a request and no more of them than the batch. What the
 * cursor takes off the queue is given back when it goes, in order, unless the tier committed it (a
 * copy started or given up), so a method that decides nothing, or throws, loses nothing. A key can
 * stand in the queue twice (forgotten and published again while it waited): it is one candidate,
 * and is given back at its later place. */
struct IdleTiers::WaitingWalk final : bc::kv_cache::Candidates {
    WaitingWalk(IdleTiers& tiers, int64_t batch) : t(tiers), limit(batch) {}
    IdleTiers& t;
    const int64_t limit;
    std::vector<std::pair<BlockHash, bc::kv_cache::EntryValue>> yielded;
    std::vector<char> committed;                    /* per candidate */
    std::vector<uint32_t> places;                   /* the candidate at each place taken */
    std::unordered_map<BlockHash, uint32_t, BlockHashHash> ids;
    bool next(bc::kv_cache::Candidate* out) override {
        while (!t.wb_q_.empty()) {
            const BlockHash key = t.wb_q_.front();
            auto it = t.recs_.find(key);
            if (it == t.recs_.end() || !t.wants_copy(it->second)) {
                if (it != t.recs_.end()) it->second.queued = false;
                t.wb_q_.pop_front();
                continue;
            }
            const auto known = ids.find(key);
            const bool again = known != ids.end();
            if (!again && (int64_t)yielded.size() >= limit) return false;
            /* Noted before it leaves the queue: whatever fails here leaves it there. */
            places.reserve(places.size() + 1);
            if (!again) {
                yielded.reserve(yielded.size() + 1);
                committed.reserve(committed.size() + 1);
                const uint32_t id = (uint32_t)yielded.size();
                ids.emplace(key, id);
                yielded.push_back({ key, { it->second.used_ns, it->second.depth } });
                committed.push_back(0);
                places.push_back(id);
            } else {
                places.push_back(known->second);
            }
            it->second.queued = false;
            t.wb_q_.pop_front();
            if (again) continue;
            *out = { places.back(), yielded.back().second, false };
            return true;
        }
        return false;
    }
    /* Back to the front, so the oldest is still asked about first. Failing here (no memory) ends
     * the process: the queue is never left half taken. */
    ~WaitingWalk() {
        for (size_t i = places.size(); i-- > 0;) {
            const uint32_t id = places[i];
            if (committed[id]) continue;
            auto it = t.recs_.find(yielded[id].first);
            if (it == t.recs_.end() || it->second.queued) continue;
            t.wb_q_.push_front(yielded[id].first);
            it->second.queued = true;
        }
    }
};

struct IdleTiers::HostWalk final : bc::kv_cache::Candidates {
    explicit HostWalk(IdleTiers& tiers) : t(tiers), at(tiers.host_lru_.begin()) {}
    IdleTiers& t;
    HostLru::iterator at;
    bool saw_pinned = false;                        /* a pinned record was passed over */
    std::vector<BlockHash> yielded;
    std::vector<bc::kv_cache::EntryValue> values;
    /* The host list, least valuable first (LruOrder). It holds host-only records with no job out. */
    bool next(bc::kv_cache::Candidate* out) override {
        while (at != t.host_lru_.end()) {
            const auto rec = t.recs_.find(at->second);
            if (rec == t.recs_.end()) { at = t.host_lru_.erase(at); continue; }
            /* A slot a save is writing out is no victim: its room would not come back yet. */
            if (t.arena_.is_pinned(rec->second.host_slot)) { saw_pinned = true; ++at; continue; }
            *out = { (uint32_t)yielded.size(), { at->first.used_ns, at->first.depth }, true };
            yielded.push_back(at->second);
            values.push_back(out->value);
            ++at;
            return true;
        }
        return false;
    }
};
