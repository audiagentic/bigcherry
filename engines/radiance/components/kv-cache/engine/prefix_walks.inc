/* BigCherry kv-cache component: the cursors the cache method walks to leave VRAM (rad0082). Included inside
 * namespace rad by core/mem/prefix.cpp, whose edited functions use them. */

/* The resident list from the end that leaves VRAM first: one pass over it as it was on entry. An
 * entry a live sequence also holds is in use: it moves to the back, stamped, so the list stays in
 * clock order and the next call does not walk the same shared run. */
struct PrefixCache::ResidentWalk final : bc::kv_cache::Candidates {
    PrefixCache& c;
    const std::unordered_set<BlockHash, BlockHashHash>* spare;
    bool demotes;           /* whether a landed host copy lets this request demote */
    bool refused_only;      /* only entries the full host tier refused: no copy is coming for them */
    const uint64_t now = rad_mono_ns();
    std::list<BlockHash>::iterator at;
    int64_t seen;
    std::vector<BlockHash> yielded;
    std::vector<char> clean;
    ResidentWalk(PrefixCache& cache, const std::unordered_set<BlockHash, BlockHashHash>* keep, bool can_demote,
                 bool only_refused = false)
        : c(cache), spare(keep), demotes(can_demote), refused_only(only_refused), at(cache.lru_.begin()), seen((int64_t)cache.lru_.size()) {}
    bool next(bc::kv_cache::Candidate* out) override {
        while (at != c.lru_.end() && seen > 0) {
            --seen;
            const BlockHash h = *at;
            auto m = c.map_.find(h);
            if (m == c.map_.end()) {                       /* not reached: removal takes the place with it */
                if (c.cursor_ == at) ++c.cursor_;
                at = c.lru_.erase(at);
                continue;
            }
            Entry& e = m->second;
            if (spare && spare->count(h)) { ++at; continue; }
            if (c.shared_with_live(e)) {
                auto after = std::next(at);
                c.lru_to_back(e);
                e.used_ns = now;
                at = after;
                continue;
            }
            if (refused_only && !c.tiers_->no_copy_coming(h)) { ++at; continue; }
            ++at;
            *out = { (uint32_t)yielded.size(), { e.used_ns, e.depth }, demotes && c.tiers_->droppable(h) };
            yielded.push_back(h);
            clean.push_back(out->clean);
            return true;
        }
        return false;
    }
};

/* Entries whose host copy has landed since the last pass, and those waiting for a sequence to
 * free their blocks. Held entries and blocks a running sequence also holds wait: dropping would
 * free nothing, and the next lookup would restore a second copy beside the one still in VRAM. */
struct PrefixCache::CleanWalk final : bc::kv_cache::Candidates {
    PrefixCache& c;
    size_t at = 0;
    std::vector<BlockHash> yielded;
    std::vector<char> clean;
    explicit CleanWalk(PrefixCache& cache) : c(cache) {}
    bool next(bc::kv_cache::Candidate* out) override {
        while (at < c.drop_scratch_.size()) {
            const BlockHash h = c.drop_scratch_[at++];
            auto it = c.map_.find(h);
            if (it == c.map_.end()) continue;
            Entry& e = it->second;
            if (!e.in_lru || !c.tiers_->droppable(h)) continue;
            if (c.held_.count(h) > 0 || c.shared_with_live(e)) {
                if (!e.drop_wait) { e.drop_wait = true; c.drop_wait_.push_back(h); }
                continue;
            }
            *out = { (uint32_t)yielded.size(), { e.used_ns, e.depth }, true };
            yielded.push_back(h);
            clean.push_back(1);
            return true;
        }
        return false;
    }
};

/* Resident entries above a group's mark that nothing holds and no host copy is coming for. */
struct PrefixCache::StragglerWalk final : bc::kv_cache::Candidates {
    PrefixCache& c;
    std::list<BlockHash>::iterator at;
    std::vector<BlockHash> yielded;
    std::vector<char> clean;
    explicit StragglerWalk(PrefixCache& cache) : c(cache), at(cache.lru_.begin()) {}
    bool next(bc::kv_cache::Candidate* out) override {
        while (at != c.lru_.end()) {
            const BlockHash h = *at++;
            auto m = c.map_.find(h);
            if (m == c.map_.end()) continue;
            Entry& e = m->second;
            bool above = false;
            for (size_t k = 0; k < c.entry_groups_.size() && k < e.blocks.size(); ++k)
                above = above || e.blocks[k] >= c.strag_mark_[k];
            if (!above || c.held_.count(h) > 0 || c.shared_with_live(e) || !c.tiers_->no_copy_coming(h))
                continue;
            *out = { (uint32_t)yielded.size(), { e.used_ns, e.depth }, false };
            yielded.push_back(h);
            clean.push_back(0);
            return true;
        }
        return false;
    }
};
