/* bounded_writeback.cpp -- the host KV tier's bounded-writeback method (docs/design/radiance-kv-cache-methods.md).
 *
 * Early copies stay, but they are reclaimable: a host copy of an entry still in VRAM is a replica the method gives up
 * to make room for a copy that matters more. What matters, in order: entries a demand needs to leave VRAM without loss
 * (reclaim targets), then the clean cushion (the entries next in line to leave VRAM). Each takes a free slot, else a
 * replica outside the cushion, else a host-only leaf worth strictly less than it, else it is refused until something
 * changes. With none of those left unclean, copies go into spare room only, most valuable first; a full host stops
 * them and nothing is removed for them.
 *
 * Leaving VRAM: clean entries are demoted first; where the request may lose an entry, leaves go before entries
 * something hangs from. The method keeps no state between calls. */
#include "cache_method.h"

#include <algorithm>
#include <limits>

namespace bc::kv_cache {
namespace {

class BoundedWriteback final : public CacheMethod {
public:
    explicit BoundedWriteback(BoundedWritebackOptions o) : opt(o) {}
    BoundedWritebackOptions opt;
    std::string_view name() const override { return "bounded-writeback"; }
    WritebackStyle writeback_style() const override { return WritebackStyle::Bounded; }
    MechanismSwitches switches() const override { return opt.mechanism; }

    void plan_writeback(const WritebackRequest& q, WritebackPlan& plan) override {
        int64_t budget = q.batch_limit;
        int64_t free = q.host_free_slots;
        bool replicas_left = q.replicas != nullptr && opt.revoke, leaf_pulled = false,
             leaves_left = q.host_leaves != nullptr;
        Candidate leaf;
        /* The victim for `c`: a replica, else the least valuable host leaf if it is worth strictly less. */
        auto victim_for = [&](const Candidate& c, uint32_t* id) {
            Candidate r;
            if (replicas_left && q.replicas->next(&r)) {
                *id = r.id;
                return true;
            }
            replicas_left = false;
            if (!leaf_pulled && leaves_left) {
                leaf_pulled = q.host_leaves->next(&leaf);
                leaves_left = leaf_pulled;
            }
            if (!leaf_pulled || !worth_less(leaf.value, c.value)) return false;
            *id = leaf.id;
            leaf_pulled = false;
            return true;
        };
        bool demand_left = false;
        for (Candidates* walk : { q.reclaim_targets, q.cushion }) {
            Candidate c;
            while (walk && budget > 0 && walk->next(&c)) {
                if (c.clean) continue;
                if (free > 0) {
                    plan.copy.push_back(c.id);
                    --free;
                    --budget;
                    continue;
                }
                uint32_t v = 0;
                if (victim_for(c, &v)) {
                    plan.exchange.push_back({ v, c.id });
                    --budget;
                } else {
                    plan.refuse.push_back(c.id);
                }
            }
            /* The batch ran out with demand still waiting: no speculative copy jumps ahead of it. */
            if (walk && budget <= 0) demand_left = true;
        }
        if (demand_left || !q.speculative || !opt.speculative) return;
        Candidate c;
        while (budget > 0 && free > 0 && q.speculative->next(&c)) {
            plan.copy.push_back(c.id);
            --free;
            --budget;
        }
    }

    void plan_reclaim(const ReclaimRequest& q, ReclaimPlan& plan) override {
        /* Clean first across the whole frontier the walk is allowed: every clean candidate is demoted before anything
         * is lost. The walk is bounded by the demand: it stops once enough are demoted, or once it has passed over
         * twice as many unclean candidates as were needed (the most it could be asked to evict, and a choice among
         * them). The shortfall of a demote-only request becomes the next copy plan's demand. */
        if (opt.front_only) {
            Candidate f;
            int64_t n = 0;
            while (n < q.entries_needed && q.resident && q.resident->next(&f)) {
                if (!f.clean && !q.may_evict) return;
                plan.take.push_back({ f.id, f.clean ? ReclaimAction::Demote : ReclaimAction::Evict });
                ++n;
            }
            return;
        }
        const int64_t need = q.entries_needed;
        const int64_t pass = need > INT64_MAX / 2 ? need : 2 * need;
        std::vector<Candidate> unclean;
        Candidate c;
        int64_t taken = 0;
        while (taken < need && (int64_t)unclean.size() < pass && q.resident && q.resident->next(&c)) {
            if (c.clean) {
                plan.take.push_back({ c.id, ReclaimAction::Demote });
                ++taken;
            } else {
                unclean.push_back(c);
            }
        }
        if (!q.may_evict || taken >= need) return;
        /* What is lost: leaves first, in the order they leave VRAM; then entries something hangs from, deepest first,
         * since an eviction takes its subtree with it. */
        std::stable_sort(unclean.begin(), unclean.end(), [](const Candidate& a, const Candidate& b) {
            if (a.leaf != b.leaf) return a.leaf;
            return !a.leaf && a.value.depth > b.value.depth;
        });
        for (const Candidate& r : unclean) {
            if (taken >= need) return;
            plan.take.push_back({ r.id, ReclaimAction::Evict });
            ++taken;
        }
    }
};

}  // namespace

std::unique_ptr<CacheMethod> make_bounded_writeback(BoundedWritebackOptions o) {
    return std::make_unique<BoundedWriteback>(o);
}

}  // namespace bc::kv_cache
