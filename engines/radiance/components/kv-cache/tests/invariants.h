/* invariants.h -- what must hold between any two operations on the host KV tier and the prefix cache, checked from
 * the outside of both (docs/design/radiance-kv-cache-methods.md, "Invariants"). The trace and contract tests call
 * check() after every step. CacheMethodTestAccess is the friend both classes name; it is defined here once.
 *
 * Kinds, each counted apart so a test can require some and only report others:
 *   slots       every host slot has one owner: a record's own slot or an outstanding write-back job's
 *   jobs        one outstanding job per record, and a record is pending exactly while it has one
 *   index       the cache and the tier agree: an entry out of VRAM has a host record, a host-only record has an entry
 *   closure     the union of VRAM and host entries is prefix-closed: every entry's parent is indexed too, the
 *               parent/child links agree both ways, and no tier drop is left unsettled between operations */
#pragma once

#include "mem/kvtier.h"
#include "mem/prefix.h"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace rad {

struct InvariantReport {
    std::map<std::string, int64_t> broken;   /* kind -> violations seen */
    std::string first;                       /* the first violation, for the failure message */
    void add(const char* kind, const std::string& what) {
        if (broken.empty()) first = std::string(kind) + ": " + what;
        ++broken[kind];
    }
    int64_t count(const char* kind) const {
        const auto it = broken.find(kind);
        return it == broken.end() ? 0 : it->second;
    }
    bool clean() const { return broken.empty(); }
};

/* The parent of an entry, when the caller knows it: false for the first block of a chain (or an unknown key). */
using ParentOf = std::function<bool(const BlockHash& key, BlockHash* parent)>;

struct CacheMethodTestAccess {
    static void set(IdleTiers& t, std::unique_ptr<bc::kv_cache::CacheMethod> m) { t.method_ = std::move(m); }
    static void set(PrefixCache& c, std::unique_ptr<bc::kv_cache::CacheMethod> m) { c.own_method_ = std::move(m); }
    /* The carousel's diagnostic switches (prefix.h). */
    static void cushion_reserve(PrefixCache& c, bool on) { c.cushion_reserve_ = on; }
    static void replica_gap(PrefixCache& c, bool on) { c.replica_gap_ = on; }
    static void cushion_step(PrefixCache& c, bool on) { c.cushion_step_ = on; }
    static void exclusive(IdleTiers& t, bool on) { t.exclusive_ = on; }
    static void fill_lru(PrefixCache& c, bool on) { c.fill_lru_ = on; }
    static void cushion_half(PrefixCache& c, bool on) { c.cushion_half_ = on; }
    static void freq(PrefixCache& c, bool on) { c.freq_ = on; }
    static void owner(PrefixCache& c, bool on) { c.owner_ = on; }
    static void overlap_reserve(PrefixCache& c, int k) { c.overlap_reserve_k_ = k; }
    static void stable(PrefixCache& c, bool on) { c.stable_ = on; }
    static void gate(PrefixCache& c, bool on) { c.gate_ = on; }
    static bool owner_of(const PrefixCache& c) { return c.owner_; }
    static int reserve_k_of(const PrefixCache& c) { return c.overlap_reserve_k_; }
    static bool stable_of(const PrefixCache& c) { return c.stable_; }
    static bool exclusive_of(const IdleTiers& t) { return t.exclusive_; }

    static std::string hex(const BlockHash& h) {
        char s[40];
        std::snprintf(s, sizeof s, "%016llx%016llx", (unsigned long long)h.hi, (unsigned long long)h.lo);
        return s;
    }

    /* Slots and jobs of the tier alone. `out` holds every job planned and not yet reported. */
    static void check_tier(const IdleTiers& t, const std::vector<TierJob>& out, InvariantReport* r) {
        std::set<int32_t> slots;
        size_t owned = 0, pending = 0;
        for (const auto& [key, rec] : t.recs_) {
            if (rec.pending) ++pending;
            if (rec.host_slot >= 0) {
                if (!slots.insert(rec.host_slot).second) r->add("slots", "slot shared by records, " + hex(key));
                ++owned;
            }
        }
        std::set<std::pair<uint64_t, uint64_t>> keys;
        for (const TierJob& j : out) {
            if (!keys.insert({ j.key.lo, j.key.hi }).second) r->add("jobs", "two jobs for " + hex(j.key));
            const auto it = t.recs_.find(j.key);
            if (it == t.recs_.end() || !it->second.pending) r->add("jobs", "job for a record not pending, " + hex(j.key));
            /* A write-back's slot belongs to the job until it reports. */
            if (j.kind == TierJob::Kind::WriteBack) {
                if (j.host_slot < 0) r->add("slots", "write-back with no slot, " + hex(j.key));
                else if (!slots.insert(j.host_slot).second) r->add("slots", "job slot also owned, " + hex(j.key));
                ++owned;
            }
        }
        if (pending != out.size())
            r->add("jobs", std::to_string(pending) + " records pending, " + std::to_string(out.size()) + " jobs out");
        if ((int64_t)owned != const_cast<IdleTiers&>(t).arena().used_slots())
            r->add("slots", std::to_string(owned) + " slots owned, arena says " +
                            std::to_string(const_cast<IdleTiers&>(t).arena().used_slots()));
    }

    /* The tier, the cache, and how they agree. `parent` may be empty: closure is then not checked. */
    static InvariantReport check(const IdleTiers& t, const PrefixCache& c, const std::vector<TierJob>& out,
                                 const ParentOf& parent = {}) {
        InvariantReport r;
        check_tier(t, out, &r);
        size_t resident = 0;
        for (const auto& [key, e] : c.map_) {
            if (e.in_lru) {
                ++resident;
                continue;
            }
            /* Out of VRAM: only the host copy holds it, or a promotion is bringing it back. */
            const auto it = t.recs_.find(key);
            if (it == t.recs_.end() || it->second.doomed ||
                !(it->second.tier == KVTier::Host || it->second.pending))
                r.add("index", "entry out of VRAM with no host record, " + hex(key));
        }
        if (resident != c.lru_.size())
            r.add("index", std::to_string(resident) + " resident entries, LRU holds " + std::to_string(c.lru_.size()));
        for (const auto& [key, rec] : t.recs_)
            if (rec.tier == KVTier::Host && !rec.doomed && !c.map_.count(key))
                r.add("index", "host record no lookup can find, " + hex(key));
        if (c.unsettled()) r.add("closure", std::to_string(c.unsettled()) + " drops not settled");
        for (const auto& [key, e] : c.map_) {
            if (e.parent.valid()) {
                const auto p = c.map_.find(e.parent);
                bool listed = false;
                if (p != c.map_.end())
                    for (BlockHash k = p->second.first_child; k.valid() && !listed; k = c.map_.at(k).next_sibling)
                        listed = k == key;
                if (!listed) r.add("closure", "entry not among its parent's children, " + hex(key));
            }
            for (BlockHash k = e.first_child; k.valid(); k = c.map_.at(k).next_sibling)
                if (!c.map_.count(k) || c.map_.at(k).parent != key) r.add("closure", "child link without parent link, " + hex(k));
        }
        if (parent)
            for (const auto& [key, e] : c.map_) {
                BlockHash p;
                if (parent(key, &p) && !c.map_.count(p))
                    r.add("closure", "entry indexed without its parent, " + hex(key));
            }
        return r;
    }
};

}  // namespace rad
