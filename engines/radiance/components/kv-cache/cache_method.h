/* cache_method.h -- what a host KV tier cache method decides (docs/design/radiance-kv-cache-methods.md).
 *
 * The engine's tier is the mechanism: it owns every record, host slot, transfer and index and enforces what is safe. A
 * method sees read-only views through cursors the mechanism owns, and answers with decisions the mechanism checks. It
 * gets no pointer to the arena, the transfer engine, the KV manager or a stream.
 *
 * Calls. The engine makes every plan_writeback and plan_reclaim call on a method instance with the scheduler's lock
 * held, so calls are serial and never nested, and a method may keep state with no lock of its own. They do not all
 * come from one thread: a request cancelled on a server thread publishes its prefix and trims the cache, which asks
 * for a reclaim plan there, so a method keeps no thread-local state. The tier's mutex is not the guarantee: a
 * write-back plan holds it too, a reclaim plan does not (its cursor takes and lets go of it, as applying the
 * decisions does). A method calls nothing in the engine but the request's cursors, keeps no cursor or id past the
 * call, and does not take a decision as done: the mechanism may refuse it, so what happened is what later requests
 * show. name() is also read from the server's threads without that lock: it returns a constant and touches no state
 * a plan changes. */
#pragma once

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace bc::kv_cache {

/* An entry's worth: how often it was reused lately (0 unless the mechanism counts reuse), when it was last used, and
 * its block's index in its conversation. */
struct EntryValue {
    uint64_t used_ns = 0;
    int64_t depth = 0;
    uint32_t reuse = 0;
};

/* Reused less lately is worth less; then older; of two used at the same moment (a chain has one clock) the deeper. */
inline bool worth_less(const EntryValue& a, const EntryValue& b) {
    if (a.reuse != b.reuse) return a.reuse < b.reuse;
    return a.used_ns != b.used_ns ? a.used_ns < b.used_ns : a.depth > b.depth;
}

/* One candidate. `id` is the mechanism's handle, good for this request only: a decision names it, and the mechanism
 * refuses one for an id the request's cursor did not yield. */
struct Candidate {
    uint32_t id = 0;
    EntryValue value;
    /* Its host copy has landed: giving up its VRAM copy loses nothing. */
    bool clean = false;
    /* Nothing in the cache index hangs from it: losing it takes nothing else with it. */
    bool leaf = false;
};

/* A lazy walk over one of the mechanism's ordered indexes. It yields only eligible entries; whatever the walk has to
 * record about the ones it passes over is the mechanism's. */
class Candidates {
public:
    virtual bool next(Candidate* out) = 0;

protected:
    ~Candidates() = default;
};

/* ------------------------------------------------------------------ write-back */

/* How a method takes write-back requests. PublicationQueue: one batch at a time from the entries waiting in publication
 * order, refusals answered later by a separate request for host victims (copy-all). Bounded: one request carries every
 * candidate class below and the method pairs each refusal it can serve with a specific victim (bounded-writeback). */
enum class WritebackStyle { PublicationQueue, Bounded };

/* PublicationQueue: one of two questions, the other's limit 0: what to copy now, or what to drop from a full host.
 * Bounded: one question; `waiting`, `victim_limit` and `wanting_room` are unused, and the cursors below are given.
 *
 * Bounded ids are one namespace across every cursor of a request: a record two cursors would both offer is yielded
 * once, by the first. */
struct WritebackRequest {
    int64_t batch_limit = 0;      /* copies to decide on */
    int64_t host_free_slots = 0;
    int64_t victim_limit = 0;     /* host entries to drop for the copies refused for room */
    /* Entries waiting for a copy, in publication order, each once and no more than batch_limit of them. One yielded
     * and not decided on waits its turn again, as does every one if the method throws. */
    Candidates* waiting = nullptr;
    /* Host-only entries that may be removed, least valuable first. */
    Candidates* host_only = nullptr;
    /* The copies the last plan refused for room, most valuable first (victim_limit). */
    const std::vector<EntryValue>* wanting_room = nullptr;

    /* ---- Bounded ---- */
    /* Entries next in line to leave VRAM that should already have a host copy (the clean cushion), and how many of
     * them have one. */
    int64_t cushion_target = 0;
    int64_t cushion_clean = 0;
    /* Unclean entries a demand needs copied before they can leave VRAM without loss (the expert loan's blockers). */
    Candidates* reclaim_targets = nullptr;
    /* Unclean cushion members, in the order they leave VRAM. */
    Candidates* cushion = nullptr;
    /* Clean entries outside the cushion, least valuable first: their host copy can be given up (revoked), the VRAM
     * copy stays. */
    Candidates* replicas = nullptr;
    /* Entries waiting for a copy, most valuable first (newer, then shallower): copies into spare room. */
    Candidates* speculative = nullptr;
    /* Host-only entries with nothing hanging from them, least valuable first: dropping one loses only itself. */
    Candidates* host_leaves = nullptr;
};

/* Bounded: a copy that needs a slot the host does not have, paired with the victim that gives it one. `victim` is a
 * replicas or host_leaves id, `for_id` a reclaim_targets or cushion id. The mechanism checks both before touching
 * either: a host leaf must be worth strictly less than the entry it makes room for, a replica must still be outside the
 * cushion, and each id is used once. */
struct Exchange {
    uint32_t victim = 0;
    uint32_t for_id = 0;
};

struct WritebackPlan {
    std::vector<uint32_t> copy;     /* waiting ids, at most host_free_slots */
    std::vector<uint32_t> retry;    /* waiting ids: no slot now; keep waiting and make room, if the host is full */
    std::vector<uint32_t> hold;     /* waiting ids: no slot and no room worth making; no copy until used again */
    /* host_only ids to drop, at most victim_limit (never more than the refusals): the k-th accepted must be worth
     * strictly less than (*wanting_room)[k]. */
    std::vector<uint32_t> victims;
    /* Bounded. `copy` takes ids from reclaim_targets, cushion and speculative, into free slots. */
    std::vector<Exchange> exchange;
    std::vector<uint32_t> refuse;   /* no room worth making now; asked again when capacity, a victim or a target changes */
    std::vector<uint32_t> defer;    /* not now; still a candidate */
    void clear() {
        copy.clear(); retry.clear(); hold.clear(); victims.clear();
        exchange.clear(); refuse.clear(); defer.clear();
    }
};

/* ------------------------------------------------------------------ reclaim */

enum class ReclaimReason { Allocation, Restore, Loan };

/* ReclaimRequest::entries_needed with no count: the loan takes every candidate its may_evict allows. */
inline constexpr int64_t kEveryEligibleEntry = std::numeric_limits<int64_t>::max();

struct ReclaimRequest {
    ReclaimReason reason = ReclaimReason::Allocation;
    /* The mechanism's: whether this request may lose an entry's only copy. */
    bool may_evict = false;
    int64_t entries_needed = 0;
    /* Entries resident in VRAM that nothing running holds, in the order they leave it. */
    Candidates* resident = nullptr;
};

enum class ReclaimAction { Demote, /* clean: the host copy stays, the VRAM copy goes */
                           Evict   /* gone for good */ };
struct ReclaimDecision {
    uint32_t id = 0;
    ReclaimAction action = ReclaimAction::Demote;
};
struct ReclaimPlan {
    std::vector<ReclaimDecision> take;  /* applied in this order */
    void clear() { take.clear(); }
};

/* Mechanism switches a method runs with. All off for copy-all and bounded-writeback; the test-only variants below
 * turn some on (they exist for the RSC30 qualification and go with whatever does not ship). */
struct MechanismSwitches {
    bool fill = false;        /* spare-room copies in VRAM eviction order */
    bool exclusive = false;   /* a restored or hit entry gives up its host copy */
    bool step = false;        /* the overlap minimum from the step's blocks */
    bool owner = false;       /* the owner's overlap rules (tail-first replicas, front-only reclaim, breach counts) */
    int reserve_k = 0;        /* owner: the overlap minimum as k x the scheduler's reserve */
    bool freq = false;        /* reuse counted from request hits */
    bool stable = false;      /* owner: reuse-aware admission with stable ties */
};

class CacheMethod {
public:
    virtual ~CacheMethod() = default;
    virtual std::string_view name() const = 0;
    virtual WritebackStyle writeback_style() const { return WritebackStyle::PublicationQueue; }
    virtual MechanismSwitches switches() const { return {}; }
    virtual void plan_writeback(const WritebackRequest& request, WritebackPlan& plan) = 0;
    virtual void plan_reclaim(const ReclaimRequest& request, ReclaimPlan& plan) = 0;
};

/* The compiled methods. An empty name is the default one. */
inline constexpr std::string_view kDefaultCacheMethod = "copy-all";
const std::vector<std::string_view>& cache_method_names();
bool is_cache_method(std::string_view name);
/* Null for a name that is not registered. */
std::unique_ptr<CacheMethod> make_cache_method(std::string_view name);
/* "copy-all, ...", for the message that refuses an unknown name. */
std::string cache_method_list();

std::unique_ptr<CacheMethod> make_copy_all();
/* Switches for the carousel's diagnostics (tests/carousel.cpp): copies into spare room, and replicas given up for room. */
struct BoundedWritebackOptions {
    bool speculative = true;
    bool revoke = true;
    /* Leaving VRAM takes candidates strictly in order: clean ones are demoted, the first unclean one ends a
     * demote-only request (the owner's design: its overlap keeps the front clean). */
    bool front_only = false;
    MechanismSwitches mechanism;
};
std::unique_ptr<CacheMethod> make_bounded_writeback(BoundedWritebackOptions options = {});

}  // namespace bc::kv_cache
