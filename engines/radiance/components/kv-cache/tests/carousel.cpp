/* carousel.cpp -- the retention comparison the cache methods are judged on, card-free (RSC30).
 *
 *   bc_kv_cache_carousel [base|fill|admission [gpu host conversations entries-each cycles [carousel|zipf|hot [grow [seed]]]]]
 *
 * A fixed set of conversations is visited in a fixed order, cycle after cycle, each visit its whole history plus a
 * short new turn, with a fresh competitor prompt between visits. The working set is larger than the host tier alone
 * and fits VRAM and host together only without duplicates, which is where a method that keeps host memory for
 * capacity should reuse more. Every request goes the engine's way: restore through PCBinding::restore_plan, the
 * promotions reported and rebound, the drops settled, a lookup, room made through PCBinding::evict, the publish,
 * then the step's tier work (copies planned and landed, the capacity pass, the scheduler's reserve trim).
 *
 * The schedule is generated before the run and is the same for every method; no fault is injected, so both methods
 * see the same requests. Per method it reports reused tokens on returning visits, fresh prefill tokens, visits that
 * reused their whole history, distinct reachable tokens and duplicate host entries (both averaged over the steps),
 * host entries given up with no other copy, entries removed with an ancestor, copies to host and back, and the copies
 * a request had to wait for (the flush). The invariants (invariants.h) are checked after every request. */
#include "invariants.h"
#include "mem/kv.h"
#include "mem/kvtier.h"
#include "mem/pools.h"
#include "mem/prefix.h"
#include "rad_internal.h"
#include "sched/mem_iface.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <list>
#include <set>
#include <unordered_map>
#include <vector>

using namespace rad;

namespace {
constexpr int kBlock = 16;
/* Copies a tick may plan, as the engine sizes it at the production config (TierExec::sizes: four staging batches,
 * the batch clamped to its floor of 64 entries at the 27B entry size): 256. */
constexpr int64_t kMaxCopy = 256;
constexpr int32_t G = 1;

std::vector<KVGroupInfo> groups() {
    KVGroupInfo k;
    k.name = "full";
    k.decl.kind = RAD_KV_FULL;
    k.decl.dtype = RAD_BF16;
    k.decl.n_head_kv = 2;
    k.decl.head_dim = 8;
    k.block_size = kBlock;
    k.layers = { 0, 1 };
    return { KVGroupInfo{}, k };
}

struct Step {
    bool visit;            /* a returning conversation, or a competitor */
    int conv;              /* which conversation, or the competitor's id */
    int entries;           /* entries this request publishes: the conversation so far with its new turn, or the competitor */
    int prev;              /* a visit: entries the conversation had published before (its whole previous history) */
};

struct Result {
    int64_t returns = 0, reused = 0, fresh = 0, whole = 0, failed = 0;
    int64_t steps = 0, reachable = 0, duplicates = 0;
    int64_t host_lost = 0, subtree = 0, to_host = 0, promoted = 0, flushed = 0, revoked = 0, broken = 0;
    int64_t held_back = 0, demoted = 0, demoted_by_trim = 0, evicted = 0, breach = 0, waits = 0;
    int64_t breach_reserve = 0, breach_alloc = 0, breach_restore = 0;
    int64_t breach_pending = 0, breach_refused = 0, breach_waiting = 0, cushion = 0, holes = 0, samples = 0;
    int64_t partial = 0, admit_refused = 0, admit_replaced = 0, ghost_hits = 0, breach_over = 0;
    std::vector<int64_t> tick_leave, tick_copy;   /* per tier tick: VRAM entries that left since the last, copies landed */
    std::vector<double> evict_us;   /* each room-making call: PCBinding::evict and the reserve trim */
};

/* The variants compared: the two methods, and bounded-writeback with one switch each. */
/* One switch set a line: bounded-writeback, and on it eject-only (no spare-room copies, no revocation), spare-room
 * copies in eviction order, exclusive restores, a fixed cushion of one step's blocks (or half), reuse-counted host
 * admission, no re-entry, no reserve term. */
struct Variant {
    const char* name;
    bool bounded = true, eject = false, fill = false, excl = false, step = false, half = false, freq = false,
         reenter = false, noreserve = false, owner = false;
    int reserve_k = 0;   /* owner: minimum overlap = k x the scheduler's reserve (0: one step + restore demand) */
    bool stable = false, gate = false;   /* owner: reuse-aware admission with stable ties, or copy-all's value gate */
};
const Variant kCopyAll{ "copy-all", false }, kBounded{ "bounded" };
const Variant kEject{ "b:eject-only", true, true }, kNoReenter{ "b:no-reenter", true, false, false, false, false, false,
                                                                  false, true };
const Variant kNoReserve{ "b:no-reserve", true, false, false, false, false, false, false, false, true };
const Variant kFill{ "b:fill-lru", true, false, true };
const Variant kFillExcl{ "b:fill+excl", true, false, true, true, true };
const Variant kFixed{ "b:fixed", true, false, false, false, true };
const Variant kFixedHalf{ "b:fixed/2", true, false, false, false, true, true };
const Variant kFreq{ "b:freq", true, false, false, false, false, false, true };
const Variant kFixedFreq{ "b:fixed+freq", true, false, false, false, true, false, true };
const Variant kFixedExclFreq{ "b:fix+excl+fq", true, false, false, true, true, false, true };
/* The owner's design: a minimum overlap of one step's blocks at the front of eviction order, grown into spare room in
 * eviction order, exclusive restores and hits, eviction from the front only. */
const Variant kOwner{ "owner", true, false, true, true, true, false, false, false, false, true };
const Variant kOwnerFreq{ "owner+freq", true, false, true, true, true, false, true, false, false, true };
const Variant kOwnerR1{ "owner:1xres", true, false, true, true, true, false, false, false, false, true, 1 };
const Variant kOwnerR2{ "owner:2xres", true, false, true, true, true, false, false, false, false, true, 2 };
const Variant kOwnerStable{ "owner+stable", true, false, true, true, true, false, true, false, false, true, 0, true };
const Variant kOwnerGate{ "owner+gate", true, false, true, true, true, false, false, false, false, true, 0, false, true };

class Carousel {
public:
    Carousel(const Variant& variant, int gpu, int host, int convs, int each, int64_t step_tokens = 2048,
             int64_t max_copy = kMaxCopy, std::vector<int> lens = {}, int sample = 1, int concurrent = 1,
             bool chunked = false)
        : method_(variant.bounded ? "bounded-writeback" : "copy-all"), convs_(convs), each_(each),
          max_copy_(max_copy), lens_(std::move(lens)), sample_(sample), concurrent_(concurrent), chunked_(chunked) {
        cfg_.vram_weights_mib = 1;
        cfg_.gpu_headroom_mib = 1;
        cfg_.host_pool_mib = 0;
        cfg_.max_seqs = 16;
        cfg_.checkpoint_interval = 64;
        cfg_.checkpoint_slots = 0;
        cfg_.prefix_cache = true;
        cfg_.max_tok = step_tokens;
        const int64_t block_bytes = 2 * 2 * 2 * 8 * 2 * kBlock;   /* layers x k,v x heads x dim x bf16 x tokens */
        cfg_.vram_kv_mib = ((int64_t)gpu * block_bytes + (1 << 20) - 1) >> 20;
        ok_ = pools_.configure(cfg_, 0, &rad_malloc_allocator(), &rad_malloc_allocator()) >= 0 &&
              kv_.configure(groups(), cfg_, pools_.kv()) >= 0 &&
              pc_.configure(cfg_, &kv_, cfg_.checkpoint_interval) >= 0;
        IdleTiers::Config c;
        c.host_cap_bytes = (int64_t)host * 1024;
        c.entry_bytes = 1024;
        c.block_tokens = kBlock;
        c.method = method_;
        ok_ = ok_ && tiers_.configure(c) >= 0 && tiers_.host_on();
        if (variant.eject) CacheMethodTestAccess::set(tiers_, bc::kv_cache::make_bounded_writeback({ false, false }));
        if (variant.owner)
            CacheMethodTestAccess::set(tiers_, bc::kv_cache::make_bounded_writeback({ true, true, true }));
        CacheMethodTestAccess::owner(pc_, variant.owner);
        CacheMethodTestAccess::overlap_reserve(pc_, variant.reserve_k);
        CacheMethodTestAccess::stable(pc_, variant.stable);
        CacheMethodTestAccess::gate(pc_, variant.gate);
        CacheMethodTestAccess::replica_gap(pc_, variant.reenter);
        CacheMethodTestAccess::cushion_reserve(pc_, !variant.noreserve);
        CacheMethodTestAccess::fill_lru(pc_, variant.fill);
        CacheMethodTestAccess::exclusive(tiers_, variant.excl);
        CacheMethodTestAccess::cushion_step(pc_, variant.step);
        CacheMethodTestAccess::cushion_half(pc_, variant.half);
        CacheMethodTestAccess::freq(pc_, variant.freq);
        pc_.set_tiers(&tiers_);
        tiers_.set_drop_sink([this](const BlockHash& h) { pc_.drop_offdevice(h); });
        binding_ = std::make_unique<PCBinding<PrefixCache>>(&pc_);
        binding_->flush_fn = [this]() { return flush(); };
    }
    bool ok() const { return ok_; }
    int64_t pool_blocks() { return kv_.total_blocks(G); }

    std::vector<int32_t> prompt(const Step& s) const {
        std::vector<int32_t> t;
        if (s.visit) {
            /* The conversation's stream, so a longer visit extends a shorter one; then half a block that is never
             * published (the reply about to be generated). */
            for (int i = 0; i < s.entries * kBlock; ++i) t.push_back(100000 * (s.conv + 1) + i);
            for (int i = 0; i < kBlock / 2; ++i) t.push_back(7 + i);
        } else {
            for (int i = 0; i < s.entries * kBlock; ++i) t.push_back(50000000 + 100000 * s.conv + i);
        }
        return t;
    }

    void run(const Step& s, bool counted) {
        const std::vector<int32_t> t = prompt(s);
        restore(t);
        std::vector<std::vector<int32_t>> found;
        const CacheHit hit = pc_.lookup(t, {}, &found);
        const uint64_t id = next_id_++;
        /* Admitted and published, or not: reuse counts only for a request that completed. */
        bool done = kv_.add_sequence(id) == RAD_OK;
        if (done && hit.n_attn_tokens > 0 && kv_.adopt(id, G, found[0], hit.n_attn_tokens) != RAD_OK) done = false;
        if (done) {
            /* As the scheduler does: room for what the request is short of, until it fits or nothing more can go. With
             * `chunked_`, the prompt is admitted a step (--max-num-batched-tokens) at a time with a tier tick between
             * steps, as the engine prefills it; otherwise all at once. */
            const int64_t len = (int64_t)t.size();
            int64_t upto = chunked_ ? std::min<int64_t>(len, hit.n_attn_tokens + cfg_.max_tok) : len;
            int st = RAD_OK;
            for (;;) {
                st = kv_.ensure(id, upto);
                while (st == RAD_E_FULL) {
                    const int64_t want = (upto + kBlock - 1) / kBlock - (int64_t)kv_.block_table(id, G).size() -
                                         kv_.free_blocks(G);
                    const auto t0 = std::chrono::steady_clock::now();
                    const int64_t got = binding_->evict(std::max<int64_t>(8, want));
                    r_.evict_us.push_back(
                        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
                    st = kv_.ensure(id, upto);
                    if (got <= 0) break;
                }
                if (st != RAD_OK || upto >= len) break;
                step();
                upto = std::min<int64_t>(len, upto + cfg_.max_tok);
            }
            done = st == RAD_OK && pc_.insert(id, t, {}, { kv_.block_table(id, G) }, (int64_t)t.size()) == RAD_OK;
        }
        /* With `concurrent_` sequences, a request keeps its blocks while the next ones run (the pool they share). */
        if (kv_.has_sequence(id)) {
            if (done && concurrent_ > 1) live_.push_back(id);
            else kv_.free_sequence(id);
        }
        while ((int)live_.size() >= concurrent_ && !live_.empty()) {
            kv_.free_sequence(live_.front());
            live_.erase(live_.begin());
        }
        if (s.visit && counted && !done) ++r_.failed;
        if (s.visit && counted && done) {
            ++r_.returns;
            r_.reused += hit.n_attn_tokens;
            r_.fresh += (int64_t)t.size() - hit.n_attn_tokens;
            if (hit.n_attn_tokens >= s.prev * kBlock) ++r_.whole;   /* the entire previous history */
        }
        step();
        ++r_.steps;
        r_.reachable += pc_.size() * kBlock;
        /* The whole-cache checks every `sample_` requests (every one at the small sizes). */
        if (++reqs_ % sample_ != 0) return;
        check();
    }

    void check() {
        const InvariantReport rep = CacheMethodTestAccess::check(tiers_, pc_, {});
        r_.broken += rep.clean() ? 0 : 1;
        if (!rep.clean() && r_.broken == 1) std::fprintf(stderr, "%s: %s\n", method_, rep.first.c_str());
        ++r_.samples;
        int64_t dup = 0;
        for (int c = 0; c < convs_; ++c) {
            const std::vector<BlockHash>& ch = chain(c);
            if (!ch.empty() && pc_.indexed(ch.front()) && !pc_.indexed(ch.back())) ++r_.partial;
            bool gone = false;
            for (const BlockHash& h : chain(c)) {
                const bool in = pc_.indexed(h);
                if (in && tiers_.droppable(h)) ++dup;
                if (in && gone) { ++r_.holes; break; }   /* indexed past a block that is not: a hole */
                gone = gone || !in;
            }
        }
        r_.duplicates += dup;
    }

    Result result() {
        r_.host_lost = tiers_.stats().host_drops;
        r_.subtree = pc_.stats().subtree;
        r_.to_host = tiers_.stats().to_host;
        r_.promoted = tiers_.stats().promoted;
        r_.revoked = tiers_.stats().revoked;
        r_.held_back = tiers_.stats().held_back;
        r_.demoted = tiers_.stats().dropped;
        r_.evicted = pc_.stats().evictions;
        r_.breach = pc_.stats().overlap_breach;
        r_.breach_reserve = pc_.stats().breach_reserve;
        r_.breach_alloc = pc_.stats().breach_alloc;
        r_.breach_restore = pc_.stats().breach_restore;
        r_.breach_pending = pc_.stats().breach_pending;
        r_.breach_refused = pc_.stats().breach_refused;
        r_.breach_waiting = pc_.stats().breach_waiting;
        r_.cushion = pc_.cushion_target();
        r_.admit_refused = pc_.stats().admit_refused;
        r_.admit_replaced = pc_.stats().admit_replaced;
        r_.ghost_hits = pc_.stats().ghost_hits;
        r_.breach_over = pc_.stats().breach_over;
        return r_;
    }

private:
    /* The conversation's chain as far as it has grown (lens_), or its fixed length. */
    const std::vector<BlockHash>& chain(int c) {
        if ((int)chains_.size() <= c) chains_.resize((size_t)c + 1);
        const int n = lens_.empty() ? each_ : lens_[(size_t)c];
        std::vector<BlockHash>& ch = chains_[(size_t)c];
        if ((int)ch.size() < n) {
            const std::vector<int32_t> t = prompt({ true, c, n, 0 });
            ch.clear();
            BlockHash p;
            for (int b = 0; b < n; ++b) {
                p = chain_block_hash(p, t.data() + b * kBlock, kBlock, nullptr, 0, b * kBlock);
                ch.push_back(p);
            }
        }
        return ch;
    }

    void plan(int64_t n, std::vector<TierJob>* out) {
        if (tiers_.bounded()) pc_.plan_copies(n, out);
        else tiers_.plan_writeback(n, out);
    }
    /* The engine's bounded flush (Engine::flush_copies): land every copy waiting, batch by batch. */
    bool flush() {
        bool landed = false;
        for (int round = 0; round < 64; ++round) {
            std::vector<TierJob> v;
            plan(max_copy_, &v);
            if (v.empty()) break;
            for (const TierJob& j : v) tiers_.report(j, true);
            r_.flushed += (int64_t)v.size();
            landed = true;
        }
        if (landed) ++r_.waits;     /* a room-making call that had to wait for copies */
        return landed;
    }
    void restore(const std::vector<int32_t>& t) {
        Request q;
        q.id = next_id_;
        q.prompt = t;
        RestoreResult res{};
        const std::vector<BlockHash> want = binding_->restore_plan(q, 0, false, &res);
        std::vector<TierJob> jobs;
        for (const BlockHash& h : want) {
            TierJob j;
            if (!tiers_.plan_promote(h, &j)) break;
            jobs.push_back(std::move(j));
        }
        std::vector<int32_t> ids;
        const int64_t m = kv_.reserve_blocks(G, (int64_t)jobs.size(), &ids);
        for (size_t i = 0; i < jobs.size(); ++i) {
            TierJob& j = jobs[i];
            j.started = (int64_t)i < m;
            j.blocks.clear();
            if (j.started) j.blocks.push_back(ids[i]);
            tiers_.report(j, j.started, rad_mono_ns());
            if (!j.started) continue;
            if (pc_.rebind(j.key, j.blocks) != RAD_OK) {
                kv_.release_block(G, j.blocks[0]);
                pc_.abandon(j.key);
            }
        }
        pc_.settle();
    }
    /* What the engine does around a step: copies planned and landed, the capacity pass, the reserve trim. */
    void step() {
        const int64_t leave = pc_.stats().drops + pc_.stats().evictions, copied = tiers_.stats().to_host;
        r_.tick_leave.push_back(leave - last_leave_);
        r_.tick_copy.push_back(copied - last_copy_);
        last_leave_ = leave;
        last_copy_ = copied;
        std::vector<TierJob> v;
        plan(max_copy_, &v);
        for (const TierJob& j : v) tiers_.report(j, true);
        if (tiers_.starved()) {
            v.clear();
            tiers_.plan(8, &v);
            for (const TierJob& j : v) tiers_.report(j, true);
            pc_.settle();
        }
        const int64_t total = kv_.total_blocks(G), reserve = total / 4;
        pc_.note_reserve(G, reserve);
        const int64_t short_by = reserve - (total - kv_.held_blocks(G));
        if (short_by > 0) {
            const auto t0 = std::chrono::steady_clock::now();
            r_.demoted_by_trim += pc_.trim(short_by);
            r_.evict_us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
    }

    const char* method_;
    int convs_, each_;
    int64_t max_copy_;
    std::vector<int> lens_;
    int sample_;
    int concurrent_;
    bool chunked_;
    int64_t last_leave_ = 0, last_copy_ = 0;
    std::vector<uint64_t> live_;
    int64_t reqs_ = 0;
    bool ok_ = false;
    Config cfg_;
    Pools pools_;
    KVManager kv_;
    PrefixCache pc_;
    IdleTiers tiers_;
    std::unique_ptr<PCBinding<PrefixCache>> binding_;
    std::vector<std::vector<BlockHash>> chains_;
    uint64_t next_id_ = 1;
    Result r_;
};

struct Random {
    uint64_t x;
    uint64_t next() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; }
    int between(int lo, int hi) { return lo + (int)(next() % (uint64_t)(hi - lo + 1)); }
};
}  // namespace

/* Upper bounds on the same schedule, with no engine in the way: an entry is a (conversation, block) or a competitor
 * block; a request reuses the prefix of its chain that is held anywhere. LRU: VRAM and host as one disjoint list,
 * VRAM the most recent part, an entry copied to the host exactly when it leaves VRAM and brought back when hit.
 * Belady: the same combined capacity, giving up the entry used again furthest in the future (prefix closure
 * ignored, so this bounds it from above). */
struct Oracle {
    int64_t returns = 0, reused = 0, fresh = 0, whole = 0, copies = 0, restores = 0, lost = 0;
};

Oracle oracle(const std::vector<Step>& schedule, int convs, int each, int64_t vram, int64_t host, bool belady) {
    auto keys = [&](const Step& s) {
        std::vector<uint64_t> k;
        const int n = s.entries;
        for (int b = 0; b < n; ++b)
            k.push_back(s.visit ? ((uint64_t)s.conv << 20) | (uint64_t)b
                                : (1ull << 40) | ((uint64_t)s.conv << 20) | (uint64_t)b);
        return k;
    };
    Oracle o;
    std::unordered_map<uint64_t, std::vector<size_t>> uses;   /* request indices, latest last */
    for (size_t i = schedule.size(); i-- > 0;)
        for (uint64_t k : keys(schedule[i])) uses[k].push_back(i);
    std::list<uint64_t> lv, lh;                                /* LRU: front most recent */
    std::unordered_map<uint64_t, std::pair<bool, std::list<uint64_t>::iterator>> at;   /* in VRAM?, place */
    std::set<std::pair<size_t, uint64_t>> by_next;              /* Belady: (next use, key) */
    std::unordered_map<uint64_t, size_t> next_of;
    const size_t never = (size_t)-1;
    for (size_t i = 0; i < schedule.size(); ++i) {
        const Step& s = schedule[i];
        const std::vector<uint64_t> k = keys(s);
        int64_t hit = 0;
        while (hit < (int64_t)k.size() && (belady ? next_of.count(k[(size_t)hit]) : at.count(k[(size_t)hit]))) ++hit;
        if (s.visit && i >= (size_t)(2 * convs)) {
            ++o.returns;
            o.reused += hit * kBlock;
            o.fresh += (int64_t)k.size() * kBlock + kBlock / 2 - hit * kBlock;
            if (hit >= s.prev) ++o.whole;
        }
        for (uint64_t key : k) {
            std::vector<size_t>& u = uses[key];
            if (!u.empty() && u.back() == i) u.pop_back();
        }
        if (belady) {
            for (uint64_t key : k) {
                auto n = next_of.find(key);
                if (n != next_of.end()) by_next.erase({ n->second, key });
                const size_t nx = uses[key].empty() ? never : uses[key].back();
                next_of[key] = nx;
                by_next.insert({ nx, key });
            }
            while ((int64_t)by_next.size() > vram + host) {
                auto last = std::prev(by_next.end());
                next_of.erase(last->second);
                by_next.erase(last);
                ++o.lost;
            }
            continue;
        }
        /* Deepest first to the front, so the chain's first block ends most recent (as the engine stamps it). */
        for (size_t b = k.size(); b-- > 0;) {
            auto a = at.find(k[b]);
            if (a != at.end()) {
                if (!a->second.first) ++o.restores;
                (a->second.first ? lv : lh).erase(a->second.second);
            }
            lv.push_front(k[b]);
            at[k[b]] = { true, lv.begin() };
        }
        while ((int64_t)lv.size() > vram) {
            const uint64_t key = lv.back();
            lv.pop_back();
            lh.push_front(key);
            at[key] = { false, lh.begin() };
            ++o.copies;
        }
        while ((int64_t)lh.size() > host) {
            at.erase(lh.back());
            lh.pop_back();
            ++o.lost;
        }
    }
    return o;
}

/* Which conversation returns. carousel: every one in a fixed order. zipf: conversation k with weight 1/(k+1).
 * hot: a fifth of them take four visits in five, the rest share the remainder evenly. The first cycle visits each
 * once in order (the fill) whatever the pattern; the pattern has its own generator, apart from the competitors'. */
std::vector<int> returns_of(const char* pattern, int convs, int visits, uint64_t seed) {
    std::vector<int> v;
    Random rng{ 0x9e3779b97f4a7c15ull ^ (seed * 0x2545f4914f6cdd1dull) };
    std::vector<double> w((size_t)convs);
    const int hot = std::max(1, convs / 5);
    for (int c = 0; c < convs; ++c)
        w[(size_t)c] = std::strcmp(pattern, "zipf") == 0 ? 1.0 / (c + 1)
                     : std::strcmp(pattern, "hot") == 0   ? (c < hot ? 0.8 / hot : 0.2 / (convs - hot))
                                                          : 1.0;
    double sum = 0;
    for (double x : w) sum += x;
    for (int i = 0; i < visits; ++i) {
        if (std::strcmp(pattern, "carousel") == 0) {
            v.push_back(i % convs);
            continue;
        }
        double r = (double)(rng.next() >> 11) / (double)(1ull << 53) * sum;
        int c = 0;
        while (c + 1 < convs && r >= w[(size_t)c]) r -= w[(size_t)c++];
        v.push_back(c);
    }
    return v;
}

/* `grow`: each visit adds that many entries to its conversation (turns accumulate); 0: the history stays as it is. */
void compare(int gpu, int host, int convs, int each, int cycles, int* bad, const char* pattern,
             int grow, const std::vector<Variant>& variants, uint64_t seed = 0) {
    Random rng{ 0x2545f4914f6cdd1dull ^ (seed * 0x9e3779b97f4a7c15ull) };
    std::vector<Step> schedule;
    const std::vector<int> back = returns_of(pattern, convs, (cycles - 1) * convs, seed);
    std::vector<int> length((size_t)convs, 0);
    for (int i = 0; i < cycles * convs; ++i) {
        const int c = i < convs ? i : back[(size_t)(i - convs)];
        const int prev = length[(size_t)c];
        length[(size_t)c] = prev == 0 ? each : prev + grow;
        schedule.push_back({ true, c, length[(size_t)c], prev });
        schedule.push_back({ false, i, rng.between(4, 24), 0 });
    }
    std::printf("\ngpu %d entries (cache part %d after the scheduler's quarter), host %d, working set %d (%d x %d%s), "
                "%d cycles, returns %s, seed %llu\n", gpu, gpu - gpu / 4, host, convs * each, convs, each,
                grow ? (", +" + std::to_string(grow) + " a visit").c_str() : "", cycles, pattern,
                (unsigned long long)seed);
    std::printf("%-14s %9s %9s %8s %6s %8s %7s %8s %8s %7s %8s %8s %6s %6s %14s\n", "", "reused", "fresh", "whole",
                "failed", "to_host", "back", "hostlost", "flushed", "revoke", "heldback", "subtree", "breach", "waits",
                "evict us med/max");
    for (const bool belady : { false, true }) {
        const Oracle o = oracle(schedule, convs, each, gpu - gpu / 4, host, belady);
        std::printf("%-14s %9lld %9lld %3lld/%-4lld %6s %8s %7s %8lld %8s %7s %8s %8s\n", belady ? "oracle:belady" : "oracle:lru",
                    (long long)o.reused, (long long)o.fresh, (long long)o.whole, (long long)o.returns, "-",
                    belady ? "-" : std::to_string(o.copies).c_str(), belady ? "-" : std::to_string(o.restores).c_str(),
                    (long long)o.lost, "-", "-", "-", "-");
    }
    for (const Variant& v : variants) {
        Carousel c(v, gpu, host, convs, each);
        if (!c.ok()) {
            std::fprintf(stderr, "%s: setup failed\n", v.name);
            ++*bad;
            return;
        }
        for (size_t i = 0; i < schedule.size(); ++i) c.run(schedule[i], i >= (size_t)(2 * convs));
        const Result r = c.result();
        std::vector<double> ev = r.evict_us;
        std::sort(ev.begin(), ev.end());
        const double med = ev.empty() ? 0 : ev[ev.size() / 2], mx = ev.empty() ? 0 : ev.back();
        std::printf("%-14s %9lld %9lld %3lld/%-4lld %6lld %8lld %7lld %8lld %8lld %7lld %8lld %8lld %6lld %6lld %6.1f/%-7.1f%s\n", v.name,
                    (long long)r.reused, (long long)r.fresh, (long long)r.whole, (long long)r.returns, (long long)r.failed,
                    (long long)r.to_host, (long long)r.promoted, (long long)r.host_lost, (long long)r.flushed,
                    (long long)r.revoked, (long long)r.held_back, (long long)r.subtree, (long long)r.breach,
                    (long long)r.waits, med, mx, r.broken ? "  INVARIANT BROKEN" : "");
        *bad += r.broken > 0;
        if (v.owner)
            std::printf("  %s breaches: reserve trim %lld, room for an allocation %lld, room for a restore %lld; front copy "
                        "out %lld, refused %lld, not yet planned %lld; cushion %lld; holes %lld\n", v.name,
                        (long long)r.breach_reserve, (long long)r.breach_alloc, (long long)r.breach_restore,
                        (long long)r.breach_pending, (long long)r.breach_refused, (long long)r.breach_waiting,
                        (long long)r.cushion, (long long)r.holes);
        if (!v.bounded)
            std::printf("  copy-all: %lld copies to host, %lld VRAM copies given up after (%lld of them by the reserve "
                        "trim), %lld entries lost\n", (long long)r.to_host, (long long)r.demoted,
                        (long long)r.demoted_by_trim, (long long)r.evicted);
    }
}

/* Production geometry, engines/radiance/configs/qwen27b-tp3-long-q8.yaml: about 942K tokens of KV (58,880 entries; the
 * scheduler keeps a quarter free), max-model-len 262,144, 8 sequences, a 2,048-token step, 256 copies a tick; a host
 * tier of 131,072 entries (auto: every session at full context, ~98 GiB) or a smaller 65,536 / 32,768. Conversations
 * of 2k / 4k / 8k / 16k entries (32K-262K tokens), growing by a 1K-token turn a visit; competitors of 1K-16K tokens;
 * 8 sequences hold their blocks at once; as many conversations as make the working set 1.5x and 3x host + VRAM.
 * Every size is divided by `scale`, so the ratios stay the same. */
void production(int scale, int* bad, bool argc_stable = false, int only_host = 0, double only_ws = 0,
                const char* only_pattern = nullptr) {
    const int gpu = 58880 / scale, usable = gpu - gpu / 4;
    const int64_t step = std::max<int64_t>(kBlock, 2048 / scale), max_copy = std::max<int64_t>(1, 256 / scale);
    const int sizes[] = { 2048 / scale, 4096 / scale, 8192 / scale, 16384 / scale };
    const int grow = std::max(1, 64 / scale), cmin = std::max(1, 64 / scale), cmax = std::max(2, 1024 / scale);
    const int mean = (sizes[0] + sizes[1] + sizes[2] + sizes[3]) / 4, cycles = 4;
    std::printf("production geometry / %d: gpu %d entries (%d usable), step %lld tokens, %lld copies a tick, 8 sequences, "
                "conversations %d/%d/%d/%d entries +%d a visit, competitors %d-%d entries, %d cycles\n", scale, gpu,
                usable, (long long)step, (long long)max_copy, sizes[0], sizes[1], sizes[2], sizes[3], grow, cmin, cmax,
                cycles);
    const std::vector<Variant> set = argc_stable ? std::vector<Variant>{ kCopyAll, kOwner, kOwnerStable, kOwnerGate }
                                                 : std::vector<Variant>{ kCopyAll, kBounded, kOwner, kOwnerFreq, kOwnerR1,
                                                                         kOwnerR2 };
    for (const int host_full : { 131072, 65536, 32768 })
        for (const double ws : { 1.5, 3.0 })
            for (const char* pattern : { "carousel", "zipf", "hot" }) {
                if (only_host && host_full != only_host) continue;
                if (only_ws > 0 && ws != only_ws) continue;
                if (only_pattern && std::strcmp(pattern, only_pattern) != 0) continue;
                const int host = host_full / scale;
                const int convs = (int)((ws * (host + gpu) + mean - 1) / mean);
                Random rng{ 0x2545f4914f6cdd1dull };
                const std::vector<int> back = returns_of(pattern, convs, (cycles - 1) * convs, 0);
                std::vector<int> length((size_t)convs, 0);
                std::vector<Step> schedule;
                for (int i = 0; i < cycles * convs; ++i) {
                    const int c = i < convs ? i : back[(size_t)(i - convs)];
                    const int prev = length[(size_t)c];
                    length[(size_t)c] = prev == 0 ? sizes[c % 4] : prev + grow;
                    schedule.push_back({ true, c, length[(size_t)c], prev });
                    schedule.push_back({ false, i, rng.between(cmin, cmax), 0 });
                }
                int64_t ws_entries = 0;
                for (int c = 0; c < convs; ++c) ws_entries += length[(size_t)c];
                std::printf("\nhost %d entries, working set %lld entries in %d conversations (%.1fx host+gpu), "
                            "returns %s\n", host, (long long)ws_entries, convs, (double)ws_entries / (host + gpu),
                            pattern);
                std::printf("%-12s %10s %10s %9s %6s %8s %7s %8s %6s %6s %16s %8s %7s\n", "", "reused", "fresh", "whole",
                            "failed", "to_host", "back", "hostlost", "waits", "breach", "evict us med/max", "dup", "wall s");
                for (const bool belady : { false, true }) {
                    const auto t0 = std::chrono::steady_clock::now();
                    const Oracle o = oracle(schedule, convs, 0, usable, host, belady);
                    std::printf("%-12s %10lld %10lld %4lld/%-4lld %6s %8s %7s %8lld %6s %6s %16s %8s %7.1f\n",
                                belady ? "oracle:bel" : "oracle:lru", (long long)o.reused, (long long)o.fresh,
                                (long long)o.whole, (long long)o.returns, "-", "-", "-", (long long)o.lost, "-", "-", "-",
                                "-", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                }
                const int sample = std::max<int>(1, (int)schedule.size() / 40);
                for (const Variant& v : set) {
                    const auto t0 = std::chrono::steady_clock::now();
                    Carousel c(v, gpu, host, convs, sizes[3], step, max_copy, length, sample, 8, true);
                    if (!c.ok()) {
                        std::fprintf(stderr, "%s: setup failed\n", v.name);
                        ++*bad;
                        return;
                    }
                    for (size_t i = 0; i < schedule.size(); ++i) c.run(schedule[i], i >= (size_t)(2 * convs));
                    c.check();
                    const Result r = c.result();
                    std::vector<double> ev = r.evict_us;
                    std::sort(ev.begin(), ev.end());
                    std::printf("%-12s %10lld %10lld %4lld/%-4lld %6lld %8lld %7lld %8lld %6lld %6lld %7.1f/%-8.1f %8lld %7.1f%s\n",
                                v.name, (long long)r.reused, (long long)r.fresh, (long long)r.whole,
                                (long long)r.returns, (long long)r.failed, (long long)r.to_host, (long long)r.promoted,
                                (long long)r.host_lost, (long long)r.waits, (long long)r.breach,
                                ev.empty() ? 0.0 : ev[ev.size() / 2], ev.empty() ? 0.0 : ev.back(),
                                (long long)(r.samples ? r.duplicates / r.samples : 0),
                                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                                r.broken ? "  INVARIANT BROKEN" : "");
                    {
                        auto pct = [](std::vector<int64_t> x, double q) {
                            if (x.empty()) return (int64_t)0;
                            std::sort(x.begin(), x.end());
                            return x[std::min(x.size() - 1, (size_t)(q * (double)x.size()))];
                        };
                        int64_t over = 0;
                        for (int64_t l : r.tick_leave) over += l > max_copy;
                        std::printf("  %s ticks %zu: entries leaving VRAM per tick median %lld p99 %lld max %lld, copies per "
                                    "tick median %lld p99 %lld (cap %lld), ticks leaving more than the cap %lld; breaches: "
                                    "front refused %lld, copy in flight %lld, not yet planned %lld, demand over the "
                                    "overlap %lld\n", v.name, r.tick_leave.size(), (long long)pct(r.tick_leave, 0.5),
                                    (long long)pct(r.tick_leave, 0.99), (long long)pct(r.tick_leave, 1.0),
                                    (long long)pct(r.tick_copy, 0.5), (long long)pct(r.tick_copy, 0.99),
                                    (long long)max_copy, (long long)over, (long long)r.breach_refused,
                                    (long long)r.breach_pending, (long long)r.breach_waiting, (long long)r.breach_over);
                    }
                    if (v.stable || v.gate || !v.bounded)
                        std::printf("  %s: conversations kept only partially (avg per sample) %.1f; admissions refused %lld, "
                                    "replaced %lld, ghost hits %lld\n", v.name,
                                    r.samples ? (double)r.partial / r.samples : 0.0, (long long)r.admit_refused,
                                    (long long)r.admit_replaced, (long long)r.ghost_hits);
                    std::fflush(stdout);
                    *bad += r.broken > 0;
                }
            }
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "production") == 0) {
        int bad = 0;
        /* production SCALE [base|stable [HOST WS PATTERN]]: the grid, or one cell of it */
        production(argc > 2 ? std::atoi(argv[2]) : 1, &bad, argc > 3 && std::strcmp(argv[3], "stable") == 0,
                   argc > 4 ? std::atoi(argv[4]) : 0, argc > 5 ? std::atof(argv[5]) : 0, argc > 6 ? argv[6] : nullptr);
        return bad ? 1 : 0;
    }
    int bad = 0;
    const std::vector<Variant> base = { kCopyAll, kBounded, kEject, kNoReenter, kNoReserve };
    const std::vector<Variant> fill = { kCopyAll, kBounded, kFill, kFillExcl };
    const std::vector<Variant> admission = { kCopyAll, kBounded,   kEject,      kFillExcl,    kFixed,
                                             kFixedHalf, kFreq,   kFixedFreq,  kFixedExclFreq };
    const std::vector<Variant> owner = { kCopyAll, kBounded, kFillExcl, kOwner, kOwnerFreq };
    const char* mode = argc > 1 ? argv[1] : "base";
    if (std::strcmp(mode, "owner") == 0 && argc <= 6) {
        for (const uint64_t seed : { 0ull, 1ull, 2ull })
            for (const int grow : { 0, 2 })
                for (const char* pattern : { "carousel", "zipf", "hot" })
                    for (const int host : { 512, 1024, 2048 })
                        compare(512, host, 22, 64, 6, &bad, pattern, grow, owner, seed);
    } else if (std::strcmp(mode, "admission") == 0 && argc <= 6) {
        /* 22 x 64 first, several seeds. */
        for (const uint64_t seed : { 0ull, 1ull, 2ull })
            for (const int grow : { 0, 2 })
                for (const char* pattern : { "carousel", "zipf", "hot" })
                    for (const int host : { 512, 1024, 2048 })
                        compare(512, host, 22, 64, 6, &bad, pattern, grow, admission, seed);
    } else if (argc > 6) {
        const std::vector<Variant>& set = std::strcmp(mode, "fill") == 0        ? fill
                                        : std::strcmp(mode, "admission") == 0 ? admission
                                        : std::strcmp(mode, "owner") == 0     ? owner
                                                                              : base;
        compare(std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]), std::atoi(argv[5]), std::atoi(argv[6]),
                &bad, argc > 7 ? argv[7] : "carousel", argc > 8 ? std::atoi(argv[8]) : 0, set,
                argc > 9 ? (uint64_t)std::atoll(argv[9]) : 0);
    } else {
        const std::vector<Variant>& set = std::strcmp(mode, "fill") == 0 ? fill : base;
        for (const int grow : { 0, 2 })
            for (const char* pattern : { "carousel", "zipf", "hot" })
                for (const int host : { 512, 1024, 2048 })
                    for (const auto& [convs, each] : { std::pair{ 16, 64 }, std::pair{ 22, 64 }, std::pair{ 30, 48 } })
                        compare(512, host, convs, each, 6, &bad, pattern, grow, set);
    }
    std::printf("\nreused/fresh: prompt tokens over returning visits (the first cycle fills); whole: visits reusing their "
                "entire previous history; failed: returns that were not admitted (not counted in reused/fresh); to_host/back: entries copied out / restored; hostlost: host "
                "entries given up (oracles: entries lost); flushed: copies a request waited for; heldback: copies a "
                "full host did not take (copy-all)\n");
    return bad ? 1 : 0;
}
