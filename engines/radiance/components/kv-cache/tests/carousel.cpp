/* carousel.cpp -- the retention comparison the cache methods are judged on, card-free (RSC30).
 *
 *   bc_kv_cache_carousel [gpu-entries host-entries conversations entries-each cycles [carousel|zipf|hot [grow [exclusive]]]]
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
    int64_t held_back = 0, demoted = 0, demoted_by_trim = 0, evicted = 0;
};

/* The variants compared: the two methods, and bounded-writeback with one switch each. */
enum Variant { CopyAll, Bounded, EjectOnly, NoReenter, NoReserve, Exclusive, Fill, FillExclusive };
const char* kVariant[] = { "copy-all", "bounded", "b:eject-only", "b:no-reenter", "b:no-reserve", "b:exclusive",
                           "b:fill-lru", "b:fill+excl" };

class Carousel {
public:
    Carousel(Variant variant, int gpu, int host, int convs, int each)
        : method_(variant == CopyAll ? "copy-all" : "bounded-writeback"), convs_(convs), each_(each) {
        cfg_.vram_weights_mib = 1;
        cfg_.gpu_headroom_mib = 1;
        cfg_.host_pool_mib = 0;
        cfg_.max_seqs = 16;
        cfg_.checkpoint_interval = 64;
        cfg_.checkpoint_slots = 0;
        cfg_.prefix_cache = true;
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
        if (variant == EjectOnly)
            CacheMethodTestAccess::set(tiers_, bc::kv_cache::make_bounded_writeback({ false, false }));
        if (variant == NoReenter) CacheMethodTestAccess::replica_gap(pc_, true);
        if (variant == NoReserve) CacheMethodTestAccess::cushion_reserve(pc_, false);
        if (variant == Fill || variant == FillExclusive) CacheMethodTestAccess::fill_lru(pc_, true);
        if (variant == Exclusive || variant == FillExclusive) {
            CacheMethodTestAccess::exclusive(tiers_, true);
            CacheMethodTestAccess::cushion_step(pc_, true);
        }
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
            int st = kv_.ensure(id, (int64_t)t.size());
            for (int tries = 0; st == RAD_E_FULL && tries < 16; ++tries) {
                (void)binding_->evict(8);
                st = kv_.ensure(id, (int64_t)t.size());
            }
            done = st == RAD_OK && pc_.insert(id, t, {}, { kv_.block_table(id, G) }, (int64_t)t.size()) == RAD_OK;
        }
        if (kv_.has_sequence(id)) kv_.free_sequence(id);
        if (s.visit && counted && !done) ++r_.failed;
        if (s.visit && counted && done) {
            ++r_.returns;
            r_.reused += hit.n_attn_tokens;
            r_.fresh += (int64_t)t.size() - hit.n_attn_tokens;
            if (hit.n_attn_tokens >= s.prev * kBlock) ++r_.whole;   /* the entire previous history */
        }
        step();
        const InvariantReport rep = CacheMethodTestAccess::check(tiers_, pc_, {});
        r_.broken += rep.clean() ? 0 : 1;
        if (!rep.clean() && r_.broken == 1) std::fprintf(stderr, "%s: %s\n", method_, rep.first.c_str());
        ++r_.steps;
        r_.reachable += pc_.size() * kBlock;
        int64_t dup = 0;
        for (int c = 0; c < convs_; ++c)
            for (const BlockHash& h : chain(c))
                if (pc_.indexed(h) && tiers_.droppable(h)) ++dup;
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
        return r_;
    }

private:
    std::vector<BlockHash> chain(int c) {
        if ((int)chains_.size() <= c) chains_.resize((size_t)c + 1);
        if (chains_[(size_t)c].empty()) {
            const std::vector<int32_t> t = prompt({ true, c, each_, 0 });
            BlockHash p;
            for (int b = 0; b < each_; ++b) {
                p = chain_block_hash(p, t.data() + b * kBlock, kBlock, nullptr, 0, b * kBlock);
                chains_[(size_t)c].push_back(p);
            }
        }
        return chains_[(size_t)c];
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
            plan(8, &v);
            if (v.empty()) break;
            for (const TierJob& j : v) tiers_.report(j, true);
            r_.flushed += (int64_t)v.size();
            landed = true;
        }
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
        std::vector<TierJob> v;
        plan(32, &v);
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
        if (short_by > 0) r_.demoted_by_trim += pc_.trim(short_by);
    }

    const char* method_;
    int convs_, each_;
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
std::vector<int> returns_of(const char* pattern, int convs, int visits) {
    std::vector<int> v;
    Random rng{ 0x9e3779b97f4a7c15ull };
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
void compare(int gpu, int host, int convs, int each, int cycles, int* bad, const char* pattern = "carousel",
             int grow = 0, bool exclusive = false) {
    Random rng{ 0x2545f4914f6cdd1dull };
    std::vector<Step> schedule;
    const std::vector<int> back = returns_of(pattern, convs, (cycles - 1) * convs);
    std::vector<int> length((size_t)convs, 0);
    for (int i = 0; i < cycles * convs; ++i) {
        const int c = i < convs ? i : back[(size_t)(i - convs)];
        const int prev = length[(size_t)c];
        length[(size_t)c] = prev == 0 ? each : prev + grow;
        schedule.push_back({ true, c, length[(size_t)c], prev });
        schedule.push_back({ false, i, rng.between(4, 24), 0 });
    }
    std::printf("\ngpu %d entries (cache part %d after the scheduler's quarter), host %d, working set %d (%d x %d%s), "
                "%d cycles, returns %s\n", gpu, gpu - gpu / 4, host, convs * each, convs, each,
                grow ? (", +" + std::to_string(grow) + " a visit").c_str() : "", cycles, pattern);
    std::printf("%-14s %9s %9s %8s %6s %8s %7s %8s %8s %7s %8s %8s\n", "", "reused", "fresh", "whole", "failed",
                "to_host", "back", "hostlost", "flushed", "revoke", "heldback", "subtree");
    for (const bool belady : { false, true }) {
        const Oracle o = oracle(schedule, convs, each, gpu - gpu / 4, host, belady);
        std::printf("%-14s %9lld %9lld %3lld/%-4lld %6s %8s %7s %8lld %8s %7s %8s %8s\n", belady ? "oracle:belady" : "oracle:lru",
                    (long long)o.reused, (long long)o.fresh, (long long)o.whole, (long long)o.returns, "-",
                    belady ? "-" : std::to_string(o.copies).c_str(), belady ? "-" : std::to_string(o.restores).c_str(),
                    (long long)o.lost, "-", "-", "-", "-");
    }
    /* `exclusive`: the fill comparison (owner's question), with and without the exclusive switches. */
    std::vector<Variant> variants = exclusive ? std::vector<Variant>{ CopyAll, Bounded, Fill, FillExclusive }
                                              : std::vector<Variant>{ CopyAll, Bounded, EjectOnly, NoReenter, NoReserve };
    for (const Variant v : variants) {
        Carousel c(v, gpu, host, convs, each);
        if (!c.ok()) {
            std::fprintf(stderr, "%s: setup failed\n", kVariant[v]);
            ++*bad;
            return;
        }
        for (size_t i = 0; i < schedule.size(); ++i) c.run(schedule[i], i >= (size_t)(2 * convs));
        const Result r = c.result();
        std::printf("%-14s %9lld %9lld %3lld/%-4lld %6lld %8lld %7lld %8lld %8lld %7lld %8lld %8lld%s\n", kVariant[v],
                    (long long)r.reused, (long long)r.fresh, (long long)r.whole, (long long)r.returns, (long long)r.failed,
                    (long long)r.to_host, (long long)r.promoted, (long long)r.host_lost, (long long)r.flushed,
                    (long long)r.revoked, (long long)r.held_back, (long long)r.subtree,
                    r.broken ? "  INVARIANT BROKEN" : "");
        *bad += r.broken > 0;
        if (v == CopyAll)
            std::printf("  copy-all: %lld copies to host, %lld VRAM copies given up after (%lld of them by the reserve "
                        "trim), %lld entries lost\n", (long long)r.to_host, (long long)r.demoted,
                        (long long)r.demoted_by_trim, (long long)r.evicted);
    }
}

int main(int argc, char** argv) {
    int bad = 0;
    if (argc > 1 && std::strcmp(argv[1], "fill") == 0) {
        for (const int grow : { 0, 2 })
            for (const char* pattern : { "carousel", "zipf", "hot" })
                for (const int host : { 512, 1024, 2048 })
                    for (const auto& [convs, each] : { std::pair{ 16, 64 }, std::pair{ 22, 64 }, std::pair{ 30, 48 } })
                        compare(512, host, convs, each, 6, &bad, pattern, grow, true);
    } else if (argc > 5) {
        compare(std::atoi(argv[1]), std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]), std::atoi(argv[5]),
                &bad, argc > 6 ? argv[6] : "carousel", argc > 7 ? std::atoi(argv[7]) : 0,
                argc > 8 && std::strcmp(argv[8], "exclusive") == 0);
    } else {
        for (const int grow : { 0, 2 })
            for (const char* pattern : { "carousel", "zipf", "hot" })
                for (const int host : { 512, 1024, 2048 })
                    for (const auto& [convs, each] : { std::pair{ 16, 64 }, std::pair{ 22, 64 }, std::pair{ 30, 48 } })
                        compare(512, host, convs, each, 6, &bad, pattern, grow);
    }
    std::printf("\nreused/fresh: prompt tokens over returning visits (the first cycle fills); whole: visits reusing their "
                "entire previous history; failed: returns that were not admitted (not counted in reused/fresh); to_host/back: entries copied out / restored; hostlost: host "
                "entries given up (oracles: entries lost); flushed: copies a request waited for; heldback: copies a "
                "full host did not take (copy-all)\n");
    return bad ? 1 : 0;
}
