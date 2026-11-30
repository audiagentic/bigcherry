/* cost_bench.cpp -- step-thread CPU cost of the host KV tier at about a million cache entries, card-free.
 *
 *   bc_kv_cache_cost_bench [method] [ticks]        method: copy-all (default) or bounded-writeback
 *
 * The cache is filled with deep chains (64 conversations of 8,192 entries) and wide trees (16 shared heads of 64
 * entries with 128 branches of 192 entries each), about 860,000 entries in a pool a little larger and a host tier half
 * its size. Each tick then does what the engine's step does around the tier: one conversation goes on by a turn of 16
 * entries (making room the way the engine does when the pool is full), the write-back plan and its landing, the
 * capacity pass, and a trim. Each phase is timed per tick, and heap allocations are counted.
 *
 * Built against the tree before prefix closure as well (no -DBC_BENCH_HEAD): the drop sink then erases at once and
 * nothing is settled, and only copy-all exists. */
#include "mem/kv.h"
#include "mem/kvtier.h"
#include "mem/pools.h"
#include "mem/prefix.h"
#include "rad_internal.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

static std::atomic<uint64_t> g_allocs{ 0 };
void* operator new(std::size_t n) {
    g_allocs.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

using namespace rad;

namespace {
constexpr int kBlock = 16;
constexpr int32_t G = 1;

std::vector<KVGroupInfo> groups() {
    KVGroupInfo k;
    k.name = "full";
    k.decl.kind = RAD_KV_FULL;
    k.decl.dtype = RAD_BF16;
    k.decl.n_head_kv = 1;
    k.decl.head_dim = 2;
    k.block_size = kBlock;
    k.layers = { 0 };
    return { KVGroupInfo{}, k };
}

struct Phase {
    const char* name;
    std::vector<double> us;
    std::vector<uint64_t> allocs;
    void add(double t, uint64_t a) { us.push_back(t); allocs.push_back(a); }
    void print() {
        if (us.empty()) return;
        std::vector<double> s = us;
        std::sort(s.begin(), s.end());
        std::vector<uint64_t> a = allocs;
        std::sort(a.begin(), a.end());
        std::printf("  %-14s median %9.1f us  p99 %9.1f us  max %9.1f us  allocs median %6llu max %8llu\n", name,
                    s[s.size() / 2], s[std::min(s.size() - 1, s.size() * 99 / 100)], s.back(),
                    (unsigned long long)a[a.size() / 2], (unsigned long long)a.back());
    }
};

template <class F> void timed(Phase& p, F&& f) {
    const uint64_t a0 = g_allocs.load(std::memory_order_relaxed);
    const auto t0 = std::chrono::steady_clock::now();
    f();
    const auto t1 = std::chrono::steady_clock::now();
    p.add(std::chrono::duration<double, std::micro>(t1 - t0).count(), g_allocs.load(std::memory_order_relaxed) - a0);
}

/* Conversation `c` up to `blocks` entries: tokens depend on (head, branch, position), so a longer prompt extends a
 * shorter one and branches share their head. */
std::vector<int32_t> tokens_of(int head, int branch, int head_blocks, int blocks) {
    std::vector<int32_t> t((size_t)blocks * kBlock);
    for (int i = 0; i < blocks * kBlock; ++i) {
        const int b = i / kBlock;
        t[(size_t)i] = b < head_blocks ? 1000000 * (head + 1) + i : 1000000 * (head + 1) + 7919 * (branch + 1) + i;
    }
    return t;
}
}  // namespace

int main(int argc, char** argv) {
    const char* method = argc > 1 ? argv[1] : "copy-all";
    const int ticks = argc > 2 ? std::atoi(argv[2]) : 400;
    struct Conv { int head, branch, head_blocks, blocks; };
    std::vector<Conv> convs;
    for (int c = 0; c < 64; ++c) convs.push_back({ c, 0, 8192, 8192 });                 /* deep */
    for (int h = 0; h < 16; ++h)
        for (int b = 0; b < 128; ++b) convs.push_back({ 1000 + h, b, 64, 64 + 192 });   /* wide */
    int64_t entries = 0;
    for (const Conv& c : convs) entries += c.blocks;
    entries -= 16 * 127 * 64;   /* shared heads counted once */

    Config cfg;
    cfg.max_seqs = 64;
    cfg.prefix_cache = true;
    cfg.checkpoint_interval = 0;
    cfg.checkpoint_slots = 0;
    cfg.host_pool_mib = 0;
    cfg.vram_weights_mib = 1;
    cfg.gpu_headroom_mib = 1;
    const int64_t block_bytes = 2 * 1 * 2 * 2 * kBlock;   /* k and v, one head of two bf16, 16 tokens, one layer */
    cfg.vram_kv_mib = (int64_t)((entries + entries / 16 + 4096) * block_bytes) / (1 << 20) + 1;
    Pools pools;
    KVManager kv;
    PrefixCache pc;
    IdleTiers tiers;
    if (pools.configure(cfg, 0, &rad_malloc_allocator(), &rad_malloc_allocator()) < 0 ||
        kv.configure(groups(), cfg, pools.kv()) < 0 || pc.configure(cfg, &kv, 0) < 0) {
        std::fprintf(stderr, "setup failed\n");
        return 2;
    }
    IdleTiers::Config c;
    c.entry_bytes = 64;
    c.host_cap_bytes = (entries / 2) * c.entry_bytes;
    c.block_tokens = kBlock;
#ifdef BC_BENCH_HEAD
    c.method = method;
#else
    if (std::strcmp(method, "copy-all") != 0) {
        std::fprintf(stderr, "this tree has copy-all only\n");
        return 2;
    }
#endif
    if (tiers.configure(c) < 0 || !tiers.host_on()) {
        std::fprintf(stderr, "tier setup failed\n");
        return 2;
    }
    pc.set_tiers(&tiers);
    tiers.set_drop_sink([&pc](const BlockHash& h) { pc.drop_offdevice(h); });
#ifdef BC_BENCH_HEAD
    const bool bounded = tiers.bounded();
#else
    const bool bounded = false;
#endif
    std::printf("method %s: %lld entries planned, pool %lld blocks, host %lld slots\n", method, (long long)entries,
                (long long)kv.total_blocks(G), (long long)tiers.arena().capacity());

    std::vector<TierJob> jobs;
    uint64_t next_id = 1;
    int64_t lost = 0;
    /* Make room as the engine's binding does: demote clean, land copies, demote again, then lose entries. */
    auto make_room = [&](int64_t n) {
        int64_t k = pc.trim(n);
        if (k >= n) return;
        for (int round = 0; round < 64; ++round) {
            jobs.clear();
#ifdef BC_BENCH_HEAD
            if (bounded) pc.plan_copies(256, &jobs);
            else tiers.plan_writeback(256, &jobs);
#else
            tiers.plan_writeback(256, &jobs);
#endif
            if (jobs.empty()) break;
            for (const TierJob& j : jobs) tiers.report(j, true);
        }
        k += pc.trim(n - k);
        if (k < n) {
            const int64_t before = pc.stats().evictions;
            pc.evict_lru(n - k);
            lost += pc.stats().evictions - before;   /* lost with no host copy, making room */
        }
    };
    auto publish = [&](const Conv& cv, int blocks) {
        const std::vector<int32_t> t = tokens_of(cv.head, cv.branch, cv.head_blocks, blocks);
        const uint64_t id = next_id++;
        if (kv.add_sequence(id) != RAD_OK) return;
        int st = kv.ensure(id, (int64_t)t.size());
        for (int tries = 0; st == RAD_E_FULL && tries < 64; ++tries) {
            make_room(64);
            st = kv.ensure(id, (int64_t)t.size());
        }
        const std::string label = cv.head < 64 ? "deep-" + std::to_string(cv.head) : std::string();
        if (st == RAD_OK) pc.insert(id, t, {}, { kv.block_table(id, G) }, (int64_t)t.size(), label);
        kv.free_sequence(id);
    };

    const auto f0 = std::chrono::steady_clock::now();
    for (const Conv& cv : convs) publish(cv, cv.blocks);
    std::printf("filled: %lld entries indexed, %lld resident, %.1f s\n", (long long)pc.size(),
                (long long)pc.resident(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - f0).count());

    Phase pub{ "publish+room" }, wb{ "write-back" }, cap{ "capacity" }, set{ "settle" }, trim{ "reserve trim" },
        evict{ "evict_lru(16)" }, rel{ "release" };
    std::vector<int64_t> cushion, free_blocks;
    int64_t trims = 0, trims_short = 0;
    uint64_t rng = 0x9e3779b97f4a7c15ull;
    auto below = [&](uint64_t n) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng % n; };
    for (int t = 0; t < ticks; ++t) {
        Conv& cv = convs[(size_t)below(convs.size())];
        cv.blocks += 16;
        timed(pub, [&] { publish(cv, cv.blocks); });
        timed(wb, [&] {
            jobs.clear();
#ifdef BC_BENCH_HEAD
            if (bounded) pc.plan_copies(256, &jobs);
            else tiers.plan_writeback(256, &jobs);
#else
            tiers.plan_writeback(256, &jobs);
#endif
            for (const TierJob& j : jobs) tiers.report(j, true);
        });
        timed(cap, [&] {
            if (!tiers.starved()) return;
            jobs.clear();
            tiers.plan(64, &jobs);
            for (const TierJob& j : jobs) tiers.report(j, true);
        });
        timed(set, [&] {
#ifdef BC_BENCH_HEAD
            pc.settle();
#endif
        });
#ifdef BC_BENCH_HEAD
        cushion.push_back(pc.cushion_target());
#endif
        free_blocks.push_back(kv.free_blocks(G));
        /* The scheduler's reserve trim (Scheduler::trim_prefix_cache): a quarter of the pool kept free. */
        timed(trim, [&] {
            const int64_t total = kv.total_blocks(G), reserve = total / 4;
#ifdef BC_BENCH_HEAD
            pc.note_reserve(G, reserve);
#endif
            const int64_t short_by = reserve - (total - kv.held_blocks(G));
            if (short_by <= 0) return;
            ++trims;
            const int64_t got = pc.trim(short_by);
            if (got < short_by) ++trims_short;
        });
        timed(evict, [&] { pc.evict_lru(16); });
    }
    /* Removing a whole deep conversation (a release), which is a subtree removal after closure. */
    int64_t released = 0;
    for (int k = 0; k < 8; ++k) {
        SessionRelease out;
        timed(rel, [&] { (void)pc.release_session("deep-" + std::to_string(k), 0, 0, &out); });
        released += out.entries;
    }
    std::printf("after %d ticks: %lld entries indexed, %lld resident, to_host %lld, host_drops %lld\n", ticks,
                (long long)pc.size(), (long long)pc.resident(), (long long)tiers.stats().to_host,
                (long long)tiers.stats().host_drops);
#ifdef BC_BENCH_HEAD
    std::printf("  evictions %lld (with an ancestor %lld, refused for a protected descendant %lld), demoted %lld\n",
                (long long)pc.stats().evictions, (long long)pc.stats().subtree, (long long)pc.stats().evict_blocked,
                (long long)pc.stats().drops);
#endif
    std::sort(free_blocks.begin(), free_blocks.end());
    std::sort(cushion.begin(), cushion.end());
    std::printf("  free blocks before the trim: median %lld, min %lld; cushion median %lld max %lld\n",
                (long long)free_blocks[free_blocks.size() / 2], (long long)free_blocks.front(),
                (long long)(cushion.empty() ? -1 : cushion[cushion.size() / 2]),
                (long long)(cushion.empty() ? -1 : cushion.back()));
    std::printf("  entries lost with no host copy while making room: %lld; reserve trims %lld, of them short %lld\n",
                (long long)lost, (long long)trims, (long long)trims_short);
    for (Phase* p : { &pub, &wb, &cap, &set, &trim, &evict }) p->print();
    std::printf("  release of a deep conversation, %lld entries over 8:\n", (long long)released);
    rel.print();
    return 0;
}
