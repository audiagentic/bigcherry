/* contract_test.cpp -- what the tier does with a method that answers wrongly. A scripted method is put in place of the
 * compiled one and asks for everything the mechanism must refuse: ids it was never given, one entry twice, more copies
 * than slots, drops nobody needs, the loss of an only copy where that is not allowed, a value that is no action, and an
 * exception in the middle of a plan. After every step each host slot has one owner and each record at most one job. */
#include "invariants.h"
#include "mem/kv.h"
#include "mem/kvtier.h"
#include "mem/pools.h"
#include "mem/prefix.h"
#include "rad_internal.h"

#include <cstdio>
#include <functional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int g_failed = 0, g_checks = 0;
const char* g_case = "";
#define CHECK(x)                                                                                  \
    do {                                                                                          \
        ++g_checks;                                                                               \
        if (!(x)) {                                                                               \
            ++g_failed;                                                                           \
            std::fprintf(stderr, "FAIL [%s] %s:%d %s\n", g_case, __FILE__, __LINE__, #x);         \
        }                                                                                         \
    } while (0)
}  // namespace

namespace kvc = bc::kv_cache;

namespace rad {
/* Slot ownership and one job per record (invariants.h), as test checks. */
void owners_of(const IdleTiers& t, const std::vector<TierJob>& out) {
    InvariantReport r;
    CacheMethodTestAccess::check_tier(t, out, &r);
    CHECK(r.clean());
    if (!r.clean()) std::fprintf(stderr, "  %s\n", r.first.c_str());
}
}  // namespace rad

using namespace rad;

namespace {
std::vector<kvc::Candidate> drain(kvc::Candidates* c) {
    std::vector<kvc::Candidate> v;
    kvc::Candidate x;
    while (c && c->next(&x)) v.push_back(x);
    return v;
}

struct Scripted final : kvc::CacheMethod {
    std::function<void(const kvc::WritebackRequest&, kvc::WritebackPlan&)> writeback;
    std::function<void(const kvc::ReclaimRequest&, kvc::ReclaimPlan&)> reclaim;
    kvc::WritebackStyle style = kvc::WritebackStyle::PublicationQueue;
    std::string_view name() const override { return "scripted"; }
    kvc::WritebackStyle writeback_style() const override { return style; }
    void plan_writeback(const kvc::WritebackRequest& q, kvc::WritebackPlan& p) override {
        if (writeback) writeback(q, p);
    }
    void plan_reclaim(const kvc::ReclaimRequest& q, kvc::ReclaimPlan& p) override {
        if (reclaim) reclaim(q, p);
    }
};

Scripted* script(IdleTiers& t) {
    auto m = std::make_unique<Scripted>();
    Scripted* p = m.get();
    CacheMethodTestAccess::set(t, std::move(m));
    return p;
}
void copy_all(IdleTiers& t) { CacheMethodTestAccess::set(t, kvc::make_copy_all()); }

constexpr int kBlock = 16;

BlockHash key_of(int i) {
    std::vector<int32_t> tokens(kBlock, 100 + i);
    return chain_block_hash(BlockHash{}, tokens.data(), kBlock, nullptr, 0, 0);
}

struct Tier {
    IdleTiers t;
    std::vector<TierJob> out;      /* planned, not reported */
    explicit Tier(int slots) {
        IdleTiers::Config c;
        c.host_cap_bytes = slots * 1024;
        c.entry_bytes = 1024;
        c.block_tokens = kBlock;
        CHECK(t.configure(c) == 0 && t.host_on() && t.arena().capacity() == slots);
    }
    void publish(int i, uint64_t at) { t.note_used(key_of(i), { i }, at); }
    std::vector<TierJob> copy(int64_t batch) {
        std::vector<TierJob> v;
        t.plan_writeback(batch, &v);
        out.insert(out.end(), v.begin(), v.end());
        owners();
        return v;
    }
    std::vector<TierJob> room(int budget) {
        std::vector<TierJob> v;
        t.plan(budget, &v);
        out.insert(out.end(), v.begin(), v.end());
        owners();
        return v;
    }
    void land() {
        while (!out.empty()) {
            const TierJob j = out.front();
            out.erase(out.begin());
            t.report(j, true);
            owners();
        }
    }
    void owners() { owners_of(t, out); }
    /* `i` in the host tier only. */
    void host_only(int i, uint64_t at) {
        publish(i, at);
        copy_all(t);
        CHECK(copy(1).size() == 1);
        land();
        t.drop_commit(key_of(i));
        owners();
    }
};

bool is(const std::vector<TierJob>& v, std::initializer_list<int> keys) {
    if (v.size() != keys.size()) return false;
    size_t i = 0;
    for (int k : keys)
        if (!(v[i++].key == key_of(k))) return false;
    return true;
}

/* Candidates the tier did not commit are still there, in publication order. */
void still_waiting(Tier& x, std::initializer_list<int> keys) {
    copy_all(x.t);
    CHECK(is(x.copy(64), keys));
}

void writeback_decisions() {
    g_case = "ids never yielded";
    {
        Tier x(4);
        for (int i = 0; i < 3; ++i) x.publish(i, 10 + i);
        script(x.t)->writeback = [](const auto&, auto& p) {
            p.copy = { 0, 1, 99 };
            p.retry = { 2 };
            p.hold = { 0, 7 };
        };
        CHECK(x.copy(8).empty());
        CHECK(x.t.stats().held_back == 0);
        still_waiting(x, { 0, 1, 2 });
    }
    g_case = "one id repeated";
    {
        Tier x(4);
        for (int i = 0; i < 3; ++i) x.publish(i, 10 + i);
        script(x.t)->writeback = [](const auto& q, auto& p) {
            drain(q.waiting);
            p.copy = { 0, 0, 0, 1 };
        };
        CHECK(is(x.copy(8), { 0, 1 }));
        still_waiting(x, { 2 });
    }
    g_case = "copy, retry and hold for one entry";
    {
        Tier x(4);
        for (int i = 0; i < 3; ++i) x.publish(i, 10 + i);
        script(x.t)->writeback = [](const auto& q, auto& p) {
            drain(q.waiting);
            p.copy = { 0 };
            p.retry = { 0, 1 };
            p.hold = { 0, 1, 2, 2 };
        };
        CHECK(is(x.copy(8), { 0 }));
        CHECK(x.t.stats().held_back == 1);
        still_waiting(x, { 1 });
    }
    g_case = "more candidates asked for than the batch";
    {
        Tier x(8);
        for (int i = 0; i < 5; ++i) x.publish(i, 10 + i);
        size_t seen = 0;
        script(x.t)->writeback = [&seen](const auto& q, auto&) {
            seen = drain(q.waiting).size() + drain(q.waiting).size();
        };
        CHECK(x.copy(2).empty());
        CHECK(seen == 2);
        still_waiting(x, { 0, 1, 2, 3, 4 });
    }
    g_case = "more copies than free slots";
    {
        Tier x(4);
        for (int i = 0; i < 6; ++i) x.publish(i, 10 + i);
        script(x.t)->writeback = [](const auto& q, auto& p) {
            for (const auto& c : drain(q.waiting)) p.copy.push_back(c.id);
        };
        CHECK(is(x.copy(16), { 0, 1, 2, 3 }));
        CHECK(x.t.arena().used_slots() == 4);
        x.land();
        CHECK(x.t.writeback_waiting() || x.t.stats().to_host == 4);
    }
    g_case = "forgotten and published again while waiting";
    {
        Tier x(8);
        x.publish(0, 10);
        x.publish(1, 11);
        x.t.forget(key_of(0));
        x.publish(0, 12);
        x.publish(2, 13);
        x.t.forget(key_of(0));
        x.publish(0, 14);
        std::vector<kvc::Candidate> got;
        script(x.t)->writeback = [&got](const auto& q, auto& p) {
            got = drain(q.waiting);
            for (const auto& c : got) p.copy.push_back(c.id);
        };
        const std::vector<TierJob> v = x.copy(8);
        CHECK(got.size() == 3);
        CHECK(v.size() == 3);
        x.land();
        CHECK(x.t.arena().used_slots() == 3);
        copy_all(x.t);
        CHECK(x.copy(8).empty());
    }
    g_case = "published again while its copy is out";
    {
        Tier x(8);
        x.publish(0, 10);
        copy_all(x.t);
        CHECK(is(x.copy(8), { 0 }));
        x.t.forget(key_of(0));
        x.publish(0, 11);
        x.publish(1, 12);
        CHECK(is(x.copy(8), { 1 }));       /* one job a record: 0 waits for its first to report */
        x.t.forget(key_of(0));             /* again, before that report */
        x.publish(0, 13);
        CHECK(x.copy(8).empty());
        x.land();
        still_waiting(x, { 0 });
        x.land();
        CHECK(x.t.arena().used_slots() == 2);
    }
    g_case = "forgotten while its copy is out";
    {
        Tier x(8);
        x.publish(0, 10);
        copy_all(x.t);
        CHECK(x.copy(8).size() == 1);
        x.t.forget(key_of(0));
        x.land();
        CHECK(x.t.arena().used_slots() == 0);
        CHECK(x.copy(8).empty());
    }
    g_case = "the method throws in the middle of a plan";
    {
        Tier x(8);
        for (int i = 0; i < 3; ++i) x.publish(i, 10 + i);
        x.t.forget(key_of(1));
        x.publish(1, 20);
        script(x.t)->writeback = [](const auto& q, auto& p) {
            for (const auto& c : drain(q.waiting)) p.copy.push_back(c.id);
            throw std::runtime_error("scripted");
        };
        bool threw = false;
        std::vector<TierJob> v;
        try {
            x.t.plan_writeback(8, &v);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw && v.empty());
        CHECK(x.t.writeback_waiting());
        x.owners();
        still_waiting(x, { 0, 2, 1 });
    }
}

void victims() {
    g_case = "victims nobody needs";
    {
        Tier x(2);
        x.host_only(0, 10);
        x.host_only(1, 11);
        script(x.t)->writeback = [](const auto& q, auto& p) {
            drain(q.host_only);
            p.victims = { 0, 1 };
        };
        CHECK(x.room(8).empty());
    }
    g_case = "a retry with a free slot is no demand";
    {
        Tier x(3);
        x.host_only(0, 10);
        x.publish(5, 50);
        Scripted* s = script(x.t);
        s->writeback = [](const auto& q, auto& p) {
            if (q.waiting) { drain(q.waiting); p.retry = { 0 }; return; }
            drain(q.host_only);
            p.victims = { 0 };
        };
        CHECK(x.copy(8).empty());
        CHECK(x.room(8).empty());
    }
    g_case = "more victims than refusals";
    {
        Tier x(3);
        for (int i = 0; i < 3; ++i) x.host_only(i, 10 + i);
        x.publish(5, 50);
        int64_t limit = -1;
        Scripted* s = script(x.t);
        s->writeback = [&limit](const auto& q, auto& p) {
            if (q.waiting) { drain(q.waiting); p.retry = { 0, 0, 9 }; return; }
            limit = q.victim_limit;
            drain(q.host_only);
            p.victims = { 99, 0, 0, 1, 2 };
        };
        CHECK(x.copy(8).empty());
        CHECK(is(x.room(8), { 0 }));
        CHECK(limit == 1);
        CHECK(x.room(8).empty());          /* the demand was served */
    }
    g_case = "a victim worth more than what it makes room for";
    {
        Tier x(2);
        x.host_only(0, 10);
        x.host_only(1, 90);
        x.publish(5, 50);
        x.publish(6, 5);
        Scripted* s = script(x.t);
        s->writeback = [](const auto& q, auto& p) {
            if (q.waiting) { drain(q.waiting); p.retry = { 0, 1 }; return; }
            drain(q.host_only);
            p.victims = { 1, 0, 1 };       /* 90 for 50: no; 10 for 50: yes; 90 for 5: no */
        };
        CHECK(x.copy(8).empty());
        CHECK(is(x.room(8), { 0 }));
    }
    g_case = "the budget bounds the victims";
    {
        Tier x(3);
        for (int i = 0; i < 3; ++i) x.host_only(i, 10 + i);
        for (int i = 5; i < 8; ++i) x.publish(i, 50 + i);
        Scripted* s = script(x.t);
        s->writeback = [](const auto& q, auto& p) {
            if (q.waiting) {
                for (const auto& c : drain(q.waiting)) p.retry.push_back(c.id);
                return;
            }
            for (const auto& c : drain(q.host_only)) p.victims.push_back(c.id);
        };
        CHECK(x.copy(8).empty());
        CHECK(is(x.room(2), { 0, 1 }));
    }
}

/* ------------------------------------------------------------------ reclaim */

std::vector<KVGroupInfo> groups() {
    KVGroupInfo k;
    k.name = "full";
    k.decl.kind = RAD_KV_FULL;
    k.decl.dtype = RAD_BF16;
    k.decl.n_head_kv = 2;
    k.decl.head_dim = 8;
    k.block_size = kBlock;
    k.layers = {0, 1};
    return {KVGroupInfo{}, k};
}

struct Cache {
    Config cfg;
    Pools pools;
    KVManager kv;
    PrefixCache pc;
    IdleTiers tiers;
    uint64_t next_id = 1;

    explicit Cache(bool tiered, int slots = 64, const char* method = "") {
        cfg.vram_weights_mib = 1;
        cfg.vram_kv_mib = 1;
        cfg.gpu_headroom_mib = 1;
        cfg.host_pool_mib = 0;
        cfg.max_seqs = 16;
        cfg.checkpoint_interval = 64;
        cfg.checkpoint_slots = 0;
        cfg.prefix_cache = true;
        CHECK(pools.configure(cfg, 0, &rad_malloc_allocator(), &rad_malloc_allocator()) >= 0);
        CHECK(kv.configure(groups(), cfg, pools.kv()) >= 0);
        CHECK(pc.configure(cfg, &kv, cfg.checkpoint_interval) >= 0);
        if (!tiered) return;
        IdleTiers::Config c;
        c.host_cap_bytes = (int64_t)slots * 1024;
        c.entry_bytes = 1024;
        c.block_tokens = kBlock;
        c.method = method;
        CHECK(tiers.configure(c) >= 0 && tiers.host_on());
        pc.set_tiers(&tiers);
        tiers.set_drop_sink([this](const BlockHash& h) { pc.drop_offdevice(h); });
    }
    static std::vector<int32_t> prompt(int family, int blocks) {
        std::vector<int32_t> tokens;
        for (int i = 0; i < blocks * kBlock; ++i) tokens.push_back(1000 * (family + 1) + i);
        return tokens;
    }
    static std::vector<BlockHash> keys(int family, int blocks) {
        const std::vector<int32_t> tokens = prompt(family, blocks);
        std::vector<BlockHash> v;
        BlockHash parent;
        for (int b = 0; b < blocks; ++b) {
            parent = chain_block_hash(parent, tokens.data() + b * kBlock, kBlock, nullptr, 0, b * kBlock);
            v.push_back(parent);
        }
        return v;
    }
    static std::vector<BlockHash> chain(const std::vector<int32_t>& tokens) {
        std::vector<BlockHash> v;
        BlockHash parent;
        for (size_t b = 0; (b + 1) * kBlock <= tokens.size(); ++b) {
            parent = chain_block_hash(parent, tokens.data() + b * kBlock, kBlock, nullptr, 0, (int64_t)b * kBlock);
            v.push_back(parent);
        }
        return v;
    }
    /* One conversation of `blocks` entries, published and over. */
    void publish(int family, int blocks) { publish_tokens(prompt(family, blocks)); }
    void publish_tokens(const std::vector<int32_t>& tokens) {
        const uint64_t id = next_id++;
        CHECK(kv.add_sequence(id) == RAD_OK);
        CHECK(kv.ensure(id, (int64_t)tokens.size()) == RAD_OK);
        pc.insert(id, tokens, {}, { kv.block_table(id, 1) }, (int64_t)tokens.size());
        kv.free_sequence(id);
    }
    /* A bounded plan, its jobs landed. */
    std::vector<TierJob> plan_and_land(int64_t batch) {
        std::vector<TierJob> v;
        pc.plan_copies(batch, &v);
        CacheMethodTestAccess::check_tier(tiers, v, &report);
        for (const TierJob& j : v) tiers.report(j, true);
        return v;
    }
    InvariantReport report;
    /* Every waiting entry gets its host copy. */
    void copy_to_host() {
        copy_all(tiers);
        std::vector<TierJob> v;
        tiers.plan_writeback(64, &v);
        for (const TierJob& j : v) tiers.report(j, true);
        owners_of(tiers, {});
    }
};

/* Every candidate, with one action, each twice and after an id never yielded. */
std::function<void(const kvc::ReclaimRequest&, kvc::ReclaimPlan&)> all(kvc::ReclaimAction a, size_t* seen = nullptr) {
    return [a, seen](const kvc::ReclaimRequest& q, kvc::ReclaimPlan& p) {
        p.take.push_back({ 1000000, a });
        const std::vector<kvc::Candidate> got = drain(q.resident);
        if (seen) *seen = got.size();
        for (const auto& c : got) {
            p.take.push_back({ c.id, a });
            p.take.push_back({ c.id, a });
        }
    };
}

/* The candidate of this depth used least recently, evicted; nothing else. */
std::function<void(const kvc::ReclaimRequest&, kvc::ReclaimPlan&)> evict_at(int64_t depth) {
    return [depth](const kvc::ReclaimRequest& q, kvc::ReclaimPlan& p) {
        const kvc::Candidate* pick = nullptr;
        const std::vector<kvc::Candidate> got = drain(q.resident);
        for (const auto& c : got)
            if (c.value.depth == depth && (!pick || c.value.used_ns < pick->value.used_ns)) pick = &c;
        if (pick) p.take.push_back({ pick->id, kvc::ReclaimAction::Evict });
    };
}

void invariants(const Cache& x) {
    const InvariantReport r = CacheMethodTestAccess::check(x.tiers, x.pc, {});
    CHECK(r.clean());
    if (!r.clean()) std::fprintf(stderr, "  %s\n", r.first.c_str());
}

void closure() {
    /* Two conversations sharing their first two blocks. */
    const std::vector<int32_t> a = Cache::prompt(0, 4);
    std::vector<int32_t> b = a;
    for (size_t i = 2 * kBlock; i < b.size(); ++i) b[i] += 7;
    g_case = "an evicted inner entry takes its subtree; the other branch stays";
    {
        Cache x(true);
        x.publish_tokens(a);
        x.publish_tokens(b);
        CHECK(x.pc.size() == 6);
        script(x.tiers)->reclaim = evict_at(2);        /* a's third block: a's end goes with it */
        CHECK(x.pc.evict_lru(1) == 2);                 /* progress is what left VRAM */
        CHECK(x.pc.size() == 4 && x.pc.stats().subtree == 1);
        CHECK(x.pc.lookup(b, {}).n_attn_tokens == 3 * kBlock);
        CHECK(!x.pc.indexed(Cache::chain(a)[3]));
        invariants(x);
    }
    g_case = "a held descendant keeps its ancestor";
    {
        Cache x(true);
        x.publish_tokens(a);
        x.publish_tokens(b);
        x.pc.hold(7, b, {});
        script(x.tiers)->reclaim = evict_at(1);        /* the shared block: both branches hang from it */
        CHECK(x.pc.evict_lru(1) == 0);
        CHECK(x.pc.stats().evict_blocked == 1 && x.pc.size() == 6);
        x.pc.release(7);
        CHECK(x.pc.evict_lru(1) == 5);
        CHECK(x.pc.size() == 1);
        invariants(x);
    }
    g_case = "a restore whose ancestor fails and descendants land";
    {
        Cache x(true);
        x.publish(0, 4);
        x.copy_to_host();
        CHECK(x.pc.trim(8) == 4 && x.pc.resident() == 0);
        const std::vector<BlockHash> hs = Cache::keys(0, 4);
        std::vector<TierJob> jobs(4);
        for (size_t i = 0; i < 4; ++i) CHECK(x.tiers.plan_promote(hs[i], &jobs[i]));
        std::vector<int32_t> ids;
        CHECK(x.kv.reserve_blocks(1, 4, &ids) == 4);
        const int64_t free_before = x.kv.free_blocks(1) + 4;
        for (size_t i = 0; i < 4; ++i) {
            TierJob& j = jobs[i];
            j.started = true;
            j.blocks = { ids[i] };
            const bool ok = i != 1;                     /* the second block's copy fails */
            if (!ok) {
                x.kv.release_block(1, ids[i]);
                j.blocks.clear();
            }
            x.tiers.report(j, ok, rad_mono_ns());
            if (ok) CHECK(x.pc.rebind(j.key, j.blocks) == RAD_OK);
        }
        CHECK(x.pc.unsettled() == 1);
        CHECK(x.pc.settle() == 3);                     /* the failed one and the two after it */
        CHECK(x.pc.size() == 1 && x.pc.resident() == 1);
        CHECK(x.kv.free_blocks(1) == free_before - 1); /* each block back once: only the first is held */
        invariants(x);
    }
}

/* A long-lived sequence holds blocks until the clean cushion is exactly `entries` (free blocks short of the
 * allocator's buffer by that many; one block an entry here). */
void pressure(Cache& x, int64_t entries) {
    const int64_t take = x.kv.free_blocks(1) - (x.kv.buffer_blocks(1) - entries);
    CHECK(take > 0);
    CHECK(x.kv.add_sequence(1u << 30) == RAD_OK);
    CHECK(x.kv.ensure(1u << 30, take * kBlock) == RAD_OK);
    CHECK(x.pc.cushion_target() == entries);
}

bool keyed(const std::vector<TierJob>& v, std::initializer_list<BlockHash> keys) {
    if (v.size() != keys.size()) return false;
    size_t i = 0;
    for (const BlockHash& k : keys)
        if (!(v[i++].key == k)) return false;
    return true;
}

void bounded_writeback() {
    const std::vector<BlockHash> f0 = Cache::keys(0, 4), f1 = Cache::keys(1, 4);
    g_case = "bounded: copies go into spare room, most valuable first";
    {
        Cache x(true, 8, "bounded-writeback");
        x.publish(0, 4);
        x.publish(1, 4);
        CHECK(keyed(x.plan_and_land(2), { f1[0], f1[1] }));   /* the newer conversation, its start first */
        invariants(x);
    }
    g_case = "bounded: a full host stops speculative copies and drops nothing; then a fixed point";
    {
        Cache x(true, 4, "bounded-writeback");
        x.publish(0, 4);
        CHECK(x.plan_and_land(8).size() == 4);
        x.publish(1, 4);
        CHECK(x.plan_and_land(8).empty());
        CHECK(x.tiers.stats().revoked == 0 && x.tiers.stats().host_drops == 0);
        const uint64_t gen = x.tiers.change_gen();
        CHECK(x.plan_and_land(8).empty() && x.tiers.change_gen() == gen);   /* nothing changed: nothing planned */
        CHECK(x.plan_and_land(8).empty() && x.tiers.change_gen() == gen);
        invariants(x);
    }
    g_case = "bounded: what must leave VRAM takes a replica's slot when the host is full";
    {
        Cache x(true, 4, "bounded-writeback");
        x.publish(0, 4);
        x.publish(1, 4);
        CHECK(keyed(x.plan_and_land(4), { f1[0], f1[1], f1[2], f1[3] }));
        pressure(x, 2);                                /* f0[3] and f0[2] leave VRAM next, with no host copy */
        const std::vector<TierJob> v = x.plan_and_land(8);
        CHECK(keyed(v, { f0[3], f0[2] }));             /* for the two least valuable replicas */
        CHECK(x.tiers.stats().revoked == 2);
        CHECK(x.pc.trim(2) == 2);                      /* and they leave without loss */
        g_case = "bounded: a revoked entry is not copied again into spare room";
        SessionRelease out;
        CHECK(x.pc.release_session(std::string(), 1, 0, &out) == RAD_OK);   /* f0 goes: two slots free */
        CHECK(x.tiers.free_slots() == 2);
        CHECK(x.plan_and_land(8).empty());             /* f1[3], f1[2] were revoked: not copied again for room */
        invariants(x);
        CHECK(x.report.clean());
    }
    g_case = "bounded: a host leaf goes only for an entry worth more";
    {
        Cache x(true, 2, "bounded-writeback");
        x.publish(0, 2);
        CHECK(x.plan_and_land(8).size() == 2);
        CHECK(x.pc.trim(2) == 2);                      /* f0 is host-only now, and older */
        x.publish(1, 2);
        x.pc.begin_demand(kvc::ReclaimReason::Allocation);   /* as PCBinding::evict does */
        CHECK(x.pc.trim(1) == 0);
        CHECK(keyed(x.plan_and_land(8), { f1[1] }));
        x.pc.end_demand();
        CHECK(x.tiers.stats().leaf_drops == 1);
        CHECK(!x.pc.indexed(f0[1]) && x.pc.indexed(f0[0]));   /* the leaf went, its parent stayed */
        invariants(x);
    }
    g_case = "bounded: a refusal is a straggler; capacity readmits it";
    {
        Cache x(true, 2, "bounded-writeback");
        x.publish(1, 2);                               /* older */
        x.publish(0, 2);                               /* newer: its copies take the host */
        CHECK(keyed(x.plan_and_land(8), { f0[0], f0[1] }));
        x.pc.begin_demand(kvc::ReclaimReason::Allocation);
        CHECK(x.pc.trim(3) == 2);                      /* f0 demoted; f1 short by one */
        CHECK(x.plan_and_land(8).empty());             /* the only leaf is worth more: refused */
        CHECK(x.tiers.no_copy_coming(f1[1]));
        CHECK(!x.tiers.no_copy_coming(f1[0]));         /* outside the demand: still waiting, not refused */
        x.pc.end_demand();
        CHECK(!x.tiers.no_copy_coming(f1[1]));         /* the demand it was refused for has ended */
        SessionRelease out;
        CHECK(x.pc.release_session(std::string(), 2, 0, &out) == RAD_OK);   /* f0 goes: two free slots */
        CHECK(!x.tiers.no_copy_coming(f1[1]));         /* the refusal is outdated: not a straggler any more */
        CHECK(x.plan_and_land(8).size() == 2);
        invariants(x);
    }
    g_case = "bounded: the mechanism refuses what a method may not do";
    {
        Cache x(true, 4, "bounded-writeback");
        x.publish(0, 4);
        x.publish(1, 4);
        CHECK(x.plan_and_land(4).size() == 4);         /* f1 replicas, host full */
        pressure(x, 2);
        Scripted* s = script(x.tiers);
        s->style = kvc::WritebackStyle::Bounded;
        std::vector<kvc::Candidate> cushion, replicas;
        s->writeback = [&](const kvc::WritebackRequest& q, kvc::WritebackPlan& p) {
            cushion = drain(q.cushion);
            replicas = drain(q.replicas);
            CHECK(cushion.size() == 2 && replicas.size() == 4);
            const uint32_t c0 = cushion[0].id, c1 = cushion[1].id, r0 = replicas[0].id, r1 = replicas[1].id;
            p.copy = { r0, 999 };                      /* a replica is not a copy candidate; an id never yielded */
            p.exchange = { { c0, c1 },                 /* a cushion member is no victim */
                           { r0, r0 },                 /* itself */
                           { 999, c0 },
                           { r0, 999 },
                           { r1, c0 },                 /* valid */
                           { r1, c1 },                 /* the same victim again */
                           { replicas[2].id, c0 } };   /* the same candidate again */
            p.refuse = { r0, 999 };
            p.defer = { c1 };
        };
        std::vector<TierJob> v;
        x.pc.plan_copies(8, &v);
        CHECK(keyed(v, { f0[3] }));
        CHECK(x.tiers.stats().revoked == 1);
        CHECK(!x.tiers.no_copy_coming(f0[2]));         /* deferred: still a candidate, not a straggler */
        owners_of(x.tiers, v);
        for (const TierJob& j : v) x.tiers.report(j, true);
        g_case = "bounded: a method that throws changes nothing";
        x.tiers.mark_dirty();
        s->writeback = [](const kvc::WritebackRequest& q, kvc::WritebackPlan& p) {
            for (const auto& c : drain(q.cushion)) p.copy.push_back(c.id);
            drain(q.speculative);
            drain(q.host_leaves);
            throw std::runtime_error("scripted");
        };
        bool threw = false;
        v.clear();
        try {
            x.pc.plan_copies(8, &v);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw && v.empty());
        CHECK(x.tiers.stats().revoked == 1);
        invariants(x);
    }
}

void owner_names() {
    g_case = "the test-only owner methods select their mechanism switches";
    {
        Cache x(true, 8, "bounded-writeback:owner-1xres");
        CHECK(CacheMethodTestAccess::owner_of(x.pc) && CacheMethodTestAccess::reserve_k_of(x.pc) == 1);
        CHECK(!CacheMethodTestAccess::stable_of(x.pc) && CacheMethodTestAccess::exclusive_of(x.tiers));
        x.publish(0, 4);
        x.plan_and_land(8);
        invariants(x);
    }
    {
        Cache x(true, 8, "bounded-writeback:owner-stable");
        CHECK(CacheMethodTestAccess::owner_of(x.pc) && CacheMethodTestAccess::stable_of(x.pc));
        CHECK(CacheMethodTestAccess::reserve_k_of(x.pc) == 0 && CacheMethodTestAccess::exclusive_of(x.tiers));
    }
    {
        Cache x(true, 8, "bounded-writeback");
        CHECK(!CacheMethodTestAccess::owner_of(x.pc) && !CacheMethodTestAccess::exclusive_of(x.tiers));
    }
}

void review2_fixes() {
    const std::vector<BlockHash> f0 = Cache::keys(0, 2), f1 = Cache::keys(1, 2);
    g_case = "bounded: a refusal the facts do not support only defers";
    {
        Cache x(true, 4, "bounded-writeback");
        x.publish(0, 2);                               /* free slots, nothing copied */
        Scripted* s = script(x.tiers);
        s->style = kvc::WritebackStyle::Bounded;
        s->writeback = [](const kvc::WritebackRequest& q, kvc::WritebackPlan& p) {
            for (const auto& c : drain(q.speculative)) p.refuse.push_back(c.id);
        };
        std::vector<TierJob> v;
        x.pc.plan_copies(8, &v);
        CHECK(v.empty());
        CHECK(!x.tiers.no_copy_coming(f0[0]) && !x.tiers.no_copy_coming(f0[1]));   /* deferred: no straggler */
        invariants(x);
    }
    g_case = "bounded: a restore's demand destroys no host-only data";
    {
        Cache x(true, 2, "bounded-writeback");
        x.publish(0, 2);
        CHECK(x.plan_and_land(8).size() == 2);
        CHECK(x.pc.trim(2) == 2);                      /* f0 host-only, older: a leaf worth less */
        x.publish(1, 2);
        x.pc.begin_demand(kvc::ReclaimReason::Restore);
        CHECK(x.pc.trim_for(Cache::prompt(9, 4), {}, 1) == 0);   /* room for another chain: f1 is short */
        CHECK(x.plan_and_land(8).empty());
        CHECK(x.tiers.stats().leaf_drops == 0 && x.pc.indexed(f0[1]));
        x.pc.end_demand();
        invariants(x);
    }
    g_case = "bounded: a hit is a change a plan depends on";
    {
        Cache x(true, 4, "bounded-writeback");
        x.publish(0, 2);
        CHECK(x.plan_and_land(8).size() == 2);
        const uint64_t gen = x.tiers.change_gen();
        x.pc.lookup(Cache::prompt(0, 2), {});
        CHECK(x.tiers.change_gen() != gen);
    }
}

void review_fixes() {
    const std::vector<BlockHash> a = Cache::keys(0, 4);
    g_case = "a held host-only descendant keeps its ancestor";
    {
        Cache x(true);
        x.publish(0, 4);
        x.copy_to_host();
        CHECK(x.pc.trim(2) == 2);                      /* a[3] and a[2] are host-only now */
        x.pc.hold(7, Cache::prompt(0, 4), {});         /* a waiting request holds a[0..2], a[2] off the card */
        x.pc.release(7);                               /* ... and still: */
        x.pc.hold(8, Cache::prompt(0, 4), {});
        script(x.tiers)->reclaim = evict_at(1);
        CHECK(x.pc.evict_lru(1) == 0);
        CHECK(x.pc.stats().evict_blocked == 1 && x.pc.indexed(a[2]));
        x.pc.release(8);
        CHECK(x.pc.evict_lru(1) == 1);                 /* a[1] in VRAM; a[2], a[3] go with it from the host */
        CHECK(!x.pc.indexed(a[2]) && !x.pc.indexed(a[3]) && x.pc.indexed(a[0]));
        invariants(x);
    }
    g_case = "a failed rebind leaves the index with its subtree";
    {
        Cache x(true);
        x.publish(0, 4);
        x.copy_to_host();
        CHECK(x.pc.trim(8) == 4);
        std::vector<TierJob> jobs(4);
        for (size_t i = 0; i < 4; ++i) CHECK(x.tiers.plan_promote(a[i], &jobs[i]));
        std::vector<int32_t> ids;
        CHECK(x.kv.reserve_blocks(1, 4, &ids) == 4);
        const int64_t free_before = x.kv.free_blocks(1) + 4;
        for (size_t i = 0; i < 4; ++i) {
            jobs[i].started = true;
            jobs[i].blocks = { ids[i] };
            x.tiers.report(jobs[i], true, rad_mono_ns());
        }
        for (size_t i = 0; i < 4; ++i) {
            /* The second's rebind fails (a shape the cache refuses): as the engine does, its reservation goes
             * back and the entry is abandoned. */
            const int rb = x.pc.rebind(a[i], i == 1 ? std::vector<int32_t>{} : jobs[i].blocks);
            if (rb != RAD_OK) {
                CHECK(i == 1);
                x.kv.release_block(1, ids[i]);
                x.pc.abandon(a[i]);
            }
        }
        CHECK(x.pc.settle() == 3);
        CHECK(x.pc.size() == 1 && x.pc.resident() == 1);
        CHECK(x.kv.free_blocks(1) == free_before - 1); /* a[2], a[3] rebound, then released once by the cache */
        invariants(x);
    }
    g_case = "a write-back's source blocks are kept until it reports";
    for (const bool by_clear : { false, true }) {
        Cache x(true);
        x.publish(0, 4);
        std::vector<TierJob> out;
        copy_all(x.tiers);
        x.tiers.plan_writeback(1, &out);               /* a[0]'s copy is out */
        CHECK(out.size() == 1 && out[0].key == a[0]);
        const int64_t free0 = x.kv.free_blocks(1);
        if (by_clear) {
            x.pc.clear();
        } else {
            script(x.tiers)->reclaim = evict_at(0);    /* the root: the whole chain goes */
            CHECK(x.pc.evict_lru(4) == 4);
        }
        CHECK(x.pc.size() == 0);
        CHECK(x.kv.free_blocks(1) == free0 + 3);       /* a[0]'s block is still read by the copy */
        CHECK(x.pc.quarantined() == 1);
        x.tiers.report(out[0], true);                  /* the copy reports (every rank): now it goes back */
        CHECK(x.kv.free_blocks(1) == free0 + 4);
        CHECK(x.pc.quarantined() == 0);
        owners_of(x.tiers, {});
    }
}

void reclaim_decisions() {
    const auto kBad = static_cast<kvc::ReclaimAction>(7);
    g_case = "no action that loses or demotes without leave";
    {
        Cache x(true);
        x.publish(0, 6);
        CHECK(x.pc.size() == 6 && x.pc.resident() == 6);
        Scripted* s = script(x.tiers);
        size_t seen = 0;
        s->reclaim = all(kvc::ReclaimAction::Evict, &seen);
        CHECK(x.pc.trim(8) == 0);          /* with a host tier a trim may not lose an only copy */
        CHECK(seen == 6);
        s->reclaim = all(kvc::ReclaimAction::Demote);
        CHECK(x.pc.trim(8) == 0);          /* no host copy has landed: nothing is clean */
        CHECK(x.pc.evict_lru(8) == 0);
        CHECK(x.pc.drop_clean(0) == 0);
        s->reclaim = all(kBad);
        CHECK(x.pc.evict_lru(8) == 0);     /* may evict, but this is no action */
        CHECK(x.pc.trim(8) == 0);
        CHECK(x.pc.size() == 6 && x.pc.resident() == 6 && x.pc.stats().evictions == 0 && x.pc.stats().drops == 0);
    }
    g_case = "one decision a candidate, no more than asked for";
    {
        Cache x(true);
        x.publish(0, 6);
        x.copy_to_host();
        Scripted* s = script(x.tiers);
        s->reclaim = all(kvc::ReclaimAction::Demote);
        CHECK(x.pc.trim(2) == 2);
        CHECK(x.pc.resident() == 4 && x.pc.stats().drops == 2);
        CHECK(x.pc.trim(100) == 4);
        CHECK(x.pc.resident() == 0 && x.pc.size() == 6 && x.pc.stats().evictions == 0);
        owners_of(x.tiers, {});
    }
    g_case = "eviction where the request allows it";
    {
        Cache x(true);
        x.publish(0, 4);
        script(x.tiers)->reclaim = all(kvc::ReclaimAction::Evict);
        CHECK(x.pc.evict_lru(3) == 3);
        CHECK(x.pc.size() == 1 && x.pc.stats().evictions == 3);
        owners_of(x.tiers, {});
    }
    g_case = "clean when offered, not when applied";
    {
        Cache x(true);
        x.publish(0, 3);
        x.copy_to_host();
        script(x.tiers)->reclaim = [&x](const auto& q, auto& p) {
            for (const auto& c : drain(q.resident)) {
                CHECK(c.clean);
                p.take.push_back({ c.id, kvc::ReclaimAction::Demote });
            }
            for (const BlockHash& h : Cache::keys(0, 3)) x.tiers.forget(h);
        };
        CHECK(x.pc.trim(8) == 0);
        CHECK(x.pc.resident() == 3 && x.pc.stats().drops == 0);
    }
    /* The loan's method asks for no candidate, one, one that it takes, all of them, or throws: every entry it
     * left is offered again once a sequence frees blocks. */
    enum Loan { AsksNone, AsksOne, TakesOne, DeclinesAll, Throws };
    static const char* kLoan[] = { "the loan's method asks for nothing", "the loan's method stops after one",
                                   "the loan's method takes one and stops", "the loan's method declines them all",
                                   "the loan's method throws" };
    for (const Loan how : { AsksNone, AsksOne, TakesOne, DeclinesAll, Throws }) {
        g_case = kLoan[how];
        Cache x(true);
        x.publish(0, 4);
        x.copy_to_host();
        script(x.tiers)->reclaim = [how](const auto& q, auto& p) {
            kvc::Candidate c;
            if (how == AsksNone) return;
            if (how == AsksOne || how == TakesOne) {
                CHECK(q.resident->next(&c));
                if (how == TakesOne) p.take.push_back({ c.id, kvc::ReclaimAction::Demote });
                return;
            }
            drain(q.resident);
            if (how == Throws) throw std::runtime_error("scripted");
        };
        const int64_t taken = how == TakesOne ? 1 : 0;
        bool threw = false;
        try {
            CHECK(x.pc.drop_clean(0) == taken);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw == (how == Throws) && x.pc.resident() == 4 - taken);
        copy_all(x.tiers);
        x.publish(1, 1);                   /* a sequence frees blocks: the loan asks again */
        CHECK(x.pc.drop_clean(0) == 4 - taken);
        owners_of(x.tiers, {});
    }
    g_case = "no host tier";
    {
        Cache x(false);
        x.publish(0, 4);
        auto m = std::make_unique<Scripted>();
        Scripted* s = m.get();
        CacheMethodTestAccess::set(x.pc, std::move(m));
        s->reclaim = all(kvc::ReclaimAction::Demote);
        CHECK(x.pc.trim(8) == 0);          /* nowhere to demote to */
        s->reclaim = all(kBad);
        CHECK(x.pc.evict_lru(8) == 0);
        s->reclaim = all(kvc::ReclaimAction::Evict);
        CHECK(x.pc.evict_lru(8) == 4);
        CHECK(x.pc.size() == 0);
    }
}
}  // namespace

int main() {
    writeback_decisions();
    victims();
    reclaim_decisions();
    closure();
    bounded_writeback();
    review_fixes();
    review2_fixes();
    owner_names();
    std::printf("%d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
