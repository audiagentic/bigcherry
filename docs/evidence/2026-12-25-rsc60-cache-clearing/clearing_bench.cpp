// The loss on qwen4-r9700-iq4r and the cost of clearing per chunk, with linear-state snapshots (RSC60). CPU only.
#include "mem/ckpt_store.h"
#include "mem/kv.h"
#include "mem/kvtier.h"
#include "mem/pools.h"
#include "mem/prefix.h"
#include "rad_internal.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
using namespace rad;
static constexpr int B = 4; static constexpr int32_t G = 1;
static double now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Rig {
    Pools pools; CheckpointStore ck; KVManager kv; PrefixCache pc; IdleTiers tiers; uint64_t next = 1;
    std::vector<double> step;
    bool init() {
        Config cfg; cfg.max_seqs = 8; cfg.prefix_cache = true; cfg.checkpoint_interval = 2048; cfg.checkpoint_slots = 96;
        cfg.host_pool_mib = 0; cfg.vram_weights_mib = 1; cfg.gpu_headroom_mib = 1; cfg.vram_kv_mib = 8;
        KVGroupInfo k; k.name = "full"; k.decl.kind = RAD_KV_FULL; k.decl.dtype = RAD_BF16; k.decl.n_head_kv = 1;
        k.decl.head_dim = 2; k.block_size = B; k.layers = { 0 };
        KVGroupInfo l; l.name = "gdn"; l.decl.kind = RAD_KV_LINEAR; l.decl.dtype = RAD_F32; l.decl.n_head_kv = 1;
        l.decl.state_dim[0] = 2; l.decl.state_dim[1] = 2; l.layers = { 1 };
        if (pools.configure(cfg, 0, &rad_malloc_allocator(), &rad_malloc_allocator()) < 0 ||
            kv.configure({ KVGroupInfo{}, k, l }, cfg, pools.kv()) < 0) return false;
        if (ck.open(kv.checkpoint_bytes(), kv.checkpoint_bytes() * 96) < 0) return false;
        kv.set_checkpoint_store(&ck, 0);
        if (pc.configure(cfg, &kv, 2048) < 0) return false;
        IdleTiers::Config c; c.entry_bytes = 64; c.host_cap_bytes = 0; c.block_tokens = B;
        if (tiers.configure(c) < 0) return false;
        pc.set_tiers(&tiers); return true;
    }
    // One prompt, prefilled in 2,048-token chunks with a snapshot after each; room is cleared 256 entries at a time.
    std::vector<int32_t> run(int64_t n) {
        std::vector<int32_t> t((size_t)n); for (int64_t i = 0; i < n; ++i) t[(size_t)i] = (int32_t)(next * 100003 + i);
        std::vector<BlockHash> hs; BlockHash p;
        for (int64_t b = 0; b + B <= n; b += B) hs.push_back(p = chain_block_hash(p, t.data() + b, B, nullptr, 0, b));
        const uint64_t id = next++; if (kv.add_sequence(id) < 0) { printf("no sequence\n"); exit(3); }
        for (int64_t at = 0; at < n;) {
            at = std::min<int64_t>(at + 2048, n); const double t0 = now();
            { const double q=now(); const auto d0=pc.stats().dead; pc.begin_step(); const double e=now()-q; if (e>20000) printf("    begin_step %.1f ms at %lld of %lld, dead +%lld\n", e/1000,(long long)at,(long long)n,(long long)(pc.stats().dead-d0)); }
            while (kv.ensure(id, at) < 0) if (const double q=now(); [&]{ const auto g=pc.trim(256); const double e=now()-q; if (e>20000) printf("    trim %.1f ms at %lld of %lld\n", e/1000,(long long)at,(long long)n); return g; }() <= 0) { printf("stuck at %lld\n", (long long)at); exit(4); }
            int32_t slot = -1; const int64_t pos = at / B * B;
            if (pc.reserve_checkpoint(id, pos, hs[(size_t)(pos / B - 1)], &slot) == RAD_OK) pc.commit_checkpoint(hs[(size_t)(pos / B - 1)]);
            step.push_back(now() - t0);
        }
        pc.insert(id, t, {}, { kv.block_table(id, G) }, n); kv.free_sequence(id);
        return t;
    }
    void ahead(const std::vector<int32_t>& t) {   // trim_prefix_cache today
        const int64_t T = kv.total_blocks(G), s = T / 4 - kv.free_blocks(G);
        if (s > 0) pc.trim_sparing(t, {}, (int64_t)t.size(), s);
    }
    void report(const char* w) { auto s = step; std::sort(s.begin(), s.end()); if (s.empty()) return;
        printf("  %-34s steps %4zu  median %8.1f us  p99 %8.1f us  max %8.1f us\n", w, s.size(), s[s.size()/2], s[s.size()*99/100], s.back()); step.clear(); }
};
int main() {
    for (int fix = 0; fix < 2; ++fix) {
        Rig r; if (!r.init()) return 2;
        printf("%s, pool %lld tokens\n", fix ? "no clearing ahead" : "today", (long long)r.kv.total_blocks(G) * B);
        auto w = r.run(6648); if (!fix) r.ahead(w);
        auto big = r.run(952872); if (!fix) r.ahead(big);
        r.step.clear();
        auto x = r.run(54148); if (!fix) r.ahead(x);
        r.report("54K prompt after the long one");
        for (int i = 0; i < 3; ++i) { const int64_t p = r.pc.lookup(big, {}).n_linear_tokens; if (i == 2) printf("  long conversation found again: %lld of 952872\n", (long long)p); }
        for (int i = 0; i < 8; ++i) { auto y = r.run(54148); if (!fix) r.ahead(y); }
        r.report("eight more 54K prompts");
        for (int i = 0; i < 6; ++i) { auto y = r.run(620000); if (!fix) r.ahead(y); }
        r.report("six 620K prompts");
        printf("  entries dropped: %lld\n", (long long)r.pc.stats().evictions);
    }
}
