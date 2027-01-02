// Host-only check of the engine's actual plan, inverse and carve.
#include "mem/kv.h"
#include "mem/pools.h"
#include <cstdio>
#include <vector>

using namespace rad;

#define REQUIRE(cond) do { if (!(cond)) { std::fprintf(stderr, "failed: %s\n", #cond); return 1; } } while (0)

int main() {
    constexpr int64_t mib = 1 << 20;
    Config cfg;
    cfg.max_seqs = 8;
    cfg.max_tok = 1024;
    cfg.max_ctx = 1 << 20;
    cfg.vram_weights_mib = cfg.gpu_headroom_mib = 1;
    cfg.host_pool_mib = cfg.checkpoint_slots = 0;
    cfg.vram_kv_mib = 32;
    std::vector<KVGroupInfo> groups(3);
    for (int i : {1, 2}) {
        auto& g = groups[i];
        g.name = i == 1 ? "long" : "window";
        g.decl.kind = i == 1 ? RAD_KV_FULL : RAD_KV_WINDOW;
        g.decl.window = i == 1 ? 0 : 512;
        g.decl.n_head_kv = 2;
        g.decl.head_dim = 64;
        g.decl.dtype = RAD_BF16;
        g.block_size = 16;
        g.layers = {i - 1};
    }
    Pools a, b;
    KVManager owner, peer;
    REQUIRE(owner.plan_groups(groups, cfg) == RAD_OK);
    groups[1].zero = true;
    REQUIRE(peer.plan_groups(groups, cfg) == RAD_OK);
    const auto tokens = owner.paged_tokens(cfg.vram_kv_mib * mib);
    REQUIRE(tokens > 8192 && tokens != KVManager::kUnboundedTokens);
    const auto need = peer.pool_mib_for_tokens(cfg.max_ctx, cfg.vram_kv_mib);
    REQUIRE(need > 0 && need < cfg.vram_kv_mib);
    REQUIRE(peer.paged_tokens(need * mib) == KVManager::kUnboundedTokens);
    REQUIRE(peer.paged_tokens((need - 1) * mib) < tokens);
    auto* alloc = &rad_malloc_allocator();
    REQUIRE(a.configure(cfg, 0, alloc, alloc) == RAD_OK);
    cfg.vram_kv_mib = need;
    REQUIRE(b.configure(cfg, 0, alloc, alloc) == RAD_OK);
    owner.cap_paged_tokens(tokens);
    peer.cap_paged_tokens(tokens);
    REQUIRE(peer.paged_tokens(need * mib) == tokens);
    REQUIRE(owner.carve(a.kv()) == RAD_OK);
    REQUIRE(peer.carve(b.kv()) == RAD_OK);
    for (int i : {1, 2}) {
        REQUIRE(owner.plan(i)->n_blocks > 0);
        REQUIRE(owner.plan(i)->n_blocks == peer.plan(i)->n_blocks);
    }
    REQUIRE(peer.plan(1)->n_blocks > peer.plan(2)->n_blocks);
    std::puts("shared long table and local window passed");
}
