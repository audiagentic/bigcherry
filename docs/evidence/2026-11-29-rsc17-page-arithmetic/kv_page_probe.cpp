#include "mem/kv.h"
#include "rad_internal.h"
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>
using namespace rad;
struct G { const char* name; int kind; int64_t block, page, window; int layers; };
static std::vector<KVGroupInfo> make(const std::vector<G>& gs) {
    std::vector<KVGroupInfo> v{KVGroupInfo{}};
    for (auto& g : gs) {
        KVGroupInfo k; k.name = g.name; k.decl.kind = g.kind; k.decl.dtype = RAD_BF16;
        k.decl.n_head_kv = 2; k.decl.head_dim = 8; k.decl.window = g.window;
        k.block_size = g.block; k.bytes_per_block = g.page;
        for (int i = 0; i < g.layers; ++i) k.layers.push_back(i);
        k.drafter = std::string(g.name) == "kv_draft";
        v.push_back(k);
    }
    return v;
}
static int64_t cdiv(int64_t a, int64_t b) { return (a + b - 1) / b; }
int main() {
    const int64_t MiB = 1 << 20, KiB = 1 << 10;
    struct L { const char* name; std::vector<G> gs; } layouts[] = {
        {"27B attn(128K)+draft(40K)", {{"kv_attn", RAD_KV_FULL, 16, 128*KiB, 0, 16}, {"kv_draft", RAD_KV_WINDOW, 16, 40*KiB, 2048, 5}}},
        {"27B attn(256K)+draft(80K)", {{"kv_attn", RAD_KV_FULL, 16, 256*KiB, 0, 16}, {"kv_draft", RAD_KV_WINDOW, 16, 80*KiB, 2048, 5}}},
        {"FlashNext 13L 52K+3.25K", {{"kv_attn", RAD_KV_FULL, 4, 52*KiB, 0, 13}, {"kv_qsa_bkey", RAD_KV_FULL, 4, 3328, 0, 13}}},
        {"FlashNext 12L 48K+3K", {{"kv_attn", RAD_KV_FULL, 4, 48*KiB, 0, 12}, {"kv_qsa_bkey", RAD_KV_FULL, 4, 3*KiB, 0, 12}}},
        {"synthetic block 4 + block 16 (no shipped layout)", {{"a", RAD_KV_FULL, 4, 52*KiB, 0, 13}, {"b", RAD_KV_FULL, 16, 40*KiB, 0, 5}}},
    };
    for (auto& l : layouts) {
        Config c; c.vram_weights_mib = 1; c.vram_kv_mib = 4; c.max_seqs = 8; c.max_tok = 2048; c.max_ctx = 262144;
        KVManager kv; if (kv.plan_groups(make(l.gs), c) < 0) { printf("plan failed %s\n", l.name); return 1; }
        const int64_t fixed = kv.fixed_bytes();
        int64_t maxbs = 0, S = 0; for (auto& g : l.gs) { maxbs = std::max(maxbs, g.block); S += g.page; }
        /* whole blocks the group can address for T tokens, as paged_split hands them out */
        auto blocks = [&](const G& g, int64_t T, size_t gi) {
            int64_t b = T / g.block;
            const KVGroupPlan* p = kv.plan((int32_t)gi + 1);
            if (g.kind == RAD_KV_WINDOW) b = std::min(b, c.max_seqs * (p->window_blocks + 1) + cdiv(c.max_tok, g.block));
            return b; };
        /* bytes a split holding t tokens of the unwindowed groups needs */
        auto need = [&](int64_t t) { int64_t n = fixed; for (size_t i = 0; i < l.gs.size(); ++i) {
            int64_t b = cdiv(t, l.gs[i].block);
            if (l.gs[i].kind == RAD_KV_WINDOW) b = std::min(b, blocks(l.gs[i], INT64_MAX / 2, i));
            n += b * l.gs[i].page; } return n; };
        int64_t over_budgets = 0, max_over = 0, spare_pools = 0, n_budgets = 0;
        for (int64_t m = 1; m <= 32768; ++m) {
            const int64_t T = kv.paged_tokens(m * MiB);
            if (T <= 0) continue;
            ++n_budgets;
            int64_t held = INT64_MAX;
            for (size_t i = 0; i < l.gs.size(); ++i)
                if (l.gs[i].kind != RAD_KV_WINDOW) held = std::min(held, blocks(l.gs[i], T, i) * l.gs[i].block);
            if (T > held) { ++over_budgets; max_over = std::max(max_over, T - held); }
            /* could this pool hold more whole blocks than the split gives? */
            if (need(held + maxbs) <= m * MiB) ++spare_pools;
        }
        /* inverse: does the pool it names hold a session of t tokens? is it the least? */
        int64_t short_mult = 0, short_other = 0, big_mult = 0, tested_mult = 0, tested_other = 0, first = -1, first_mib = 0, first_held = 0;
        for (int64_t t = 1; t <= 300000; ++t) {
            const int64_t m = kv.pool_mib_for_tokens(t, 65536);
            if (m < 0) continue;
            const bool mult = t % maxbs == 0; (mult ? tested_mult : tested_other)++;
            const bool holds = need(t) <= m * MiB;
            bool carved = true; const int64_t T = kv.paged_tokens(m * MiB);
            for (size_t i = 0; i < l.gs.size(); ++i)
                if (l.gs[i].kind != RAD_KV_WINDOW) carved = carved && blocks(l.gs[i], T, i) >= cdiv(t, l.gs[i].block);
            if (!carved) { (mult ? short_mult : short_other)++; if (first < 0) { first = t; first_mib = m;
                first_held = INT64_MAX; for (size_t i = 0; i < l.gs.size(); ++i) if (l.gs[i].kind != RAD_KV_WINDOW) first_held = std::min(first_held, blocks(l.gs[i], T, i) * l.gs[i].block); } }
            if (mult && carved && m > 1 && need(t) <= (m - 1) * MiB) ++big_mult;
            (void)holds;
        }
        printf("%s\n  fixed %lld bytes\n  split, 1..32768 MiB: token figure above carved capacity in %lld of %lld pools (most %lld tokens); pools with room for another block of every group: %lld\n"
               "  inverse, targets 1..300000: short for %lld of %lld multiples of %lld and %lld of %lld others; multiples where 1 MiB less would do: %lld\n",
               l.name, (long long)fixed, (long long)over_budgets, (long long)n_budgets, (long long)max_over, (long long)spare_pools,
               (long long)short_mult, (long long)tested_mult, (long long)maxbs, (long long)short_other, (long long)tested_other, (long long)big_mult);
        if (first >= 0) printf("  first short inverse: target %lld tokens -> %lld MiB, which carves %lld tokens\n", (long long)first, (long long)first_mib, (long long)first_held);
        for (int64_t t : {65, 8192, 65536, 131072, 262144}) {
            const int64_t m = kv.pool_mib_for_tokens(t, 65536); printf("  target %lld -> %lld MiB, token figure %lld\n", (long long)t, (long long)m, (long long)(m < 0 ? -1 : kv.paged_tokens(m * MiB))); }
    }
}
