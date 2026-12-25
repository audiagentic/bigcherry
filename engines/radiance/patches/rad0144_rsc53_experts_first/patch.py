"""RSC53 experts first: the KV cache a fleet's cards can page once every expert is loaded."""
import re

from bigcherry.patcher import Edit, FilePatch


def edit(key, anchor, text, guard):
    return Edit(id="rsc53-experts-first-" + key, mode="replace", anchor=re.escape(anchor), text=text, guard=re.escape(guard),
                expect_matches=1, max_span_lines=anchor.count("\n") + 1, rationale="one declaration seen whole")


RESOLVE = "int vram_budget_resolve(Config& cfg, const std::vector<VramFacts>& per_rank, VramBudget* out);\n"

HEADER = FilePatch(path="core/mem/vram_budget.h", language="none", description="the pure rule", edits=(
    edit("rule", RESOLVE, RESOLVE + r"""
/* BC_RSC53: experts first. All experts are loaded, then the KV cache takes the rest.
 *
 * One rank: its static weights, every expert it holds with the mover's spare slots (expert_vram_floor(wf, 0), the spare
 * counted once), its activation arena, and what its card has above the smallest one (vram_budget_rank_spare_mib,
 * named_only = false). The two KV questions are the rank's KVManager's: pool_mib_for_tokens(tokens, max_mib), -1 when
 * max_mib does not page `tokens`, and paged_tokens(bytes), INT64_MAX when the rank limits nothing. */
struct ExpertsFirstRank {
    int64_t statics_bytes = 0, experts_bytes = 0, arena_bytes = 0, spare_mib = 0;
    std::function<int64_t(int64_t, int64_t)> pool_mib_for_tokens;
    std::function<int64_t(int64_t)> paged_tokens;
};
struct ExpertsFirst {
    bool    experts_first = false;   /* false: one session of `wanted`, and the split as with a stated amount */
    int64_t tokens = 0, least = 0;   /* the cache, and the least it had to hold */
    std::vector<int64_t> weights_mib, kv_mib;   /* each rank's final pools; empty without experts_first */
};
/* `claimable_bytes` and `arena_bytes` are the common split's, `wanted` one session's full length, `stated_len` a stated
 * max-model-len (0: none), `block` a multiple of every paged group's block. A rank's room is rad0126's: the common
 * claimable MiB, its card's spare and what its arena is smaller, less its weights. All experts fit when the least every
 * rank pages there covers, in whole blocks, one batch of each session (or the stated length, never more than
 * `sessions` full sessions). `tokens` is that paged count itself, as the Nano split has planned it. */
inline ExpertsFirst experts_first_derive(const std::vector<ExpertsFirstRank>& ranks, int64_t claimable_bytes,
                                         int64_t arena_bytes, int64_t sessions, int64_t batch, int64_t wanted,
                                         int64_t stated_len, int64_t block) {
    constexpr int64_t mib = int64_t{1} << 20;
    const int64_t step = block > 0 ? block : 1;
    ExpertsFirst out, one;
    one.tokens = wanted;
    int64_t demand = 0, batches = 0;
    if (__builtin_mul_overflow(sessions, wanted, &demand) || __builtin_mul_overflow(sessions, batch, &batches))
        return one;
    out.least = std::max<int64_t>(1, std::min(std::max(batches, stated_len), demand));
    out.tokens = demand;
    one.least = out.least;
    if (ranks.empty()) return one;
    std::vector<int64_t> room;
    for (const ExpertsFirstRank& r : ranks) {
        int64_t bytes = 0;
        if (__builtin_add_overflow(r.statics_bytes, r.experts_bytes, &bytes) || bytes > INT64_MAX - mib) return one;
        out.weights_mib.push_back((bytes + mib - 1) / mib);
        room.push_back(claimable_bytes / mib + r.spare_mib + std::max<int64_t>(arena_bytes - r.arena_bytes, 0) / mib -
                       out.weights_mib.back());
        if (room.back() < 1) return one;
        const int64_t n = r.paged_tokens(room.back() * mib);
        if (n != INT64_MAX) out.tokens = std::min(out.tokens, n);
    }
    if (out.tokens / step * step < out.least) return one;
    for (size_t i = 0; i < ranks.size(); ++i) {
        out.kv_mib.push_back(ranks[i].pool_mib_for_tokens(out.tokens, room[i]));
        if (out.kv_mib.back() < 1) return one;
    }
    out.experts_first = true;
    return out;
}
""", "BC_RSC53: experts first"),
    edit("includes", "#include <string>\n#include <vector>\n",
         "#include <algorithm>\n#include <cstdint>\n#include <functional>\n#include <string>\n#include <vector>\n",
         "#include <functional>"),
))

TESTS = FilePatch(path="tests/place_test.cpp", language="none", description="the rule's table", edits=(
    edit("tests", "TEST(the_expert_floor_places_every_expert) {\n", r"""/* BC_RSC53: experts first. A toy KV of `per_token` bytes a token after `fixed` bytes of state; `claimable` and `need`
 * are MiB, with no arena difference and no spare. */
static ExpertsFirstRank experts_first_rank(int64_t need, int64_t per_token, int64_t fixed = 1 << 20) {
    ExpertsFirstRank r;
    r.statics_bytes = need << 20;
    r.paged_tokens = [=](int64_t bytes) { return per_token ? std::max<int64_t>(bytes - fixed, 0) / per_token : INT64_MAX; };
    r.pool_mib_for_tokens = [=](int64_t tokens, int64_t max_mib) -> int64_t {
        const int64_t mib = (fixed + tokens * per_token + (1 << 20) - 1) >> 20;
        return mib <= max_mib ? mib : -1;
    };
    return r;
}
static ExpertsFirst experts_first_of(const std::vector<ExpertsFirstRank>& ranks, int64_t claimable, int64_t sessions,
                                     int64_t batch, int64_t wanted, int64_t stated = 0, int64_t block = 256) {
    return experts_first_derive(ranks, claimable << 20, 0, sessions, batch, wanted, stated, block);
}
/* NemoChonk on two XTX and an R9700, the start of 2026-12-24: the plan's claimable and per-card free bytes, the arena
 * difference of 26 MiB and the weights the log states a rank wants. The R9700 pages 1,241,756 tokens in 12,393 MiB (its
 * KVManager's recorded answers); the XTX keep state alone. Today's split, which this must equal. */
TEST(experts_first_gives_nemochonk_the_pools_it_has_today) {
    constexpr int64_t MiB = 1 << 20, claimable = 23822405624, arena = 1226833920, recorded = 1241756;
    const auto xtx = [&] {
        ExpertsFirstRank r;
        r.statics_bytes = 1813258240;
        r.experts_bytes = 16998 * MiB - r.statics_bytes;
        r.arena_bytes = arena;
        r.paged_tokens = [](int64_t) { return INT64_MAX; };
        r.pool_mib_for_tokens = [](int64_t, int64_t max_mib) -> int64_t { return max_mib >= 181 ? 181 : -1; };
        return r;
    };
    ExpertsFirstRank r9700;
    r9700.statics_bytes = 1813258240;
    r9700.experts_bytes = 18385 * MiB - r9700.statics_bytes;
    r9700.arena_bytes = arena - 26 * MiB;
    r9700.spare_mib = (33944502272 - 25520242688) / MiB;
    int64_t asked = 0;
    r9700.paged_tokens = [&](int64_t bytes) { asked = bytes / MiB; return recorded; };
    r9700.pool_mib_for_tokens = [](int64_t tokens, int64_t max_mib) -> int64_t {
        return tokens <= recorded && max_mib >= 12393 ? 12393 : -1;
    };
    const auto d = experts_first_derive({xtx(), xtx(), r9700}, claimable, arena, 8, 2048, 1048576, 0, 16);
    CHECK_EQ(r9700.spare_mib, 8034);
    CHECK_EQ(asked, 12393);
    CHECK(d.experts_first);
    CHECK_EQ(d.tokens, recorded);
    CHECK(d.weights_mib == (std::vector<int64_t>{16998, 16998, 18385}));
    CHECK(d.kv_mib == (std::vector<int64_t>{181, 181, 12393}));
    /* the block table covers whole blocks only: 12 tokens of the count are in none */
    CHECK_EQ(d.tokens / 16 * 16, 1241744);
}
TEST(experts_first_gives_the_cache_what_every_expert_leaves) {
    /* 1 KiB a token after 1 MiB of state. 8 sessions of 2048 need 16384 tokens, 17 MiB. */
    const auto one = experts_first_of({experts_first_rank(900, 1024)}, 1001, 8, 2048, 1 << 20);
    CHECK(one.experts_first);
    CHECK_EQ(one.tokens, 100 * 1024);
    CHECK_EQ(one.least, 8 * 2048);
    CHECK(one.weights_mib == std::vector<int64_t>{900});
    CHECK(one.kv_mib == std::vector<int64_t>{101});
    /* the least rank decides, and a rank with state alone limits nothing */
    const auto three = experts_first_of({experts_first_rank(900, 1024), experts_first_rank(950, 1024),
                                         experts_first_rank(990, 0)}, 1001, 8, 2048, 1 << 20);
    CHECK(three.experts_first);
    CHECK_EQ(three.tokens, 50 * 1024);
    CHECK(three.kv_mib == (std::vector<int64_t>{51, 51, 1}));
    /* never more than every session at full length */
    CHECK_EQ(experts_first_of({experts_first_rank(0, 1024)}, 100000, 8, 2048, 4096).tokens, 8 * 4096);
}
TEST(experts_first_does_not_fit_below_one_batch_a_session) {
    CHECK(experts_first_of({experts_first_rank(900, 1024)}, 917, 8, 2048, 524288).experts_first);
    const auto below = experts_first_of({experts_first_rank(900, 1024)}, 916, 8, 2048, 524288);
    CHECK(!below.experts_first);
    CHECK_EQ(below.tokens, 524288);   /* one full session */
    CHECK(below.weights_mib.empty() && below.kv_mib.empty());
    /* a byte over a MiB of weights takes the whole MiB */
    auto edge = experts_first_rank(900, 1024);
    edge.experts_bytes = 1;
    CHECK(!experts_first_of({edge}, 917, 8, 2048, 524288).experts_first);
    /* no room at all, one rank of several short, no rank, a product that overflows */
    CHECK(!experts_first_of({experts_first_rank(950, 1024)}, 900, 8, 2048, 524288).experts_first);
    CHECK(!experts_first_of({experts_first_rank(900, 1024), experts_first_rank(995, 1024)}, 1001, 8, 2048, 524288)
               .experts_first);
    CHECK(!experts_first_of({}, 2000, 8, 2048, 524288).experts_first);
    CHECK(!experts_first_of({experts_first_rank(900, 1024)}, 1001, 8, 2048, INT64_MAX / 4).experts_first);
}
TEST(experts_first_holds_the_least_in_whole_blocks) {
    const auto r = experts_first_rank(900, 1024);
    CHECK(experts_first_of({r}, 1001, 8, 2048, 131072, 100 * 1024).experts_first);
    CHECK(!experts_first_of({r}, 1001, 8, 2048, 131072, 100 * 1024 + 1).experts_first);
    /* 1000 tokens would fit 1024, but no block of 4096 does */
    CHECK(!experts_first_of({experts_first_rank(900, 1024)}, 902, 1, 1000, 524288, 0, 4096).experts_first);
    /* a batch longer than a session asks for no more than every session at full length */
    const auto long_batch = experts_first_of({experts_first_rank(900, 1024)}, 909, 8, 2048, 1024);
    CHECK(long_batch.experts_first);
    CHECK_EQ(long_batch.tokens, 8 * 1024);
}
TEST(the_expert_floor_places_every_expert) {
""", "BC_RSC53: experts first. A toy KV"),
))

PATCHES = (HEADER, TESTS)
