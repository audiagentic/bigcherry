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
 * One rank: claimable_bytes is what its card gives the program (the charges of vram_budget_resolve), need_bytes its
 * static weights and every expert with the mover's spare slots, the spare counted once. The two KV questions are the
 * rank's KVManager's: pool_mib_for_tokens(tokens, max_mib), -1 when max_mib does not page `tokens`, and
 * paged_tokens(bytes), INT64_MAX when the rank limits nothing. */
struct ExpertsFirstRank {
    int64_t claimable_bytes = 0, need_bytes = 0;
    std::function<int64_t(int64_t, int64_t)> pool_mib_for_tokens;
    std::function<int64_t(int64_t)> paged_tokens;
};
struct ExpertsFirst {
    bool    experts_first = false;   /* false: one session of `wanted`, and the experts take what that leaves */
    int64_t tokens = 0, least = 0;   /* the cache, and the least it had to hold */
    std::vector<int64_t> weights_mib, kv_mib;   /* each rank's pools for `tokens`; empty without experts_first */
};
/* `wanted` is one session's full length, `stated_len` a stated max-model-len (0: none), `block` a multiple of every
 * paged group's block. All experts fit when every rank has room beside them for one batch of each session (or the
 * stated length), never more than `sessions` full sessions. The cache is then the least any rank pages in its room,
 * down to a whole block, and it must still hold that least after the rounding. */
inline ExpertsFirst experts_first_derive(const std::vector<ExpertsFirstRank>& ranks, int64_t sessions, int64_t batch,
                                         int64_t wanted, int64_t stated_len, int64_t block) {
    constexpr int64_t mib = int64_t{1} << 20;
    const int64_t step = block > 0 ? block : 1;
    ExpertsFirst out, one;
    out.least = std::max<int64_t>(1, std::min(std::max(sessions * batch, stated_len), sessions * wanted));
    out.tokens = sessions * wanted;
    one.tokens = wanted;
    one.least = out.least;
    if (ranks.empty()) return one;
    std::vector<int64_t> room;
    for (const ExpertsFirstRank& r : ranks) {
        out.weights_mib.push_back((r.need_bytes + mib - 1) / mib);
        room.push_back(r.claimable_bytes / mib - out.weights_mib.back());
        if (room.back() < 1 || r.pool_mib_for_tokens(out.least, room.back()) < 0) return one;
        const int64_t n = r.paged_tokens(room.back() * mib);
        if (n != INT64_MAX) out.tokens = std::min(out.tokens, n / step * step);
    }
    if (out.tokens < out.least) return one;
    for (size_t i = 0; i < ranks.size(); ++i) {
        out.kv_mib.push_back(ranks[i].pool_mib_for_tokens(out.tokens, room[i]));
        if (out.kv_mib.back() < 0) return one;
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
    edit("tests", "TEST(the_expert_floor_places_every_expert) {\n", r"""/* BC_RSC53: experts first. A toy KV of `per_token` bytes a token after `fixed` bytes of state. */
static ExpertsFirstRank experts_first_rank(int64_t claimable, int64_t need, int64_t per_token, int64_t fixed = 0) {
    ExpertsFirstRank r;
    r.claimable_bytes = claimable << 20;
    r.need_bytes = need << 20;
    r.paged_tokens = [=](int64_t bytes) { return per_token ? std::max<int64_t>(bytes - fixed, 0) / per_token : INT64_MAX; };
    r.pool_mib_for_tokens = [=](int64_t tokens, int64_t max_mib) -> int64_t {
        const int64_t mib = (fixed + tokens * per_token + (1 << 20) - 1) >> 20;
        return mib <= max_mib ? mib : -1;
    };
    return r;
}
TEST(experts_first_gives_the_cache_what_every_expert_leaves) {
    /* 1 KiB a token: a MiB of room is 1024 tokens. 8 sessions of 2048 need 16384 tokens, 16 MiB. */
    auto one = experts_first_derive({experts_first_rank(1000, 900, 1024)}, 8, 2048, 1 << 20, 0, 256);
    CHECK(one.experts_first);
    CHECK_EQ(one.tokens, 100 * 1024);
    CHECK_EQ(one.least, 8 * 2048);
    CHECK(one.weights_mib == std::vector<int64_t>{900});
    CHECK(one.kv_mib == std::vector<int64_t>{100});
    /* the least rank decides, and a rank whose groups are all zero limits nothing */
    auto three = experts_first_derive({experts_first_rank(1000, 900, 1024), experts_first_rank(1000, 950, 1024),
                                       experts_first_rank(1000, 990, 0)}, 8, 2048, 1 << 20, 0, 256);
    CHECK(three.experts_first);
    CHECK_EQ(three.tokens, 50 * 1024);
    CHECK(three.weights_mib == (std::vector<int64_t>{900, 950, 990}));
    CHECK(three.kv_mib == (std::vector<int64_t>{50, 50, 0}));   /* every rank's pool for the common T */
    /* never more than every session at full length */
    CHECK_EQ(experts_first_derive({experts_first_rank(100000, 0, 1024)}, 8, 2048, 4096, 0, 256).tokens, 8 * 4096);
}
TEST(experts_first_does_not_fit_below_one_batch_a_session) {
    CHECK(experts_first_derive({experts_first_rank(916, 900, 1024)}, 8, 2048, 524288, 0, 256).experts_first);
    const auto below = experts_first_derive({experts_first_rank(915, 900, 1024)}, 8, 2048, 524288, 0, 256);
    CHECK(!below.experts_first);
    CHECK_EQ(below.tokens, 524288);   /* one full session */
    CHECK(below.weights_mib.empty() && below.kv_mib.empty());
    /* a byte over a MiB of weights takes the whole MiB, and a part of a claimable MiB gives none */
    auto edge = experts_first_rank(916, 900, 1024);
    edge.need_bytes += 1;
    CHECK(!experts_first_derive({edge}, 8, 2048, 524288, 0, 256).experts_first);
    edge = experts_first_rank(916, 900, 1024);
    edge.claimable_bytes -= 1;
    CHECK(!experts_first_derive({edge}, 8, 2048, 524288, 0, 256).experts_first);
    /* no room at all, one rank of several short, no rank */
    CHECK(!experts_first_derive({experts_first_rank(900, 950, 1024)}, 8, 2048, 524288, 0, 256).experts_first);
    CHECK(!experts_first_derive({experts_first_rank(2000, 900, 1024), experts_first_rank(910, 900, 1024)},
                                8, 2048, 524288, 0, 256).experts_first);
    CHECK(!experts_first_derive({}, 8, 2048, 524288, 0, 256).experts_first);
}
TEST(experts_first_holds_a_stated_session_length) {
    const auto r = experts_first_rank(1000, 900, 1024);
    CHECK(experts_first_derive({r}, 8, 2048, 131072, 100 * 1024, 256).experts_first);
    CHECK(!experts_first_derive({r}, 8, 2048, 131072, 100 * 1024 + 1, 256).experts_first);
    /* the least is checked again after rounding down to the block */
    const auto odd = experts_first_derive({experts_first_rank(1000, 900, 1024)}, 1, 1000, 524288, 0, 4096);
    CHECK(odd.experts_first);
    CHECK_EQ(odd.tokens, 100 * 1024 / 4096 * 4096);
    CHECK(!experts_first_derive({experts_first_rank(901, 900, 1024)}, 1, 1000, 524288, 0, 4096).experts_first);
}
TEST(experts_first_asks_no_more_than_full_sessions_and_charges_fixed_state) {
    /* a batch longer than a session: the least is every session at full length, 8 MiB here, not 16 */
    const auto long_batch = experts_first_derive({experts_first_rank(908, 900, 1024)}, 8, 2048, 1024, 0, 256);
    CHECK(long_batch.experts_first);
    CHECK_EQ(long_batch.tokens, 8 * 1024);
    /* a rank with state alone pages without limit, but that state still has to fit its room */
    CHECK(experts_first_derive({experts_first_rank(1000, 900, 1024), experts_first_rank(910, 900, 0, 10 << 20)},
                               8, 2048, 524288, 0, 256).experts_first);
    CHECK(!experts_first_derive({experts_first_rank(1000, 900, 1024), experts_first_rank(909, 900, 0, 10 << 20)},
                                8, 2048, 524288, 0, 256).experts_first);
}
TEST(the_expert_floor_places_every_expert) {
""", "BC_RSC53: experts first. A toy KV"),
))

PATCHES = (HEADER, TESTS)
