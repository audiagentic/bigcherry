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
 * One rank: claimable_mib is what its card gives the program, need_mib the whole MiB of its static weights and every
 * expert with the mover's spare slots, the spare counted once. The two KV questions are the rank's KVManager's: pool_mib_for_tokens(tokens,
 * max_mib), -1 when max_mib does not page `tokens`, and paged_tokens(bytes), INT64_MAX when the rank limits nothing. */
struct ExpertsFirstRank {
    int64_t claimable_mib = 0, need_mib = 0;
    std::function<int64_t(int64_t, int64_t)> pool_mib_for_tokens;
    std::function<int64_t(int64_t)> paged_tokens;
};
struct ExpertsFirst {
    int64_t tokens = 0;    /* the cache, used as a stated kv-cache-tokens is */
    bool    fits = false;  /* false: one full session, and the experts take what that leaves */
};
/* `wanted` is one session's full length, `stated_len` a stated max-model-len (0: none), `block` a multiple of every
 * paged group's block. All experts fit when every rank has room beside them for one batch of each session (or the
 * stated length), never more than `sessions` full sessions. The cache is then the least any rank pages in its room,
 * down to a whole block, and it must still hold that least after the rounding. */
inline ExpertsFirst experts_first_tokens(const std::vector<ExpertsFirstRank>& ranks, int64_t sessions, int64_t batch,
                                         int64_t wanted, int64_t stated_len, int64_t block) {
    const int64_t step  = block > 0 ? block : 1;
    const int64_t least = std::max<int64_t>(1, std::min(std::max(sessions * batch, stated_len), sessions * wanted));
    ExpertsFirst out;
    out.tokens = sessions * wanted;
    out.fits = !ranks.empty();
    for (const ExpertsFirstRank& r : ranks) {
        const int64_t room = r.claimable_mib - r.need_mib;
        if (room < 1 || r.pool_mib_for_tokens(least, room) < 0) {
            out.fits = false;
            break;
        }
        const int64_t n = r.paged_tokens(room << 20);
        if (n != INT64_MAX) out.tokens = std::min(out.tokens, n / step * step);
    }
    if (out.tokens < least) out.fits = false;
    if (!out.fits) out.tokens = wanted;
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
    r.claimable_mib = claimable;
    r.need_mib = need;
    r.paged_tokens = [=](int64_t bytes) { return per_token ? std::max<int64_t>(bytes - fixed, 0) / per_token : INT64_MAX; };
    r.pool_mib_for_tokens = [=](int64_t tokens, int64_t max_mib) -> int64_t {
        const int64_t mib = (fixed + tokens * per_token + (1 << 20) - 1) >> 20;
        return mib <= max_mib ? mib : -1;
    };
    return r;
}
TEST(experts_first_gives_the_cache_what_every_expert_leaves) {
    /* 1 KiB a token: a MiB of room is 1024 tokens. 8 sessions of 2048 need 16384 tokens, 16 MiB. */
    auto one = experts_first_tokens({experts_first_rank(1000, 900, 1024)}, 8, 2048, 1 << 20, 0, 256);
    CHECK(one.fits);
    CHECK_EQ(one.tokens, 100 * 1024);
    /* the least rank decides, and a rank whose groups are all zero limits nothing */
    auto three = experts_first_tokens({experts_first_rank(1000, 900, 1024), experts_first_rank(1000, 950, 1024),
                                       experts_first_rank(1000, 990, 0)}, 8, 2048, 1 << 20, 0, 256);
    CHECK(three.fits);
    CHECK_EQ(three.tokens, 50 * 1024);
    /* never more than every session at full length */
    CHECK_EQ(experts_first_tokens({experts_first_rank(100000, 0, 1024)}, 8, 2048, 4096, 0, 256).tokens, 8 * 4096);
}
TEST(experts_first_does_not_fit_below_one_batch_a_session) {
    CHECK(experts_first_tokens({experts_first_rank(916, 900, 1024)}, 8, 2048, 524288, 0, 256).fits);
    const auto below = experts_first_tokens({experts_first_rank(915, 900, 1024)}, 8, 2048, 524288, 0, 256);
    CHECK(!below.fits);
    CHECK_EQ(below.tokens, 524288);   /* one full session */
    /* no room at all, one rank of several short, no rank */
    CHECK(!experts_first_tokens({experts_first_rank(900, 950, 1024)}, 8, 2048, 524288, 0, 256).fits);
    CHECK(!experts_first_tokens({experts_first_rank(2000, 900, 1024), experts_first_rank(910, 900, 1024)},
                                8, 2048, 524288, 0, 256).fits);
    CHECK(!experts_first_tokens({}, 8, 2048, 524288, 0, 256).fits);
}
TEST(experts_first_holds_a_stated_session_length) {
    const auto r = experts_first_rank(1000, 900, 1024);
    CHECK(experts_first_tokens({r}, 8, 2048, 131072, 100 * 1024, 256).fits);
    CHECK(!experts_first_tokens({r}, 8, 2048, 131072, 100 * 1024 + 1, 256).fits);
    /* the least is checked again after rounding down to the block */
    const auto odd = experts_first_tokens({experts_first_rank(1000, 900, 1024)}, 1, 1000, 524288, 0, 4096);
    CHECK(odd.fits);
    CHECK_EQ(odd.tokens, 100 * 1024 / 4096 * 4096);
    CHECK(!experts_first_tokens({experts_first_rank(901, 900, 1024)}, 1, 1000, 524288, 0, 4096).fits);
}
TEST(experts_first_asks_no_more_than_full_sessions_and_charges_fixed_state) {
    /* a batch longer than a session: the least is every session at full length, 8 MiB here, not 16 */
    const auto long_batch = experts_first_tokens({experts_first_rank(908, 900, 1024)}, 8, 2048, 1024, 0, 256);
    CHECK(long_batch.fits);
    CHECK_EQ(long_batch.tokens, 8 * 1024);
    /* a rank with state alone pages without limit, but that state still has to fit its room */
    CHECK(experts_first_tokens({experts_first_rank(1000, 900, 1024), experts_first_rank(910, 900, 0, 10 << 20)},
                               8, 2048, 524288, 0, 256).fits);
    CHECK(!experts_first_tokens({experts_first_rank(1000, 900, 1024), experts_first_rank(909, 900, 0, 10 << 20)},
                                8, 2048, 524288, 0, 256).fits);
}
TEST(the_expert_floor_places_every_expert) {
""", "BC_RSC53: experts first. A toy KV"),
))

PATCHES = (HEADER, TESTS)
