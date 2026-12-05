/* HOST-ONLY: the F3 expected-route sidecar derive (route_sidecar.h). Production
 * does not call this header; this test proves the derive decisions only --
 * helper membership by the ownership map, row_base normalisation to parent
 * tokens, zero-weight routes kept, invalid dimensions refused, deterministic
 * output -- not any evaluation, claim, kernel, wire or device behaviour.
 * Every expected count, key and token is computed from the fixture inputs;
 * no assertion carries a hand-picked router size. */
#include "route_sidecar.h"
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

using namespace r3::route_sidecar;
static unsigned checks;
static void check(bool ok, const char* name) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", name); std::exit(1); }
}
// Protocol input (ticket/epoch/generation slot), not a router dimension.
static const Identity identity{17, 3, 1};

// A pre-mask dense router snapshot of extent rows x top_k slots over an expert
// space that interleaves local (-1) and helper-owned experts. The expert
// count and id pattern follow the requested dimensions, so the shapes tested
// are taken from the inputs.
struct Fixture {
    uint32_t extent, top_k, helpers;
    std::vector<int32_t> ids;
    std::vector<uint16_t> weights;
    std::vector<int32_t> owner;
};
static Fixture make_fixture(uint32_t extent, uint32_t top_k, uint32_t helpers) {
    Fixture fx;
    fx.extent = extent;
    fx.top_k = top_k;
    fx.helpers = helpers;
    const uint32_t experts = 3 * helpers + 2;
    fx.owner.resize(experts);
    for (uint32_t e = 0; e < experts; ++e)
        fx.owner[e] = (e % 4 == 3) ? -1 : int32_t(e % helpers);
    fx.ids.resize(uint64_t(extent) * top_k);
    fx.weights.resize(fx.ids.size());
    for (size_t i = 0; i < fx.ids.size(); ++i) {
        fx.ids[i] = int32_t((i * 5 + i / top_k) % experts);
        fx.weights[i] = uint16_t(0x3c00 + i); // nonzero exact weight bits
    }
    return fx;
}
static Sidecar derive_fixture(const Fixture& fx, uint32_t row_base = 0) {
    return derive(identity, row_base, fx.extent, fx.top_k, fx.ids, fx.weights, fx.owner, fx.helpers);
}
static bool ascending(const std::vector<Entry>& routes) {
    for (size_t i = 1; i < routes.size(); ++i)
        if (!(routes[i - 1].token < routes[i].token ||
              (routes[i - 1].token == routes[i].token && routes[i - 1].slot < routes[i].slot)))
            return false;
    return true;
}
static bool sidecars_equal(const Sidecar& a, const Sidecar& b) {
    if (a.valid != b.valid || a.row_base != b.row_base || a.extent != b.extent || a.top_k != b.top_k ||
        a.identity.ticket != b.identity.ticket || a.identity.epoch != b.identity.epoch ||
        a.identity.generation_slot != b.identity.generation_slot || a.helpers.size() != b.helpers.size())
        return false;
    for (size_t h = 0; h < a.helpers.size(); ++h)
        if (a.helpers[h].helper != b.helpers[h].helper || a.helpers[h].routes != b.helpers[h].routes)
            return false;
    return true;
}

static void test_membership_by_ownership_map() {
    // Dense oracle: for every shape, each snapshot cell belongs to exactly the
    // helper owning its expert, with the snapshot expert and exact weight bits,
    // and no helper owns a cell the map does not give it.
    for (uint32_t extent = 0; extent <= 5; ++extent)
      for (uint32_t top_k = 1; top_k <= 4; ++top_k)
        for (uint32_t helpers = 1; helpers <= 3; ++helpers) {
            const Fixture fx = make_fixture(extent, top_k, helpers);
            const Sidecar s = derive_fixture(fx);
            check(s.valid, "PROPOSED sidecar derives valid for the shape");
            check(s.helpers.size() == fx.helpers, "PROPOSED one set per helper");
            std::vector<size_t> per_helper(fx.helpers, 0);
            for (uint32_t t = 0; t < fx.extent; ++t)
              for (uint32_t slot = 0; slot < fx.top_k; ++slot) {
                const auto at = uint64_t(t) * top_k + slot;
                const int32_t h = fx.owner[fx.ids[at]];
                if (h < 0) {
                    // local expert: the cell must appear in NO helper's set
                    for (uint32_t g = 0; g < fx.helpers; ++g)
                        check(std::none_of(s.helpers[g].routes.begin(), s.helpers[g].routes.end(),
                            [&](const Entry& e) { return e.token == t && e.slot == slot; }),
                            "PROPOSED local cell absent from every helper");
                    continue;
                }
                ++per_helper[h];
                const Entry want{t, slot, fx.ids[at], fx.weights[at]};
                check(std::count(s.helpers[h].routes.begin(), s.helpers[h].routes.end(), want) == 1,
                      "PROPOSED owned cell present exactly once in its helper");
                for (uint32_t g = 0; g < fx.helpers; ++g)
                    if (g != h)
                        check(std::none_of(s.helpers[g].routes.begin(), s.helpers[g].routes.end(),
                            [&](const Entry& e) { return e.token == t && e.slot == slot; }),
                            "PROPOSED owned cell absent from the other helpers");
            }
            for (uint32_t h = 0; h < fx.helpers; ++h) {
                check(s.helpers[h].helper == h, "PROPOSED helper index is positional");
                check(s.helpers[h].routes.size() == per_helper[h],
                      "PROPOSED per-helper count from the ownership map");
                check(ascending(s.helpers[h].routes), "PROPOSED helper list ascending");
            }
            size_t total = 0;
            for (uint32_t h = 0; h < fx.helpers; ++h) total += s.helpers[h].routes.size();
            check(total == std::accumulate(per_helper.begin(), per_helper.end(), size_t(0)),
                  "PROPOSED union covers exactly the helper-owned cells");
            // The empty pass (extent 0) is a valid sidecar whose sets are all
            // empty: emptiness is derived, not an absent helper.
            if (extent == 0)
                check(total == 0, "PROPOSED empty pass derives empty sets");
        }
}

static void test_row_base_normalisation() {
    // The same snapshot with different pass row_bases: every parent token is
    // the local row plus row_base, tokens stay inside [row_base, row_base +
    // extent), and everything but the token offset is unchanged.
    const Fixture fx = make_fixture(4, 3, 2);
    const std::vector<uint32_t> row_bases{0, 1, fx.extent, 2 * fx.extent + 1};
    for (uint32_t row_base : row_bases) {
        const Sidecar s = derive_fixture(fx, row_base);
        const Sidecar s0 = derive_fixture(fx, 0);
        check(s.valid && s0.valid, "PROPOSED row_base does not invalidate the snapshot");
        check(s.row_base == row_base && s.extent == fx.extent, "PROPOSED pass geometry recorded");
        for (uint32_t h = 0; h < fx.helpers; ++h) {
            check(s.helpers[h].routes.size() == s0.helpers[h].routes.size(),
                  "PROPOSED set size independent of row_base");
            for (size_t i = 0; i < s.helpers[h].routes.size(); ++i) {
                const Entry& a = s.helpers[h].routes[i];
                const Entry& b = s0.helpers[h].routes[i];
                check(a.token == b.token + row_base && a.slot == b.slot &&
                        a.expert == b.expert && a.weight_bits == b.weight_bits,
                      "PROPOSED parent token is local row plus row_base, rest unchanged");
                check(a.token >= row_base && a.token < row_base + fx.extent,
                      "PROPOSED parent tokens stay in the pass interval");
            }
        }
    }
    // Boundary: row_base + extent == UINT32_MAX still fits every parent token.
    const uint32_t max_base = UINT32_MAX - 1;
    const Sidecar edge = derive(identity, max_base, 1, fx.top_k,
        std::vector<int32_t>(fx.ids.begin(), fx.ids.begin() + fx.top_k),
        std::vector<uint16_t>(fx.weights.begin(), fx.weights.begin() + fx.top_k),
        fx.owner, fx.helpers);
    std::vector<size_t> per_helper(fx.helpers, 0);
    for (uint32_t slot = 0; slot < fx.top_k; ++slot)
        if (fx.owner[fx.ids[slot]] >= 0)
            ++per_helper[fx.owner[fx.ids[slot]]];
    check(edge.valid, "PROPOSED row_base + extent == UINT32_MAX admitted");
    for (uint32_t h = 0; h < fx.helpers; ++h) {
        check(edge.helpers[h].routes.size() == per_helper[h],
              "PROPOSED edge pass derives the single row");
        for (const auto& e : edge.helpers[h].routes)
            check(e.token == max_base, "PROPOSED edge parent token fits");
    }
}

static void test_zero_weights_kept() {
    // Zero exact weight bits are routes: kept, with their bits, in the helper
    // owning the expert -- including one full row of zeros.
    const Fixture fx = make_fixture(3, 4, 2);
    std::vector<uint16_t> weights(fx.weights);
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = (i % 3 == 0) ? uint16_t(0x0000) : weights[i];
    for (uint32_t slot = 0; slot < fx.top_k; ++slot)
        weights[fx.top_k + slot] = 0x0000; // one full row of zeros
    const Sidecar s = derive(identity, 0, fx.extent, fx.top_k, fx.ids, weights, fx.owner, fx.helpers);
    check(s.valid, "PROPOSED zero weights do not invalidate the snapshot");
    size_t zero_owned = 0, owned = 0;
    for (size_t i = 0; i < fx.ids.size(); ++i) {
        const int32_t h = fx.owner[fx.ids[i]];
        if (h < 0) continue;
        ++owned;
        if (weights[i] == 0x0000) ++zero_owned;
    }
    size_t zero_present = 0, present = 0;
    for (const auto& h : s.helpers)
        for (const auto& e : h.routes) {
            ++present;
            if (e.weight_bits == 0x0000) ++zero_present;
        }
    check(owned > 0 && zero_owned > 0, "fixture owns cells, some with zero weight");
    check(present == owned, "PROPOSED every owned cell kept, zero weights among them");
    check(zero_present == zero_owned, "PROPOSED zero-weight routes kept exactly");
}

static void test_invalid_dimensions_refused() {
    const Fixture fx = make_fixture(3, 2, 2);
    check(derive_fixture(fx).valid, "base fixture derives valid");
    auto refused = [&](const char* name, const Sidecar& s) {
        check(!s.valid && s.helpers.empty(), name);
    };
    // Dense shape: ids/weights must be exactly extent * top_k.
    { std::vector<int32_t> ids = fx.ids; ids.pop_back();
      refused("PROPOSED ids shorter than extent*top_k refused",
              derive(identity, 0, fx.extent, fx.top_k, ids, fx.weights, fx.owner, fx.helpers)); }
    { std::vector<int32_t> ids = fx.ids; ids.push_back(0);
      refused("PROPOSED ids longer than extent*top_k refused",
              derive(identity, 0, fx.extent, fx.top_k, ids, fx.weights, fx.owner, fx.helpers)); }
    { std::vector<uint16_t> w = fx.weights; w.pop_back();
      refused("PROPOSED weights shorter than ids refused",
              derive(identity, 0, fx.extent, fx.top_k, fx.ids, w, fx.owner, fx.helpers)); }
    { std::vector<uint16_t> w = fx.weights; w.push_back(0);
      refused("PROPOSED weights longer than ids refused",
              derive(identity, 0, fx.extent, fx.top_k, fx.ids, w, fx.owner, fx.helpers)); }
    // Degenerate geometry.
    refused("PROPOSED top_k zero refused",
            derive(identity, 0, fx.extent, 0, {}, {}, fx.owner, fx.helpers));
    refused("PROPOSED helper count zero refused",
            derive(identity, 0, fx.extent, fx.top_k, fx.ids, fx.weights, fx.owner, 0));
    refused("PROPOSED empty ownership map refused",
            derive(identity, 0, 0, fx.top_k, {}, {}, {}, fx.helpers));
    // Snapshot content: masked or out-of-range ids are not a pre-mask snapshot.
    { std::vector<int32_t> ids = fx.ids; ids[0] = -1;
      refused("PROPOSED masked (negative) snapshot id refused",
              derive(identity, 0, fx.extent, fx.top_k, ids, fx.weights, fx.owner, fx.helpers)); }
    { std::vector<int32_t> ids = fx.ids; ids[0] = int32_t(fx.owner.size());
      refused("PROPOSED snapshot id past the ownership map refused",
              derive(identity, 0, fx.extent, fx.top_k, ids, fx.weights, fx.owner, fx.helpers)); }
    // Ownership map values must be a helper or -1.
    { std::vector<int32_t> owner = fx.owner; owner.back() = int32_t(fx.helpers);
      refused("PROPOSED ownership at the helper count refused",
              derive(identity, 0, fx.extent, fx.top_k, fx.ids, fx.weights, owner, fx.helpers)); }
    { std::vector<int32_t> owner = fx.owner; owner.back() = -2;
      refused("PROPOSED ownership below -1 refused",
              derive(identity, 0, fx.extent, fx.top_k, fx.ids, fx.weights, owner, fx.helpers)); }
    // Identity: the sidecar is the ticket binding; an unbound one proves nothing.
    refused("PROPOSED zero ticket refused", derive({0, 3, 1}, 0, fx.extent, fx.top_k,
            fx.ids, fx.weights, fx.owner, fx.helpers));
    refused("PROPOSED zero epoch refused", derive({17, 0, 1}, 0, fx.extent, fx.top_k,
            fx.ids, fx.weights, fx.owner, fx.helpers));
    refused("PROPOSED generation slot out of range refused", derive({17, 3, r3::moe_shm::v26::kGenerationSlots}, 0, fx.extent, fx.top_k,
            fx.ids, fx.weights, fx.owner, fx.helpers));
    // Pass interval: row_base + extent must still fit a parent token.
    refused("PROPOSED row_base + extent past UINT32_MAX refused",
            derive(identity, UINT32_MAX, 1, fx.top_k,
                   std::vector<int32_t>(fx.ids.begin(), fx.ids.begin() + fx.top_k),
                   std::vector<uint16_t>(fx.weights.begin(), fx.weights.begin() + fx.top_k),
                   fx.owner, fx.helpers));
}

static void test_deterministic_output() {
    const Fixture fx = make_fixture(5, 4, 3);
    const uint32_t row_base = 2 * fx.extent + 1;
    const Sidecar a = derive_fixture(fx, row_base);
    const Sidecar b = derive_fixture(fx, row_base);
    check(sidecars_equal(a, b), "PROPOSED identical inputs derive an identical sidecar");
    // The same snapshot in fresh storage derives the same sidecar: the result
    // depends only on the inputs, not on their containers.
    std::vector<int32_t> ids(fx.ids.begin(), fx.ids.end());
    std::vector<uint16_t> weights(fx.weights.begin(), fx.weights.end());
    std::vector<int32_t> owner(fx.owner.begin(), fx.owner.end());
    const Sidecar c = derive(identity, row_base, fx.extent, fx.top_k, ids, weights, owner, fx.helpers);
    check(sidecars_equal(a, c), "PROPOSED same snapshot in different storage derives the same sidecar");
}

int main() {
    test_membership_by_ownership_map();
    test_row_base_normalisation();
    test_zero_weights_kept();
    test_invalid_dimensions_refused();
    test_deterministic_output();
    std::printf("F3 route sidecar derive: %u checks passed; production does not call the sidecar yet\n", checks);
}
