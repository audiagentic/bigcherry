/* Native helper executor is not implemented. This is deliberately NOT a
 * declare/step test: characterize the real production identity predicate and
 * the proposed independent completeness model without faking native issue.
 */
#include "mailbox_completion.h"
#include "mailbox_route_expected.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace expected = r3::mailbox_route_expected;
static void check(bool ok, const char* name) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", name); std::exit(1); }
}

int main() {
    // Synthetic protocol inputs, not tuning constants or model geometry.
    const std::vector<std::vector<int32_t>> router{{0, 1}, {1, 0}};
    const std::vector<int32_t> owner{0, 1};
    const uint32_t rows = router.size(), top_k = router.front().size();
    std::vector<int32_t> ids;
    for (const auto& row : router) {
        check(row.size() == top_k, "rectangular router fixture");
        ids.insert(ids.end(), row.begin(), row.end());
    }
    // Zero weights remain expected routes, not evidence of nonparticipation.
    const std::vector<uint16_t> weights(ids.size(), 0);
    StepTicket ticket{};
    ticket.ticket_id = 1;
    ticket.placement_epoch = 1;
    const expected::Identity identity{ticket.ticket_id, ticket.placement_epoch,
                                      ticket.generation_slot};
    r3::moe_shm::Request request{};
    request.sequence = 1;
    request.placement_epoch = ticket.placement_epoch;
    request.generation_slot = ticket.generation_slot;
    request.rows = rows;

    unsigned omissions = 0;
    for (uint32_t helper = 0; helper < owner.size(); ++helper) {
        const auto plan = expected::derive(identity, helper, rows, top_k, ids, weights,
            owner, {{0, rows, request.sequence, identity.epoch, identity.generation_slot, {}}});
        check(plan.valid && !plan.routes.empty(), "independent unmasked expectation valid");
        expected::Chunk full{0, request.sequence, identity, uint32_t(plan.routes.size()), true, {}};
        for (const auto& route : plan.routes)
            full.claims.push_back({route.key, helper, route.weight});
        request.route_count = full.count;
        check(r3::mailbox_completion::matches_request(ticket, request.sequence, request),
              "READ real request identity predicate accepts matching full request");
        check(expected::evaluate(plan, {full}, false).complete(),
              "PROPOSED model accepts complete route union");
        for (size_t slot = 0; slot < full.claims.size(); ++slot) {
            auto shortened = full;
            const auto missing = shortened.claims[slot].key;
            shortened.claims.erase(shortened.claims.begin() + slot);
            shortened.count = shortened.claims.size();
            request.route_count = shortened.count;
            check(r3::mailbox_completion::matches_request(ticket, request.sequence, request),
                  "READ real identity predicate does not detect omitted expected slot");
            const auto verdict = expected::evaluate(plan, {shortened}, false);
            check(!verdict.complete() && verdict.invalid && !verdict.pending &&
                  verdict.missing == std::vector<expected::Key>{missing},
                  "PROPOSED completed omission refused with exact missing key");
            shortened.done = false;
            check(expected::evaluate(plan, {shortened}, false).pending,
                  "PROPOSED unfinished omission stays pending");
            ++omissions;
        }
        request.route_count = 0;
        check(r3::mailbox_completion::matches_request(ticket, request.sequence, request),
              "READ identity predicate alone accepts zero count; full mark kernel does not");
        check(!expected::evaluate(plan, {}, false).complete(),
              "PROPOSED wholly absent helper cannot complete");
    }
    ++request.placement_epoch;
    check(!r3::mailbox_completion::matches_request(ticket, request.sequence, request),
          "READ real predicate rejects stale epoch control");
    check(omissions == ids.size(), "every expected slot omitted once across helpers");
    std::printf("F3 native seam: %u single-slot omissions; real identity predicate accepts, "
                "PROPOSED model refuses. Native helper declare/step NOT EXECUTED: "
                "executor/request/result binding absent. No hang/stale-row conclusion.\n", omissions);
}
