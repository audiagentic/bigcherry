/* HOST-ONLY: CHARACTERIZED retained decisions and PROPOSED native protocol.
 * Retained kernels do NOT call this header; production still has NO expected-
 * route completeness check. This is no atomicity, visibility or device proof.
 *
 * CHARACTERIZED (source line references are to retained code):
 * moe_mailbox_ops.hip:286-293,320-321 allocates/publishes no request for a
 * helper with route_count=0. Its published slot stays zero (205,378).
 * slot_request:401-404 returns null for an unpublished slot; wait:437 and
 * mark:526-527 skip it. This is no-request participation, not an empty ACK.
 * A published zero-count request traps at mark:538-540.
 * mailbox_completion.h:45-52 requires nonzero sequence and matching epoch/slot;
 * Request has no ticket ID (moe_remote_shm.h:488-499).
 * ChunkDescriptor is a sequence matrix/done table (moe_remote_shm.h:477-480).
 * worker_combine.h:176-178 skips unpublished helpers; 218-226 waits every
 * combine row subchunk of participating helpers using their REQUEST sequence,
 * including row ranges with no routes. No per-subchunk route-count record.
 * mark:545-550 checks bounds/weight/duplicate CAS; merge:631-652 suppresses
 * local remote-slots and adds each helper weighted row once.
 *
 * PROPOSED: all types/functions below the characterized namespace, except
 * select(), model an additional independent expected-set protocol. Retained
 * code defines NO completion rule for these independent ChunkPlan/Chunk
 * records. They are NOT wire Request or existing combine subchunks.
 * Dense contiguous coverage, nonzero per-plan sequences, independent counts,
 * claim-attempt logs, ticket equality and mandatory ACKs even for empty planned
 * chunks are proposals: explicit coverage/ACKs distinguish unfinished work
 * from absent claims. This deliberately changes zero-route helper publication
 * if such a helper is given a plan; it is NOT an adapter for retained slots.
 * Native integration must adopt this proposal explicitly or revise the plan
 * representation to omit unpublished ranges and bind only participating work.
 * No such protocol choice or runtime integration is made by this host model.
 * Snapshot router ids/weights and ownership BEFORE masking ids; never derive
 * expectations from returned routes/count/marks. A seam must bind immutable
 * inputs, retain claim failures and gate readiness after completion/acquire.
 */
#pragma once
#include "mailbox_route_contract.h"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace r3 { namespace mailbox_route_expected {
// CHARACTERIZED source predicates only; copied decisions, not runtime guards.
namespace characterized {
inline bool publishes_helper(uint32_t route_count) { return route_count != 0; }
inline bool waits_for_slot(uint32_t published) { return published != 0; }
inline bool mark_count_valid(uint32_t count, uint32_t rows, uint32_t top_k) {
    return count != 0 && count <= uint64_t(rows) * top_k;
}
} // namespace characterized

// PROPOSED expected-set protocol (see rationale and wire mapping above).
struct Key {
    uint32_t token, slot;
    bool operator==(const Key& b) const { return token == b.token && slot == b.slot; }
    bool operator<(const Key& b) const { return token < b.token || (token == b.token && slot < b.slot); }
};
struct Route { Key key; uint16_t weight; };
struct Identity { uint64_t ticket; uint32_t epoch, generation_slot; };
inline bool same_identity(Identity a, Identity b) {
    return a.ticket != 0 && a.epoch != 0 && a.generation_slot < 2 &&
        a.ticket == b.ticket && a.epoch == b.epoch && a.generation_slot == b.generation_slot;
}
struct ChunkPlan {
    uint32_t begin, end, sequence; // half-open token interval; nonzero per-chunk sequence
    uint32_t epoch, generation_slot;
    std::vector<Route> routes; // derived, never copied from observed count
};
struct Expected {
    Identity identity;
    uint32_t helper;
    bool valid = true;
    std::vector<Route> routes;
    std::vector<ChunkPlan> chunks;
};
// Dense router arrays have rows*top_k entries; owner[expert] is helper or -1
// for local. Zero weights are still routes; equality is on exact BF16 bits.
inline Expected derive(Identity identity, uint32_t helper, uint32_t rows, uint32_t top_k,
                       const std::vector<int32_t>& ids, const std::vector<uint16_t>& weights,
                       const std::vector<int32_t>& owner, std::vector<ChunkPlan> chunks) {
    Expected e{identity, helper, true, {}, std::move(chunks)};
    e.valid = same_identity(identity, identity) && top_k != 0 &&
        ids.size() == uint64_t(rows)*top_k && weights.size() == ids.size();
    uint32_t next = 0;
    for (auto& c : e.chunks) {
        c.routes.clear();
        e.valid = e.valid && c.begin == next && c.end >= c.begin && c.end <= rows &&
            c.sequence != 0 && c.epoch == identity.epoch && c.generation_slot == identity.generation_slot;
        next = c.end;
    }
    e.valid = e.valid && next == rows;
    if (!e.valid) return e;
    for (uint32_t t = 0; t < rows; ++t) for (uint32_t s = 0; s < top_k; ++s) {
        const auto at = uint64_t(t)*top_k+s;
        const int32_t id = ids[at];
        if (id < 0 || uint64_t(id) >= owner.size()) { e.valid = false; continue; }
        if (owner[id] != int64_t(helper)) continue;
        Route r{{t,s},weights[at]};
        e.routes.push_back(r);
        for (auto& c : e.chunks) if (t >= c.begin && t < c.end) c.routes.push_back(r);
    }
    return e;
}
struct Claim { Key key; uint32_t helper; uint16_t weight; };
struct Chunk {
    uint32_t index, sequence;
    Identity identity;
    uint32_t count; // observed declared route count, independent of claim vector
    bool done;
    std::vector<Claim> claims;
};
struct Verdict {
    std::vector<Key> missing, duplicate, unexpected, wrong_helper, wrong_weight;
    bool stale = false, cancelled = false, invalid = false, pending = false;
    bool complete() const {
        return missing.empty() && duplicate.empty() && unexpected.empty() &&
            wrong_helper.empty() && wrong_weight.empty() && !stale && !cancelled && !invalid && !pending;
    }
};
inline void unique_keys(std::vector<Key>& keys) {
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
}
// PROPOSED evaluator precondition: cancelled must be authoritative lifecycle
// state latched by the caller for this immutable request identity. Once true,
// it must remain true on every later evaluation of that request. This function
// is stateless: supplying false later can return complete; it neither implements
// nor proves cancellation latching, request retirement or restart handling.
inline Verdict evaluate(const Expected& e, const std::vector<Chunk>& observed, bool cancelled) {
    Verdict v;
    v.cancelled = cancelled;
    v.invalid = !e.valid;
    std::vector<Key> seen;
    std::vector<bool> arrived(e.chunks.size(), false);
    for (const auto& c : observed) {
        if (c.index >= e.chunks.size()) { v.invalid = true; continue; }
        const auto& p = e.chunks[c.index];
        if (!same_identity(e.identity, c.identity) || c.sequence != p.sequence ||
            c.identity.epoch != p.epoch || c.identity.generation_slot != p.generation_slot) {
            v.stale = true; continue;
        }
        if (arrived[c.index]) v.invalid = true; // replayed chunk is not a new completion
        arrived[c.index] = true;
        v.pending = v.pending || !c.done;
        if (c.count != p.routes.size() || c.count != c.claims.size()) v.invalid = true;
        for (const auto& m : c.claims) {
            const auto expected = std::find_if(p.routes.begin(), p.routes.end(),
                [&](const Route& r) { return r.key == m.key; });
            if (std::find(seen.begin(), seen.end(), m.key) != seen.end()) v.duplicate.push_back(m.key);
            seen.push_back(m.key);
            if (expected == p.routes.end()) v.unexpected.push_back(m.key);
            if (m.helper != e.helper) v.wrong_helper.push_back(m.key);
            if (expected != p.routes.end() && m.weight != expected->weight) v.wrong_weight.push_back(m.key);
        }
    }
    for (bool a : arrived) v.pending = v.pending || !a;
    for (const auto& r : e.routes)
        if (std::find(seen.begin(), seen.end(), r.key) == seen.end()) v.missing.push_back(r.key);
    unique_keys(v.missing); unique_keys(v.duplicate); unique_keys(v.unexpected);
    unique_keys(v.wrong_helper); unique_keys(v.wrong_weight);
    return v;
}
// CHARACTERIZED retained mark/merge source selection (citations above).
// Selection, not arithmetic/TP all-reduce proof. Remote rows are weighted sums
// per helper/token, added once, not once per marked slot. Shadow mode compares
// remote against local; shadow_missing is an error, not a fallback choice.
enum class Source { none, local, remote, invalid };
struct Selection { Source source; uint32_t rank; bool shadow_missing; };
inline Selection select(uint32_t layer, uint32_t world, uint32_t rank,
                        mailbox_route_contract::Slot slot) {
    if (!world || rank >= world) return {Source::invalid, rank, false};
    const uint32_t consumer = layer % world;
    if (slot.remote && rank != consumer) return {Source::invalid, rank, false};
    return {slot.remote ? Source::remote : (slot.use_local() ? Source::local : Source::none),
            slot.remote ? consumer : rank, slot.shadow_missing()};
}
}} // namespace r3::mailbox_route_expected
