/* Engine GPU route-mark identity: each pass has a device-local ticket copy.
 * The route-mark validates engine-owned Request identity before either add
 * or shadow reads helper output; wait only acquires the helper's exact
 * done_sequence and checks its status, as on main. The helper's independent
 * last epoch/slot identity is corroborated at drain ACK. The predicate is
 * shared with card-free tests. mailbox_claim_log.h additionally binds every
 * helper envelope and attempted claim to the immutable engine snapshot; its
 * stream-ordered finalizer must succeed before a reader may execute. */
#pragma once
#include "moe_remote_hook.h"
#include "moe_remote_shm.h"
#include <cstdint>
#if defined(__HIPCC__)
#define R3_MAILBOX_HD __host__ __device__
#else
#define R3_MAILBOX_HD
#endif

namespace r3 { namespace mailbox_completion {
using namespace moe_shm;
// Published scratch consists of one flag per live helper/rank slot, one
// combine-generation word, a mirror per actual chunk, and four ticket words.
// Derive this from validated runtime geometry, not a compiled maximum.
R3_MAILBOX_HD constexpr uint32_t published_ticket_offset(uint32_t slots, uint32_t max_rows) {
    return slots + 1u + (max_rows + kCombineChunkRows - 1u) / kCombineChunkRows;
}

/* The pass copy, not the rank's mutable ticket cell. Reject a 32-bit slot
 * before narrowing to the wire ticket's uint8_t generation_slot. */
R3_MAILBOX_HD inline bool pass_ticket(const uint32_t* published, uint32_t ticket_offset, StepTicket* out) {
    if (!published || !out) return false;
    const uint32_t slot = published[ticket_offset + 3];
    const uint64_t id = (uint64_t)published[ticket_offset] |
                        ((uint64_t)published[ticket_offset + 1] << 32);
    const uint32_t epoch = published[ticket_offset + 2];
    if (!id || !epoch || slot > 1) return false;
    StepTicket t{};
    t.ticket_id = id;
    t.placement_epoch = epoch;
    t.generation_slot = (uint8_t)slot;
    *out = t;
    return true;
}

/* These are engine-owned Request words, immutable from release of
 * request_sequence until the existing ledger's final consumption event. */
R3_MAILBOX_HD inline bool matches_request(const StepTicket& t, uint32_t sequence,
                                           const Request& q) {
    return t.ticket_id && t.placement_epoch && t.generation_slot < 2 &&
           !t.reserved[0] && !t.reserved[1] && !t.reserved[2] &&
           sequence && q.sequence == sequence &&
           q.placement_epoch == t.placement_epoch &&
           q.generation_slot == t.generation_slot;
}

// Copy only engine-owned immutable claim envelope words. Helpers concurrently
// write completion/status/trace words; those are acquired by the existing
// output wait after claim finalization and are not input authorization.
R3_MAILBOX_HD inline Request claim_envelope(const Request& q) {
    Request e{};
    e.sequence=q.sequence; e.placement_epoch=q.placement_epoch; e.generation_slot=q.generation_slot;
    e.layer=q.layer; e.slot=q.slot; e.world=q.world; e.rows=q.rows; e.hidden=q.hidden;
    e.route_count=q.route_count; e.route_offset=q.route_offset;
    e.result_offset=q.result_offset; e.result_stride=q.result_stride;
    e.helper=q.helper; e.lane=q.lane; e.lane_slot=q.lane_slot;
    e.row_base=q.row_base; e.consumer=q.consumer;
    return e;
}

}} // namespace r3::mailbox_completion
#undef R3_MAILBOX_HD
