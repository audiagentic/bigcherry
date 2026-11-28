#pragma once
/* Start-up check of a live engine memory plan against the manifest's expected one (spec §5.2, amendment 5; RSC08
 * acceptance). Typed, structured: invalid input is BC_CFG_INVALID_VALUE, stable drift BC_CFG_PLAN_MISMATCH, and a
 * live split that cannot hold what the plan requires BC_CFG_ADMISSION_REFUSED. The shared vectors in
 * docs/design/serving-manifest-v2/admission-vectors.json are the cases it must reproduce. */
#include "error.h"
#include "serving_types.h"

#include <cstdint>
#include <string_view>
#include <vector>

namespace bc::serving::v2 {

/* The KV share the refit raises toward: max(one full-length session's KV, ceil(kv_ceiling * ppm / 10^6)), without a
 * product past 2^63. A preference, not a requirement: no start is refused for a smaller pool. */
int64_t kv_preferred(int64_t kv_ceiling, int64_t kv_one_session, int64_t kv_backing_floor_ppm);

/* The kv_backing_floor.fraction_ppm range, [0, 1000000): the one validator for the manifest's calibration value. */
Status check_kv_backing_floor_ppm(int64_t kv_backing_floor_ppm);

/* What an admitted start-up had to spare, and the resolved KV budget against one full-length session's KV. For the
 * engine's one start-up line; meaningful after check_engine_plan admitted. */
struct AdmissionMargins {
    int64_t required_total;   // statics + live experts + live stage + resolved KV
    int64_t claimable;        // live
    int64_t kv_resolved;      // live
    int64_t kv_one_session;
};
AdmissionMargins admission_margins(const EnginePlan& expected, const EnginePlan& live);

/* Refit elastic weights/KV to exact MiB pools, the KV share raised toward
 * kv_preferred as far as the experts can give above their floor.
 * Independent pool rounding must fit live claimable bytes; the measured
 * expert floor is never spent to make room, and a split that took the experts
 * below it (one session too large to fit beside it) is raised back to it. */
struct ServingPools {
    int64_t experts_bytes;
    int64_t kv_bytes;
    int64_t weights_mib;
    int64_t kv_mib;
};
Result<ServingPools> refit_serving_pools(int64_t claimable, int64_t statics,
                                                int64_t experts, int64_t stage,
                                                int64_t expert_floor, int64_t kv,
                                                int64_t kv_one_session, int64_t kv_ceiling,
                                                int64_t kv_backing_floor_ppm);

/* S5's host allocation admission, measured at the same pre-weight decision.
 * No guessed RAM/pin cap or byte constants: call only with a readable bound
 * and the remaining allocations actually requested. */
Status check_host_room(std::string_view resource, int64_t available_bytes,
                       int64_t headroom_bytes,
                       const std::vector<std::pair<std::string, int64_t>>& components);

/* Checks, in order: every VRAM term a byte count (invalid value); stable facts by exact
 * equality - host consumers (name, bytes, residence, inventory), checkpoints, one session's KV, host_pool_mib, statics,
 * expert floor and ceiling, KV ceiling, card count and expert-plane geometry, card capacity as a minimum (plan
 * mismatch); then admission on the live split - experts >= expert_floor, claimable >= statics + experts + stage +
 * kv_resolved (admission refused). */
Status check_engine_plan(const EnginePlan& expected, const EnginePlan& live, std::string_view device_bdf = {});

}  // namespace bc::serving::v2
