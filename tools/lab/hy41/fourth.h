#pragma once
#include "hy41_split.h"
// One private decode channel per TP rank. Each rank retains the
// ability to execute all of its own routes locally.
namespace fourth {
constexpr int layers = 41, local = hy41_split::max_width, copies = 96, hidden = 1536;
constexpr int owners = hy41_split::ranks, experts = hy41_split::total, tile_size = 4;
constexpr int row_limit = 1024, batch = 8, top = 16;
// Two proposals plus the anchor for each client. Keep admission at eight clients.
constexpr int queue_rows = 3 * batch, max_routes = queue_rows * top;
static_assert(tile_size <= 256 && tile_size <= max_routes);
constexpr unsigned gate_bytes = 2433024, expert_bytes = 3649536;
#ifdef __HIPCC__
#define FOURTH_FN __host__ __device__
#else
#define FOURTH_FN
#endif
// Original model IDs, before the per-rank scatter subtracts the base.
inline int base(int owner) { return hy41_split::current().edge[owner]; }
static_assert(copies % (8 * owners) == 0);
// The first slot of each tile or new token carries a weighted partial sum.
FOURTH_FN constexpr bool starts_group(int i, int slot, int prev) {
    return i % tile_size == 0 || slot / top != prev / top;
}
// One more cold expert per layer for each step of held KV (in MiB).
// A small floor permits measuring a short-context control.
FOURTH_FN constexpr int active(int held_mib, int floor, int step) {
    return held_mib < 0 ? 0 : (held_mib / step >= copies - floor ? copies : floor + held_mib / step);
}
FOURTH_FN constexpr bool eligible(int order, int width) {
    return order >= 0 && order < width && order < copies;
}
#undef FOURTH_FN
} // namespace fourth
