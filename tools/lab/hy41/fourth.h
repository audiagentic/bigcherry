#pragma once
#include "hy41_split.h"
// One private decode channel per TP rank. Each rank retains the
// ability to execute all of its own routes locally.
namespace fourth {
constexpr int layers = 41, local = hy41_split::max_width, copies = 96, hidden = 1536;
constexpr int owners = hy41_split::ranks, experts = hy41_split::total, tile_size = 4;
// Eight clients verifying two draft tokens can issue 24 rows.
#ifndef HY41_FOURTH_ROWS
#define HY41_FOURTH_ROWS 8
#endif
// The 1024-row variant keeps the 8-row decode queue intact.
constexpr int row_limit = HY41_FOURTH_ROWS;
constexpr int batch = row_limit == 1024 ? 8 : row_limit, top = 16, max_routes = batch * top;
static_assert(batch == 8 || batch == 24);
constexpr unsigned gate_bytes = 2433024, expert_bytes = 3649536;
#ifdef __HIPCC__
#define FOURTH_FN __host__ __device__
#else
#define FOURTH_FN
#endif
// Original model IDs, before the per-rank scatter subtracts the base.
inline int base(int owner) { return hy41_split::current().edge[owner]; }
static_assert(copies % (8 * owners) == 0);
// A group cannot cross a stream or a graph replay boundary. The first
// slot of each group carries its partial sum back to the owning rank.
FOURTH_FN constexpr bool starts_group(int i, int first, int slot, int prev) {
    int start = i >= first ? first : 0;
    return (i - start) % tile_size == 0 || slot / top != prev / top;
}
// Split only a sufficiently wide group. A zero threshold keeps one lane.
FOURTH_FN constexpr int partition(int n, int threshold) {
    return threshold > 1 && n >= threshold ? (n + 1) / 2 : n;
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
