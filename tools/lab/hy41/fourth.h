#pragma once
// One private, single-model decode stream. Top-16 routes keep their
// original score and slot. The primary can execute every route locally.
namespace fourth {
constexpr int layers = 41, local = 168, copies = 96, hidden = 1536;
constexpr int batch = 8, top = 16, max_routes = batch * top;
constexpr unsigned gate_bytes = 2433024, expert_bytes = 3649536;
#ifdef __HIPCC__
#define FOURTH_FN __host__ __device__
#else
#define FOURTH_FN
#endif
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
