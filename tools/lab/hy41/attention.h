#pragma once
#include <cstdlib>

// One shared parse for serving admission and the architecture. Remote shares
// are per peer. Full-history layers move in untapped pairs from the trunk.
namespace hy41_attention {
struct Plan {
    int publish = 0, window = 0, projection = 0, pairs = 0, gate_rows = 0;
    bool valid() const {
        const auto share = [](int n) { return n == 0 || n == 8 || n == 16; };
        return (publish == 0 || publish == 1) && share(window) && share(projection) &&
               !(window && projection) && pairs >= 0 && pairs <= 3 &&
               gate_rows >= 0 && gate_rows <= 16 && (!gate_rows || (!window && !projection));
    }
    int owner(int layer) const {
        if (layer < 1 || layer >= 8*pairs || (layer-1)%4) return 0;
        return 1 + (layer-1)/4%2;
    }
    int heads(int rank) const { return rank ? window : 64 - 2*window; }
    int first(int rank) const { return rank ? 64 - (3-rank)*window : 0; }
};
inline Plan current() {
    auto get = [](const char* key) {
        const char* s = std::getenv(key);
        if (!s) return 0;
        char* end = nullptr;
        const auto v = std::strtol(s, &end, 10);
        return end != s && !*end && v >= 0 && v <= 64 ? int(v) : -1;
    };
    return {get("HY41_BROADCAST"), get("HY41_WINDOW"), get("HY41_PROJECTION"), get("HY41_PAIRS"), get("HY41_GATE_ROWS")};
}
}
