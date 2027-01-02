// Lab-only policy for a causal block drafter with one active drafting lane.
#pragma once
#include <charconv>
#include <cstdlib>
#include <string_view>

namespace hy_verify {
// -1 delegates to Radiance, 0 measures just the first proposal. A positive
// value prices an additional verification row as a percent of a depth-one step.
inline int parse(std::string_view text) {
    if (text.empty()) return -1;
    if (text == "one") return 0;
    int v = 0;
    const auto last = text.data() + text.size();
    const auto result = std::from_chars(text.data(), last, v);
    return result.ec == std::errc{} && result.ptr == last && v > 0 && v <= 100 ? v : -2;
}

inline int price() {
    static const int value = [] {
        const char* p = std::getenv("HY41_VERIFY_ROW_PCT");
        return parse(p ? p : "");
    }();
    return value;
}

// The block has already been paid for. An extra row returns one more
// token only if its whole prefix survives. Later conditional probabilities
// cannot compensate for rejecting an earlier token. Keep the shorter tie.
inline int window(const float* conditional, int limit, int percent) {
    if (limit < 1) return 0;
    if (!percent) return 1;
    double survive = conditional[0], tokens = 1.0 + survive;
    const double row = percent / 100.0;
    for (int i = 1; i < limit; ++i) {
        survive *= conditional[i];
        if (!(survive * (1 + (i - 1) * row) > tokens * row)) return i;
        tokens += survive;
    }
    return limit;
}
}
