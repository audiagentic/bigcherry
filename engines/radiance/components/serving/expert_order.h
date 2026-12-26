// Optional whole-expert placement. The existing split still owns all rank boundaries.
#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace bc::serving {
struct ExpertOrder {
    std::vector<int32_t> checkpoint_id; // indexed by global router label
    std::vector<uint64_t> before, after; // recorded selections per rank
};

inline ExpertOrder balance_experts(const std::vector<uint64_t>& use, const std::vector<int64_t>& slots) {
    if (slots.empty() || use.empty() || use.size() > INT32_MAX)
        throw std::invalid_argument("expert order requires experts and ranks");
    ExpertOrder result;
    result.before.resize(slots.size());
    result.after.resize(slots.size());
    std::vector<size_t> next, end;
    size_t offset = 0;
    uint64_t total = 0;
    for (size_t r = 0; r < slots.size(); ++r) {
        if (slots[r] <= 0 || static_cast<uint64_t>(slots[r]) > use.size() - offset)
            throw std::invalid_argument("expert count disagrees with split");
        next.push_back(offset);
        end.push_back(offset + slots[r]);
        for (; offset < end.back(); ++offset) {
            if (use[offset] > UINT64_MAX - total)
                throw std::overflow_error("expert use total exceeds uint64");
            total += use[offset];
            result.before[r] += use[offset];
        }
    }
    if (offset != use.size() || !total)
        throw std::invalid_argument("incomplete expert order or empty routed layer");

    std::vector<int32_t> ids(use.size());
    std::iota(ids.begin(), ids.end(), 0);
    std::sort(ids.begin(), ids.end(), [&](int32_t a, int32_t b) {
        return use[a] != use[b] ? use[a] > use[b] : a < b;
    });
    result.checkpoint_id.resize(ids.size());
    for (int32_t id : ids) {
        size_t best = slots.size();
        // Compare selections per assigned place exactly. Strict inequality keeps
        // the lower rank on a tie. A 64-bit count times a 31-bit capacity fits.
        for (size_t r = 0; r < slots.size(); ++r) {
            if (next[r] == end[r]) continue;
            if (best == slots.size() ||
                static_cast<unsigned __int128>(result.after[r]) * slots[best] <
                    static_cast<unsigned __int128>(result.after[best]) * slots[r])
                best = r;
        }
        // The validated capacities sum to ids.size(), so a slot is always available.
        result.checkpoint_id[next[best]++] = id;
        result.after[best] += use[id];
    }
    return result;
}
} // namespace bc::serving
