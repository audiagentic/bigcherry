/* RSC56 section 15 step B: which of a slot's small lanes works ahead. Only that lane keeps requests queued before they
 * are published; the others queue a request when it arrives. An armed lane costs the lane that is working time on the
 * card. Pure: the calls are the caller's. */
#pragma once
#include <cstdint>

namespace r3 { namespace lane_in_use {

constexpr uint32_t kClasses = 4;

/* One slot's small lanes, by size class. Not thread safe. */
struct Choice {
    uint32_t main = 0;                /* the smallest class at a start: one client's steps */
    uint32_t total = 0, seen[kClasses] = {};

    /* `n` requests of class `cls` finished. After `window` of them (two steps' worth) the class that took more than half
     * becomes the main one; with no such class the main one stays. */
    uint32_t finished(uint32_t cls, uint32_t n, uint32_t window) {
        if (cls >= kClasses) return main;
        seen[cls] += n;
        total += n;
        if (total < window) return main;
        for (uint32_t c = 0; c < kClasses; ++c)
            if (seen[c] > total / 2) main = c;
        for (uint32_t& s : seen) s = 0;
        total = 0;
        return main;
    }
};

}} // namespace r3::lane_in_use
