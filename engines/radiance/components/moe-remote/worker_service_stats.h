#pragma once
// Helper-side service-time totals, kept for every sampled request whether or not the live placement policy is on.
//
// Inputs are the samples the lanes already take (HIP events around a sampled request, read after its lane has
// synced), so recording adds no device query, no synchronisation and no allocation: each lane thread is the only
// writer of its own slots, and the totals are read after the lanes have joined (Lanes::report). Large lanes are
// sampled on every request and give service time against the exact number of routed expert-rows, from which a fixed
// cost and a cost per routed row are fitted by least squares. Small lanes serve a fixed row count per lane class and
// are sampled on one request in 64; their routed rows are not recorded (a small lane pre-queues several requests, so
// its row counts may already describe a later one), so only the mean service time is kept for each class.
//
// The fit is the input a card-speed rule needs: a card's time for a layer's work is fixed + per_row * routed rows.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace r3::service {

struct Series {
    uint64_t n = 0;
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    void add(double x, double y) {
        ++n; sx += x; sy += y; sxx += x * x; sxy += x * y;
    }
    void merge(const Series& o) {
        n += o.n; sx += o.sx; sy += o.sy; sxx += o.sxx; sxy += o.sxy;
    }
    // Least squares y = fixed + slope * x. False when there are fewer than two samples or every x is equal (the
    // fixed cost and the slope cannot be told apart then).
    bool fit(double* fixed, double* slope) const {
        if (n < 2) return false;
        const double dn = (double)n;
        const double den = dn * sxx - sx * sx;
        if (!(den > 1e-9 * dn * sxx)) return false;
        const double b = (dn * sxy - sx * sy) / den;
        *slope = b;
        *fixed = (sy - b * sx) / dn;
        return true;
    }
};

struct SmallTotals {
    uint64_t n = 0;
    double us = 0;
};

class Stats {
public:
    Stats(uint32_t lanes, uint32_t lanes_per_class, uint32_t small_classes)
        : per_class_(lanes_per_class), small_classes_(small_classes), large_(lanes), small_(lanes) {}

    // One sampled large-lane request: service time in us for `routed_rows` expert-rows. Rejects non-finite or
    // non-positive input, as the policy source does.
    void record_large(uint32_t lane, uint64_t routed_rows, double us) {
        if (lane >= large_.size() || !routed_rows || !std::isfinite(us) || us <= 0) return;
        large_[lane].add((double)routed_rows, us);
    }
    // One sampled small-lane request: elapsed us.
    void record_small(uint32_t lane, double us) {
        if (lane >= small_.size() || !std::isfinite(us) || us <= 0) return;
        ++small_[lane].n;
        small_[lane].us += us;
    }

    bool is_small(uint32_t lane) const { return per_class_ && lane / per_class_ < small_classes_; }

    Series large_total() const {
        Series s;
        for (uint32_t l = 0; l < large_.size(); ++l)
            if (!is_small(l)) s.merge(large_[l]);
        return s;
    }
    SmallTotals small_class(uint32_t cls) const {
        SmallTotals t;
        for (uint32_t l = 0; l < small_.size(); ++l)
            if (per_class_ && l / per_class_ == cls) { t.n += small_[l].n; t.us += small_[l].us; }
        return t;
    }

    // One line for the large lanes and one for each small class that has samples. `class_rows[c]` is the row limit
    // of small class c. The line is stable text for a parser: key=value pairs.
    void report(std::FILE* out, const uint32_t* class_rows) const {
        const Series s = large_total();
        double fixed = 0, slope = 0;
        const bool fitted = s.fit(&fixed, &slope);
        if (s.n)
            std::fprintf(out, "r3_moe_worker: service large samples=%llu mean_routed_rows=%.1f mean_us=%.2f fit=%s "
                              "fixed_us=%.2f us_per_routed_row=%.4f\n",
                         (unsigned long long)s.n, s.sx / (double)s.n, s.sy / (double)s.n, fitted ? "ok" : "none",
                         fitted ? fixed : 0.0, fitted ? slope : 0.0);
        for (uint32_t c = 0; c < small_classes_; ++c) {
            const SmallTotals t = small_class(c);
            if (t.n)
                std::fprintf(out, "r3_moe_worker: service small class=%u rows_le=%u samples=%llu mean_us=%.2f\n", c,
                             class_rows ? class_rows[c] : 0u, (unsigned long long)t.n, t.us / (double)t.n);
        }
    }

private:
    uint32_t per_class_, small_classes_;
    std::vector<Series> large_;
    std::vector<SmallTotals> small_;
};

}  // namespace r3::service
