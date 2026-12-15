// Card-free test of the helper's service-time totals: the least-squares fit, the lane-class split and the report text.
#include "worker_service_stats.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using r3::service::Series;
using r3::service::Stats;

static void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "service stats FAIL: %s\n", why); std::exit(1); }
}
static bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

static std::string capture(const Stats& s, const uint32_t* rows) {
    std::FILE* f = std::tmpfile();
    check(f != nullptr, "tmpfile");
    s.report(f, rows);
    std::fflush(f);
    std::rewind(f);
    std::string out;
    char buf[512];
    while (std::fgets(buf, sizeof buf, f)) out += buf;
    std::fclose(f);
    return out;
}

int main() {
    // Exact line y = 1700 + 0.00191 * x recovers its fixed cost and slope.
    {
        Series s;
        for (double x : {500.0, 1000.0, 4000.0, 9000.0, 20000.0}) s.add(x, 1700.0 + 0.00191 * x);
        double fixed = 0, slope = 0;
        check(s.fit(&fixed, &slope), "fit of a line");
        check(near(fixed, 1700.0, 1e-6) && near(slope, 0.00191, 1e-9), "line recovered");
    }
    // Fewer than two samples, or one repeated x: no fit, never a made-up one.
    {
        Series s;
        double f = 0, m = 0;
        check(!s.fit(&f, &m), "empty");
        s.add(100, 5);
        check(!s.fit(&f, &m), "one sample");
        s.add(100, 7);
        check(!s.fit(&f, &m), "equal x");
    }
    // Merging two series equals one series over all the samples.
    {
        Series a, b, all;
        for (int i = 1; i <= 6; ++i) {
            const double x = 300.0 * i, y = 40.0 + 0.5 * x + (i % 2 ? 3.0 : -3.0);
            (i <= 3 ? a : b).add(x, y);
            all.add(x, y);
        }
        a.merge(b);
        double f1, m1, f2, m2;
        check(a.fit(&f1, &m1) && all.fit(&f2, &m2) && near(f1, f2, 1e-9) && near(m1, m2, 1e-12), "merge equals whole");
    }
    // Lane split: 2 lanes per class, 4 small classes, so lanes 0..7 are small and lane 8 and up are large.
    {
        Stats s(10, 2, 4);
        check(s.is_small(0) && s.is_small(7) && !s.is_small(8) && !s.is_small(9), "lane classes");
        s.record_small(0, 100.0);
        s.record_small(1, 200.0);   // class 0
        s.record_small(2, 50.0);    // class 1
        s.record_large(8, 1000, 2000.0);
        s.record_large(9, 3000, 3000.0);
        s.record_large(9, 3000, 3000.0);
        s.record_small(0, -1.0);    // rejected
        s.record_small(0, std::nan(""));
        s.record_large(8, 0, 5.0);
        s.record_large(8, 10, 0.0);
        s.record_large(42, 10, 5.0);
        check(s.small_class(0).n == 2 && near(s.small_class(0).us, 300.0, 1e-9), "small class 0 totals");
        check(s.small_class(1).n == 1 && s.small_class(2).n == 0, "small class 1 and empty class 2");
        check(s.large_total().n == 3, "large samples");
        const uint32_t rows[4] = {8, 16, 32, 64};
        const std::string text = capture(s, rows);
        check(text.find("service large samples=3") != std::string::npos, "large line");
        check(text.find("fit=ok") != std::string::npos, "fit reported");
        check(text.find("service small class=0 rows_le=8 samples=2 mean_us=150.00") != std::string::npos, "class 0 line");
        check(text.find("service small class=1 rows_le=16 samples=1 mean_us=50.00") != std::string::npos, "class 1 line");
        check(text.find("class=2") == std::string::npos, "no line for an empty class");
    }
    // Large lanes with one repeated size: the line says the fit is not available.
    {
        Stats s(2, 1, 1);
        s.record_large(1, 500, 10.0);
        s.record_large(1, 500, 12.0);
        check(capture(s, nullptr).find("fit=none") != std::string::npos, "no fit with equal x");
    }
    std::puts("service stats: ok");
    return 0;
}
