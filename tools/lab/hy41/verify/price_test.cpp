#include "price.h"
#include <cassert>
#include <cmath>

int main() {
    using namespace hy_verify;
    assert(parse("") == -1 && parse("one") == 0);
    assert(parse("1") == 1 && parse("100") == 100);
    for (const auto v : {" 5", "-1", "0", "1.5", "5s", "101", "ONE"})
        assert(parse(v) == -2);
    const float easy[] = {1, 1, 1, 1, 1, 1, 1};
    const float hard[] = {0.3f, 0.2f, 1, 1};
    const float decay[] = {0.6f, 0.5f, 0.3f, 0.2f};
    assert(window(easy, 7, 0) == 1);
    assert(window(easy, 7, 10) == 7);
    assert(window(hard, 4, 10) == 1);
    assert(window(decay, 4, 10) == 2);
    assert(window(decay, 4, 4) == 3);
    assert(window(nullptr, 0, 10) == 0);
    // Compare the marginal cut with exhaustive pricing of every prefix.
    for (int seed = 0; seed < 5000; ++seed) {
        float a[7];
        for (int k = 0; k < 7; ++k) a[k] = float(((seed + k * 11) * 37) % 101) / 100;
        const int price = 1 + seed % 50, limit = 1 + seed % 7;
        const int chosen = window(a, limit, price);
        assert(1 <= chosen && chosen <= limit);
        double best = 0, value = 0, tokens = 1, reach = 1;
        for (int k = 0; k < limit; ++k) {
            reach *= a[k];
            tokens += reach;
            const double rate = tokens / (100 + k * price);
            if (rate > best) best = rate;
            if (k + 1 == chosen) value = rate;
        }
        assert(std::abs(best - value) < 1e-12);
    }
}
