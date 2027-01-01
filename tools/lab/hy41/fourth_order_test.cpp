// Host-only complement check. The input is a priority file produced by
// helper_seed.py. Rebuild cold-first order by counting colder peers.
#include "fourth_order.h"
#include <cstdio>

int main(int argc, char **argv) {
    using namespace fourth;
    Order order;
    if (argc != 2 || order.load(nullptr, 0) || order.load(argv[1], owners))
        return 1;
    std::vector<uint32_t> priority(65536);
    std::ifstream file(argv[1], std::ios::binary);
    if (!file.read((char *)priority.data(), priority.size() * sizeof(uint32_t)))
        return 1;
    for (int rank = 0; rank < owners; ++rank) {
        if (bank_width(rank) < stage_width || !order.load(argv[1], rank))
            return 1;
        for (int layer = 1; layer <= layers; ++layer) {
            const int start = layer * experts + base(rank);
            const int end = layer * experts + base(rank + 1);
            int hot = 0, selected = 0;
            for (int i = start; i < end; ++i) {
                int colder = 0;
                for (int j = start; j < end; ++j)
                    if (priority[j] > priority[i] || (priority[j] == priority[i] && j < i))
                        ++colder;
                if (order.index[layer][i - start] != colder)
                    return 1;
                hot += colder >= bank_width(rank);
                if (stage_candidate(rank, colder)) {
                    if (colder < bank_width(rank) - stage_width || colder >= bank_width(rank))
                        return 1;
                    ++selected;
                }
            }
            if (rank && (hot != pinned_count(rank) || selected != stage_width))
                return 1;
        }
    }
    std::puts("PASS all three rank permutations and XTX complements");
}
