// Offline oracle for the standalone expert reader. Build against the same
// Radiance sources and libr4d as the TP ranks. The native fragment packer
// has internal linkage, so expose it only in this test translation unit.
#include "fourth_weights.h"
#include "r4d_layout.cpp"
#include <cstdio>
#include <random>
#include <vector>

int main() {
    using namespace fourth;
    std::mt19937 rng(99346);
    for (int i = 0; i < 7; ++i) {
        std::vector<unsigned char> raw(expert_bytes);
        for (auto &x : raw)
            x = rng();
        auto expected = raw, actual = raw;
        moew4_frag_permute(raw.data(), expected.data(), hidden * 2, hidden, true);
        moew4_frag_permute(raw.data() + gate_bytes, expected.data() + gate_bytes, hidden, hidden, true);
        pack_expert(actual.data());
        if (actual != expected) {
            std::fprintf(stderr, "expert %d differs from native W4 packing\n", i);
            return 1;
        }
    }
    std::puts("PASS 7 full signed experts and scales vs native W4 relayout");
}
