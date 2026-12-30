// Check the lab worker contract against every matrix without loading any device.
#include "experts.h"
#include <cstdio>

int main(int argc, char** argv) {
    using namespace bc::experts;
    using namespace r3::moe_backend;
    Container model;
    if (argc != 2 || !model.open(argv[1])) return 1;
    if (model.layers != 42 || model.experts != 512 || model.top_k != 16) return 2;
    for (auto arch : {"gfx1100", "gfx1030"})
        if (!backend_accepts(model, arch, "w4a8", true, nullptr)) return 3;
    unsigned checked = 0;
    for (unsigned l = 1; l < model.layers; ++l) {
        for (unsigned e = 0; e < model.experts; ++e) {
            MoeExpertDesc d{};
            if (!describe_expert(model, l, e, &d) || d.weight.format != MOE_FMT_W4A8 ||
                expert_bytes(d) != 3649536 || expert_bytes(d) != canonical_expert_bytes(model, l, e))
                return 4;
            d.weight.block_k = 64;
            if (expert_bytes(d) >= 0) return 5;
            ++checked;
        }
    }
    std::printf("%u W4A8 experts checked\n", checked);
}
