#include "locked_profile.h"
#include <iostream>
namespace {
using namespace bc::serving::hy41;

Json gpu(std::string name, int ordinal, std::string arch, int free = 16350) {
    return {{"bdf", name}, {"hip_ordinal", ordinal}, {"arch", arch},
            {"vram_available_mib", free}, {"vram_total_mib", 16368}};
}
void test_roles() {
    const Json inventory = Json::array({gpu("X", 0, "gfx1100"), gpu("B", 1, "gfx1030"),
                                      gpu("Y", 2, "gfx1100"), gpu("A", 3, "gfx1201")});
    const std::vector<std::string> tensor{"A", "X", "Y"};
    const auto run = [&](const Json& gpus, const std::vector<std::string>& ranks) {
        return admission(gpus, ranks, "gfx1030", 16300);
    };
    const auto env = run(inventory, tensor);
    require(env.at("ROCR_VISIBLE_DEVICES") == "3,0,2,1", "unexpected rank order");
    require(env.at("HIP_VISIBLE_DEVICES") == "0,1,2,3", "unexpected logical order");
    require(env.at("GPU_MAX_HW_QUEUES") == "4", "unexpected HIP queue limit");
    const auto refuse = [&](Json gpus, const std::vector<std::string>& ranks) {
        try {
            run(gpus, ranks);
        } catch (const std::exception&) {
            return;
        }
        throw std::logic_error("admitted invalid roles");
    };
    refuse(inventory, {"X", "A", "X"});
    refuse(inventory, {"X", "A", "C"});
    refuse(inventory, {"X", "A", "B"});
    refuse(inventory, {"X", "A"});
    Json gpus = inventory;
    gpus[1]["vram_available_mib"] = 16300;
    run(gpus, tensor);
    gpus[1]["vram_available_mib"] = 16299;
    refuse(gpus, tensor);
    gpus[1].erase("vram_available_mib");
    refuse(gpus, tensor);
    gpus = inventory;
    gpus[1]["hip_ordinal"] = 3;
    refuse(gpus, tensor);
    gpus = inventory;
    gpus.push_back(gpu("C", 4, "gfx1030"));
    refuse(gpus, tensor);
    gpus = inventory;
    gpus[1]["arch"] = "gfx1201";
    refuse(gpus, tensor);
    gpus = inventory;
    gpus[1]["bdf"] = "X";
    refuse(gpus, tensor);
}
} // namespace
int main() {
    test_roles();
    std::cout << "PASS native expert role admission\n";
}
