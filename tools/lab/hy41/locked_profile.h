// The dedicated HY01 front admits one frozen profile and no alternative
// layouts. Ordinary builds never include this header or modify visibility.
#pragma once

#include "sha256.h"
#include "locked_target.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace bc::serving::hy41 {
using Json = nlohmann::json;
namespace fs = std::filesystem;
using Env = std::map<std::string, std::string>;

inline void require(bool pass, const std::string& message) {
    if (!pass) throw std::runtime_error("Hy4.1 admission: " + message);
}

inline void verify_input(const fs::path& path, uint64_t size, size_t prefix, const std::string& digest) {
    require(fs::is_regular_file(path) && fs::file_size(path) == size, "unexpected size for " + path.filename().string());
    std::string buffer(prefix, '\0');
    std::ifstream input(path, std::ios::binary);
    require(input.read(buffer.data(), prefix) && sha256_hex(buffer) == digest,
            "wrong identity for " + path.filename().string());
}

inline Env admission(const Json& inventory, const std::vector<std::string>& ranks,
                     const std::string& expert_arch, int floor_mib) {
    require(ranks.size() == 3 && std::set<std::string>(ranks.begin(), ranks.end()).size() == 3,
            "expected three different tensor ranks");
    std::set<int> ordinals;
    std::set<std::string> devices;
    int expert = -1;
    for (const auto& gpu : inventory) {
        const int id = gpu.at("hip_ordinal").get<int>();
        const std::string bdf = gpu.at("bdf");
        require(id >= 0 && ordinals.insert(id).second && !bdf.empty() && devices.insert(bdf).second,
                "invalid or duplicate device");
        if (std::find(ranks.begin(), ranks.end(), bdf) != ranks.end() || gpu.at("arch") != expert_arch) continue;
        require(expert < 0, "ambiguous expert device");
        const int64_t free = gpu.at("vram_available_mib").get<int64_t>();
        require(free >= floor_mib && free <= gpu.at("vram_total_mib").get<int64_t>(),
                "insufficient free VRAM on expert device " + bdf + " (" + std::to_string(free) +
                " MiB free, need " + std::to_string(floor_mib) + " MiB)");
        expert = id;
    }
    require(expert >= 0, "no spare expert device with the requested kernels");
    std::string rocr;
    for (const auto& bdf : ranks) {
        const auto gpu = std::find_if(inventory.begin(), inventory.end(), [&](const auto& g) {
            return g.at("bdf") == bdf;
        });
        require(gpu != inventory.end(), "tensor rank disappeared");
        if (!rocr.empty()) rocr += ",";
        rocr += std::to_string(gpu->at("hip_ordinal").get<int>());
    }
    return {{"ROCR_VISIBLE_DEVICES", rocr + "," + std::to_string(expert)},
            {"HIP_VISIBLE_DEVICES", "0,1,2,3"}, {"GPU_MAX_HW_QUEUES", "4"}};
}

// The engine has three tensor ranks. The fourth logical device runs
// experts only and must never become a member of the tensor collective.
inline Env launch(const fs::path& home, const std::vector<std::string>& ranks, const Json& facts,
                  const std::string& yaml, const fs::path& root) {
    const auto cfg = Json::parse(profile);
    require(sha256_hex(yaml) == cfg.at("layout_sha256").get<std::string>(), "this build requires the frozen overlap layout");
    const auto& expert = cfg.at("expert_device");
    const auto& gpus = facts.at("gpus");
    auto env = admission(gpus, ranks, expert.at("arch").get<std::string>(), expert.at("min_free_mib").get<int>());
    for (const auto& gpu : gpus) {
        const auto rank = std::find(ranks.begin(), ranks.end(), gpu.at("bdf").get<std::string>());
        if (rank != ranks.end())
            require(cfg.at("engine_archs").at(rank - ranks.begin()) == gpu.at("arch"), "wrong tensor architecture");
    }
    const auto model = fs::canonical(root / "hy41-ram.rad");
    const auto heat = fs::canonical(home.parent_path() / "bin/heat");
    require(fs::equivalent(model, home.parent_path() / "bin/model"), "different expert and engine models");
    verify_input(model, cfg.at("file_size").get<uint64_t>(), cfg.at("header_size").get<uint64_t>(), cfg.at("directory_sha256").get<std::string>());
    verify_input(heat, 262144, 262144, cfg.at("heat_sha256").get<std::string>());
    for (const auto& path : {"kernels/libhyfour.so", "kernels/libhy41_gfx11.so", "kernels/libr3d-bc.so",
                             "architectures/hyv4flash.so"})
        require(fs::is_regular_file(home / path) && fs::file_size(home / path), "missing " + std::string(path));
    env.insert({{"RADIANCE_HOME", home.string()},
                {"HY41_FOURTH_MODEL", model.string()}, {"HY41_FOURTH_HEAT", heat.string()},
                {"HY41_FOURTH_I8", "1"}, {"HY41_FOURTH_QUEUES", "1"},
                {"HY41_FOURTH_SPREAD", "1"}, {"HY41_FOURTH_SUM", "1"},
                {"HY41_FOURTH_FLOOR", std::to_string(cfg.at("cold_experts_per_layer").at(0).get<int>())}, {"HY41_FOURTH_STEP", "96"},
                {"HY41_XTX_BANK", "1"}, {"HY41_XTX_PIN", "1"},
                {"HY41_XTX_FIXED", "1"}, {"HY41_PIN_OWNER", "1"}});
    return env;
}
} // namespace bc::serving::hy41
