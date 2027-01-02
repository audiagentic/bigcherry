// Private HY01 launch adapter. The native loader handles the layout and
// power policy. Expert placement comes from the runtime data directory.
#pragma once

#include "yaml_reader.h"
#include "model_directory.h"
#include <nlohmann/json.hpp>
#include "attention.h"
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

inline Env admission(const Json& inventory, const std::vector<std::string>& ranks,
                     const std::string& expert_arch, int floor_mib) {
    require(!ranks.empty() && std::set<std::string>(ranks.begin(), ranks.end()).size() == ranks.size(),
            "expected different tensor ranks");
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
    std::string rocr, logical;
    for (size_t i = 0; i < ranks.size(); ++i) {
        const auto& bdf = ranks[i];
        const auto gpu = std::find_if(inventory.begin(), inventory.end(), [&](const auto& g) {
            return g.at("bdf") == bdf;
        });
        require(gpu != inventory.end(), "tensor rank disappeared");
        if (!rocr.empty()) rocr += ",";
        logical += std::to_string(i) + ",";
        rocr += std::to_string(gpu->at("hip_ordinal").get<int>());
    }
    return {{"ROCR_VISIBLE_DEVICES", rocr + "," + std::to_string(expert)},
            {"HIP_VISIBLE_DEVICES", logical + std::to_string(ranks.size())}};
}

inline int number(const Json& v, int low, int high) {
    require(v.is_number_integer() && v >= low && v <= high, "invalid expert placement count");
    return v.get<int>();
}

inline Json expert_settings(const fs::path& home) {
    std::ifstream input(home.parent_path() / "experts.json");
    require(input.good(), "missing runtime expert settings");
    auto cfg = Json::parse(input);
    number(cfg.at("host_staging_mib"), 0, 1048576);
    return cfg;
}

inline int64_t pool_limit(const Json& cfg, int64_t floor, int64_t room) {
    const int64_t staging = number(cfg.at("host_staging_mib"), 0, 1048576);
    require(floor >= 0 && room >= floor, "insufficient host room for expert spill");
    return floor + std::min(room - floor, staging);
}

inline Env placement(const Json& cfg) {
    const auto& widths = cfg.at("experts_per_rank");
    require(widths.is_array() && widths.size() == hy41_split::ranks, "expected owner and projection pair");
    std::string counts;
    for (const auto& width : widths) {
        if (!counts.empty()) counts += ",";
        counts += std::to_string(number(width, 1, hy41_split::max_width));
    }
    const auto split = hy41_split::parse(counts.c_str());
    require(split.valid(), "invalid whole-expert partition");
    const auto& cold = cfg.at("cold_experts_per_layer");
    require(cold.is_array() && cold.size() == widths.size(), "expected one bank per rank");
    const auto& device = cfg.at("expert_device");
    const int limit = number(device.at("bank_limit_per_layer"), 1, fourth::copies * fourth::owners);
    const int mib = number(device.at("min_free_mib"), 1, 1048576);
    require(int64_t(limit) * fourth::layers * fourth::expert_bytes < (int64_t(mib) << 20),
            "free VRAM requirement does not cover expert weights");
    const int left = number(cold.at(1), 1, std::min(fourth::copies, split.width(1) - 1));
    const int right = number(cold.at(2), 1, std::min(fourth::copies, split.width(2) - 1));
    const int capacity = limit - left - right;
    require(capacity > 0 && capacity <= fourth::copies, "invalid attention owner bank capacity");
    const int floor = number(cold.at(0), 0, capacity);
    const int hot = number(cfg.at("owner_pinned_per_layer"), 1, split.width(0) - capacity);
    const auto opts = cfg.value("attention", Json::object());
    require(opts.is_object(), "expected attention settings");
    for (const auto& key : opts.items())
        require(key.key() == "broadcast" || key.key() == "window_heads" ||
                key.key() == "projection_heads" || key.key() == "layer_pairs" ||
                key.key() == "gate_rows",
                "unexpected attention setting");
    const auto count = [&](const char* key) {
        return opts.contains(key) ? int(number(opts.at(key), 0, 64)) : 0;
    };
    const hy41_attention::Plan plan{opts.value("broadcast", false), count("window_heads"),
                                   count("projection_heads"), count("layer_pairs"), count("gate_rows")};
    require(plan.valid(), "invalid or unsupported attention partition");
    Env env = {{"HY41_BROADCAST", std::to_string(plan.publish)},
            {"HY41_WINDOW", std::to_string(plan.window)},
            {"HY41_PROJECTION", std::to_string(plan.projection)},
            {"HY41_PAIRS", std::to_string(plan.pairs)},
            {"HY41_GATE_ROWS", std::to_string(plan.gate_rows)},
            {"HY41_EXPERT_COUNTS", counts},
            {"GPU_MAX_HW_QUEUES", std::to_string(number(cfg.at("hardware_queues"), 1, 64))},
            {"HY41_FOURTH_FLOOR", std::to_string(floor)},
            {"HY41_FOURTH_STEP", std::to_string(number(cfg.at("pressure_step"), 1, 9999))},
            {"HY41_OWNER_CAPACITY", std::to_string(capacity)},
            {"HY41_COLD_1", std::to_string(left)}, {"HY41_COLD_2", std::to_string(right)},
            {"HY41_OWNER_HOT", std::to_string(hot)},
            {"HY41_DONOR_MIB", std::to_string(number(cfg.at("donor_mib"), 0, 16384))}};
    if (cfg.contains("idle_batch_us"))
        env.emplace("HY41_IDLE_BATCH_US", std::to_string(number(cfg.at("idle_batch_us"), 0, 5000)));
    if (cfg.contains("prompt_min_rows"))
        env.emplace("HY41_PROMPT_MIN_ROWS", std::to_string(number(cfg.at("prompt_min_rows"), 25, 257)));
    if (cfg.contains("profile_every"))
        env.emplace("RADIANCE_PROFILE_EVERY", std::to_string(number(cfg.at("profile_every"), 1, 4096)));
    if (cfg.contains("verify_row_pct")) {
        const auto& price = cfg.at("verify_row_pct");
        require(price.is_number_integer() && price >= 1 && price <= 100,
                "verify_row_pct must be a whole percentage from 1 to 100");
        env.emplace("HY41_VERIFY_ROW_PCT", std::to_string(price.get<int>()));
    }
    return env;
}

inline fs::path model_path(const std::string& yaml, const fs::path& root) {
    const auto settings = parse_yaml(yaml, "Hy4.1 layout");
    const auto& models = settings.at("models");
    require(models.is_object() && models.size() == 1, "expected one model");
    const auto& m = *models.begin();
    require(m.at("tp") == fourth::owners && m.at("placement") == "expert_tiered",
            "expected three tensor ranks and tiered experts");
    number(m.at("max-num-batched-tokens"), 1, fourth::row_limit);
    number(m.at("max-num-seqs"), 1, fourth::batch);
    return fs::canonical(root / models.begin()->at("model").get<std::string>());
}

// The engine has three tensor ranks. The fourth logical device runs
// experts only and must never become a member of the tensor collective.
inline Env launch(const fs::path& home, const std::vector<std::string>& ranks, const Json& facts,
                  const std::string& yaml, const fs::path& root) {
    const auto cfg = expert_settings(home);
    const auto policy = placement(cfg);
    require(ranks.size() == cfg.at("experts_per_rank").size(), "layout and partition size differ");
    const auto& expert = cfg.at("expert_device");
    const auto& gpus = facts.at("gpus");
    auto env = admission(gpus, ranks, expert.at("arch").get<std::string>(), number(expert.at("min_free_mib"), 1, 1048576));
    const auto model = model_path(yaml, root);
    const auto heat = fs::canonical(home.parent_path() / "bin/heat");
    require(fs::is_regular_file(model), "missing model");
    require(fs::is_regular_file(heat) && fs::file_size(heat) == 65536 * sizeof(uint32_t),
            "expected 65536 expert heat entries");
    std::ifstream source(model, std::ios::binary);
    fourth::Directory directory;
    std::vector<uint64_t> offsets;
    require(directory.read(source) && directory.ram(offsets), "incompatible Hy4.1 expert or Engram geometry");
    env.insert(policy.begin(), policy.end());
    for (const auto& path : {"kernels/libhyfour.so", "kernels/libhy41_gfx11.so", "kernels/libr3d-bc.so",
                             "architectures/hyv4flash.so"})
        require(fs::is_regular_file(home / path) && fs::file_size(home / path), "missing " + std::string(path));
    env.insert({{"RADIANCE_HOME", home.string()},
                {"HY41_FOURTH_MODEL", model.string()}, {"HY41_FOURTH_HEAT", heat.string()}});
    return env;
}
} // namespace bc::serving::hy41
