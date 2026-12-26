// Validate the final --expert-stats snapshot against the opened model before
// handing out any rank slices. Decode rows are in checkpoint numbering.
#pragma once
#include "expert_order.h"
#include <nlohmann/json.hpp>
#include <string>

namespace bc::serving {
struct ExpertRecording {
    std::vector<std::vector<int32_t>> labels;
    std::vector<uint64_t> before, after;
};

inline ExpertRecording expert_recording(const nlohmann::json& stats, const std::string& arch,
                                        const std::string& model, const std::vector<int64_t>& trunk_width,
                                        const std::vector<int64_t>& slots) {
    using Json = nlohmann::json;
    auto check = [](bool ok, const std::string& key) {
        if (!ok) throw std::invalid_argument("invalid expert recording: " + key);
    };
    auto number = [&](const Json& value) {
        check(value.is_number_unsigned(), "expected unsigned count");
        return value.get<uint64_t>();
    };
    check(stats.at("format") == "radiance-expert-stats/1" && stats.at("final") == true, "format or final");
    check(stats.at("arch") == arch && stats.at("model") == model, "model identity");
    const auto layers = number(stats.at("n_layers"));
    check(!trunk_width.empty() && number(stats.at("n_trunk_layers")) == trunk_width.size()
          && layers >= trunk_width.size(), "trunk layers");
    auto array = [&](const Json& parent, const char* key, uint64_t n) -> const Json& {
        const auto& row = parent.at(key);
        check(row.is_array() && row.size() == n, key);
        return row;
    };
    const auto ranks = number(stats.at("tp"));
    check(ranks > 0, "tp");
    for (auto key : {"credited", "unmapped", "dropped", "unclassified"})
        for (const auto& count : array(stats.at("ranks"), key, ranks))
            check((number(count) > 0) == (std::string(key) == "credited"), key);
    const auto& counts = array(stats.at("counts"), "decode", layers);
    const auto& selections = array(stats.at("selections"), "decode", layers);
    const auto& maps = array(stats, "map", layers);
    const auto& widths = array(stats, "layer_experts", layers);
    const auto width = *std::max_element(trunk_width.begin(), trunk_width.end());
    check(width > 0 && number(stats.at("n_experts")) == static_cast<uint64_t>(width), "expert count");
    ExpertRecording out;
    out.labels.resize(trunk_width.size());
    out.before.resize(slots.size());
    out.after.resize(slots.size());
    auto add = [](uint64_t& to, uint64_t value) {
        if (value > UINT64_MAX - to) throw std::overflow_error("recorded selections overflow");
        to += value;
    };
    for (size_t l = 0; l < trunk_width.size(); ++l) {
        const auto& row = counts[l];
        check(trunk_width[l] >= 0 && row.is_array() && row.size() == static_cast<size_t>(trunk_width[l])
              && number(widths[l]) == row.size(), "layer " + std::to_string(l));
        if (row.empty()) {
            check(!number(selections[l]), "unexpected selections on dense layer");
            continue;
        }
        check(maps[l] == "container", "missing checkpoint IDs for layer " + std::to_string(l));
        std::vector<uint64_t> use;
        uint64_t total = 0;
        for (const auto& cell : row) {
            use.push_back(number(cell));
            add(total, use.back());
        }
        check(number(selections[l]) == total, "selection total for layer " + std::to_string(l));
        auto order = balance_experts(use, slots);
        for (size_t r = 0; r < slots.size(); ++r) {
            add(out.before[r], order.before[r]);
            add(out.after[r], order.after[r]);
        }
        out.labels[l] = std::move(order.checkpoint_id);
    }
    return out;
}
} // namespace bc::serving
