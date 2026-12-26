#pragma once
#include "sha256.h"
#include "v2/document_bytes.h"
#include <filesystem>
#include <fstream>
#include <set>
#include <vector>
#include <nlohmann/json.hpp>

namespace bc::serving {
// Both planning and admission read bounded bytes. The digest in the plan
// pins exactly what was resolved even if a recording is replaced mid-start.
inline std::string expert_input_bytes(const std::filesystem::path& file) {
    namespace fs = std::filesystem;
    if (!file.is_absolute() || !fs::is_regular_file(file))
        throw std::invalid_argument("expert-order needs an absolute path to a regular file");
    const auto n = fs::file_size(file);
    if (!n || n > v2::kMaxDocumentBytes)
        throw std::invalid_argument("expert-order recording is empty or too large");
    std::string bytes(n, '\0');
    std::ifstream in(file, std::ios::binary);
    if (!in.read(bytes.data(), n) || in.peek() != std::char_traits<char>::eof() || in.bad())
        throw std::invalid_argument("cannot read complete expert-order recording");
    return bytes;
}

inline nlohmann::json frozen_expert_input(const std::string& bytes, const std::string& digest,
                                         const std::string& model_digest) {
    using Json = nlohmann::json;
    if (sha256_hex(bytes) != digest)
        throw std::invalid_argument("expert-order recording changed after resolution");
    // The recorder writes fractional uptime. Omit that and unrelated pass
    // kinds before putting the integer counts in the sealed admission.
    std::vector<std::set<std::string>> keys;
    Json j = Json::parse(bytes, [&](int depth, Json::parse_event_t event, Json& value) {
        if (depth > 16) throw std::invalid_argument("expert-order recording too deep");
        if (event == Json::parse_event_t::object_start) keys.emplace_back();
        if (event == Json::parse_event_t::key && !keys.back().insert(value.get<std::string>()).second)
            throw std::invalid_argument("duplicate expert-order recording key");
        if (event == Json::parse_event_t::object_end) keys.pop_back();
        return true;
    });
    if (model_digest.empty() || j.at("model_digest") != model_digest)
        throw std::invalid_argument("expert-order recording belongs to another model artifact");
    Json out = Json::object();
    for (const char* key : {"format","arch","model","tp","final","n_layers","n_trunk_layers","n_experts",
                            "layer_experts","map","ranks"})
        out[key] = j.at(key);
    for (const char* key : {"counts","selections"})
        out[key]["decode"] = j.at(key).at("decode");
    return out;
}
} // namespace bc::serving
