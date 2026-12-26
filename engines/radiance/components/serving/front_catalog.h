#pragma once

#include "config_init.h"
#include "config_loader.h"
#include "front_routes.h"

namespace bc::serving::front {

// Use the same precedence as serve. A local override with missing weights
// must hide the bundled entry too, otherwise discovery and launch disagree.
inline std::vector<Route> catalog(const std::vector<std::filesystem::path>& given,
                                  const std::filesystem::path& bundled,
                                  const std::filesystem::path& model_root, int public_port) {
    namespace fs = std::filesystem;
    auto dirs = config_dirs(given);
    if (!bundled.empty()) dirs.push_back(bundled);
    const auto root = fs::canonical(model_root);
    std::vector<Route> out;
    std::set<std::string> seen;
    for (const auto& c : config_init::candidates(dirs, {}, {})) {
        if (c.path != config_yaml_for(c.name, given, bundled) || !seen.insert(c.name).second) continue;
        const auto& models = c.doc.at("models");
        if (models.size() != 1 || c.name.starts_with("-")) continue;
        const auto model = models.begin();
        const auto file = root / model.value().value("model", "");
        std::error_code ec;
        if (!fs::is_regular_file(file, ec)) continue;
        const auto relative = fs::canonical(file).lexically_relative(root);
        if (relative.empty() || *relative.begin() == "..") continue;
        const auto& server = c.doc.at("server");
        if (server.value("host", "") != "127.0.0.1")
            throw std::invalid_argument("front requires loopback engine: " + c.name);
        const auto& port = server.at("port");
        if (!port.is_number_integer() || port < 1 || port > 65535 || port == public_port)
            throw std::invalid_argument("invalid or conflicting engine port: " + c.name);
        out.push_back({c.name, model.key(), port.get<int>()});
    }
    return out;
}
} // namespace bc::serving::front
