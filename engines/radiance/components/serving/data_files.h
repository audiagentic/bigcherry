#pragma once
// The data files bc-serve reads at run time (card types, ...): YAML shipped with the release as <prefix>/data/NAME.yaml.
#include <filesystem>
#include <string>

#include <nlohmann/json.hpp>

namespace bc::serving {

// Where the files are: the directory given here (bc-serve passes the installed release's data/ directory); without one, for
// a build that is not an installed release, the repository's engines/radiance/ directory the build was made from.
void set_data_dir(const std::filesystem::path& dir);

// The parsed file NAME (read once per process). Throws std::runtime_error naming the file when it is missing or invalid.
const nlohmann::json& data_file(const std::string& name);

} // namespace bc::serving
