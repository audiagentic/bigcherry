// The release's data files and this host's overrides of them (RSC24 gate A).
#include "data_files.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;
using bc::serving::data_file;

static void expect(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "data_files_test: %s\n", what); std::exit(1); }
}
static void write(const fs::path& p, const std::string& text) { std::ofstream(p) << text; }
static bool refused(const char* name, const char* fragment) {
    try { (void)data_file(name); } catch (const std::runtime_error& e) {
        return std::string(e.what()).find(fragment) != std::string::npos;
    }
    return false;
}

int main() {
    const fs::path root = fs::temp_directory_path() / ("bc-data-files-" + std::to_string(::getpid()));
    fs::create_directories(root / "release");
    fs::create_directories(root / "host");
    write(root / "release/archs.yaml", "schema: 1\narch: {gfx1100: {plugins: [libr3.so]}}\n");
    write(root / "release/broken.yaml", "a: [1, 2\n");
    bc::serving::set_data_dir(root / "release");
    expect(data_file("archs.yaml").at("arch").contains("gfx1100"), "the shipped file is read");
    expect(refused("missing.yaml", "cannot read"), "a missing file names itself");
    expect(refused("broken.yaml", "broken.yaml"), "a malformed file names itself");
    // A host override replaces the shipped file as a whole; without one the shipped file stays.
    bc::serving::set_host_data_dir(root / "host");
    expect(data_file("archs.yaml").at("arch").contains("gfx1100"), "no override: the shipped file");
    expect(bc::serving::data_file_path("archs.yaml") == root / "release/archs.yaml", "the path reported is the shipped one");
    write(root / "host/archs.yaml", "schema: 1\narch: {gfx1201: {plugins: [libr4d.so]}}\n");
    bc::serving::set_host_data_dir(root / "host");
    expect(data_file("archs.yaml").at("arch").contains("gfx1201") && !data_file("archs.yaml").at("arch").contains("gfx1100"),
           "the host's file replaces the shipped one whole");
    expect(bc::serving::data_file_path("archs.yaml") == root / "host/archs.yaml", "the path reported is the host's");
    write(root / "host/broken.yaml", "a: 1\na: 2\n");
    expect(refused("broken.yaml", (root / "host/broken.yaml").string().c_str()), "a malformed override names the host's file");
    fs::remove_all(root);
    return 0;
}
