"""What a shutdown save keeps when it removes its own older file for room (kv-cache/save_view.cpp, RSC74).

The real SaveFile is built against the composed source's headers; the engine's writer is a stub that succeeds or fails
on request."""
import subprocess
import tempfile
import unittest
from pathlib import Path

from bigcherry.core import paths

try:
    from . import libr4d_rows as lr
except ImportError:
    import libr4d_rows as lr

KV = paths.REPO_ROOT / "engines" / "radiance" / "components" / "kv-cache"

PROGRAM = r'''
#include "save_view.h"
#include "rad_internal.h"
#include "rad_core.h"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sys/stat.h>

static bool fail_write;
namespace rad {
Log log_level() { return Log{}; }
void log_emit(Log, const char*, int, const char*, ...) {}
uint64_t rad_mono_ns() { return 0; }
int PrefixCache::write_save(const std::string& path, const SaveSnapshot&, FileStats*) {
    if (fail_write) return RAD_E_IO;
    std::ofstream(path) << "new";
    return RAD_OK;
}
}

int main(int, char** argv) {
    const std::string path = std::string(argv[1]) + "/cache.kv";
    static char slot[4096];
    rad::PrefixCache::SaveSnapshot source;
    source.id = "model";
    source.block_size = 4;
    source.slot_bytes = sizeof slot;
    source.rows.emplace_back();
    for (uint64_t i = 1; i <= 8; ++i) {
        auto& e = source.ents.emplace_back();
        e.key = {i, i};
        e.tokens.assign(4, 0);
        e.data = slot;
        source.rows[0].chain.push_back(e.key);
    }
    for (const bool short_of_room : {false, true})
        for (const bool fails : {false, true}) {
            std::filesystem::remove(path);
            std::ofstream(path) << std::string(1 << 20, 'o');
            chmod(path.c_str(), 0600);
            rad::Config cfg;
            cfg.prefix_cache_save = path;
            cfg.save_progress = path + ".progress";
            /* The folder is on tmpfs: a headroom above the host's memory leaves room only for what the old file holds. */
            cfg.host_headroom_mib = short_of_room ? INT64_MAX : 0;
            fail_write = fails;
            bc::kv_cache::SaveFile file(cfg, source, source.ents.size(), true);
            const size_t entries = file.view.ents.size();
            const int rc = file.write(nullptr);
            std::error_code ec;
            const auto size = std::filesystem::file_size(path, ec);
            const char* left = ec ? "none" : size == 3 ? "new" : "old";
            std::printf("%s %s: kept %zu, %s, file %s\n", short_of_room ? "short" : "room",
                        fails ? "failure" : "success", entries, rc == RAD_OK ? "ok" : "error", left);
        }
}
'''


class ReclaimingTheOldCache(unittest.TestCase):
    def test_the_old_file_survives_a_failed_write_unless_it_was_removed_for_room(self):
        if not Path("/dev/shm").is_mount():
            self.skipTest("needs a tmpfs at /dev/shm")
        core = lr.source() / "core"
        with tempfile.TemporaryDirectory() as build, tempfile.TemporaryDirectory(dir="/dev/shm") as store:
            src = Path(build) / "t.cpp"
            src.write_text(PROGRAM, encoding="utf-8")
            built = subprocess.run([lr.host_cxx(), "-std=c++20", f"-I{KV}", f"-I{core}", f"-I{core / 'runtime'}",
                                    f"-I{lr.source() / 'abi'}", str(src), str(KV / "save_view.cpp"), "-o",
                                    str(Path(build) / "t")], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr[-2000:])
            ran = subprocess.run([str(Path(build) / "t"), store], capture_output=True, text=True)
            self.assertEqual(ran.stdout.splitlines(), [
                "room success: kept 8, ok, file new",
                "room failure: kept 8, error, file old",
                "short success: kept 8, ok, file new",
                "short failure: kept 8, error, file none",
            ], ran.stdout + ran.stderr)


if __name__ == "__main__":
    unittest.main()
