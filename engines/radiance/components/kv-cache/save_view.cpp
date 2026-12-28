#include "save_view.h"
#include "rad_internal.h"
#include "rad_core.h"
#include <filesystem>
#include <fstream>
#include <fcntl.h>
#include <linux/magic.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>

namespace bc::kv_cache {
namespace {
uint64_t available_memory() {
    std::ifstream in("/proc/meminfo");
    std::string key;
    uint64_t kib;
    while (in >> key >> kib) {
        if (key == "MemAvailable:") return kib * 1024;
        in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    return 0;
}

// A managed folder has already passed ownership checks. Never credit an unrelated file or a link.
uint64_t own_bytes(const std::string& path) {
    struct stat st{};
    if (lstat(path.c_str(), &st) || !S_ISREG(st.st_mode) || st.st_uid != geteuid() ||
        st.st_nlink != 1 || (st.st_mode & 0777) != 0600) return 0;
    return uint64_t(st.st_blocks) * 512;
}

int progress_fd(const std::string& path) {
    return open(path.c_str(), O_WRONLY | O_APPEND | O_CLOEXEC | O_NOFOLLOW);
}
}

void copy_progress(const std::string& path, size_t count) {
    if (path.empty() || !count) return;
    const int fd = progress_fd(path);
    if (fd >= 0) {
        dprintf(fd, "%zu\n", count);
        close(fd);
    }
}

SaveFile::SaveFile(const rad::Config& cfg, const Snapshot& source, size_t slots, bool shutdown)
    : progress(shutdown ? cfg.save_progress : ""), held(source.ents.size() * source.block_size) {
    const auto consider = [&](const std::string& target, const std::string& alternate) {
        if (target.empty()) return;
        const auto folder = std::filesystem::path(target).parent_path();
        struct statfs fs{};
        if (statfs(folder.empty() ? "." : folder.c_str(), &fs) || fs.f_bsize <= 0) return;
        const uint64_t room = uint64_t(fs.f_bavail) * fs.f_bsize;
        uint64_t spare = UINT64_MAX;
        if (fs.f_type == TMPFS_MAGIC || fs.f_type == RAMFS_MAGIC) {
            const auto available = available_memory();
            const auto reserve = uint64_t(std::clamp<int64_t>(cfg.host_headroom_mib, 0, UINT64_MAX >> 20)) << 20;
            spare = available - std::min(available, reserve);
        }
        const auto free = std::min(room, spare);
        const auto own = cfg.save_progress.empty() ? 0 : own_bytes(target);
        for (const uint64_t credit : {uint64_t{0}, own}) {
            const auto bytes = free + std::min(UINT64_MAX - free, credit);
            Snapshot candidate;
            bounded_view(source, bytes, candidate, slots, shutdown);
            // RAM is considered first. Preserve the previous file unless removing it keeps more tokens.
            if (path.empty() || candidate.ents.size() > view.ents.size()) {
                path = target;
                other = alternate;
                budget = bytes;
                reclaim = credit != 0;
                limit = room <= spare ? "folder" : "host-reserve";
                view = std::move(candidate);
            }
            if (!own || view.ents.size() >= std::min(slots, source.ents.size())) break;
        }
    };
    if (cfg.save_ram.empty() && cfg.save_disk.empty()) consider(cfg.prefix_cache_save, {});
    else {
        consider(cfg.save_ram, cfg.save_disk);
        if (view.ents.size() < std::min(slots, source.ents.size()) || path.empty()) consider(cfg.save_disk, cfg.save_ram);
    }
}

int SaveFile::write(rad::PrefixCache::FileStats* stats) {
    if (view.ents.empty()) return RAD_E_IO;
    if (reclaim) {
        if (!own_bytes(path) || unlink(path.c_str())) return RAD_E_IO;
        RAD_WARN("prefix cache: removed %s to make room for a longer save", path.c_str());
    }
    const int rc = rad::PrefixCache::write_save(path, view, stats);
    if (rc == RAD_OK && !other.empty() && own_bytes(other) && unlink(other.c_str()))
        RAD_WARN("prefix cache: could not remove older %s", other.c_str());
    return rc;
}

void SaveFile::report(int rc, int64_t bytes, uint64_t start, uint64_t copied) const {
    const uint64_t now = rad::rad_mono_ns();
    const char* result = rc == RAD_OK ? "saved" : !held ? "empty" : "failed";
    char line[384];
    snprintf(line, sizeof line,
        "%s kept=%llu held=%llu bytes=%lld budget=%llu limit=%s copy_ms=%llu write_ms=%llu",
        result, rc == RAD_OK ? (unsigned long long)view.ents.size()*view.block_size : 0,
        (unsigned long long)held, (long long)bytes, (unsigned long long)budget, limit,
        (unsigned long long)((copied-start)/1000000), (unsigned long long)((now-copied)/1000000));
    RAD_INFO("prefix cache: %s", line);
    if (progress.empty()) return;
    const int fd = progress_fd(progress);
    if (fd >= 0) {
        dprintf(fd, "%s\n", line);
        close(fd);
    }
}
}
