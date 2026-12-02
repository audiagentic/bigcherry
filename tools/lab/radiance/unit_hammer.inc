/* A selftest-only, stream-ordered load generator: reused device operands, no CPU oracle in the launch loop. */
static bool uh_hammer_enabled() { return std::getenv("UH_HAMMER_SECONDS") != nullptr; }
static bool uh_hammer_wanted(const char* row) {
    const char* wanted = std::getenv("UH_HAMMER_ROW");
    return wanted && std::strcmp(row, wanted) == 0;
}
static long long uh_hammer_integer(const char* name) {
    const char* p = std::getenv(name);
    if (!p || !*p) return -1;
    char* end = nullptr;
    const long long v = std::strtoll(p, &end, 10);
    return end && *end == '\0' && v > 0 ? v : -1;
}
static double uh_hammer_real(const char* name) {
    const char* p = std::getenv(name);
    if (!p || !*p) return -1;
    char* end = nullptr;
    const double v = std::strtod(p, &end);
    return end && *end == '\0' && std::isfinite(v) && v > 0 ? v : -1;
}
static bool uh_hammer_shape(long long n, long long k, long long m) {
    const char* p = std::getenv("UH_HAMMER_SHAPE");
    long long nn = 0, kk = 0, mm = 0; int used = 0;
    return p && std::sscanf(p, "%lld:%lld:%lld%n", &nn, &kk, &mm, &used) == 3 &&
           p[used] == '\0' && n == nn && k == kk && m == mm;
}
static unsigned long long uh_hammer_digest(const std::vector<uint8_t>& bytes) {
    uint64_t digest = 1469598103934665603ull;
    for (uint8_t b : bytes) { digest ^= b; digest *= 1099511628211ull; }
    return digest;
}
/* Per-launch time from the selftest's event-based timer determines the entire
 * queue depth for the caller's check interval. No device synchronization or
 * host oracle occurs inside a batch. */
static int uh_hammer(const RadKernelInfo* row, RadArgs* args, void* out, size_t bytes) {
    const double seconds = uh_hammer_real("UH_HAMMER_SECONDS");
    const double check_seconds = uh_hammer_real("UH_HAMMER_CHECK_SECONDS");
    const long long calib = uh_hammer_integer("UH_HAMMER_CALIB_ITERS");
    if (!(seconds > 0 && check_seconds > 0 && calib > 0 && calib <= std::numeric_limits<int>::max() && bytes > 0 && out)) {
        std::printf("HAMMERFAIL %s bad parameters\n", row->name); std::fflush(stdout); return 1;
    }
    const double us = st_time_us([&](int) { row->launch(args, nullptr); }, (int)calib, nullptr);
    if (!(us > 0 && std::isfinite(us))) {
        std::printf("HAMMERFAIL %s invalid calibration\n", row->name); std::fflush(stdout); return 1;
    }
    const double depth_d = std::ceil(check_seconds * 1000000.0 / us);
    if (!(depth_d >= 1 && depth_d <= (double)std::numeric_limits<int>::max())) {
        std::printf("HAMMERFAIL %s launch depth overflow\n", row->name); std::fflush(stdout); return 1;
    }
    const int depth = (int)depth_d;
    if (row->launch(args, nullptr) != RAD_OK || st_stream_sync(nullptr) != hipSuccess) {
        std::printf("HAMMERFAIL %s baseline launch\n", row->name); std::fflush(stdout); return 1;
    }
    std::vector<uint8_t> readback(bytes);
    st_memcpy(readback.data(), out, bytes, hipMemcpyDeviceToHost);
    const auto original = uh_hammer_digest(readback);
    std::printf("HAMMERBASE %s %016llx\n", row->name, original);
    std::fflush(stdout);
    const auto begin = std::chrono::steady_clock::now();
    long long launches = 0, checks = 0;
    int failed = 0;
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() < seconds) {
        for (int i = 0; i < depth; ++i) {
            if (row->launch(args, nullptr) != RAD_OK) { failed = 1; break; }
            ++launches;
        }
        if (st_stream_sync(nullptr) != hipSuccess) failed = 1;
        if (failed) break;
        st_memcpy(readback.data(), out, bytes, hipMemcpyDeviceToHost);
        ++checks;
        const auto digest = uh_hammer_digest(readback);
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        std::printf("HAMMERCHECK %s %lld %.6f %016llx\n", row->name, launches, elapsed, digest);
        std::fflush(stdout);
        if (digest != original) { failed = 1; break; }
    }
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    std::printf("HAMMERDONE %s %d %lld %lld %.6f %d %.6f\n",
                row->name, failed, launches, checks, us, depth, elapsed);
    std::fflush(stdout);
    return failed;
}
