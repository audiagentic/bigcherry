"""RSC65: a step stall report describes every rank thread and each card's busy figure."""
import re

from bigcherry.patcher import Edit, FilePatch


def edit(key, anchor, text, guard, mode="replace"):
    return Edit(id="rsc65-stall-ranks-" + key, mode=mode, anchor=re.escape(anchor), text=text, guard=re.escape(guard),
                expect_matches=1, max_span_lines=anchor.count("\n") + 1, rationale="one place seen whole")


DECL = "std::string stall_describe_thread(pid_t tid, bool stack);\n"
HEADER = FilePatch(path="core/util/stallwatch.h", language="none", description="named threads", edits=(
    edit("decl", DECL, DECL + """
/* BC_RSC65: while one of these lives, every stall report describes the thread that made it, with its stack. The
 * report's own thread is the one that waits; the one that did not come back is a rank's, and it is rarely inside a
 * driver call. */
class StallNamed {
public:
    explicit StallNamed(std::string name);
    ~StallNamed();
    StallNamed(const StallNamed&) = delete;
    StallNamed& operator=(const StallNamed&) = delete;

private:
    pid_t tid_;
};
""", "BC_RSC65"),
))

HELPERS = "bool is_ioctl(long nr) { return nr == SYS_ioctl; }\n"
OTHERS = "                if (t <= 0 || t == holder || t == me) continue;\n"
WARN = """        RAD_WARN("%s: nothing has been logged for %.0f s since the line above. The thread doing "
"""
TAIL = """                 stall_describe_thread(holder, true).c_str(), others.c_str(), phase.c_str());
"""
CTOR = "StallWatch::StallWatch(const char* phase, uint64_t quiet_ms) : p_(std::make_unique<Impl>()) {\n"

SOURCE = FilePatch(path="core/util/stallwatch.cpp", language="none", description="report named threads", edits=(
    edit("registry", HELPERS, HELPERS + """
/* BC_RSC65: the threads StallNamed holds. A listed thread cannot exit while the lock is held, so it may be signalled. */
std::mutex g_named_mu;
std::vector<std::pair<pid_t, std::string>> g_named;

bool is_named(pid_t tid) {
    std::lock_guard<std::mutex> lk(g_named_mu);
    for (const auto& n : g_named)
        if (n.first == tid) return true;
    return false;
}

/* The driver's busy figure of every card that states one; it includes other processes' work. */
std::string cards_busy() {
    std::string s;
    for (int i = 0; i < 64; ++i) {
        const std::string v = read_first_line(fmt("/sys/class/drm/card%d/device/gpu_busy_percent", i));
        if (!v.empty()) s += fmt("%scard%d %s %%", s.empty() ? "" : ", ", i, v.c_str());
    }
    return s;
}
""", "BC_RSC65: the threads"),
    edit("skip", OTHERS, "                if (t <= 0 || t == holder || t == me || is_named(t)) continue;\n", "is_named(t)"),
    edit("named", WARN, """        {
            std::lock_guard<std::mutex> lk(g_named_mu);   /* BC_RSC65_REPORT */
            for (const auto& n : g_named)
                if (n.first != holder && n.first != me)
                    others += "\\n  " + n.second + ": " + stall_describe_thread(n.first, true);
        }
""" + WARN, "BC_RSC65_REPORT"),
    edit("cards", TAIL, TAIL + """        /* BC_RSC65_CARDS: its own line, so a driver that does not answer cannot hold back the report above. */
        if (const std::string busy = cards_busy(); !busy.empty()) RAD_WARN("  cards busy: %s", busy.c_str());
""", "BC_RSC65_CARDS"),
    edit("class", CTOR, """StallNamed::StallNamed(std::string name) : tid_((pid_t)syscall(SYS_gettid)) {
    install_stack_handler();
    std::lock_guard<std::mutex> lk(g_named_mu);
    g_named.emplace_back(tid_, std::move(name));
}

StallNamed::~StallNamed() {
    std::lock_guard<std::mutex> lk(g_named_mu);
    std::erase_if(g_named, [this](const auto& n) { return n.first == tid_; });
}

""" + CTOR, "StallNamed::StallNamed"),
))

BIND = """        RAD_ERR("rank %d: could not bind its device", index);
        step_status_.store(RAD_E_DEVICE, std::memory_order_release);
    }
"""
ENGINE = FilePatch(path="core/engine.cpp", language="none", description="name the rank threads", edits=(
    edit("rank", BIND, BIND + '    const StallNamed named(fmt("rank %d", index));   /* BC_RSC65_RANK */\n', "BC_RSC65_RANK"),
))

NEXT = "/* A phase that keeps logging is not quiet, however long it runs:"
TEST = FilePatch(path="tests/util_test.cpp", language="none", description="test the named threads", edits=(
    edit("test", NEXT, """/* BC_RSC65_TEST: a named thread waiting in user space is in the report with its stack, and leaves it when it ends. */
TEST(a_named_thread_is_reported_with_its_stack_though_it_is_in_no_driver_call) {
    const auto stalled = [](bool name_it) {
        return stderr_of([name_it] {
            std::mutex mu;
            std::condition_variable cv;
            bool reported = false;
            std::atomic<bool> up{false};
            std::thread other([&] {
                std::optional<StallNamed> named;
                if (name_it) named.emplace("rank 7");
                std::unique_lock<std::mutex> lk(mu);
                up = true;
                cv.wait(lk, [&] { return reported; });
            });
            while (!up) std::this_thread::yield();
            const uint64_t before = log_last_line_ns();
            std::thread watcher([&] {
                const uint64_t give_up = rad_mono_ns() + 10'000'000'000ull;
                while (log_last_line_ns() == before && rad_mono_ns() < give_up)
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                std::lock_guard<std::mutex> g(mu);
                reported = true;
                cv.notify_all();
            });
            {
                std::unique_lock<std::mutex> lk(mu);
                StallWatch w("probe", 40);
                cv.wait(lk, [&] { return reported; });
            }
            watcher.join();
            other.join();
        });
    };
    const std::string out = stalled(true);
    const size_t at = out.find("  rank 7: tid ");
    CHECK(at != std::string::npos);
    CHECK(at != std::string::npos && out.find("stack: ", at) != std::string::npos);
    CHECK(stalled(false).find("rank 7") == std::string::npos);
}

""" + NEXT, "BC_RSC65_TEST"),
    edit("include", "#include <mutex>\n", "#include <mutex>\n#include <optional>\n", "#include <optional>"),
))

PATCHES = [HEADER, SOURCE, ENGINE, TEST]
