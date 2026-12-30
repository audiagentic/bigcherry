#include <cstdio>
#include <cstdlib>
#include <string>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <memory>
#include <thread>
#include <unistd.h>
namespace eng32 {
struct Actor {
  using Run = int(int, char **, int, std::atomic<int> *);
  std::thread thread;
  std::atomic<bool> closing{false};
  std::atomic<int> state{0};
  void (*stop)() = nullptr;
  bool start(const std::string &fd, int index, int ordinal) {
    const auto path =
        std::filesystem::canonical("/proc/self/exe").parent_path() /
        ("eng32-" + std::to_string(index) + ".so");
    void *lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
      std::fprintf(stderr, "engine pool: %s\n", dlerror());
      return false;
    }
    auto *run = reinterpret_cast<Run *>(dlsym(lib, "bc_integrated_run"));
    stop = reinterpret_cast<void (*)()>(dlsym(lib, "bc_integrated_stop"));
    if (!run || !stop)
      return false;
    thread = std::thread([this, run, index, ordinal, fd] {
      std::array<std::string, 5> command{"engine-worker", "--settings-fd", fd,
                                         "--role",
                                         "helper" + std::to_string(index)};
      char *argv[6]{};
      for (int i = 0; i < 5; ++i)
        argv[i] = command[i].data();
      int result = run(5, argv, ordinal, &state);
      std::fprintf(stderr, "engine pool %d stopped rc=%d\n", index, result);
      int old = state.exchange(-1);
      if (old == 1 && !closing.load()) {
        std::fprintf(stderr,
                     "ENG32 worker lost during live engine execution\n");
        std::fflush(stderr);
        std::_Exit(70);
      }
    });
    auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(120);
    while (!state.load() && std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    return state.load() == 1;
  }
  void finish() {
    if (thread.joinable()) {
      closing.store(true);
      stop();
      thread.join();
    }
  }
  ~Actor() { finish(); }
};
static Actor pools[3];
static int n = 0, base = 0;
static std::string descriptors[3];
static bool start() {
  for (int i = 0; i < n; ++i)
    if (!pools[i].start(descriptors[i], i, base + i))
      return false;
  return true;
}
static void finish() {
  for (int i = n - 1; i >= 0; --i)
    pools[i].finish();
}
} // namespace eng32
