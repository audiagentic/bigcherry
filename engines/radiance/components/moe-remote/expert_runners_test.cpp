// The runner library as the engine loads it (ENG29), without a card: it resolves against this process's rad_core, a runner that
// cannot start is named with its device, and its instance slot is free again.
#include "build/startup.h"
#include "engine/abi/bc_expert_runners.h"
#include "../serving/v2/helper_settings.h"

#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <string>
#include <sys/mman.h>

extern "C" {
int rad_code_preload(int ord, const void* caller);
void** __hipRegisterFatBinary(const void* data);
void __hipRegisterFunction(void**, const void*, char*, const char*, unsigned, void*, void*, void*, void*, int*);
void __hipUnregisterFatBinary(void**);
}

static void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "r3_expert_runners_test: FAILED %s\n", why); std::exit(1); }
}

/* A library the engine closed leaves its kernels' records, here at an address of this program and with its code unmapped. They are
 * not this program's kernels: looking at them reads the unmapped code, or a device this test does not have. */
static void closed_library_is_not_preloaded() {
    static const char stub = 0;
    void* code = ::mmap(nullptr, 4096, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    check(code != MAP_FAILED, "a page for the library's code");
    struct { unsigned magic, version; const void* binary; void* reserved; } wrapper{0, 0, code, nullptr};   // HIP refuses it
    void** handle = __hipRegisterFatBinary(&wrapper);
    check(handle, "the engine keeps a record of it");
    char name[] = "closed_kernel";
    __hipRegisterFunction(handle, &stub, name, name, 0, nullptr, nullptr, nullptr, nullptr, nullptr);
    __hipUnregisterFatBinary(handle);
    ::munmap(code, 4096);
    check(rad_code_preload(0, &stub) == 0, "a closed library's kernels are not loaded ahead");
}

int main(int argc, char** argv) {
    check(argc == 2, "usage: r3_expert_runners_test LIBRARY");
    void* library = ::dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!library) std::fprintf(stderr, "%s\n", ::dlerror());
    check(library, "the library loads beside one rad_core");
    const auto start = (decltype(&bc_expert_runners_start))::dlsym(library, "bc_expert_runners_start");
    const auto stop = (decltype(&bc_expert_runners_stop))::dlsym(library, "bc_expert_runners_stop");
    check(start && stop, "both functions are exported");

    closed_library_is_not_preloaded();

    int engine = -1;
    check(rad::rad_engine_claim("engine", 2, &engine) == RAD_OK && engine == 0, "the engine claims its ranks first");
    bc::serving::HelperSettings settings;
    settings.role = "helper0";
    settings.helper.count = 1;
    settings.helper.engine_ranks = 2;
    settings.model = "/nonexistent/model.rad";
    settings.handoff.shm = "/r3-moe-runner-test";
    settings.budgets_mib = {1};
    settings.budget_mib = 1;
    settings.shares = {1};
    const std::string document = bc::serving::helper_settings_to_json(settings).dump();
    const BcExpertRunner runner{document.c_str(), 7};
    char why_not_null[8];   // a refusal must clear the output
    for (int i = 0; i < 40; ++i) {   // more often than there are slots
        BcExpertRunners* out = reinterpret_cast<BcExpertRunners*>(why_not_null);
        char why[256] = "";
        check(start(&runner, 1, &out, why, sizeof why) != RAD_OK && !out, "a runner without a model is refused");
        if (std::string(why).find("helper0 on device 7") == std::string::npos) std::fprintf(stderr, "%s\n", why);
        check(std::string(why).find("helper0 on device 7") != std::string::npos, "the refusal names the runner and its device");
    }
    int next = -1;
    check(rad::rad_engine_claim("another", 1, &next) == RAD_OK && next == 2, "a refused runner gives its slot back");

    const BcExpertRunner bad{"{}", 0};
    BcExpertRunners* out = nullptr;
    char why[256] = "";
    check(start(&bad, 1, &out, why, sizeof why) != RAD_OK && !out && why[0], "settings that do not parse are refused");
    stop(nullptr);
    std::puts("r3_expert_runners_test: ok");
}
