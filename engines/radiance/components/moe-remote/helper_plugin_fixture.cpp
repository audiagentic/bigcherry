// A card-free DSO using the exact configuration implementation built into each kernel library.
#define BC_R4D_HELPER_CONFIG_IMPLEMENTATION
#include "../kernel-shared/helper-config/bc_helper_config.h"
#undef BC_R4D_HELPER_CONFIG_IMPLEMENTATION
#include "r4d_plugin.h"
#include "../serving/bc_engine_settings.h"
#include <cstring>

static unsigned env_reads;
// Bind locally (-Bsymbolic-functions) to detect any application environment read.
extern "C" char* getenv(const char* name) noexcept {
    ++env_reads;
    static char off[] = "0", two[] = "2";
    if (std::strcmp(name, "R3_MOE_PROBE") == 0) return two;
    return off;
}
extern "C" unsigned test_env_reads() { return env_reads; }
extern "C" BcR4dHelperConfig test_moe_settings() {
    if (const auto* c = bc_r4d_helper_config()) return *c;
    const auto s = bc_engine_settings_snapshot();
    return {sizeof(BcR4dHelperConfig), s.moe_native, s.moe_fp16, s.moe_ahalf, 0u};
}
