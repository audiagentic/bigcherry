// libr2 kernel table: libr4d's rows for gfx10.3 (RDNA2), the ones whose unit is built (units.txt). The remote-MoE mailbox rows live in the
// libr3moe plugin (components/moe-remote), which serves every architecture.
#include "rad_abi.h"
#include "r2_w4_rows.h"

#include <vector>
#include <cstring>
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <string>

// Production availability is independent of numerical qualification.
// Required gfx1030 rows remain unqualified until leased device evidence.
constexpr const char* required_i8_rows[] = {"moe_gemm_i8a8", "moe_gemm_i8a8_mod4"};

extern "C" {
int r4d_up_kernel_schema_count(void);
const RadOpSchema* r4d_up_kernel_schema_at(int i);
int r4d_up_kernel_count(void);
const RadKernelInfo* r4d_up_kernel_at(int i);
int r4d_up_kernel_concurrent(int i);
int r4d_up_kernel_collective(int i);
int r4d_up_kernel_chain(int i);
const RadPluginInfo* r4d_up_plugin_info(void);
extern const char r3_stub_begin[];
extern const char r3_stub_end[];
}

namespace {
bool is_stub(const void* fn) {
    const auto p = reinterpret_cast<uintptr_t>(fn);
    return p >= reinterpret_cast<uintptr_t>(r3_stub_begin) && p < reinterpret_cast<uintptr_t>(r3_stub_end);
}
struct LiveRow { int upstream = -1; const RadKernelInfo* custom = nullptr; };
const std::vector<LiveRow>& live() {
    static const std::vector<LiveRow> rows = [] {
        std::vector<LiveRow> out;
        const int n = r4d_up_kernel_count();
        for (int i = 0; i < n; ++i) {
            const RadKernelInfo* k = r4d_up_kernel_at(i);
            if (k && k->launch && !is_stub(reinterpret_cast<const void*>(k->launch))) out.push_back({i, nullptr});
        }
        for (const char* name : required_i8_rows) {
            int found = 0;
            for (const auto& row : out) {
                const auto* k = r4d_up_kernel_at(row.upstream);
                if (k->name && !std::strcmp(k->name, name)) ++found;
            }
            if (found != 1) throw std::runtime_error(
                std::string("R2_DECLARED_I8_ROW_UNAVAILABLE: libr2 gfx1030 declared INT8 row ") + name +
                " missing, duplicate or stubbed (qualification: unqualified)");
        }
        // BigCherry's own rows, each over the upstream row it falls back to.
        const size_t upstream_rows = out.size();
        for (size_t i = 0; i < upstream_rows; ++i) {
            const auto* k = r4d_up_kernel_at(out[i].upstream);
            if (k->name && !std::strcmp(k->name, "moe_gemm_w4a8")) out.push_back({-1, r2_w4::row(k)});
        }
        return out;
    }();
    return rows;
}
}  // namespace

// Validate before selection through the native lifecycle hook. Exceptions stay
// inside the plugin; a broken required declaration is an error, not an ISA skip.
extern "C" int rad_plugin_open(void) {
    try {
        (void)live();
        return RAD_OK;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return RAD_E_NOKERNEL;
    }
}

extern "C" const RadPluginInfo* rad_plugin_info(void) {
    static const RadPluginInfo info = {
        RAD_PLUGIN_KERNEL, "libr2", "0.0.1",
        "libr4d gfx10.3 kernels; signed INT8 qualification: unqualified", R2_TARGETS,
    };
    return &info;
}
extern "C" int rad_kernel_schema_count(void) {
    return r4d_up_kernel_schema_count();
}
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    return r4d_up_kernel_schema_at(i);
}
extern "C" int rad_kernel_count(void) { return static_cast<int>(live().size()); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    const auto& rows = live();
    if (i < 0 || i >= static_cast<int>(rows.size())) return nullptr;
    return rows[i].custom ? rows[i].custom : r4d_up_kernel_at(rows[i].upstream);
}
extern "C" int rad_kernel_concurrent(int i) {
    const auto& rows = live();
    if (i < 0 || i >= static_cast<int>(rows.size()) || rows[i].custom) return 0;
    return r4d_up_kernel_concurrent(rows[i].upstream);
}
// Chaining is row-indexed like concurrency. Preserve the upstream distinction between a
// chained row (1) and a row whose device wait supplies the acquire fence (2).
extern "C" int rad_kernel_chain(int i) {
    const auto& rows = live();
    if (i < 0 || i >= static_cast<int>(rows.size()) || rows[i].custom) return 0;
    return r4d_up_kernel_chain(rows[i].upstream);
}
// ABI 17 (rad_abi.h, RadKernelCollectiveFn): the engine indexes this library's live table, so the answer is mapped
// from the live index to the upstream index like rad_kernel_concurrent. 1 is forwarded as 1; 2 (the row ends the
// link hold itself through link_gate) is clamped to 1, as libr3 does: a wrong 2 leaves the gate odd so every yielding DMA list on
// that card waits forever, and answering 1 is always safe. (libr2 builds none of the cross-card rows today.)
extern "C" int rad_kernel_collective(int i) {
    const auto& rows = live();
    if (i < 0 || i >= static_cast<int>(rows.size()) || rows[i].custom) return 0;
    return r4d_up_kernel_collective(rows[i].upstream) != 0 ? 1 : 0;
}
extern "C" int r2_rows_present(void) { return static_cast<int>(live().size()); }
extern "C" int r2_rows_upstream(void) { return r4d_up_kernel_count(); }
