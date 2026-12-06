// Card-free production registry check against the matched ABI; no device work.
#include "rad_abi.h"
#include "r2_w4_rows.h"
#include <cassert>
#include <cstring>
#include <set>
#include <string>

extern "C" {
asm(".pushsection .text\n.global r3_stub_begin\nr3_stub_begin:\n.space 32\n.global r3_stub_end\nr3_stub_end:\n.popsection\n");
extern const char r3_stub_begin[];
int rad_plugin_open();
int rad_kernel_count();
const RadKernelInfo* rad_kernel_at(int);
const RadPluginInfo* rad_plugin_info();
}
static RadKernelInfo rows[3]{};
static int count = 3;
static int launch(const RadArgs*, RadStream) { return 0; }
static const RadKernelInfo* w4_base = nullptr;   // the row the registry puts the W4 rows row over
const RadKernelInfo* r2_w4::row(const RadKernelInfo* base) {
    static RadKernelInfo info;
    w4_base = base;
    info = *base;
    info.name = r2_w4::kRowName;
    return &info;
}
extern "C" int r4d_up_kernel_schema_count() { return 0; }
extern "C" const RadOpSchema* r4d_up_kernel_schema_at(int) { return nullptr; }
extern "C" int r4d_up_kernel_count() { return count; }
extern "C" const RadKernelInfo* r4d_up_kernel_at(int i) { return &rows[i]; }
extern "C" int r4d_up_kernel_concurrent(int) { return 0; }
extern "C" int r4d_up_kernel_collective(int) { return 0; }
extern "C" int r4d_up_kernel_chain(int) { return 0; }
int main(int argc, char** argv) {
    assert(argc == 2);
    rows[0].name = "moe_gemm_i8a8";
    rows[1].name = "moe_gemm_i8a8_mod4";
    rows[2].name = "moe_gemm_w4a8";
    for (auto& row : rows) row.launch = launch;
    assert(std::strstr(rad_plugin_info()->description, "INT8 qualification: unqualified"));
    bool valid = !std::strcmp(argv[1], "valid");
    if (!std::strcmp(argv[1], "missing")) count = 1;
    if (!std::strcmp(argv[1], "duplicate")) { count = 3; rows[2] = rows[0]; }
    if (!std::strcmp(argv[1], "stub")) rows[1].launch = reinterpret_cast<RadLaunchFn>(const_cast<char*>(r3_stub_begin));
    assert(rad_plugin_open() == (valid ? RAD_OK : RAD_E_NOKERNEL));
    if (valid) {
        // gfx1030's declared signed INT8 set must equal the exported set:
        // cardinality or membership changes cannot silently remove a row.
        const std::set<std::string> declared = {"moe_gemm_i8a8", "moe_gemm_i8a8_mod4"};
        std::set<std::string> exported;
        for (int i = 0; i < rad_kernel_count(); ++i)
            assert(exported.insert(rad_kernel_at(i)->name).second);
        for (const auto& name : declared) assert(exported.count(name) == 1);
        // The upstream rows, then the W4 rows row over moe_gemm_w4a8.
        assert(rad_kernel_count() == 4);
        assert(w4_base == &rows[2]);
        assert(!std::strcmp(rad_kernel_at(2)->name, "moe_gemm_w4a8"));
        assert(!std::strcmp(rad_kernel_at(3)->name, r2_w4::kRowName));
        assert(!std::strcmp(rad_kernel_at(0)->name, rows[0].name));
        assert(!std::strcmp(rad_kernel_at(1)->name, rows[1].name));
        assert(rad_kernel_at(4) == nullptr);
    }
    return 0;
}
