// RUM26 N1, host part: the engine's own expert block (MoeQ::declare, which is what the native helper's executor declares) is
// given W4NL64 experts and the rotated E4M3 pair against the real built kernel libraries, and must select a device row at every
// band, its moe_gemm_q rows the owned W4 rows the helper's private path launches (libr4d-bc, libr3d-bc, libr2d-bc).
//   usage: native_helper_w4_declare_test <radiance_home/kernels directory>
#include "native_helper_executor.h"
#include "rad_encoding.h"

#include <cstdio>
#include <set>
#include <string>
#include <vector>

static int failures = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) { std::fprintf(stderr, "native helper w4 declare FAIL: %s\n", what.c_str()); ++failures; }
}

namespace {
constexpr int kHidden = 2560, kMid = 640, kExperts = 256, kTopK = 8;

// The stored encoding of one W4NL64 matrix: rotated codebook codes, one E4M3 scale per 64 of K under a fixed second level.
RadEncoding w4_encoding() {
    RadEncoding e;
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_copy_str(e.transform, "fwht128");
    rad_enc_add_plane(&e, "codes", RAD_U4, 1, 1);
    rad_enc_add_table(&e, "table", RAD_F32, 1, 16);
    rad_enc_add_plane(&e, "scale", RAD_F8E4M3, 1, 64);
    rad_enc_add_plane(&e, "scale.1", RAD_F32, 0, 0);
    return e;
}

void run(const std::string& dir, const char* arch, const std::vector<std::string>& libraries, const std::string& want_row) {
    rad::Registry registry;
    registry.set_code_device(-1);
    check(registry.load_dirs({dir}, libraries) == RAD_OK, std::string(arch) + ": the kernel libraries load");
    rad::arch::Geom g{};
    g.n_layer = 1; g.n_embd = kHidden; g.n_ff = g.n_ff_all = kMid;
    g.max_tok = g.max_seqs = 16; g.max_ctx = 1;
    g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.world = 1;
    rad::arch::MoeQ::Config config{};
    config.n_expert = config.n_expert_all = kExperts; config.top_k = kTopK;
    config.n_ff_exp = kMid; config.rows = 16;
    r3::set_expert_form(config, r3::stored_expert_form(MOE_FMT_W4NL64));
    check(r3::reads_fp8_pair(config) && config.expert_g64 == 2, std::string(arch) + ": the stored form is W4NL64");
    const RadEncoding enc = w4_encoding();
    r3::NativeHelperExecutor executor;
    const int rc = executor.declare(registry, g, config, [&](const std::string& name, const rad::Program&, rad::WeightSource* source) {
        const bool down = name.find("down") != std::string::npos;
        source->rank = 2;
        source->shape[0] = down ? kHidden : 2 * kMid;
        source->shape[1] = down ? kMid : kHidden;
        source->enc = enc;
        return RAD_OK;
    });
    std::string errors;
    for (const std::string& e : executor.errors()) errors += "; " + e;
    check(rc == RAD_OK, std::string(arch) + ": the engine block declares W4NL64 experts (rc " + std::to_string(rc) + errors + ")");
    if (rc != RAD_OK) return;
    std::set<std::string> rows;
    for (size_t op = 1; op < executor.program().ops.size(); ++op) {
        const auto& info = executor.program().ops[op];
        for (const auto& band : info.bands) {
            const auto& row = band.dom[RAD_DOMAIN_DEVICE];
            const char* name = row.row && row.row->info ? row.row->info->name : "<none>";
            std::printf("%s: %s M<=%lld -> %s\n", arch, info.op.c_str(), (long long)band.hi, name);
            if (info.op == "moe_gemm_q") rows.insert(name);
        }
    }
    check(rows == std::set<std::string>{want_row}, std::string(arch) + ": every moe_gemm_q band selects " + want_row);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: native_helper_w4_declare_test <kernels directory>\n"); return 2; }
    const std::string dir = argv[1];
    // libr2d and libr3d load only where their card is present, so those arms take the other operators from libr4d.
    run(dir, "gfx1201", {"libr4d-bc.so", "libr4d.so", "libr3moe.so", "libref.so"}, "moe_gemm_w4a8_gemv_bc");
    run(dir, "gfx1100", {"libr3d-bc.so", "libr4d.so", "libr3moe.so", "libref.so"}, "moe_gemm_w4a8_gemv_bc");
    run(dir, "gfx1030", {"libr2d-bc.so", "libr2d.so", "libr4d.so", "libr3moe.so", "libref.so"}, "moe_gemm_w4a8_rows_bc");
    if (failures) return 1;
    std::puts("r3_native_helper_w4_declare_test: ok");
    return 0;
}
