// The native helper's expert form for IQR (RUM38): the int8 activation pair is chosen for IQR as for IQ8R, and the form a helper
// runs an IQR container with before any engine declared its own is rotated, as the engine's expert block requires. Host only: the
// declaration is made against an empty registry, so it never reaches a kernel row; what it proves is that the engine block accepts
// the form (the first refusals are the form rules) and which activation buffers the executor declared for it.
#include "native_helper_executor.h"

#include <cstdio>
#include <cstdlib>
#include <string>

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "native helper executor iqr FAIL: %s\n", what); ++failures; }
}

namespace {
// The Qwen4-shaped declaration the worker makes for one lane; the sizes only have to be a legal grouped expert shape.
int declare_with(uint32_t format, bool rotate, bool* pair, std::vector<std::string>* errors) {
    rad::arch::Geom g{};
    g.n_layer = 1; g.n_embd = 2048; g.n_ff = g.n_ff_all = 512;
    g.max_tok = g.max_seqs = 16; g.max_ctx = 1;
    g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.world = 1;
    rad::arch::MoeQ::Config config{};
    config.n_expert = config.n_expert_all = 256; config.top_k = 8;
    config.n_ff_exp = 512; config.rows = 16;
    r3::set_expert_form(config, format);
    if (!rotate) config.expert_rot = 0;
    rad::Registry registry;
    r3::NativeHelperExecutor executor;
    const int rc = executor.declare(registry, g, config,
        [](const std::string&, const rad::Program&, rad::WeightSource*) { return RAD_OK; });
    *pair = r3::reads_int8_pair(config);
    if (errors) *errors = executor.errors();
    return rc;
}
}  // namespace

int main() {
    using namespace r3::moe_shm;
    // The default (unadopted) form of each stored format.
    const uint32_t iqr = r3::stored_expert_form(MOE_FMT_IQR), i8 = r3::stored_expert_form(MOE_FMT_IQ8R),
                   iq2 = r3::stored_expert_form(MOE_FMT_IQ2_XXS);
    check(iqr == ((1u << kExpertIqr) | (1u << kExpertRot)), "an IQR container defaults to the rotated IQR form");
    check(i8 == ((1u << kExpertI8) | (1u << kExpertRot)), "IQ8R keeps its rotated int8 form");
    check(iq2 == (1u << kExpertGgml), "IQ2 keeps the plain stored form");

    rad::arch::MoeQ::Config c{};
    r3::set_expert_form(c, iqr);
    check(c.expert_iqr == 1 && c.expert_rot == 1 && c.expert_i8 == 0 && c.expert_ggml == 0, "the IQR form sets its flags");
    check(r3::reads_int8_pair(c), "IQR reads the int8 pair");
    r3::set_expert_form(c, i8);
    check(r3::reads_int8_pair(c) && c.expert_i8 == 1 && c.expert_iqr == 0, "IQ8R reads the int8 pair");
    r3::set_expert_form(c, iq2);
    check(!r3::reads_int8_pair(c), "IQ2 reads BF16 rows");
    r3::set_expert_form(c, 1u << kExpertW4);
    check(!r3::reads_int8_pair(c), "W4 reads BF16 rows");

    // The engine's expert block against each form (no kernel rows are registered, so a declaration that passes the form rules
    // ends at the missing kernel, never at the form).
    bool pair = false;
    std::vector<std::string> errors;
    const int iqr_rc = declare_with(iqr, true, &pair, &errors);
    check(pair, "the executor declares the int8 pair for IQR");
    check(iqr_rc == declare_with(i8, true, &pair, nullptr), "the engine block takes IQR as it takes IQ8R");
    check(iqr_rc != RAD_E_INVAL && iqr_rc != RAD_E_UNSUPPORTED, "the rotated IQR form passes the block's form rules");
    check(declare_with(iqr, false, &pair, nullptr) != iqr_rc, "an unrotated IQR form is refused by the block, which is why the default carries the rotation");
    if (failures) return 1;
    std::puts("r3_native_helper_executor_iqr_test: ok");
    return 0;
}
