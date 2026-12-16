// libr4d-bc's own row beside the shared one (registry.cpp): BigCherry's owned IQR rows for gfx1100 and gfx1201, listed ahead of libr3 and libr4d in --kernels
// (RCS23; folded in from the IQR overlay that was a separate plugin before RUM42 step 7). A row here wins where its constraints hold (radiance's plugin hierarchy: the first plugin with a
// matching row supplies it) and the base library serves everything else. The op schemas are the base's (this component declares none). The weight layout, relayout, shape
// and fusion hooks are upstream's own host code (r4d_iqr_layout.cpp, r4d_shapes.cpp, r4d_fuse.cpp) compiled into this plugin unchanged, so the stored bytes are exactly
// libr4d's and libr3's with no lookup in another library. A form an owned kernel declines is declined by the base too (the same forms, the same source), so nothing is
// handed back.
//
// One plugin, both architectures: the device code is built for gfx1100 and gfx1201 and the runtime picks the code object of the card the launch runs on. The 8-bit GEMM's
// split-K counter and narrow-tile geometry helpers are compiled here too (bc_8a8_host.cpp): nothing is looked up in another library.
//
// embed_lookup_iqr (bc_iqr_embed.hip): the embedding gather over an IQR table.
// logits_gemm_vocab_iqr (bc_iqr_vocab.hip): the vocabulary-weighted IQR head.
// gemm_iqr_nt_m64, gemm_iqr_gated, gemm_iqr_tiled (bc_iqr_gemm*.hip): the IQR GEMM family, the fused single-band prefill tile included.
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "r4d_plugin.h"   // the layout, relayout, shape and fusion hooks this plugin compiles itself (r4d_iqr_layout.cpp, r4d_shapes.cpp, r4d_fuse.cpp)

#include <hip/hip_runtime_api.h>

#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>

extern "C" int bc_rad_embed_lookup_iqr(const RadArgs* a, RadStream s);   // bc_iqr_embed.hip
extern "C" int bc_rad_logits_gemm_vocab(const RadArgs* a, RadStream s);   // bc_iqr_vocab.hip
extern "C" int64_t bc_rad_logits_gemm_vocab_scratch(const RadArgs* a);    // bc_iqr_vocab.hip
extern "C" int bc_rad_gemm_iqr_m64(const RadArgs* a, RadStream s);        // bc_iqr_gemm*.hip
extern "C" int64_t bc_rad_gemm_iqr_m64_scratch(const RadArgs* a);
extern "C" int bc_rad_gemm_iqr_gated(const RadArgs* a, RadStream s);
extern "C" int64_t bc_rad_gemm_iqr_gated_scratch(const RadArgs* a);
extern "C" int bc_rad_gemm_iqr_tiled(const RadArgs* a, RadStream s);
extern "C" int64_t bc_rad_gemm_iqr_tiled_scratch(const RadArgs* a);

namespace bc_w4_gemv { const RadKernelInfo* row(const RadKernelInfo* base); }   // w4_gemv_row.hip

/* What the owned GEMM source asks of the host (bc_iqr_gemm.hip declares them; bc_8a8_host.cpp defines the 8-bit GEMM's split-K counter and
 * narrow-tile geometry): and the card family, from the device the call runs on. */
bool bc_card_is_gfx11();
namespace {
int card_family();
}
bool bc_card_is_gfx11() { return card_family() == 11; }

namespace {

/* The architecture of the card this call runs on: "gfx12*" is RDNA4, "gfx11*" RDNA3; cached per device. */
int card_family() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return 0;
    static std::mutex m;
    static std::map<int, int> family;
    std::lock_guard<std::mutex> lock(m);
    auto it = family.find(dev);
    if (it == family.end()) {
        hipDeviceProp_t p;
        if (hipGetDeviceProperties(&p, dev) != hipSuccess) return 0;
        it = family.emplace(dev, std::strncmp(p.gcnArchName, "gfx12", 5) == 0 ? 12 : std::strncmp(p.gcnArchName, "gfx11", 5) == 0 ? 11 : 0).first;
    }
    return it->second;
}

/* The layout hooks are libr4d's own host code (r4d_iqr_layout.cpp), compiled here. */
int relayout_gemm(const RadParam* p, int n_p, int op, const RadEncoding* e, const int* sel, const RadTensor* pl, int n_pl,
                  void* dst, int64_t dst_bytes) {
    return r4d_rad_relayout_iqr(p, n_p, op, e, sel, pl, n_pl, dst, dst_bytes);
}
int unrelayout_gemm(const RadParam* p, int n_p, int op, const RadEncoding* e, const int* sel, const void* src, int64_t src_bytes,
                    const RadTensor* pl, int n_pl) {
    return r4d_rad_unrelayout_iqr(p, n_p, op, e, sel, src, src_bytes, pl, n_pl);
}
/* The base's fusion claim for the gated row (a chain of two rows: the GEMM, then the rotating quantiser). */
int fuse_gated(const RadParam* p, int n_p, uint64_t present, int step, RadFuseStep* out) {
    return r4d_fuse_gemm_nt_q_gated_iqr(p, n_p, present, step, out);
}

int layout_vocab(const RadParam* p, int n_p, int op, const RadEncoding* e, const int* sel, const RadTensor* pl, int n_pl,
                 RadLayout* out) {
    return r4d_rad_layout_iqr_vocab(p, n_p, op, e, sel, pl, n_pl, out);   // refuse, never accept, without the base's hook
}
int relayout_vocab(const RadParam* p, int n_p, int op, const RadEncoding* e, const int* sel, const RadTensor* pl, int n_pl,
                   void* dst, int64_t dst_bytes) {
    return r4d_rad_relayout_iqr_vocab(p, n_p, op, e, sel, pl, n_pl, dst, dst_bytes);
}
int unrelayout_vocab(const RadParam* p, int n_p, int op, const RadEncoding* e, const int* sel, const void* src, int64_t src_bytes,
                     const RadTensor* pl, int n_pl) {
    return r4d_rad_unrelayout_iqr_vocab(p, n_p, op, e, sel, src, src_bytes, pl, n_pl);
}

int layout_embed(const RadParam* p, int n_p, int op, const RadEncoding* e, const int* sel, const RadTensor* pl, int n_pl,
                 RadLayout* out) {
    /* Without the base's hook the row cannot say what it reads: refuse (RAD_E_DTYPE is the loader's "not my encoding"), never
     * accept, or it would claim every embedding table of the op. */
    return r4d_rad_layout_iqr_embed(p, n_p, op, e, sel, pl, n_pl, out);
}
int relayout_embed(const RadParam* p, int n_p, int op, const RadEncoding* e, const int* sel, const RadTensor* pl, int n_pl,
                   void* dst, int64_t dst_bytes) {
    return r4d_rad_relayout_iqr_embed(p, n_p, op, e, sel, pl, n_pl, dst, dst_bytes);
}
int shape_embed(const RadParam* p, int n_p, int op, RadOpdDesc* out) {
    return r4d_shape_embed_lookup(p, n_p, op, out);
}

/* The base's embed_lookup_iqr constraints. */
const RadConstraint kEmbedBf16[] = { RAD_CIN("dtype", "bf16") };
/* The base's gemm_iqr_* constraints (R4D_FP8_BLOCK is 128). */
const RadConstraint kGemmM64[] = { RAD_CLE("M", 64), RAD_CDIV("K", 256), RAD_CDIV("N", 16), RAD_CEQ("group", 128),
                                   RAD_CIN("dtype", "i8a8 i8a8h") };
const RadConstraint kGemmGated[] = { RAD_CLE("M", 16), RAD_CDIV("K", 256), RAD_CDIV("N", 256), RAD_CEQ("group", 128),
                                     RAD_CIN("dtype", "i8a8h"), RAD_CIN("act", "silu") };
const RadConstraint kGemmTiled[] = { RAD_CDIV("K", 256), RAD_CDIV("N", 128), RAD_CEQ("group", 128), RAD_CIN("dtype", "i8a8 i8a8h") };
/* The base's logits_gemm_vocab_iqr constraints. */
const RadConstraint kVocab[] = { RAD_CDIV("n_embd", 256), RAD_CIN("dtype", "bf16") };

const RadKernelInfo kRows[] = {
    { "bc_embed_lookup_iqr", "embed_lookup", "vocab",
      "embedding gather over an IQR table kept at its codes' width (RCS23 S3a): libr4d's computation and stored form, the "
      "128-wide Hadamard of a rotated table by wave shuffles where the card has them (gfx1100)",
      "n_embd a multiple of 128; a negative or out-of-range id writes a zero row; otherwise as libr4d's embed_lookup_iqr",
      "i32 tokens, an IQR table (r4d_iqr.h), bf16 output; each value the form's int8 times its row's scale, the rotation "
      "undone in f32 and rounded once, bit for bit libr4d's",
      RAD_DOMAIN_DEVICE, 60,
      kEmbedBf16, (int)(sizeof(kEmbedBf16) / sizeof(kEmbedBf16[0])),
      nullptr, 0, nullptr,
      nullptr, nullptr, bc_rad_embed_lookup_iqr, nullptr, layout_embed, relayout_embed, shape_embed, nullptr,
      nullptr },
    { "bc_logits_gemm_vocab_iqr", "logits_gemm_vocab", "vocab",
      "the vocabulary-weighted IQR head in one launch over every class (RCS23 S3b): libr4d's computation and stored form, the "
      "gfx11 accumulator-layout and lookahead forms of libr3 under __gfx1100__",
      "any M (64 tokens a pass); n_embd a multiple of 256; each class a multiple of 256 rows; otherwise as libr4d's "
      "logits_gemm_vocab_iqr",
      "bf16 x, rotated by fwht128 and quantised to 16 bits a (token, 128) in the call's scratch; classes of tcq_code=mad codes "
      "under one f32 scale a row; F32 LOGITS OUT, int32 block sums folded in fp32, bit for bit libr4d's",
      RAD_DOMAIN_DEVICE, 70,
      kVocab, (int)(sizeof(kVocab) / sizeof(kVocab[0])),
      nullptr, 0, nullptr,
      nullptr, nullptr, bc_rad_logits_gemm_vocab, bc_rad_logits_gemm_vocab_scratch, layout_vocab, relayout_vocab, nullptr, unrelayout_vocab,
      nullptr },
    /* The base rows' relative order is kept (m64 60, tiled 40, the gated fold on its own op): +30 each. */
    { "bc_gemm_iqr_nt_m64", "gemm_nt_q", "gemm",
      "gemm_i8a8_nt_m16 over an IQR weight kept at its codes' width, the 16- and 64-token tiles (RCS23 S3c): libr4d's computation "
      "and stored form, libr3's gfx11 forms under __gfx1100__",
      "M <= 64; K a multiple of 256; N a multiple of 16, and of a trellis's run; otherwise as libr4d's gemm_iqr_nt_m64",
      "as libr4d's gemm_iqr_nt_m64, bit for bit",
      RAD_DOMAIN_DEVICE, 90, kGemmM64, (int)(sizeof(kGemmM64) / sizeof(kGemmM64[0])), nullptr, 0, nullptr,
      nullptr, nullptr, bc_rad_gemm_iqr_m64, bc_rad_gemm_iqr_m64_scratch, r4d_rad_layout_iqr, relayout_gemm,
      nullptr, unrelayout_gemm, nullptr },
    { "bc_gemm_iqr_gated", "gemm_nt_q_gated", "gemm",
      "gemm_iqr_nt_m64's GEMV and 16-token tile over a gate_up weight with the gated rotate-and-quantise pass in the epilogue "
      "(RCS23 S3c)",
      "M <= 16; K a multiple of 256; N a multiple of 256; act silu; otherwise as libr4d's gemm_iqr_gated",
      "as libr4d's gemm_iqr_gated, byte-identical to gemm_iqr_nt_m64 followed by gated_had_quant_i8g",
      RAD_DOMAIN_DEVICE, 80, kGemmGated, (int)(sizeof(kGemmGated) / sizeof(kGemmGated[0])), nullptr, 0, nullptr,
      nullptr, nullptr, bc_rad_gemm_iqr_gated, bc_rad_gemm_iqr_gated_scratch, r4d_rad_layout_iqr,
      relayout_gemm, nullptr, unrelayout_gemm, fuse_gated },
    { "bc_gemm_iqr_tiled", "gemm_nt_q", "gemm",
      "the prefill GEMM over an IQR weight (RCS23 S3c): the single-band fused tile up to 128 rows, the decoded-plane route above",
      "any M; K a multiple of 256 and N of 128; otherwise as libr4d's gemm_iqr_tiled",
      "as libr4d's gemm_iqr_tiled, through the int8 prefill tile's arithmetic and output bytes",
      RAD_DOMAIN_DEVICE, 70, kGemmTiled, (int)(sizeof(kGemmTiled) / sizeof(kGemmTiled[0])), nullptr, 0, nullptr,
      nullptr, nullptr, bc_rad_gemm_iqr_tiled, bc_rad_gemm_iqr_tiled_scratch, r4d_rad_layout_iqr,
      relayout_gemm, nullptr, unrelayout_gemm, nullptr },
};

/* libr4d's moe_gemm_w4a8 row (r4d_rows.cpp): the base of the owned Gemv row below, compiled into this library from the pinned source and never listed in the row table, so
 * everything outside the Gemv band is served by it through that row, and libr4d.so is not asked for it. Constraints, hooks and scratch are libr4d's. */
const RadConstraint kMoeW4[] = {
    RAD_CGE("M", 1), RAD_CDIV("N", 64), RAD_CDIV("K", 128), RAD_CGE("n_expert", 1), RAD_CLE("n_expert", 65536),
    RAD_CGE("top_k", 1), RAD_CEQ("group", 128),
    RAD_CIN("dtype", "w4a8 w4a8h w4nla8h w4nl64a8h w4nl32a8h w5nl64a8h w6nl64a8h"),
};
const RadKernelInfo kMoeW4Base = {
    "moe_gemm_w4a8", "moe_gemm_q", "moe", "", "", "",
    RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, kMoeW4, (int)(sizeof(kMoeW4) / sizeof(kMoeW4[0])), nullptr, 0, nullptr, nullptr, nullptr,
    r4d_rad_moe_gemm_w4a8, r4d_rad_moe_gemm_w4a8_scratch, r4d_rad_layout_moe_w4, r4d_rad_relayout_moe_w4, nullptr, r4d_rad_unrelayout_moe_w4, nullptr, 0,
};

}  // namespace

// The rows follow the shared row in the plugin's table; the base answers (concurrent 0, chain 0, no schemas of their own) are the ones the overlay always gave.
constexpr int kOwnCount = (int)(sizeof(kRows) / sizeof(kRows[0]));
// kRows, then the owned Gemv row over libr4d's moe_gemm_w4a8 (kMoeW4Base).
int bc_extra_row_count() { return kOwnCount + 1; }
const RadKernelInfo* bc_extra_row_at(int i) {
    if (i < 0) return nullptr;
    if (i < kOwnCount) return &kRows[i];
    return i == kOwnCount ? bc_w4_gemv::row(&kMoeW4Base) : nullptr;
}
// The IQR rows keep the overlay's answers (concurrent 0, chain 0). The Gemv row answers libr4d's for moe_gemm_w4a8 (r4d_rows.cpp kChained: concurrent 1, chain 2): it
// keeps no scratch of its own, and the base it hands the rest to is concurrent.
int bc_extra_row_concurrent(int i) { return i == kOwnCount ? 1 : 0; }
int bc_extra_row_chain(int i) { return i == kOwnCount ? 2 : 0; }
// The Gemv row's op, moe_gemm_q: libr4d declares the same schema (both come from Radiance's builder), which the loader accepts as a re-declaration.
int bc_extra_op_count() { return 1; }
const char* bc_extra_op_at(int i) { return i == 0 ? "moe_gemm_q" : nullptr; }
