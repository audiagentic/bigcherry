// RUM19 harness-ladder H05: scalar host reference and layout adapter for the W4NL64 (w4nl64a8h) decode form.
//
// This file has no plugin, no card and no production import; it mirrors, with file:line, the format rules a
// host oracle must preserve, and it is judged against an independent double-precision oracle and hand values.
//
// W4NL64 = w4nl64a8h (libr4d/r4d_layout.cpp:201-207): a 16-entry codebook (kW4nlTable, libr4d/r4d_args.h:282-284;
// the same values as kGemvW4nl, moe-remote/moe_lane_gemm.h:32-33) with one E4M3 weight scale byte per (row, 64 of
// K) (r4d_layout.cpp:201-202; moe_lane_gemm.h:15) under a fixed f32 second level kW4G64Scale = 2^-13
// (r4d_args.h:334; the legacy kernel applies the exact 0x1p-13f at moe_lane_gemm.h:452). The activation is E4M3
// with an f32 scale per 128 of K (moe_lane_gemm.h:15-16, :402, :447); the Hadamard rotation is already in both
// (moe_lane_gemm.h:16; r4d_layout.cpp:202 "fwht128"). E4M3 here is bias 7 with no infinities: 0x7F/0xFF decode
// to the finite +/-480 (moe_lane_gemm.h:20-24, :936-937).
//
// Stored planes (r4d_layout.cpp:201-205, :1319, :1087-1090): the code plane is the canonical nibble order put
// through moew4_permute -- in each dword byte b holds element b in its low nibble and element b+4 in its high
// nibble (r4d_layout.cpp:1116-1119); the forward pass is the vector form of the two step swaps, the scalar
// steps are moew4_bytes/moew4_nibbles (:1120-1129), and the inverse applies the steps in reverse order
// (:1119, :1168). The E4M3 scale plane is stored unchanged, row-major [N][K/64] (:203-205, :1299, :1063-1067).
// The table plane must equal kW4nlTable value for value (:1318, :1096-1101) and the second level must equal
// kW4G64Scale (:1295-1298), else the load refuses. Legacy reads: code row codes + n*(K/2), scale row
// scales + n*(K/64) (moe_lane_gemm.h:420-421; the narrow kernel :110-111), dword d reads 32 elements with the
// low nibbles of bytes 0..3 the first four elements (:120, :440-441).
//
// The scalar host reference (this file's "fake") reproduces lane_moe_gemv_w4h2 in kernel order
// (moe_lane_gemm.h:377-458):
//   - activation staging: every E4M3 code widens to the exact f16 value by the TK04 bit construction
//     h = ((v & 0x7F) << 7) | ((v & 0x80) << 8) then f16(h) * f16(256) (:404-405; the packed two-code form is
//     :938-944, :932-937). All 256 codes are exact in f16 (the constructed value is the code's value / 256; the
//     power-of-two multiply rounds nothing). Codes 1..7 construct an f16 SUBNORMAL and rely on the
//     denormal-preserving multiply default (:935-937); 0x7F/0xFF are the finite +/-480, not another
//     encoding's NaN (:936-937).
//   - weight levels: the f32 table values are exact in f16 (:361); the kernel's byte-permute decoder
//     w4nl_to_h2x2 (:367-376) must produce those exact f16 bits (RAD49 TK01/TK02, :845-848); a dword's four
//     fdot2 pair elements (8q+2i, 8q+2i+1) (:437-445).
//   - dot: f16 x f16 products are exact in f32 (:361); each fdot2 is one f32 rounding (AMDGPU V_DOT2 model --
//     marked in the report as the one host-unverifiable rounding assumption). 16 fdot2 per 32-element partial.
//   - scale fold per 32-element group d: acc += part * (e4m3fast(srow[d/2]) * asr[d/4]) -- weight scale per 64
//     of K, activation f32 scale per 128 of K; 32 is the partial width, not a scale group (:447). Three f32
//     roundings per group (ws*asc, part*s, acc+).
//   - wave32 model only: five shfl_down f32 adds (:450); lane l owns groups d == l (mod 32), ascending (:423-433).
//   - narrow: acc * 0x1p-13f exact (power of two), one bf16 round ties-to-even (:452-455).
//   - column: GU (TOKEN) puts part 1 at n - N/2 + part_pitch when part_pitch is set (:454); down is identity;
//     class = expert parity, entry = expert >> 1, that class's N and K (:394-395).
//   - refusal: r >= off[experts] no write (:385); n_base >= N or K % 64 no write (:397); missing code or scale
//     plane no write (:412). Dropped slots are zero rows and unowned class-padding columns are zero (the native
//     semantics a ported row must adopt, w4-decode-check.cpp:4-5, design section 3.4; verified directly in the
//     native reference, libref/ref_moe.cpp:588-611: a row with sorted_tok < 0 (or a token past the activations)
//     gets e = -1 and every column zeroed, and a live narrower class zeros each part's columns past its width,
//     n - (n/fy)*fy >= fc with fy = Nmax/parts).
//
// Judging: the independent oracle is a double-precision sum, over k < K, of
//     e4m3(act_code[k]) * act_scale[k/128] * level(elem_code[k]) * e4m3(weight_scale[k/64]) * 2^-13
// reading the CANONICAL codes (never the stored bytes, never the fake's accessors). The envelope is
//     |y - ref| <= u16 (|ref| + e) + e,   e = c u32 l1 / (1 - c u32),   c = 19*K/32 + 5,
// The implemented e also adds gamma_(K+4)(u64)*l1 and inflates l1 for oracle rounding.
// With u32 = 2^-24, u16 = 2^-8 (half a bf16 ulp) and l1 the sum of the absolute terms: 16 fdot2 and 3 scale-fold
// roundings per 32-element group, five lane-fold adds, the final 2^-13 exact. A fdot2 partial is unscaled while
// running, but its roundings are later multiplied by the group's ws*asc, and |partial| * |ws*asc| is the group's
// share of l1, so each rounding contributes at most u32 of its l1 share (the same argument as
// w4-decode-check.cpp:23-24). Not fitted to output.
//
// Modes:
//   --selftest         hand values, all-256-code checks, the layout adapter, plane refusals, the miniature
//                      fixture roundtrip, the envelope and every fault against named checks
//   --pipeline         the clean reference pipeline on the toy shapes vs the oracle, three bit-identical runs
//   --pipeline-fault N one injected fault; must exit 1 with a named failure (N: nibble, sign, ftz, e4m3nan,
//                      group, ascale, unit, parity, expert, part, coef, canonical, noscale, nocodes,
//                      unwritten, redzone)
//
// Build: g++ -O2 -std=c++20 -Wall -Wextra -Werror w4nl64-hostref.cpp -o w4nl64-hostref

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

// ------------------------------------------------------------------------------------------------ numbers and bits
constexpr double kU32 = 5.9604644775390625e-8;   // 2^-24: f32 unit roundoff (round to nearest)
constexpr double kU16 = 0.00390625;              // 2^-8: half a bf16 ulp (round to nearest)

inline double r32(double d) { return (double)(float)d; }   // the explicit f32 rounding of the model

uint16_t f2bf(float f) {                                     // bf16 round nearest, ties to even (w4-decode-check.cpp:56-59)
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }

// f16, exact encode/decode (the model's operands are always exactly representable; h_bits aborts otherwise).
double h_val(uint16_t h) {
    const uint32_t s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    if (e == 31) return s ? -INFINITY : INFINITY;
    const double x = e ? std::ldexp(1.0 + m / 1024.0, (int)e - 15) : std::ldexp((double)m, -24);
    return s ? -x : x;
}
uint16_t h_bits(double v) {
    if (v == 0.0) return (uint16_t)(std::signbit(v) ? 0x8000u : 0u);
    const bool neg = v < 0.0;
    const double a = std::fabs(v);
    uint32_t e, m;
    if (a < std::ldexp(1.0, -14)) {
        m = (uint32_t)std::llround(a / std::ldexp(1.0, -24));
        if (m < 1 || m > 1023 || (double)m * std::ldexp(1.0, -24) != a) {
            std::fprintf(stderr, "w4nl64-hostref: h_bits: %g not an exact f16\n", v); std::abort();
        }
        e = 0;
    } else {
        const int ex = (int)std::ilogb(a);
        e = (uint32_t)(ex + 15);
        m = (uint32_t)std::llround((a / std::ldexp(1.0, ex) - 1.0) * 1024.0);
        if (e < 1 || e > 30 || m > 1023 || std::ldexp(1.0, (int)e - 15) * (1.0 + m / 1024.0) != a) {
            std::fprintf(stderr, "w4nl64-hostref: h_bits: %g not an exact f16\n", v); std::abort();
        }
    }
    return (uint16_t)((neg ? 0x8000u : 0u) | (e << 10) | m);
}

// Three independent E4M3 decoders, cross-checked over all 256 codes (bias 7, no infinities, 0x7F/0xFF finite
// +/-480: moe_lane_gemm.h:20-24, :936-937).
double e4m3_arith(uint8_t v) {                        // direct arithmetic (w4-decode-check.cpp:65-69)
    const int s = v >> 7, e = (v >> 3) & 15, m = v & 7;
    const double x = e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp((double)m, -9);
    return s ? -x : x;
}
float f32_from_bits(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }  // __uint_as_float
uint32_t f32_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }    // __float_as_uint
float e4m3_bits(uint8_t v) {                          // gemv_e4m3, verbatim (moe_lane_gemm.h:20-24)
    const uint32_t s = v >> 7, e = (v >> 3) & 15u, m = v & 7u;
    float f = e ? f32_from_bits(((e + 120u) << 23) | (m << 20)) : (float)m * 0x1p-9f;
    return s ? -f : f;
}
float e4m3_fast(uint8_t v) {                          // gemv_e4m3_fast, verbatim (moe_lane_gemm.h:28-30)
    const uint32_t b = v;
    return f32_from_bits(((b << 20) & 0x07F00000u) | ((b << 24) & 0x80000000u)) * 0x1p120f;
}

// TK04 exact E4M3 -> f16 widening (moe_lane_gemm.h:404-405 scalar; :938-944 packed, :932-937 for the
// denormal and finite-480 notes).
uint16_t tk04_construct(uint8_t v) { return (uint16_t)(((v & 0x7Fu) << 7) | ((v & 0x80u) << 8)); }
uint16_t tk04_from_constructed(uint16_t h, bool ftz) {
    double x = h_val(h);
    if (ftz && x != 0.0 && std::fabs(x) < std::ldexp(1.0, -14)) x = 0.0;   // flush-to-zero fault
    return h_bits(x * 256.0);                                              // x2^8 exact
}
uint16_t tk04_widen(uint8_t v, bool ftz) { return tk04_from_constructed(tk04_construct(v), ftz); }
uint32_t tk04_pack(uint32_t t, bool ftz) {                                 // :938-944, two codes a lane op
    const uint32_t b = ((t & 0x007F007Fu) << 7) | ((t & 0x00800080u) << 8);
    return (uint32_t)tk04_from_constructed((uint16_t)(b & 0xFFFFu), ftz) |
           ((uint32_t)tk04_from_constructed((uint16_t)(b >> 16), ftz) << 16);
}
bool is_f16_subnormal(uint16_t h) { return h != 0 && h_val(h) != 0 && std::fabs(h_val(h)) < std::ldexp(1.0, -14); }

// The 16-entry codebook (moe_lane_gemm.h:32-33 == kW4nlTable, r4d_args.h:282-284) and the exact f16 bits the
// kernel's byte-permute decoder must produce (documented at moe_lane_gemm.h:368: low bytes 80 80 80 00 80 00 80 80,
// high bytes 3C 42 45 48 49 4B 4C 4D).
constexpr float kLevel[16] = { 1.125f, 3.25f, 5.5f, 8.0f, 11.0f, 14.0f, 18.0f, 22.0f,
                               -1.125f, -3.25f, -5.5f, -8.0f, -11.0f, -14.0f, -18.0f, -22.0f };
constexpr uint32_t kLevelF32Bits[8] = { 0x3F900000u, 0x40500000u, 0x40B00000u, 0x41000000u,
                                       0x41300000u, 0x41600000u, 0x41900000u, 0x41B00000u };
constexpr uint16_t kLevelF16Doc[16] = { 0x3C80, 0x4280, 0x4580, 0x4800, 0x4980, 0x4B00, 0x4C80, 0x4D80,
                                       0xBC80, 0xC280, 0xC580, 0xC800, 0xC980, 0xCB00, 0xCC80, 0xCD80 };

uint64_t mix(uint64_t x) { x += 0x9e3779b97f4a7c15ull; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull; x = (x ^ (x >> 27)) * 0x94d049bb133111ebull; return x ^ (x >> 31); }
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(mix(seed)) {}
    uint64_t next() { s = mix(s); return s; }
    double range(double lo, double hi) { return lo + (hi - lo) * (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
};
uint64_t fnv64(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
uint64_t fnv64u(uint64_t x, uint64_t h) { return fnv64(&x, sizeof x, h); }

// ------------------------------------------------------------------------------------------------ layout adapter
// The two step swaps, verbatim (libr4d/r4d_layout.cpp:1122-1129), and the documented element order ("in each
// dword byte b holds element b low and element b+4 high", r4d_layout.cpp:1116-1119; the same read the legacy
// kernel performs, moe_lane_gemm.h:120, :440-441). Verified empirically (selftest st-layout-*): forward is the
// nibble step after the byte step, inverse the reverse (the source's own inverse, r4d_layout.cpp:1168).
constexpr uint64_t w4_step_bytes(uint64_t x) {
    return (x & 0xFF0000FFFF0000FFull) | ((x & 0x0000FF000000FF00ull) << 8) |
           ((x >> 8) & 0x0000FF000000FF00ull);
}
constexpr uint64_t w4_step_nibbles(uint64_t x) {
    return (x & 0xF00FF00FF00FF00Full) | ((x & 0x00F000F000F000F0ull) << 4) |
           ((x >> 4) & 0x00F000F000F000F0ull);
}
constexpr uint64_t w4_word_fwd(uint64_t x) { return w4_step_nibbles(w4_step_bytes(x)); }   // canonical -> stored
constexpr uint64_t w4_word_inv(uint64_t x) { return w4_step_bytes(w4_step_nibbles(x)); }   // stored -> canonical

int code_byte(int k) { return 4 * (k / 8) + (k % 4); }    // w4-decode-check.cpp:103, :109
bool code_high(int k) { return (k % 8) >= 4; }
void w4_row_store_elem(const uint8_t* el, uint8_t* by, int K) {    // element-form store (independent of the steps)
    std::memset(by, 0, (size_t)K / 2);
    for (int k = 0; k < K; ++k) {
        const int b = code_byte(k);
        const uint8_t c = el[k] & 0xFu;
        by[b] = code_high(k) ? (uint8_t)((by[b] & 0x0Fu) | (c << 4)) : (uint8_t)((by[b] & 0xF0u) | c);
    }
}
uint8_t w4_load_elem(const uint8_t* by, int k) {                  // the legacy kernel's read formula
    const int b = code_byte(k);
    return code_high(k) ? (uint8_t)(by[b] >> 4) : (uint8_t)(by[b] & 0xFu);
}
void w4_row_store_step(const uint8_t* el, uint8_t* by, int K) {   // step-form store (K/2 a multiple of 8)
    for (int w = 0; w < K / 16; ++w) {
        uint64_t x = 0;
        for (int i = 0; i < 16; ++i) x |= (uint64_t)(el[16 * w + i] & 0xFu) << (4 * i);
        const uint64_t y = w4_word_fwd(x);
        std::memcpy(by + 8 * w, &y, 8);
    }
}
void w4_row_load_step(const uint8_t* by, uint8_t* el, int K) {    // step-form load (the inverse)
    for (int w = 0; w < K / 16; ++w) {
        uint64_t y;
        std::memcpy(&y, by + 8 * w, 8);
        const uint64_t x = w4_word_inv(y);
        for (int i = 0; i < 16; ++i) el[16 * w + i] = (uint8_t)((x >> (4 * i)) & 0xFu);
    }
}

// Plane contracts of the default-group w4nl64a8h encoding (r4d_layout.cpp:100-107,
// :1041-1092, :1295-1322, :1334-1362; r4d_args.h:229 group=128, :245 N tile=16).
// UNKNOWN: device fdot2 rounding/contraction and non-wave32 execution are not established here.
// Host execution refuses K not divisible by 128: the kernel guard at :397 allows K=64,
// but asc staging at :407 initializes only K/128 entries before the read at :447.
bool w4_table_ok(const float* t) {                                    // :1318, :1096-1101
    for (int i = 0; i < 16; ++i) if (t[i] != kLevel[i]) return false;
    return true;
}
bool w4_second_ok(float s) { return s == 0x1p-13f; }                  // :1295-1298 (r4d_args.h:334)
bool w4_enc_dims_ok(int K, int64_t code_bytes, int64_t scale_bytes, int N) {
    if (K <= 0 || N <= 0 || N % 16 || K % 128) return false;  // wgeom :104-106, default group=128
    if (K % 8) return false;                                 // :1047
    return code_bytes == (int64_t)N * K / 2 && scale_bytes == (int64_t)N * K / 64;   // :1087-1090
}
bool w4h2_eligible(int K) { return K > 0 && K % 64 == 0; }            // moe_lane_gemm.h:397

bool w4h2_staging_safe(int K) { return w4h2_eligible(K) && K % 128 == 0; }

// ------------------------------------------------------------------------------------------------ the pilot shapes
// The toy geometries of w4-decode-check.cpp (test shapes, not production constants): gu is parts 2 with mixed
// class widths, dn is parts 1 with mixed class K; mini is the miniature roundtrip fixture (the
// format group width is 128; K=64 passes the kernel predicate but cannot stage its scale).
// The sensitive N=8 raw-plane test below is kernel arithmetic only, not native loader admission.
struct Toy {
    const char* name;
    int N[2], K[2];
    int parts;
    int part_pitch;
    int out_stride;
    bool token_order;      // GU reads the routed slot's token; down reads the sorted row itself
};
static const Toy kGu{ "gu", { 256, 128 }, { 128, 128 }, 2, 128, 256, true };
static const Toy kDn{ "dn", { 128, 128 }, { 256, 128 }, 1, 0, 128, false };
static const Toy kMini{ "mini", { 32, 16 }, { 128, 128 }, 2, 16, 32, true };
static const Toy kToys[2] = { kGu, kDn };
constexpr int kNToys = 2, kRedCells = 128;      // 128 uint16 = 256 bytes of margin after the live plane

int kmax_of(const Toy& t) { return std::max(t.K[0], t.K[1]); }
int out_col(const Toy& t, int cls, int n) {     // moe_lane_gemm.h:454
    return t.parts == 2 && n >= t.N[cls] / 2 ? t.part_pitch + (n - t.N[cls] / 2) : n;
}
bool is_owned(const Toy& t, int cls, int col) {
    if (t.parts == 1) return col < t.N[cls];
    return col < t.N[cls] / 2 || (col >= t.part_pitch && col < t.part_pitch + t.N[cls] / 2);
}

// ------------------------------------------------------------------------------------------------ generated inputs
// One class's W4NL64 weight table: canonical element codes, the E4M3 scale bytes (stored unchanged) and the
// stored code plane (the layout adapter's forward).
struct Fixture {
    int cls_n = 0;
    std::vector<uint8_t> canon[2], stored[2], scale[2];
    static Fixture gen(uint64_t seed, const Toy& t, int ne) {
        Fixture f; f.cls_n = ne / 2;
        for (int c = 0; c < 2; ++c) {
            const int N = t.N[c], K = t.K[c];
            f.canon[c].resize((size_t)f.cls_n * N * K);
            f.stored[c].resize((size_t)f.cls_n * N * K / 2);
            f.scale[c].resize((size_t)f.cls_n * N * K / 64);
            for (int ix = 0; ix < f.cls_n; ++ix)
                for (int n = 0; n < N; ++n) {
                    uint8_t* el = &f.canon[c][((size_t)ix * N + n) * K];
                    for (int k = 0; k < K; ++k) {
                        Rng g(seed ^ (0xc0deull + (uint64_t)(ix * 31 + c) * 104729ull + (uint64_t)n * 4096ull + (uint64_t)k));
                        el[k] = (uint8_t)(g.next() % 16u);
                    }
                    w4_row_store_step(el, &f.stored[c][((size_t)ix * N + n) * K / 2], K);
                    uint8_t* sc = &f.scale[c][((size_t)ix * N + n) * K / 64];
                    for (int s = 0; s < K / 64; ++s) {
                        Rng g(seed ^ (0xf75cull + (uint64_t)(ix * 31 + c) * 104729ull + (uint64_t)n * 512ull + (uint64_t)s));
                        sc[s] = (uint8_t)(g.next() % 256u);
                    }
                }
        }
        return f;
    }
    static const uint8_t* f_canon_row(const Fixture& f, int cls, int ix, int n, const Toy& t) {
        return &f.canon[cls][((size_t)ix * t.N[cls] + n) * t.K[cls]];
    }
    static const uint8_t* stored_row(const Fixture& f, int cls, int ix, int n, const Toy& t) {
        return &f.stored[cls][((size_t)ix * t.N[cls] + n) * t.K[cls] / 2];
    }
    static const uint8_t* scale_row(const Fixture& f, int cls, int ix, int n, const Toy& t) {
        return &f.scale[cls][((size_t)ix * t.N[cls] + n) * t.K[cls] / 64];
    }
};

// Activations: E4M3 code bytes and f32 scales per 128, one row per token (token order) or per sorted row (down).
struct Act {
    std::vector<uint8_t> code;
    std::vector<float> scale;
    static Act gen(uint64_t seed, long long n_a, int kmax) {
        Act a; a.code.assign((size_t)n_a * kmax, 0); a.scale.assign((size_t)n_a * (kmax / 128), 1.f);
        for (long long r = 0; r < n_a; ++r) {
            Rng g(seed ^ (0xa11ull + (uint64_t)r * 977ull));
            if (r % 4 == 3) {      // sparse row: <= 16 nonzero codes, the rest zero
                const int nnz = std::min(16, std::max(1, kmax / 16));
                for (int j = 0; j < nnz; ++j)
                    a.code[(size_t)r * kmax + g.next() % (uint64_t)kmax] = (uint8_t)(0x11 + g.next() % 220u);
            } else {
                for (int k = 0; k < kmax; ++k) a.code[(size_t)r * kmax + k] = (uint8_t)(g.next() % 256u);
            }
            Rng gs(seed ^ (0xb22ull + (uint64_t)r * 881ull));
            for (int s = 0; s < kmax / 128; ++s) a.scale[(size_t)r * (kmax / 128) + s] = (float)gs.range(0.125, 2.0);
        }
        return a;
    }
};

// One pass: tokens, routing, sorted rows. A dropped slot has the stable identity (token 0, last slot).
struct Pass {
    int tokens = 0, ne = 0, top_k = 0, dropped = -1;
    std::vector<int32_t> sorted_tok, off;
    int rows() const { return (int)sorted_tok.size(); }
};
void route_token(uint64_t seed, int t, int ne, int top_k, bool force0, std::vector<int>& out) {
    Rng g(seed ^ (0x5151ull + (uint64_t)t * 131ull));
    out.clear();
    if (force0) out.push_back(0);
    while ((int)out.size() < top_k) {
        const int e = (int)(g.next() % (uint64_t)ne);
        if (std::find(out.begin(), out.end(), e) == out.end()) out.push_back(e);
    }
}
Pass make_pass(uint64_t seed, int ne, int top_k, int tokens, bool force0, bool drop) {
    Pass p; p.tokens = tokens; p.ne = ne; p.top_k = top_k;
    std::vector<std::vector<int>> by(ne);
    std::vector<int> r;
    for (int t = 0; t < tokens; ++t) {
        route_token(seed, t, ne, top_k, force0, r);
        for (int j = 0; j < top_k; ++j) by[r[j]].push_back(t * top_k + j);
    }
    p.off.assign(ne + 1, 0);
    for (int e = 0; e < ne; ++e) {
        p.off[e] = (int)p.sorted_tok.size();
        for (int f : by[e]) p.sorted_tok.push_back(f);
    }
    p.off[ne] = (int)p.sorted_tok.size();
    if (drop)
        for (int i = 0; i < p.rows(); ++i)
            if (p.sorted_tok[i] == top_k - 1) { p.dropped = i; p.sorted_tok[i] = -1; }
    return p;
}
// The last e with off[e] <= r (the kernel's binary search, moe_lane_gemm.h:388-392).
int expert_of(const Pass& p, int r) {
    int lo = 0, hi = p.ne;
    while (hi - lo > 1) { const int mid = (lo + hi) / 2; if (p.off[mid] <= r) lo = mid; else hi = mid; }
    return lo;
}
// Oracle routing uses a linear interval walk, independent of the fake binary search.
int reference_expert(const Pass& p, int r) {
    for (int e = 0; e < p.ne; ++e)
        if (p.off[e] <= r && r < p.off[e + 1]) return e;
    std::abort();
}

// ------------------------------------------------------------------------------------------------ the scalar host reference
struct Mut {
    bool nibble = false, sign = false, ftz = false, e4m3nan = false, group = false, ascale = false;
    bool unit = false, parity = false, expert = false, part = false, coef = false, canonical = false;
    bool noscale = false, nocodes = false, unwritten = false, redzone = false;
};

double level_value(int c, const Mut& m) {
    const double lv = h_val(kLevelF16Doc[c & 15]);      // the exact f16 level the kernel looks up
    return m.coef ? r32(1.01 * lv) : lv;                // fault: the codebook off by 1%
}
uint8_t read_code(const uint8_t* row, int k, bool sign) {
    const int b = code_byte(k);
    const uint8_t c = code_high(k) ? (uint8_t)(row[b] >> 4) : (uint8_t)(row[b] & 0xFu);
    return (uint8_t)(sign ? (c & 7u) : c);
}

// Activation staging for one row: the TK04 f16 values in element order (moe_lane_gemm.h:403-406), as exact
// doubles (the f16 -> f32 conversion of the fdot2 is exact).
void stage_row(const Act& a, int arow, int kmax, const Mut& m, std::vector<double>& out) {
    out.assign((size_t)kmax, 0.0);
    for (int k = 0; k < kmax; ++k) {
        const uint8_t v = a.code[(size_t)arow * kmax + k];
        if (m.e4m3nan && (v == 0x7F || v == 0xFF)) { out[(size_t)k] = std::nan(""); continue; }
        out[(size_t)k] = h_val(tk04_widen(v, m.ftz));
    }
}

// One owned output element in the kernel's operation order (moe_lane_gemm.h:417-456). a16 is the staged row.
uint16_t ref_elem(const Toy& t, const Fixture& f, const Act& a, int cls, int ix, int arow, int n, int kmax,
                  const Mut& m, const std::vector<double>& a16) {
    const int K = t.K[cls];
    const uint8_t* crow = m.canonical
        ? Fixture::f_canon_row(f, cls, ix, n, t)      // fault: the canonical plane under the stored read formula
        : Fixture::stored_row(f, cls, ix, n, t);
    const uint8_t* srow = Fixture::scale_row(f, cls, ix, n, t);
    double lane[32];
    std::fill(lane, lane + 32, 0.0);
    for (int d = 0; d < K / 32; ++d) {                 // 32-element partials (:414, :437)
        double part = 0.0;
        for (int q = 0; q < 4; ++q)
            for (int i = 0; i < 4; ++i) {              // four fdot2 a dword (:437-445)
                const int k = 32 * d + 8 * q + 2 * i;
                const int c0 = read_code(crow, m.nibble ? (k ^ 4) : k, m.sign);
                const int c1 = read_code(crow, m.nibble ? ((k + 1) ^ 4) : k + 1, m.sign);
                const double p0 = a16[(size_t)k] * level_value(c0, m);            // exact in f32 (:361)
                const double p1 = a16[(size_t)k + 1] * level_value(c1, m);
                part = r32(part + p0 + p1);                                 // one fdot2 rounding
            }
        const int gs = m.group ? (d / 2 + 1) % (K / 64) : d / 2;             // weight scale per 64 K (:447)
        const int ga = m.ascale ? (d / 4 + 1) % (kmax / 128) : d / 4;        // activation scale per 128 K (:447)
        double ws = e4m3_arith(srow[gs]);
        if (m.e4m3nan && (srow[gs] == 0x7F || srow[gs] == 0xFF)) ws = std::nan("");
        const double s = r32(ws * a.scale[(size_t)arow * (kmax / 128) + ga]); // ws*asc (:447)
        lane[d % 32] = r32(lane[d % 32] + r32(part * s));                     // acc += part * s
    }
    double acc[32];
    std::copy(lane, lane + 32, acc);
    for (int o = 16; o; o >>= 1) for (int l = 0; l + o < 32; ++l) acc[l] = r32(acc[l] + acc[l + o]);  // :450
    const double fin = m.unit ? acc[0] : acc[0] * 0x1p-13;                     // exact (:452)
    return f2bf((float)fin);
}

// The derived error envelope (see the header).
double w4h2_bound(double ref, double l1, int K) {
    const int c = 19 * (K / 32) + 5;
    // Account also for oracle products/summation and a possibly rounded-down l1.
    // At most four multiplies and K additions per term path; no fixture term under/overflows.
    const double u64 = std::numeric_limits<double>::epsilon() / 2;
    const double g64 = (K + 4) * u64 / (1.0 - (K + 4) * u64);
    const double l1_upper = l1 / (1.0 - g64);
    const double e = c * kU32 * l1_upper / (1.0 - c * kU32) + g64 * l1_upper;
    return kU16 * (std::fabs(ref) + e) + e;
}

// One pass over the live plane with adjacent leading/trailing margins. y holds T_launch x out_stride live
// cells between two kRedCells canaries of 0xC0DE; only r < p.rows() are routed rows, the rest (a grid launched
// past the routed count) must stay untouched (moe_lane_gemm.h:385).
void ref_run(const Toy& t, const Pass& p, const Fixture& f, const Act& a, const Mut& m, std::vector<uint16_t>& y,
             int T_launch = -1) {
    const int T = p.rows();
    if (T_launch < 0) T_launch = T;
    const int kmax = kmax_of(t);
    y.assign((size_t)T_launch * t.out_stride + 2 * kRedCells, 0xC0DE);
    std::fill(y.begin() + kRedCells, y.end() - kRedCells, (uint16_t)0x7f7f);
    int first_live = -1;
    for (int r = 0; r < T_launch; ++r) {
        if (r >= T) continue;                                   // refusal: past the routed rows (:385)
        if (p.sorted_tok[r] < 0) continue;                      // dropped: zeroed in the semantics pass
        if (first_live < 0) first_live = r;
        const int e = expert_of(p, r);
        const int cls = (e & 1) ^ (m.parity ? 1 : 0);
        int ix = (e >> 1) + (m.expert ? 1 : 0);
        if (ix >= f.cls_n) ix %= f.cls_n;
        const int N = t.N[cls], K = t.K[cls];
        if (!w4h2_staging_safe(K)) continue;                        // refusal: K % 64 (:397)
        if (m.noscale || m.nocodes) continue;                   // refusal: missing code or scale plane (:412)
        const int arow = t.token_order ? (int)(p.sorted_tok[r] / p.top_k) : r;
        std::vector<double> a16;
        stage_row(a, arow, kmax, m, a16);
        for (int n = 0; n < N; ++n) {
            const int col = m.part ? n : out_col(t, cls, n);    // the GU part mapping (:454)
            if (col < 0 || col >= t.out_stride) continue;       // refusal: past the live view
            if (m.unwritten && r == first_live && n == t.N[cls] / 2 + 3) continue;
            y[kRedCells + (size_t)r * t.out_stride + col] = ref_elem(t, f, a, cls, ix, arow, n, kmax, m, a16);
        }
    }
    // native semantics (w4-decode-check.cpp:4-5): a dropped slot is a zero row; unowned class-padding columns
    // are zero; nothing else is written
    for (int r = 0; r < T; ++r) {
        uint16_t* row = &y[kRedCells + (size_t)r * t.out_stride];
        if (p.sorted_tok[r] < 0) { std::fill(row, row + t.out_stride, (uint16_t)0); continue; }
        const int cls = expert_of(p, r) & 1;
        for (int c = 0; c < t.out_stride; ++c) if (!is_owned(t, cls, c)) row[c] = 0;
    }
    if (m.redzone) y[kRedCells + (size_t)T_launch * t.out_stride + 1] = 0x1234;
}

// The independent oracle: a double-precision sum, reading the CANONICAL codes (w4-decode-check.cpp:317-333 form).
double oracle_ref(const Toy& t, const Pass& p, const Fixture& f, const Act& a, int r, int n, double& l1) {
    const int e = reference_expert(p, r), cls = e & 1, ix = e >> 1;
    const int K = t.K[cls], kmax = kmax_of(t);
    const int arow = t.token_order ? (int)(p.sorted_tok[r] / p.top_k) : r;
    const uint8_t* el = Fixture::f_canon_row(f, cls, ix, n, t);
    const uint8_t* sc = Fixture::scale_row(f, cls, ix, n, t);
    double ref = 0; l1 = 0;
    for (int k = 0; k < K; ++k) {
        const double term = e4m3_arith(a.code[(size_t)arow * kmax + k]) * a.scale[(size_t)arow * (kmax / 128) + k / 128]
            * (double)kLevel[el[k]] * e4m3_arith(sc[k / 64]) * 0x1p-13;
        ref += term; l1 += std::fabs(term);
    }
    return ref;
}

// ------------------------------------------------------------------------------------------------ reporting and checks
struct Report {
    long checks = 0, fails = 0;
    std::map<std::string, std::pair<long, long>> by;
    int shown = 0;
    bool quiet = false;
    void ok(const std::string& name, bool good, const std::string& detail) {
        ++checks; auto& pr = by[name]; ++pr.first;
        if (!good) {
            ++fails; ++pr.second;
            if (!quiet && shown++ < 40) std::printf("FAIL %s: %s\n", name.c_str(), detail.c_str());
        }
    }
};
std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
    char b[512]; va_list ap; va_start(ap, f); std::vsnprintf(b, sizeof b, f, ap); va_end(ap); return b;
}
std::set<std::string> failed_names(const Report& r) { std::set<std::string> n; for (auto& kv : r.by) if (kv.second.second) n.insert(kv.first); return n; }
std::string join(const std::set<std::string>& s) { std::string o; for (auto& x : s) o += (o.empty() ? "" : ",") + x; return o.empty() ? "(none)" : o; }

void check_pass(const Toy& t, const Pass& p, const Fixture& f, const Act& a,
                const std::vector<uint16_t>& y,
                Report& rep, const std::string& tag, int T_launch = -1) {
    const int T = p.rows();
    if (T_launch < 0) T_launch = T;
    long unwritten = 0, bad_drop = 0, bad_pad = 0;
    for (int r = 0; r < T; ++r) {
        const uint16_t* row = &y[kRedCells + (size_t)r * t.out_stride];
        if (p.sorted_tok[r] < 0) { for (int c = 0; c < t.out_stride; ++c) bad_drop += row[c] != 0; continue; }
        const int cls = expert_of(p, r) & 1;
        for (int c = 0; c < t.out_stride; ++c) {
            if (is_owned(t, cls, c)) unwritten += row[c] == 0x7f7f;
            else bad_pad += row[c] != 0;
        }
    }
    // rows launched past the routed count stay untouched (the refusal is a no-write, not a write of garbage)
    long stale = 0;
    for (int r = T; r < T_launch; ++r)
        for (int c = 0; c < t.out_stride; ++c) stale += y[kRedCells + (size_t)r * t.out_stride + c] != 0x7f7f;
    rep.ok("rows-written", unwritten == 0 && stale == 0, tag + fmt(": %ld owned elements still sentinel, %ld stale", unwritten, stale));
    rep.ok("dropped-row-zero", bad_drop == 0, tag + fmt(": %ld nonzero elements in a dropped row", bad_drop));
    rep.ok("padding-zero", bad_pad == 0, tag + fmt(": %ld nonzero elements in unowned columns", bad_pad));
    long bad_m = 0;
    for (int c = 0; c < kRedCells; ++c) {
        bad_m += y[c] != 0xC0DE;
        bad_m += y[kRedCells + (size_t)T_launch * t.out_stride + c] != 0xC0DE;
    }
    rep.ok("margin-intact", bad_m == 0, tag + fmt(": %ld margin cells disturbed", bad_m));
    double worst = 0; long n_el = 0, bad = 0;
    for (int r = 0; r < T; ++r) {
        if (p.sorted_tok[r] < 0) continue;
        const int cls = expert_of(p, r) & 1, N = t.N[cls];
        for (int n = 0; n < N; ++n) {
            double l1;
            const double ref = oracle_ref(t, p, f, a, r, n, l1);
            const double got = bf2f(y[kRedCells + (size_t)r * t.out_stride + out_col(t, cls, n)]);
            const double bnd = w4h2_bound(ref, l1, t.K[cls]);
            ++n_el;
            if (!std::isfinite(ref) || !std::isfinite(l1) || !std::isfinite(bnd) || !std::isfinite(got) || std::fabs(got - ref) > bnd) {
                ++bad;
                if (bad <= 3) rep.ok("ref-bound", false, tag + fmt(": row %d col %d got %.9g ref %.9g err %.3g bound %.3g", r, n, got, ref, std::fabs(got - ref), bnd));
            } else if (bnd > 0) worst = std::max(worst, std::fabs(got - ref) / bnd);
        }
    }
    if (bad == 0) rep.ok("ref-bound", true, "");
    if (!rep.quiet) std::printf("w4nl64 %s: %ld elements, max |y-ref|/bound = %.3g\n", tag.c_str(), n_el, worst);
}

struct Opts {
    uint64_t seed = 20261205;
    std::vector<int> tokens{ 1, 2, 4, 7, 8 };
    int ne = 4, top_k = 2;
    std::string hash_out;
    bool selftest = false;
    Mut fault;
};

Report pipeline(const Opts& o, std::FILE* hf, bool quiet = false) {
    Report rep; rep.quiet = quiet;
    const struct { const char* name; bool force0, drop; } vars[] = { { "plain", false, false }, { "drop", false, true }, { "force0", true, false } };
    for (const Toy& t : kToys) {
        const Fixture f = Fixture::gen(o.seed, t, o.ne);
        const int kmax = kmax_of(t);
        for (int tokens : o.tokens)
            for (const auto& v : vars) {
                Pass p = make_pass(o.seed, o.ne, o.top_k, tokens, v.force0, v.drop);
                const Act a = Act::gen(o.seed ^ (t.name[0] * 0x9e3779b97f4a7c15ull), t.token_order ? p.tokens : p.rows(), kmax);
                std::vector<uint16_t> y[3];
                const Mut& m = o.fault;
                for (int i = 0; i < 3; ++i) { ref_run(t, p, f, a, m, y[i]);
                    check_pass(t, p, f, a, y[i], rep, "repeat"); }
                const std::string tag = fmt("w4nl64 %s tokens=%d variant=%s", t.name, tokens, v.name);
                rep.ok("deterministic-3-runs", y[0] == y[1] && y[1] == y[2], tag);
                check_pass(t, p, f, a, y[0], rep, tag);
                if (hf) std::fprintf(hf, "HASH %s %016llx\n", tag.c_str(), (unsigned long long)fnv64(y[0].data(), y[0].size() * 2));
            }
    }
    return rep;
}

}  // namespace

// ------------------------------------------------------------------------------------------------ selftest
int selftest() {
    Report rep;
    auto expect = [&](const std::string& name, bool good, const std::string& detail) { rep.ok(name, good, detail); };

    // f16 exact encode/decode: the roundtrip on the values this model uses, incl. subnormal and the 480 bound.
    {
        bool ok = true;
        const uint16_t grid[] = { 0x0000, 0x0400, 0x0080, 0x3C80, 0x4D80, 0x7BFF, 0x7777, 0xBC80, 0x8000, 0x0001 };
        for (uint16_t h : grid) ok = ok && h_bits(h_val(h)) == h;
        ok = ok && h_bits(480.0) == 0x5F80 && h_bits(-480.0) == 0xDF80 && h_bits(std::ldexp(1.0, -9)) == 0x1800
            && h_bits(1.125) == 0x3C80 && std::fabs(h_val(0x0400) - std::ldexp(1.0, -14)) < 1e-30;
        expect("st-f16-exact", ok, "f16 exact encode/decode roundtrip differs");
    }
    // bf16 ties-to-even and neighbours (w4-decode-check.cpp:453-456).
    expect("st-bf16-rounding", f2bf(1.0f) == 0x3f80 && f2bf(-0.0f) == 0x8000 &&
           f2bf(1.00390625f) == 0x3f80 && f2bf(1.01171875f) == 0x3f82 &&
           f2bf(std::nextafter(1.00390625f, 2.0f)) == 0x3f81,
           "BF16 rounding must use nearest, ties to even");

    // All 256 E4M3 codes: the three decoders agree, and the hand values hold.
    {
        bool agree = true, sub_ok = true, fin_ok = true;
        for (int v = 0; v < 256; ++v) {
            const uint8_t c = (uint8_t)v;
            agree = agree && (float)e4m3_arith(c) == e4m3_bits(c) && e4m3_bits(c) == e4m3_fast(c);
            if (v >= 1 && v <= 7) sub_ok = sub_ok && (float)e4m3_arith(c) == std::ldexp((double)v, -9);
            if (v == 0x7F || v == 0xFF) fin_ok = fin_ok && std::isfinite((double)e4m3_fast(c));
        }
        expect("st-codes256-e4m3", agree, "an E4M3 code decodes differently in the three forms");
        expect("st-codes256-hand", sub_ok && fin_ok && e4m3_arith(0x00) == 0.0 && (float)e4m3_arith(0x38) == 1.0f &&
               e4m3_arith(0x20) == 0.125 && e4m3_arith(0x78) == 256.0 && e4m3_arith(0x7F) == 480.0 &&
               e4m3_arith(0xFF) == -480.0 && e4m3_arith(0x80) == -0.0 && e4m3_arith(0x01) == std::ldexp(1.0, -9),
               "E4M3 hand values disagree");
    }
    // TK04: every code widens to the exact f16 of its E4M3 value; codes 1..7 pass through an f16 subnormal;
    // 0x7F/0xFF stay the finite +/-480; the flush-to-zero fault touches exactly the 14 nonzero denormals.
    {
        bool exact = true, subnormal = true, finite = true;
        int ftz_diff = 0;
        for (int v = 0; v < 256; ++v) {
            const uint8_t c = (uint8_t)v;
            const uint16_t w = tk04_widen(c, false);
            exact = exact && h_val(w) == e4m3_arith(c) && w == h_bits(e4m3_arith(c));
            if (v >= 1 && v <= 7) subnormal = subnormal && is_f16_subnormal(tk04_construct(c)) && !std::signbit(h_val(w)) && h_val(w) == std::ldexp((double)v, -9);
            if (v == 0x7F || v == 0xFF) finite = finite && std::isfinite((double)h_val(w)) && std::fabs(std::fabs(h_val(w)) - 480.0) < 1e-12;
            if (tk04_widen(c, true) != tk04_widen(c, false)) ++ftz_diff;
        }
        expect("st-codes256-tk04", exact, "a TK04 widened code is not the exact f16 of its E4M3 value");
        expect("st-codes256-tk04-denormal", subnormal && ftz_diff == 14,
               fmt("codes 1..7 must pass through an f16 subnormal; FTZ differs on %d of 256 (want 14)", ftz_diff));
        expect("st-codes256-tk04-finite", finite, "0x7F/0xFF must widen to the finite +/-480, not a NaN");
    }
    // TK04 packed two-code form equals the scalar form for every pair (moe_lane_gemm.h:938-944 vs :404-405).
    {
        bool ok = true;
        for (int c0 = 0; c0 < 256; ++c0)
            for (int c1 = 0; c1 < 256; ++c1) {
                const uint32_t t = (uint32_t)c0 | ((uint32_t)c1 << 16);
                const uint32_t w = tk04_pack(t, false);
                ok = ok && (uint16_t)(w & 0xFFFFu) == tk04_widen((uint8_t)c0, false) &&
                          (uint16_t)(w >> 16) == tk04_widen((uint8_t)c1, false);
            }
        expect("st-codes256-tk04-packed", ok, "the packed two-code TK04 form disagrees with the scalar form");
    }
    // The 16-entry codebook: f32 table hand bits, exact f16 encode, and the kernel's documented f16 constants
    // (moe_lane_gemm.h:368); the signed entries differ only in bit 15.
    {
        bool ok = true;
        for (int i = 0; i < 8; ++i) {
            ok = ok && f32_bits(kLevel[i]) == kLevelF32Bits[i] && h_bits((double)kLevel[i]) == kLevelF16Doc[i];
            ok = ok && kLevelF16Doc[8 + i] == (uint16_t)(kLevelF16Doc[i] | 0x8000u) && f32_bits(kLevel[8 + i]) == (uint32_t)(kLevelF32Bits[i] | 0x80000000u);
        }
        expect("st-codes256-level", ok, "codebook f32 bits, exact f16 encode or documented f16 constants disagree");
    }

    // The layout adapter: hand values, roundtrips, and the step forms equal to the element order.
    {
        const uint8_t el[16] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
        uint8_t by[8];
        w4_row_store_elem(el, by, 16);
        expect("st-layout-hand", std::memcmp(by, "\x40\x51\x62\x73\xC8\xD9\xEA\xFB", 8) == 0,
               fmt("codes 0..15 stored as %02x %02x %02x %02x %02x %02x %02x %02x (want 40 51 62 73 C8 D9 EA FB)",
                   by[0], by[1], by[2], by[3], by[4], by[5], by[6], by[7]));
    }
    {
        const int K = 1024;
        std::vector<uint8_t> e(K), b1(K / 2), b2(K / 2), e2(K);
        Rng g(7);
        for (auto& x : e) x = (uint8_t)(g.next() % 16u);
        w4_row_store_elem(e.data(), b1.data(), K);
        w4_row_store_step(e.data(), b2.data(), K);
        bool agree = std::memcmp(b1.data(), b2.data(), K / 2) == 0;
        w4_row_load_step(b1.data(), e2.data(), K);
        bool rt = agree && std::memcmp(e.data(), e2.data(), K) == 0;
        bool load = true;
        for (int k = 0; k < K; ++k) load = load && w4_load_elem(b1.data(), k) == (e[k] & 0xFu);
        expect("st-layout-roundtrip", rt && load, "element store vs step store, step load roundtrip, or the kernel read formula differs");
    }
    {
        bool fwd = true, inv = true, wrong = false;
        Rng g(11);
        for (int i = 0; i < 20000; ++i) {
            uint64_t x = 0;
            for (int j = 0; j < 16; ++j) x |= (uint64_t)(g.next() & 0xFu) << (4 * j);
            uint64_t s = 0;
            for (int p = 0; p < 16; ++p) {          // element form: stored position p holds element (p/2&3)+4*(p&1), per dword
                const int in = (p & 1) ? ((p >> 1) & 3) + 4 : (p >> 1) & 3;
                const int elidx = (p >> 3) * 8 + in;
                s |= ((x >> (4 * elidx)) & 0xFull) << (4 * p);
            }
            fwd = fwd && w4_word_fwd(x) == s;
            inv = inv && w4_word_inv(s) == x;
            if (w4_word_inv(x) != s && i < 1000) wrong = true;   // B o N is not the forward on any small sample
        }
        expect("st-layout-steps", fwd && inv, "the step forms do not equal the documented element order (forward or inverse)");
        expect("st-layout-wrongorder", wrong, "the inverse order applied forward coincides with the forward (non-tautology)");
    }

    // Plane contracts: the table value-for-value, the second level, the dimensions.
    {
        float tab[16];
        std::memcpy(tab, kLevel, sizeof tab);
        int rejects = 0;
        for (int i = 0; i < 16; ++i) {
            float t2[16];
            std::memcpy(t2, tab, sizeof t2);
            t2[i] = std::nextafter(t2[i], INFINITY);
            rejects += w4_table_ok(t2) ? 0 : 1;
        }
        expect("st-planes-table", w4_table_ok(tab) && rejects == 16,
               fmt("table plane: accept %d, 1-ulp rejects %d of 16", (int)w4_table_ok(tab), rejects));
        expect("st-planes-second", w4_second_ok(0x1p-13f) && !w4_second_ok(0x1p-12f) &&
               !w4_second_ok(std::nextafter(0x1p-13f, 1.0f)) && !w4_second_ok(std::nextafter(0x1p-13f, 0.0f)),
               "second level must be exactly 2^-13");
        expect("st-planes-dims", w4_enc_dims_ok(128, 16 * 64, 16 * 2, 16) &&
               !w4_enc_dims_ok(64, 16 * 32, 16, 16) && !w4_enc_dims_ok(128, 8 * 64, 8 * 2, 8) &&
               !w4_enc_dims_ok(0, 0, 0, 16) && !w4_enc_dims_ok(128, 0, 0, 0) &&
               !w4_enc_dims_ok(96, 0, 0, 8) && !w4_enc_dims_ok(128, 16 * 64 + 1, 16 * 2, 16) && !w4_enc_dims_ok(128, 16 * 64, 16 * 2 + 1, 16),
               "default-group dimension refusals differ (positive N/K, N%16, K%128, plane sizes)");
        expect("st-refuse-k", w4h2_eligible(64) && w4h2_eligible(128) && w4h2_eligible(256) && w4h2_eligible(192) &&
               !w4h2_eligible(32) && !w4h2_eligible(48) && !w4h2_eligible(96) && !w4h2_eligible(95) && !w4h2_eligible(0),
               "the kernel's K % 64 refusal (moe_lane_gemm.h:397) differs");
    }

    // The reference on hand data: two groups, hand arithmetic, exact bits.
    {
        const Toy& t = kGu;
        Fixture f = Fixture::gen(0, t, 4);
        std::fill_n(f.canon[0].begin(), 128, (uint8_t)0);
        w4_row_store_step(f.canon[0].data(), &f.stored[0][0], 128);
        f.scale[0][0] = 0x38; f.scale[0][1] = 0x40;
        Act a; a.code.assign(128, 0); a.scale = {1.f};
        a.code[0] = 0x38; a.code[64] = 0x40;
        Pass p; p.tokens = 1; p.ne = 4; p.top_k = 1;
        p.sorted_tok = {0}; p.off = {0, 1, 1, 1, 1};
        std::vector<double> a16;
        stage_row(a, 0, 128, Mut{}, a16);
        // (1*1.125*1 + 2*1.125*2) * 2^-13 = 5.625/8192 = 1.40625 * 2^-11, exactly BF16 0x3a34.
        const uint16_t got = ref_elem(t, f, a, 0, 0, 0, 0, 128, Mut{}, a16);
        double l1;
        const double ref = oracle_ref(t, p, f, a, 0, 0, l1);
        expect("st-two-group-hand", ref == 5.625 / 8192.0 && got == 0x3a34 && f2bf((float)ref) == 0x3a34,
               fmt("two-group scaled dot: ref %.9g (want %.9g), fake bits %04x (want 3a34)", ref, 5.625 / 8192.0, got));
    }
    // Exact power-of-two scale-address grid: one power-of-two activation per 32-group, level 8.0 (code 3),
    // cycling power-of-two E4M3 weight scales and f32 activation scales. Every f32/f16 operation is exact, so
    // the fake must equal the integer hand sum, rounded once to bf16, for every row, entry, class and group.
    for (const Toy& t : kToys) {
        Fixture f; f.cls_n = 2;
        for (int cls = 0; cls < 2; ++cls) {
            const int N = t.N[cls], K = t.K[cls];
            f.canon[cls].assign((size_t)2 * N * K, 3);          // code 3 = level 8.0
            f.stored[cls].resize((size_t)2 * N * K / 2);
            f.scale[cls].assign((size_t)2 * N * K / 64, 0);
            for (int ix = 0; ix < 2; ++ix)
                for (int n = 0; n < N; ++n) {
                    w4_row_store_step(&f.canon[cls][((size_t)ix * N + n) * K],
                                      &f.stored[cls][((size_t)ix * N + n) * K / 2], K);
                    for (int g = 0; g < K / 64; ++g)
                        f.scale[cls][((size_t)ix * N + n) * K / 64 + g] = (uint8_t)(0x38 + 8 * ((ix + n + g + cls) % 4));
                }
        }
        for (int cls = 0; cls < 2; ++cls) {
            const int K = t.K[cls], kmax = kmax_of(t), G = K / 32;
            Act a; a.code.assign(kmax, 0); a.scale.assign(kmax / 128, 1.f);
            for (int d = 0; d < G; ++d) {
                a.code[32 * d] = (uint8_t)(0x38 + 8 * (d % 4));                 // 1, 2, 4, 8
                a.scale[d / 4] = (float)std::ldexp(1.0, (d / 4) % 3);          // 1, 2, 4
            }
            for (int ix = 0; ix < f.cls_n; ++ix) {
                Pass p; p.tokens = 1; p.ne = 2 * f.cls_n; p.top_k = 1;
                p.sorted_tok = {0}; p.off.assign(p.ne + 1, 0);
                for (int e = 2 * ix + cls + 1; e <= p.ne; ++e) p.off[e] = 1;
                std::vector<double> a16;
                stage_row(a, 0, kmax, Mut{}, a16);
                for (int n = 0; n < t.N[cls]; ++n) {
                    long long num = 0;
                    for (int d = 0; d < G; ++d) {
                        const int act = (d) % 4;                                   // 2^act
                        const int wsc = (ix + n + d / 2 + cls) % 4;                // 2^wsc, per 64 K
                        const int asc = (d / 4) % 3;                               // 2^asc, per 128 K
                        num += 1LL << (act + wsc + asc);                           // level 8.0 = 2^3, factor 2^-13 -> 2^-10
                    }
                    const double want = (double)num * 0x1p-10;
                    const uint16_t got = ref_elem(t, f, a, cls, ix, 0, n, kmax, Mut{}, a16);
                    expect("st-powers-" + std::string(t.name) + fmt("-class%d-entry%d-row%d", cls, ix, n),
                           got == f2bf((float)want),
                           fmt("exact power-of-two dot: got bits %04x want %04x (sum 2^e over %d groups)", got, f2bf((float)want), G));
                }
            }
        }
    }

    // The envelope: accepts the model, rejects two bounds, and stays tight on a sparse row.
    {
        Opts o; o.seed = 21; o.tokens = { 4 }; o.ne = 4; o.top_k = 2;
        const Toy& t = kGu;
        const Fixture f = Fixture::gen(o.seed, t, o.ne);
        Pass p = make_pass(o.seed, o.ne, o.top_k, 4, false, false);
        const Act a = Act::gen(o.seed ^ (t.name[0] * 0x9e3779b97f4a7c15ull), p.tokens, kmax_of(t));
        int r = 0; while (r < p.rows() && p.sorted_tok[r] < 0) ++r;
        const int e = expert_of(p, r), cls = e & 1, ix = e >> 1;
        std::vector<double> a16;
        stage_row(a, (int)(p.sorted_tok[r] / p.top_k), kmax_of(t), Mut{}, a16);
        double l1;
        const double ref = oracle_ref(t, p, f, a, r, 5, l1);
        const double got = bf2f(ref_elem(t, f, a, cls, ix, (int)(p.sorted_tok[r] / p.top_k), 5, kmax_of(t), Mut{}, a16));
        const double bnd = w4h2_bound(ref, l1, t.K[cls]);
        expect("st-bound-accepts-model", std::fabs(got - ref) <= bnd, fmt("err %.3g bound %.3g", std::fabs(got - ref), bnd));
        expect("st-bound-rejects-2x", !(std::fabs(got + 2 * bnd - ref) <= bnd), "an error of two bounds would slip through");
        const int K = t.K[0], kmax = kmax_of(t);
        double l1s = 0;
        for (int k = 0; k < K; ++k) {
            const double cv = e4m3_arith(a.code[(size_t)3 * kmax + k]);
            if (cv != 0.0) l1s += std::fabs(cv) * a.scale[3] * 22.0 * 480.0 * 0x1p-13;
        }
        expect("st-bound-sparse-tight", l1s > 0 && w4h2_bound(l1s, l1s, K) / l1s < 0.01 && 0.01 * l1s > w4h2_bound(l1s, l1s, K),
               fmt("sparse bound is %.4g of l1; a 1%% coefficient shift must clear it", w4h2_bound(l1s, l1s, K) / l1s));
    }

    // The miniature fixture roundtrip: canonical -> stored -> canonical, the two adapter forms, the unchanged
    // scale plane, canary padding, a deterministic digest, and the reference vs the oracle on the stored plane.
    {
        const Toy& t = kMini;
        const uint64_t seed = 5;
        const int ne = 4;
        const Fixture f = Fixture::gen(seed, t, ne);
        // (1) adapter decode agreement: the kernel read formula on the stored plane recovers the canonical codes
        long diff = 0;
        for (int c = 0; c < 2; ++c)
            for (int ix = 0; ix < f.cls_n; ++ix)
                for (int n = 0; n < t.N[c]; ++n)
                    for (int k = 0; k < t.K[c]; ++k)
                        diff += w4_load_elem(Fixture::stored_row(f, c, ix, n, t), k) != (f.canon[c][((size_t)ix * t.N[c] + n) * t.K[c] + k] & 0xFu);
        expect("st-fixture-decode-agree", diff == 0, fmt("%ld elements differ between stored read and canonical", diff));
        // (2) step-form inverse roundtrip on every row
        bool rt = true;
        std::vector<uint8_t> back(256);
        for (int c = 0; c < 2 && rt; ++c)
            for (int row = 0; row < f.cls_n * t.N[c] && rt; ++row) {
                w4_row_load_step(&f.stored[c][(size_t)row * t.K[c] / 2], back.data(), t.K[c]);
                rt = std::memcmp(back.data(), &f.canon[c][(size_t)row * t.K[c]], t.K[c]) == 0;
            }
        expect("st-fixture-roundtrip", rt, "stored -> canonical (step inverse) lost a code");
        // (3) the scale plane is stored unchanged: regenerate one row's scales by the documented rule and compare
        bool scale_ok = true;
        for (int c = 0; c < 2 && scale_ok; ++c)
            for (int ix = 0; ix < f.cls_n && scale_ok; ++ix)
                for (int n = 0; n < t.N[c] && scale_ok; ++n)
                    for (int s = 0; s < t.K[c] / 64; ++s) {
                        Rng g(seed ^ (0xf75cull + (uint64_t)(ix * 31 + c) * 104729ull + (uint64_t)n * 512ull + (uint64_t)s));
                        scale_ok = (uint8_t)(g.next() % 256u) == f.scale[c][((size_t)ix * t.N[c] + n) * t.K[c] / 64 + s];
                    }
        expect("st-fixture-scale-unchanged", scale_ok, "the E4M3 scale plane is not stored unchanged ([N][K/64], row-major)");
        // (4) canary padding: the adapter writes exactly the plane, no byte beyond
        {
            const int N = t.N[0], K = t.K[0], bytes = N * K / 2;
            constexpr int margin = 32;
            std::vector<uint8_t> pad(bytes + 2 * margin, 0xE5);
            std::vector<uint8_t> src((size_t)N * K);
            Rng g(31);
            for (auto& x : src) x = (uint8_t)(g.next() % 16u);
            w4_row_store_step(src.data(), pad.data() + margin, N * K);             // one word-block chain over the whole plane
            expect("st-fixture-canary", std::all_of(pad.begin(), pad.begin() + margin, [](uint8_t v) { return v == 0xE5; }) &&
                   std::all_of(pad.end() - margin, pad.end(), [](uint8_t v) { return v == 0xE5; }),
                   "the adapter touched bytes outside the plane");
        }
        // (5) deterministic digest and bit-identical replay
        Pass p = make_pass(seed, ne, 2, 2, false, false);
        const Act a = Act::gen(seed ^ (t.name[0] * 0x9e3779b97f4a7c15ull), p.tokens, kmax_of(t));
        uint64_t dig = 0;
        dig = fnv64u(seed, dig);
        for (int c = 0; c < 2; ++c) dig = fnv64(f.canon[c].data(), f.canon[c].size(), dig), dig = fnv64(f.scale[c].data(), f.scale[c].size(), dig);
        dig = fnv64(a.code.data(), a.code.size(), dig);
        std::vector<uint16_t> y[3];
        for (int i = 0; i < 3; ++i) ref_run(t, p, f, a, Mut{}, y[i]);
        expect("st-fixture-digest", y[0] == y[1] && y[1] == y[2] && dig != 0,
               fmt("replay not bit-identical or digest zero (%016llx)", (unsigned long long)dig));
        Report r; r.quiet = true;
        check_pass(t, p, f, a, y[0], r, "mini");
        expect("st-fixture-envelope", r.fails == 0, fmt("mini fixture vs oracle: %s", join(failed_names(r)).c_str()));
    }

    // Refusals are no-writes: missing planes, a grid launched past the routed rows, and the K % 64 guard.
    {
        const Toy& t = kMini;
        const Fixture f = Fixture::gen(7, t, 4);
        Pass p = make_pass(7, 4, 2, 2, false, false);
        const Act a = Act::gen(7 ^ (t.name[0] * 0x9e3779b97f4a7c15ull), p.tokens, kmax_of(t));
        std::vector<uint16_t> y;
        ref_run(t, p, f, a, Mut{ .noscale = true }, y);
        Report r; r.quiet = true;
        check_pass(t, p, f, a, y, r, "refuse-noscale");
        expect("st-refuse-noscale", r.by.count("rows-written") && r.by.at("rows-written").second > 0,
               "a missing scale plane must leave every owned cell unwritten");
        std::vector<uint16_t> y2;
        ref_run(t, p, f, a, Mut{ .nocodes = true }, y2);
        Report r2; r2.quiet = true;
        check_pass(t, p, f, a, y2, r2, "refuse-nocodes");
        expect("st-refuse-nocodes", r2.by.count("rows-written") && r2.by.at("rows-written").second > 0,
               "a missing code plane must leave every owned cell unwritten");
        // one launched row past the routed count: it must stay the untouched sentinel
        std::vector<uint16_t> y3;
        ref_run(t, p, f, a, Mut{}, y3, p.rows() + 1);
        long stale = 0;
        const int T = p.rows();
        for (int c = 0; c < t.out_stride; ++c) stale += y3[kRedCells + (size_t)T * t.out_stride + c] != 0x7f7f;
        Report r3; r3.quiet = true;
        check_pass(t, p, f, a, y3, r3, "refuse-rowrange", T + 1);
        expect("st-refuse-rowrange", stale == 0 && r3.fails == 0,
               fmt("a grid row past off[experts] must not write (%ld stale)", stale));
    }

    // K=64/192 pass the raw kernel predicate but leave the last activation scale unstaged.
    // Refuse on the host rather than invent initialized device data (moe_lane_gemm.h:407,447).
    for (int K : {64, 192}) {
        const Toy t{ "unstaged", {16, 16}, {K, K}, 1, 0, 16, true };
        const Fixture f = Fixture::gen(7, t, 4);
        const Pass p = make_pass(7, 4, 1, 1, false, false);
        const Act a = Act::gen(7, p.tokens, kmax_of(t));
        std::vector<uint16_t> y;
        ref_run(t, p, f, a, Mut{}, y);
        expect("st-refuse-unstaged-scale", std::all_of(y.begin() + kRedCells, y.end() - kRedCells,
               [](uint16_t v) { return v == 0x7f7f; }), "unsupported scale staging must not write");
    }
    // More than four groups per lane: exercise lane reuse and the U=4 loop boundary.
    {
        const Toy t{ "long-k", {32, 16}, {33 * 128, 128}, 2, 16, 32, true };
        const Fixture f = Fixture::gen(13, t, 4);
        const Pass p = make_pass(13, 4, 2, 2, false, false);
        const Act a = Act::gen(13, p.tokens, kmax_of(t));
        std::vector<uint16_t> y;
        ref_run(t, p, f, a, Mut{}, y);
        Report r; r.quiet = true;
        check_pass(t, p, f, a, y, r, "long-k");
        expect("st-long-k", r.fails == 0, "multi-group-per-lane reference must meet oracle envelope");
    }

    // Non-finite references must never silently pass (w4-decode-check.cpp:474-487).
    {
        const Toy& t = kMini;
        const Fixture f = Fixture::gen(9, t, 4);
        Pass p = make_pass(9, 4, 2, 2, false, false);
        Act a = Act::gen(9 ^ (t.name[0] * 0x9e3779b97f4a7c15ull), p.tokens, kmax_of(t));
        std::vector<uint16_t> y;
        ref_run(t, p, f, a, Mut{}, y);
        a.scale[0] = std::nanf("");
        Report r; r.quiet = true;
        check_pass(t, p, f, a, y, r, "nonfinite-reference");
        expect("st-nonfinite-reference", r.by.count("ref-bound") && r.by.at("ref-bound").second > 0,
               "a NaN reference accepted a finite output");
    }

    // The clean pipeline: no failures, and every check category really ran.
    {
        Opts o; o.seed = 11; o.tokens = { 1, 3 };
        const Report r = pipeline(o, nullptr, true);
        expect("st-pipeline-clean", r.fails == 0 && r.by.count("ref-bound") && r.by.count("rows-written") &&
               r.by.count("padding-zero") && r.by.count("margin-intact") && r.by.count("dropped-row-zero") &&
               r.by.count("deterministic-3-runs") && r.by.at("ref-bound").first > 0,
               fmt("%ld failures of %ld checks: %s", r.fails, r.checks, join(failed_names(r)).c_str()));
    }

    // Every fault, on a small sensitive geometry where each one is guaranteed to bite (denormal-dominated
    // activations, a 0x7F weight scale byte and all 16 levels in the live rows), is named by its category.
    // K = 256 gives two activation scale groups (the ascale fault needs both); the narrow class
    // (N = 8, pitch 8) makes the part mapping nontrivial.
    {
        const Toy t{ "sensitive", { 16, 8 }, { 256, 256 }, 2, 8, 16, true };
        const uint64_t seed = 41;
        const int ne = 4;
        Fixture fbase = Fixture::gen(seed, t, ne);
        Pass p = make_pass(seed, ne, 2, 2, false, false);
        Act a = Act::gen(seed ^ (t.name[0] * 0x9e3779b97f4a7c15ull), p.tokens, kmax_of(t));
        // The activation rows are dominated by the subnormal E4M3 codes 1..7 (signed, both scale groups): the
        // ftz fault zeroes exactly these terms, so its error is the whole reference and clears the envelope.
        // 0x7F/0xFF activation codes are deliberately absent -- a 480-magnitude term would dominate l1 and hide
        // the ftz error under the bound; the e4m3nan fault is triggered by the weight scale byte 0x7F below.
        for (int row = 0; row < 2; ++row)
            for (int k = 0; k < 256; ++k)
                a.code[(size_t)row * 256 + k] = (uint8_t)((1 + (k % 7)) | ((k / 7) % 2 ? 0x80u : 0x00u));
        // Cover every level and a 0x7F scale byte on each class's first entry, first row.
        for (int c = 0; c < 2; ++c) {
            for (int k = 0; k < 256; ++k) fbase.canon[c][(size_t)k] = (uint8_t)(k % 16);
            w4_row_store_step(fbase.canon[c].data(), &fbase.stored[c][0], 256);
            fbase.scale[c][0] = 0x7F;
        }
        const struct { const char* name; Mut m; const char* check; } cases[] = {
            { "nibble", Mut{ .nibble = true }, "ref-bound" },
            { "sign", Mut{ .sign = true }, "ref-bound" },
            { "ftz", Mut{ .ftz = true }, "ref-bound" },
            { "e4m3nan", Mut{ .e4m3nan = true }, "ref-bound" },
            { "group", Mut{ .group = true }, "ref-bound" },
            { "ascale", Mut{ .ascale = true }, "ref-bound" },
            { "unit", Mut{ .unit = true }, "ref-bound" },
            { "parity", Mut{ .parity = true }, "ref-bound" },
            { "expert", Mut{ .expert = true }, "ref-bound" },
            { "part", Mut{ .part = true }, "ref-bound" },
            { "coef", Mut{ .coef = true }, "ref-bound" },
            { "canonical", Mut{ .canonical = true }, "ref-bound" },
            { "noscale", Mut{ .noscale = true }, "rows-written" },
            { "nocodes", Mut{ .nocodes = true }, "rows-written" },
            { "unwritten", Mut{ .unwritten = true }, "rows-written" },
            { "redzone", Mut{ .redzone = true }, "margin-intact" },
        };
        // Clean run of the sensitive geometry passes first (the faults are measured against a green baseline).
        {
            std::vector<uint16_t> y;
            ref_run(t, p, fbase, a, Mut{}, y);
            Report r; r.quiet = true;
            check_pass(t, p, fbase, a, y, r, "sensitive-clean");
            expect("st-sensitive-clean", r.fails == 0, fmt("sensitive baseline: %s", join(failed_names(r)).c_str()));
        }
        for (const auto& c : cases) {
            std::vector<uint16_t> y;
            ref_run(t, p, fbase, a, c.m, y);
            Report r; r.quiet = true;
            check_pass(t, p, fbase, a, y, r, "mutation");
            expect(fmt("st-mut-%s", c.name), r.fails > 0 && r.by.count(c.check) && r.by.at(c.check).second > 0,
                   fmt("%s not named by %s (failed: %s)", c.name, c.check, join(failed_names(r)).c_str()));
        }
    }

    std::printf("selftest: %ld checks, %ld failed\n", rep.checks, rep.fails);
    for (auto& kv : rep.by) std::printf("  %-40s %6ld checks %4ld failed\n", kv.first.c_str(), kv.second.first, kv.second.second);
    return rep.fails ? 1 : 0;
}

[[noreturn]] void usage_fail(const std::string& m) { std::fprintf(stderr, "w4nl64-hostref: %s\n", m.c_str()); std::exit(2); }
long to_long(const std::string& x, const char* what) {
    char* end = nullptr; const long v = std::strtol(x.c_str(), &end, 10);
    if (x.empty() || *end || v <= 0 || v > 1000000L) usage_fail(std::string(what) + ": '" + x + "' is not a positive integer");
    return v;
}
std::vector<int> ints(const std::string& s, const char* what) {
    std::vector<int> v; std::stringstream ss(s); std::string x;
    while (std::getline(ss, x, ',')) v.push_back((int)to_long(x, what));
    if (!s.empty() && s.back() == ',') usage_fail(std::string(what) + ": trailing comma");
    if (v.empty()) usage_fail(std::string(what) + ": empty list");
    return v;
}

int main(int argc, char** argv) {
    Opts o;
    bool pipeline_mode = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) usage_fail(a + " needs a value"); return argv[++i]; };
        if (a == "--selftest") o.selftest = true;
        else if (a == "--pipeline") pipeline_mode = true;
        else if (a == "--pipeline-fault") {
            const std::string f = next();
            if (f == "nibble") o.fault.nibble = true;
            else if (f == "sign") o.fault.sign = true;
            else if (f == "ftz") o.fault.ftz = true;
            else if (f == "e4m3nan") o.fault.e4m3nan = true;
            else if (f == "group") o.fault.group = true;
            else if (f == "ascale") o.fault.ascale = true;
            else if (f == "unit") o.fault.unit = true;
            else if (f == "parity") o.fault.parity = true;
            else if (f == "expert") o.fault.expert = true;
            else if (f == "part") o.fault.part = true;
            else if (f == "coef") o.fault.coef = true;
            else if (f == "canonical") o.fault.canonical = true;
            else if (f == "noscale") o.fault.noscale = true;
            else if (f == "nocodes") o.fault.nocodes = true;
            else if (f == "unwritten") o.fault.unwritten = true;
            else if (f == "redzone") o.fault.redzone = true;
            else usage_fail("unknown --pipeline-fault " + f);
            pipeline_mode = true;
        }
        else if (a == "--seed") { char* e = nullptr; const std::string v = next(); o.seed = std::strtoull(v.c_str(), &e, 10); if (v.empty() || *e) usage_fail("--seed: '" + v + "' is not an integer"); }
        else if (a == "--tokens") o.tokens = ints(next(), "--tokens");
        else if (a == "--n-expert") o.ne = (int)to_long(next(), "--n-expert");
        else if (a == "--top-k") o.top_k = (int)to_long(next(), "--top-k");
        else if (a == "--hash-out") o.hash_out = next();
        else usage_fail("unknown argument " + a + " (modes: --selftest, --pipeline)");
    }
    if (o.selftest && pipeline_mode) usage_fail("--selftest and --pipeline are separate modes");
    if (o.selftest) return selftest();
    if (!pipeline_mode) usage_fail("choose --selftest or --pipeline");
    if (o.ne < 2 || o.ne % 2 || o.top_k < 1 || o.top_k > o.ne) usage_fail("need 2 <= --n-expert (even) and 1 <= --top-k <= --n-expert");
    if (o.tokens.empty()) usage_fail("--tokens: empty list");
    if (o.ne > 64) usage_fail("supports at most 64 experts");
    for (int t : o.tokens) if (t > 129 || t * o.top_k > 4096)
        usage_fail("supports at most 129 tokens and 4096 routed slots");
    std::FILE* hf = o.hash_out.empty() ? nullptr : std::fopen(o.hash_out.c_str(), "w");
    if (!o.hash_out.empty() && !hf) usage_fail("cannot open --hash-out " + o.hash_out);
    const Report rep = pipeline(o, hf);
    if (hf) std::fclose(hf);
    if (rep.checks == 0) { std::printf("SUMMARY 0 checks\nRESULT FAIL (nothing was checked)\n"); return 1; }
    std::printf("\nSUMMARY %ld checks, %ld failed\n", rep.checks, rep.fails);
    for (auto& kv : rep.by) std::printf("  %-28s %7ld checks %5ld failed\n", kv.first.c_str(), kv.second.first, kv.second.second);
    std::printf(rep.fails ? "RESULT FAIL\n" : "RESULT PASS\n");
    return rep.fails ? 1 : 0;
}
