// RUM22 S1: correctness of libr3's ggml expert row (moe_gemm_ggml over IQ2_XXS blocks) and scored-router row
// (router_scored_topk) on a gfx11 card, through the kernel plugin's own ABI -- no model, no engine.
//
// The plugin (libr3.so) is dlopen()ed and its rows are launched exactly as the engine launches them, as r3-arbench.cpp and the
// upstream r4d_ggml_wmma_device_test.cpp (a gfx12 test that loads libr4d by name) do. Inputs are seeded, and every input row
// depends only on its own identity (token, slot), never on how many rows share the pass, so results can be compared across passes.
//
// Judging (no tuned tolerance; each bound is derived from the element's own inputs or is an exact promise of the row):
//   moe, per sampled element (one global stride over the live sorted rows plus a second set of sparse rows, each capped by --ref-rows): |y - ref| <= u16 * (|ref| + g * l1) + g * l1, where ref is the exact double sum of the dequantised
//       weight times the bf16 activation, l1 the sum of the absolute terms, g = K * 2^-24 / (1 - K * 2^-24) the bound on K
//       sequential f32 additions, u16 = 2^-8 the bf16 round-to-nearest unit. The ratio |y - ref| / bound is printed.
//   moe, exact: a dropped slot writes a row of zeros; no output row is left unwritten; three launches give identical bits; in the
//       decode band (sorted rows <= --decode-band-rows, the pinned source's kMdMaxT) a token's rows have the same bits whatever
//       the pass holds, and every checked expert's rows equal gemm_nt_ggml's rows for that expert (the promise the kernel's header
//       makes). Outside the band the first two are reported, not required.
//   router: score error derived for the device's own evaluation (libr4d's settled ds_exp_n / ds_log1p_n then sqrt: relative 3u + 2^-37, see
//       kDelta), propagated through selection (ids follow the long-double ranking except where two ranks differ by less than twice the largest
//       rank error; identical (logit, bias) ties go to the lower expert exactly; NaN is never chosen) and through normalisation (the score is in
//       the numerator AND the denominator: 2 kDelta + gamma_{k-1} + 4u). No host-libm or libavx measurement stands in for that derivation.
//   Sensitivity, stated plainly: a dense row's bound is wide under cancellation (K = 5120, |ref| = 100, l1 = 5120 allows about 1.96%), so dense rows
//       alone cannot show a 1% coefficient error; every fourth activation row is therefore sparse (<= 16 nonzeros), whose bound is a fraction of a
//       percent, and the selftest injects a 1% coefficient error and a flipped bit to show both are named. What this test does NOT cover: the
//       plane layout / relayout / pointer-table path (it launches stacked native blocks), kernel paths other than the aligned decode ones for the
//       exactness promises, and the engine's routing. Ties between different inputs that round to the same f32 rank are not observable here.
//
// Modes: default (card), --fake (the same pipeline with a host stand-in for the plugin, for the checks of this file; use small
// --moe-shapes), --selftest (no plugin, no card: the checkers against known-good and known-bad outputs), --rows-only (dlopen the
// plugin, list the rows this test needs, exit 3 if one is missing; no card needed).
//
// Build (card-free): g++ -O2 -std=c++20 -D__HIP_PLATFORM_AMD__ -I<rad include> -I<ROCm root>/include ggml-row-check.cpp
//                    -L<ROCm root>/lib -Wl,-rpath,<ROCm root>/lib -lamdhip64 -ldl -lpthread -o ggml-row-check
// Run (needs the gpu lease; ggml-row-check.sh takes it): see its header.
#include <hip/hip_runtime.h>

#include "rad_abi.h"

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

// ------------------------------------------------------------------------------------------------ numbers and bits
constexpr double kU32 = 5.9604644775390625e-8;    // 2^-24: f32 unit roundoff (round to nearest)
constexpr double kU16 = 0.00390625;               // 2^-8: bf16 unit roundoff (round to nearest)

uint16_t f2bf(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }
double h2d(uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    const double v = e ? std::ldexp(1.0 + m / 1024.0, e - 15) : std::ldexp(m / 1024.0, -14);
    return s ? -v : v;
}
// The score of the DeepSeek router in f32 with exp, log1p and sqrt each correctly rounded (what libr4d's settled device evaluation gives).
float score_stage_float(float x) {
    if (x > 20.0f) return std::sqrt(x);
    const float t = (float)std::exp((double)x);
    const float l = (float)std::log1p((double)t);
    return std::sqrt(l);
}
uint64_t mix(uint64_t x) { x += 0x9e3779b97f4a7c15ull; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull; x = (x ^ (x >> 27)) * 0x94d049bb133111ebull; return x ^ (x >> 31); }
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(mix(seed)) {}
    uint64_t next() { s = mix(s); return s; }
    double uni() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }          // [0, 1)
    double range(double lo, double hi) { return lo + (hi - lo) * uni(); }
    double normal() { double a = uni() + 1e-300, b = uni(); return std::sqrt(-2.0 * std::log(a)) * std::cos(6.283185307179586 * b); }
};
uint64_t fnv64(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

// llama.cpp's iq2xxs_grid (ggml-common.h): 256 rows of 8 bytes, each byte 8, 25 or 43.
const uint64_t kGrid[256] = {
    0x0808080808080808ull, 0x080808080808082bull, 0x0808080808081919ull, 0x0808080808082b08ull,
    0x0808080808082b2bull, 0x0808080808190819ull, 0x0808080808191908ull, 0x08080808082b0808ull,
    0x08080808082b082bull, 0x08080808082b2b08ull, 0x08080808082b2b2bull, 0x0808080819080819ull,
    0x0808080819081908ull, 0x0808080819190808ull, 0x0808080819192b08ull, 0x08080808192b0819ull,
    0x08080808192b1908ull, 0x080808082b080808ull, 0x080808082b08082bull, 0x080808082b082b2bull,
    0x080808082b2b082bull, 0x0808081908080819ull, 0x0808081908081908ull, 0x0808081908190808ull,
    0x0808081908191919ull, 0x0808081919080808ull, 0x080808192b081908ull, 0x080808192b192b08ull,
    0x0808082b08080808ull, 0x0808082b0808082bull, 0x0808082b082b082bull, 0x0808082b2b08082bull,
    0x0808190808080819ull, 0x0808190808081908ull, 0x0808190808190808ull, 0x08081908082b0819ull,
    0x08081908082b1908ull, 0x0808190819080808ull, 0x080819081908082bull, 0x0808190819082b08ull,
    0x08081908192b0808ull, 0x080819082b080819ull, 0x080819082b081908ull, 0x080819082b190808ull,
    0x080819082b2b1908ull, 0x0808191908080808ull, 0x080819190808082bull, 0x0808191908082b08ull,
    0x08081919082b0808ull, 0x080819191908192bull, 0x08081919192b2b19ull, 0x080819192b080808ull,
    0x080819192b190819ull, 0x0808192b08082b19ull, 0x0808192b08190808ull, 0x0808192b19080808ull,
    0x0808192b2b081908ull, 0x0808192b2b2b1908ull, 0x08082b0808080808ull, 0x08082b0808081919ull,
    0x08082b0808082b08ull, 0x08082b0808191908ull, 0x08082b08082b2b08ull, 0x08082b0819080819ull,
    0x08082b0819081908ull, 0x08082b0819190808ull, 0x08082b081919082bull, 0x08082b082b082b08ull,
    0x08082b1908081908ull, 0x08082b1919080808ull, 0x08082b2b0808082bull, 0x08082b2b08191908ull,
    0x0819080808080819ull, 0x0819080808081908ull, 0x0819080808190808ull, 0x08190808082b0819ull,
    0x0819080819080808ull, 0x08190808192b0808ull, 0x081908082b081908ull, 0x081908082b190808ull,
    0x081908082b191919ull, 0x0819081908080808ull, 0x0819081908082b08ull, 0x08190819082b0808ull,
    0x0819081919190808ull, 0x0819081919192b2bull, 0x081908192b080808ull, 0x0819082b082b1908ull,
    0x0819082b19081919ull, 0x0819190808080808ull, 0x0819190808082b08ull, 0x08191908082b0808ull,
    0x08191908082b1919ull, 0x0819190819082b19ull, 0x081919082b080808ull, 0x0819191908192b08ull,
    0x08191919192b082bull, 0x0819192b08080808ull, 0x0819192b0819192bull, 0x08192b0808080819ull,
    0x08192b0808081908ull, 0x08192b0808190808ull, 0x08192b0819080808ull, 0x08192b082b080819ull,
    0x08192b1908080808ull, 0x08192b1908081919ull, 0x08192b192b2b0808ull, 0x08192b2b19190819ull,
    0x082b080808080808ull, 0x082b08080808082bull, 0x082b080808082b2bull, 0x082b080819081908ull,
    0x082b0808192b0819ull, 0x082b08082b080808ull, 0x082b08082b08082bull, 0x082b0819082b2b19ull,
    0x082b081919082b08ull, 0x082b082b08080808ull, 0x082b082b0808082bull, 0x082b190808080819ull,
    0x082b190808081908ull, 0x082b190808190808ull, 0x082b190819080808ull, 0x082b19081919192bull,
    0x082b191908080808ull, 0x082b191919080819ull, 0x082b1919192b1908ull, 0x082b192b2b190808ull,
    0x082b2b0808082b08ull, 0x082b2b08082b0808ull, 0x082b2b082b191908ull, 0x082b2b2b19081908ull,
    0x1908080808080819ull, 0x1908080808081908ull, 0x1908080808190808ull, 0x1908080808192b08ull,
    0x19080808082b0819ull, 0x19080808082b1908ull, 0x1908080819080808ull, 0x1908080819082b08ull,
    0x190808081919192bull, 0x19080808192b0808ull, 0x190808082b080819ull, 0x190808082b081908ull,
    0x190808082b190808ull, 0x1908081908080808ull, 0x19080819082b0808ull, 0x19080819192b0819ull,
    0x190808192b080808ull, 0x190808192b081919ull, 0x1908082b08080819ull, 0x1908082b08190808ull,
    0x1908082b19082b08ull, 0x1908082b1919192bull, 0x1908082b192b2b08ull, 0x1908190808080808ull,
    0x1908190808082b08ull, 0x19081908082b0808ull, 0x190819082b080808ull, 0x190819082b192b19ull,
    0x190819190819082bull, 0x19081919082b1908ull, 0x1908192b08080808ull, 0x19082b0808080819ull,
    0x19082b0808081908ull, 0x19082b0808190808ull, 0x19082b0819080808ull, 0x19082b0819081919ull,
    0x19082b1908080808ull, 0x19082b1919192b08ull, 0x19082b19192b0819ull, 0x19082b192b08082bull,
    0x19082b2b19081919ull, 0x19082b2b2b190808ull, 0x1919080808080808ull, 0x1919080808082b08ull,
    0x1919080808190819ull, 0x1919080808192b19ull, 0x19190808082b0808ull, 0x191908082b080808ull,
    0x191908082b082b08ull, 0x1919081908081908ull, 0x191908191908082bull, 0x191908192b2b1908ull,
    0x1919082b2b190819ull, 0x191919082b190808ull, 0x191919082b19082bull, 0x1919191908082b2bull,
    0x1919192b08080819ull, 0x1919192b19191908ull, 0x19192b0808080808ull, 0x19192b0808190819ull,
    0x19192b0808192b19ull, 0x19192b08192b1908ull, 0x19192b1919080808ull, 0x19192b2b08082b08ull,
    0x192b080808081908ull, 0x192b080808190808ull, 0x192b080819080808ull, 0x192b0808192b2b08ull,
    0x192b081908080808ull, 0x192b081919191919ull, 0x192b082b08192b08ull, 0x192b082b192b0808ull,
    0x192b190808080808ull, 0x192b190808081919ull, 0x192b191908190808ull, 0x192b19190819082bull,
    0x192b19192b081908ull, 0x192b2b081908082bull, 0x2b08080808080808ull, 0x2b0808080808082bull,
    0x2b08080808082b2bull, 0x2b08080819080819ull, 0x2b0808082b08082bull, 0x2b08081908081908ull,
    0x2b08081908192b08ull, 0x2b08081919080808ull, 0x2b08082b08190819ull, 0x2b08190808080819ull,
    0x2b08190808081908ull, 0x2b08190808190808ull, 0x2b08190808191919ull, 0x2b08190819080808ull,
    0x2b081908192b0808ull, 0x2b08191908080808ull, 0x2b0819191908192bull, 0x2b0819192b191908ull,
    0x2b08192b08082b19ull, 0x2b08192b19080808ull, 0x2b08192b192b0808ull, 0x2b082b080808082bull,
    0x2b082b1908081908ull, 0x2b082b2b08190819ull, 0x2b19080808081908ull, 0x2b19080808190808ull,
    0x2b190808082b1908ull, 0x2b19080819080808ull, 0x2b1908082b2b0819ull, 0x2b1908190819192bull,
    0x2b1908192b080808ull, 0x2b19082b19081919ull, 0x2b19190808080808ull, 0x2b191908082b082bull,
    0x2b19190819081908ull, 0x2b19191919190819ull, 0x2b192b082b080819ull, 0x2b192b19082b0808ull,
    0x2b2b08080808082bull, 0x2b2b080819190808ull, 0x2b2b08082b081919ull, 0x2b2b081908082b19ull,
    0x2b2b082b08080808ull, 0x2b2b190808192b08ull, 0x2b2b2b0819190808ull, 0x2b2b2b1908081908ull,};

constexpr int kBB = 66, kQK = 256;       // IQ2_XXS: a 66-byte block holds 256 values

// One expert's [N, K] weight in the stored form (blocks row after row), a pure function of (seed, expert).
void gen_expert(uint64_t seed, int e, int N, int K, uint8_t* out) {
    const long long rb = (long long)(K / kQK) * kBB;
    Rng g(seed * 1000003ull + (uint64_t)e * 7919ull + 17);
    for (long long i = 0; i < (long long)N * rb; i += 8) {
        const uint64_t v = g.next();
        const long long n = std::min<long long>(8, (long long)N * rb - i);
        std::memcpy(out + i, &v, (size_t)n);
    }
    for (int n = 0; n < N; ++n)
        for (int b = 0; b < K / kQK; ++b) {      // d: a positive normal f16, 2^-8 .. 2^-7
            uint8_t* p = out + (size_t)n * rb + (size_t)b * kBB;
            const uint16_t d = (uint16_t)(0x1c00u + (g.next() % 0x0800u));
            p[0] = (uint8_t)(d & 0xffu); p[1] = (uint8_t)(d >> 8);
        }
}
// llama.cpp's dequant of value k of a stored row.
double iq2_val(const uint8_t* row, int k) {
    const uint8_t* b = row + (size_t)(k / kQK) * kBB;
    const int kk = k % kQK, u = kk / 32, G = (kk % 32) / 8, t = kk % 8;
    uint32_t a0, a1;
    std::memcpy(&a0, b + 2 + 8 * u, 4);
    std::memcpy(&a1, b + 6 + 8 * u, 4);
    const double db = h2d((uint16_t)(b[0] | (b[1] << 8))) * (0.5 + (a1 >> 28)) * 0.25;
    const int gv = (int)((kGrid[(a0 >> (8 * G)) & 255u] >> (8 * t)) & 255u);
    const uint32_t sx = (a1 >> (7 * G)) & 127u;
    const uint32_t sg = sx | ((uint32_t)(__builtin_popcount(sx) & 1) << 7);
    return ((sg >> t) & 1u) ? -db * gv : db * gv;
}

// ------------------------------------------------------------------------------------------------ reporting
struct Report {
    long checks = 0, fails = 0;
    std::map<std::string, std::pair<long, long>> by;       // check name -> (checks, fails)
    int shown = 0;
    bool quiet = false;                                    // checks of the checkers: failures are expected, not printed
    void ok(const std::string& name, bool good, const std::string& detail) {
        ++checks; auto& p = by[name]; ++p.first;
        if (!good) {
            ++fails; ++p.second;
            if (!quiet && shown++ < 40) std::printf("FAIL %s: %s\n", name.c_str(), detail.c_str());
        }
    }
};
std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
    char b[512]; va_list a; va_start(a, f); std::vsnprintf(b, sizeof b, f, a); va_end(a); return b;
}

// ------------------------------------------------------------------------------------------------ the expert checks
// |y - ref| <= u16 (|ref| + g l1) + g l1: K sequential f32 additions then one round to bf16 (see the header).
double moe_bound(double ref, double l1, int K) {
    const double g = K * kU32 / (1.0 - K * kU32);
    return kU16 * (std::fabs(ref) + g * l1) + g * l1;
}

struct MoeShape { std::string name; int N, K; bool sorted; bool exact = true; };   // exact=false: reference bound only (a shape whose kernel path is not the aligned decode one)

// One pass: tokens, routing and the rows' content as pure functions of (seed, token, slot).
struct Pass {
    int tokens = 0, ne = 0, top_k = 0, N = 0, K = 0;
    bool sorted_order = false;
    std::vector<int32_t> sorted_tok, off;    // sorted_tok[i] = flat id token * top_k + slot (or -1: dropped); off[ne + 1]
    std::vector<int32_t> flat_of;            // the flat id of sorted row i before any drop
    int dropped = -1;
    std::vector<uint16_t> a;                 // [rows, K]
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
// Every fourth activation row is sparse: a few nonzero entries, so its dots are well conditioned (little cancellation, few terms) and a wrong
// coefficient anywhere under those entries shows against the rounding bound even at K = 5120, where a dense row's bound is too wide to see
// a 1% error (|ref| is about sqrt(K) terms, the bound's g * l1 about K * 2^-24 * K terms).
bool sparse_act(long long id) { return id % 4 == 3; }
void act_row(uint64_t seed, int K, long long id, uint16_t* out) {      // id: token (token order) or flat id (sorted order)
    Rng g(seed ^ (0xa11ull + (uint64_t)id * 977ull));
    if (sparse_act(id)) {
        std::fill(out, out + K, (uint16_t)0);
        const int nnz = std::min(16, std::max(1, K / 16));
        for (int j = 0; j < nnz; ++j) out[g.next() % (uint64_t)K] = f2bf((float)((g.uni() < 0.5 ? -1.0 : 1.0) * g.range(0.5, 1.0)));
        return;
    }
    for (int k = 0; k < K; ++k) out[k] = f2bf((float)g.range(-1.0, 1.0));
}
Pass make_pass(uint64_t seed, const MoeShape& sh, int tokens, int ne, int top_k, bool force0, bool drop) {
    Pass p; p.tokens = tokens; p.ne = ne; p.top_k = top_k; p.N = sh.N; p.K = sh.K; p.sorted_order = sh.sorted;
    std::vector<std::vector<int>> by(ne);
    std::vector<int> r;
    for (int t = 0; t < tokens; ++t) {
        route_token(seed, t, ne, top_k, force0, r);
        for (int j = 0; j < top_k; ++j) by[r[j]].push_back(t * top_k + j);
    }
    p.off.assign(ne + 1, 0);
    for (int e = 0; e < ne; ++e) {
        p.off[e] = (int)p.sorted_tok.size();
        for (int f : by[e]) { p.sorted_tok.push_back(f); p.flat_of.push_back(f); }
    }
    p.off[ne] = (int)p.sorted_tok.size();
    // The dropped slot has a stable identity: (token 0, last slot), present in every pass, so a pass-to-pass comparison sees the same live rows.
    if (drop)
        for (int i = 0; i < p.rows(); ++i)
            if (p.flat_of[i] == top_k - 1) { p.dropped = i; p.sorted_tok[i] = -1; }
    const int n_a = sh.sorted ? p.rows() : tokens;
    p.a.resize((size_t)n_a * sh.K);
    for (int i = 0; i < n_a; ++i) act_row(seed, sh.K, sh.sorted ? p.flat_of[i] : i, &p.a[(size_t)i * sh.K]);
    return p;
}
const uint16_t* a_row_of(const Pass& p, int i) {       // the activation row sorted row i reads
    const int idx = p.sorted_order ? i : p.flat_of[i] / p.top_k;
    return &p.a[(size_t)idx * p.K];
}
long long act_id_of(const Pass& p, int i) { return p.sorted_order ? p.flat_of[i] : p.flat_of[i] / p.top_k; }

// ------------------------------------------------------------------------------------------------ backends
struct Backend {
    virtual ~Backend() {}
    virtual bool has_row(const char* name) = 0;
    virtual void set_weights(const MoeShape& sh, int ne, uint64_t seed) = 0;
    // y: rows x N bf16 (the sentinel 0x7f7f pre-filled by the backend); returns the launch status
    virtual int moe(const char* row, const Pass& p, std::vector<uint16_t>& y) = 0;
    // gemm_nt_ggml over expert e's weight, M rows (<= 16) of K bf16; y M x N bf16
    virtual int gemm(const char* row, int e, const std::vector<uint16_t>& x, int M, std::vector<uint16_t>& y) = 0;
    virtual int router(const char* row, int M, int ne, int k, int norm, double scale, const std::vector<float>& logits,
                       const std::vector<float>& bias, std::vector<int32_t>& ids, std::vector<float>& w) = 0;
};

// The stand-in for the plugin: a host evaluation with f32 sequential sums and one bf16 rounding (the contract of the row), for
// checking this file's pipeline. It makes the same rows as the contract says, so a correct run reports zero failures.
struct FakeBackend : Backend {
    int N = 0, K = 0, ne = 0; uint64_t seed = 0; long long rb = 0;
    long fault = 0;                           // fault injection: flip bit `fault_bit` of element 0 of sorted row `fault` (moe output only)
    int fault_bit = 0;
    double coef_eps = 0;                      // fault injection: every expert weight scaled by (1 + coef_eps) in the moe output only
    static float step(float s, double v) { return (float)((double)s + v); }   // one f32 addition of an exact product
    bool has_row(const char*) override { return true; }
    void set_weights(const MoeShape& sh, int ne_, uint64_t sd) override { N = sh.N; K = sh.K; ne = ne_; seed = sd; rb = (long long)(K / kQK) * kBB; }
    void expert_rows(int e, std::vector<uint8_t>& w) const { w.resize((size_t)N * rb); gen_expert(seed, e, N, K, w.data()); }
    int moe(const char*, const Pass& p, std::vector<uint16_t>& y) override {
        y.assign((size_t)p.rows() * N, 0x7f7f);
        std::vector<uint8_t> w; int cur = -1;
        for (int e = 0; e < ne; ++e)
            for (int i = p.off[e]; i < p.off[e + 1]; ++i) {
                if (p.sorted_tok[i] < 0) { std::fill(&y[(size_t)i * N], &y[(size_t)i * N] + N, 0); continue; }
                if (cur != e) { expert_rows(e, w); cur = e; }
                const uint16_t* a = a_row_of(p, i);
                for (int n = 0; n < N; ++n) {
                    float s = 0.f;
                    for (int k = 0; k < K; ++k) s = step(s, iq2_val(&w[(size_t)n * rb], k) * (1.0 + coef_eps) * (double)bf2f(a[k]));
                    y[(size_t)i * N + n] = f2bf(s);
                }
            }
        if (fault > 0 && p.rows() > (int)fault) y[(size_t)fault * N] ^= (uint16_t)(1u << fault_bit);
        return RAD_OK;
    }
    int gemm(const char*, int e, const std::vector<uint16_t>& x, int M, std::vector<uint16_t>& y) override {
        std::vector<uint8_t> w; expert_rows(e, w);
        y.assign((size_t)M * N, 0);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                float s = 0.f;
                for (int k = 0; k < K; ++k) s = step(s, iq2_val(&w[(size_t)n * rb], k) * (double)bf2f(x[(size_t)m * K + k]));
                y[(size_t)m * N + n] = f2bf(s);
            }
        return RAD_OK;
    }
    int router(const char*, int M, int ne_, int k, int norm, double scale, const std::vector<float>& lg, const std::vector<float>& bias,
               std::vector<int32_t>& ids, std::vector<float>& w) override {
        // libref's router_topk_scored (ref_glm.cpp) with each stage of the score correctly rounded to f32 (exp, log1p, sqrt), the way a device
        // evaluation that settles its fast paths against a double reference behaves
        ids.assign((size_t)M * k, -1); w.assign((size_t)M * k, 0.f);
        const float sc = (float)scale;
        for (int r = 0; r < M; ++r) {
            std::vector<float> scores(ne_), select(ne_), chosen(k); std::vector<int> index(k);
            for (int e = 0; e < ne_; ++e) { const float x = lg[(size_t)r * ne_ + e]; scores[e] = score_stage_float(x); select[e] = scores[e] + bias[e]; }
            float sum = 0;
            for (int j = 0; j < k; ++j) {
                int best = -1;
                for (int e = 0; e < ne_; ++e) if (select[e] > -INFINITY && (best < 0 || select[e] > select[best])) best = e;
                if (best < 0) return RAD_E_SHAPE;
                index[j] = best; chosen[j] = scores[best]; sum += chosen[j]; select[best] = -INFINITY;
            }
            for (int j = 0; j < k; ++j) { ids[(size_t)r * k + j] = index[j]; w[(size_t)r * k + j] = chosen[j] * (norm ? sc / (sum + 1e-20f) : sc); }
        }
        return RAD_OK;
    }
};

inline void dfree(void* p) { (void)hipFree(p); }
#define HIP_OK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "ggml-row-check: %s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

RadParam pi(const char* k, long long v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
RadParam ps(const char* k, const char* v) { RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }
RadParam pf(const char* k, double v) { RadParam p{}; p.key = k; p.kind = RAD_P_F64; p.dval = v; return p; }
RadTensor tens(void* d, int dtype, long long r, long long c) {
    RadTensor t{}; t.data = d; t.dtype = dtype; t.rank = 2; t.shape[0] = r; t.shape[1] = c; t.stride[0] = c; t.stride[1] = 1; return t;
}
RadTensor tens1(void* d, int dtype, long long n) {
    RadTensor t{}; t.data = d; t.dtype = dtype; t.rank = 1; t.shape[0] = n; t.stride[0] = 1; return t;
}

struct GpuBackend : Backend {
    void* so = nullptr;
    int (*count)() = nullptr;
    const RadKernelInfo* (*at)(int) = nullptr;
    hipStream_t st = nullptr;
    void* dw = nullptr;           // the stacked experts [ne, N, rb]
    int N = 0, K = 0, ne = 0; long long rb = 0;
    explicit GpuBackend(void* h) : so(h) {
        count = reinterpret_cast<int (*)()>(dlsym(so, "rad_kernel_count"));
        at = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(so, "rad_kernel_at"));
        HIP_OK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    }
    ~GpuBackend() override { if (dw) dfree(dw); }
    const RadKernelInfo* row(const char* name) {
        for (int i = 0; i < count(); ++i) if (const RadKernelInfo* k = at(i); k && k->name && !std::strcmp(k->name, name)) return k;
        return nullptr;
    }
    bool has_row(const char* name) override { return row(name) != nullptr; }
    void set_weights(const MoeShape& sh, int ne_, uint64_t seed) override {
        if (dw) { dfree(dw); dw = nullptr; }
        N = sh.N; K = sh.K; ne = ne_; rb = (long long)(K / kQK) * kBB;
        HIP_OK(hipMalloc(&dw, (size_t)ne * N * rb));
        std::vector<uint8_t> w((size_t)N * rb);
        for (int e = 0; e < ne; ++e) {
            gen_expert(seed, e, N, K, w.data());
            HIP_OK(hipMemcpy((uint8_t*)dw + (size_t)e * N * rb, w.data(), w.size(), hipMemcpyHostToDevice));
        }
    }
    int moe(const char* rowname, const Pass& p, std::vector<uint16_t>& y) override {
        const RadKernelInfo* k = row(rowname);
        if (!k) return RAD_E_UNSUPPORTED;
        const int T = p.rows(), n_a = p.sorted_order ? T : p.tokens;
        void *da, *dso, *dof, *dy;
        HIP_OK(hipMalloc(&da, p.a.size() * 2)); HIP_OK(hipMalloc(&dso, (size_t)T * 4)); HIP_OK(hipMalloc(&dof, (size_t)(ne + 1) * 4));
        HIP_OK(hipMalloc(&dy, (size_t)T * N * 2));
        HIP_OK(hipMemcpy(da, p.a.data(), p.a.size() * 2, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dso, p.sorted_tok.data(), (size_t)T * 4, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dof, p.off.data(), (size_t)(ne + 1) * 4, hipMemcpyHostToDevice));
        std::vector<uint16_t> sentinel((size_t)T * N, 0x7f7f);
        HIP_OK(hipMemcpy(dy, sentinel.data(), sentinel.size() * 2, hipMemcpyHostToDevice));
        RadTensor W{}; W.data = dw; W.dtype = RAD_U8; W.rank = 3; W.shape[0] = ne; W.shape[1] = N; W.shape[2] = rb;
        W.stride[0] = (long long)N * rb; W.stride[1] = rb; W.stride[2] = 1;
        RadTensor t[5] = { tens(da, RAD_BF16, n_a, K), W, tens1(dso, RAD_I32, T), tens1(dof, RAD_I32, ne + 1), tens(dy, RAD_BF16, T, N) };
        std::vector<RadParam> prm = { ps("type", "iq2_xxs"), pi("N", N), pi("K", K), pi("n_expert", ne), pi("top_k", p.top_k),
                                      ps("a_order", p.sorted_order ? "sorted" : "token"), ps("dtype", "bf16") };
        RadArgs a{}; a.t = t; a.n_t = 5; a.p = prm.data(); a.n_p = (int)prm.size();
        const int rc = k->launch(&a, st);
        HIP_OK(hipStreamSynchronize(st));
        y.assign((size_t)T * N, 0);
        HIP_OK(hipMemcpy(y.data(), dy, y.size() * 2, hipMemcpyDeviceToHost));
        dfree(da); dfree(dso); dfree(dof); dfree(dy);
        return rc;
    }
    int gemm(const char* rowname, int e, const std::vector<uint16_t>& x, int M, std::vector<uint16_t>& y) override {
        const RadKernelInfo* k = row(rowname);
        if (!k) return RAD_E_UNSUPPORTED;
        void *dx, *dy;
        HIP_OK(hipMalloc(&dx, x.size() * 2)); HIP_OK(hipMalloc(&dy, (size_t)M * N * 2));
        HIP_OK(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
        RadTensor t[3] = { tens(dx, RAD_BF16, M, K), tens((uint8_t*)dw + (size_t)e * N * rb, RAD_U8, N, rb), tens(dy, RAD_BF16, M, N) };
        std::vector<RadParam> prm = { ps("type", "iq2_xxs"), pi("M", M), pi("N", N), pi("K", K), ps("dtype", "bf16") };
        RadArgs a{}; a.t = t; a.n_t = 3; a.p = prm.data(); a.n_p = (int)prm.size();
        const int rc = k->launch(&a, st);
        HIP_OK(hipStreamSynchronize(st));
        y.assign((size_t)M * N, 0);
        HIP_OK(hipMemcpy(y.data(), dy, y.size() * 2, hipMemcpyDeviceToHost));
        dfree(dx); dfree(dy);
        return rc;
    }
    int router(const char* rowname, int M, int ne_, int k_, int norm, double scale, const std::vector<float>& lg, const std::vector<float>& bias,
               std::vector<int32_t>& ids, std::vector<float>& w) override {
        const RadKernelInfo* k = row(rowname);
        if (!k) return RAD_E_UNSUPPORTED;
        void *dl, *db, *di, *dwt;
        HIP_OK(hipMalloc(&dl, lg.size() * 4)); HIP_OK(hipMalloc(&db, bias.size() * 4));
        HIP_OK(hipMalloc(&di, (size_t)M * k_ * 4)); HIP_OK(hipMalloc(&dwt, (size_t)M * k_ * 4));
        HIP_OK(hipMemcpy(dl, lg.data(), lg.size() * 4, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(db, bias.data(), bias.size() * 4, hipMemcpyHostToDevice));
        std::vector<int32_t> si((size_t)M * k_, -1); std::vector<float> sw((size_t)M * k_, std::nanf(""));
        HIP_OK(hipMemcpy(di, si.data(), si.size() * 4, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(dwt, sw.data(), sw.size() * 4, hipMemcpyHostToDevice));
        RadTensor t[4] = { tens(dl, RAD_F32, M, ne_), tens1(db, RAD_F32, ne_), tens(di, RAD_I32, M, k_), tens(dwt, RAD_F32, M, k_) };
        std::vector<RadParam> prm = { pi("M", M), pi("n_expert", ne_), pi("top_k", k_), pi("norm", norm), pf("route_scale", scale),
                                      ps("score", "sqrtsoftplus"), ps("dtype", "f32") };
        RadArgs a{}; a.t = t; a.n_t = 4; a.p = prm.data(); a.n_p = (int)prm.size();
        const int rc = k->launch(&a, st);
        HIP_OK(hipStreamSynchronize(st));
        ids.assign((size_t)M * k_, 0); w.assign((size_t)M * k_, 0.f);
        HIP_OK(hipMemcpy(ids.data(), di, ids.size() * 4, hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(w.data(), dwt, w.size() * 4, hipMemcpyDeviceToHost));
        dfree(dl); dfree(db); dfree(di); dfree(dwt);
        return rc;
    }
};

// ------------------------------------------------------------------------------------------------ the expert run
struct Opts {
    std::string lib;
    uint64_t seed = 20261203;
    std::vector<int> tokens{1, 2, 16, 17, 129, 2048};
    std::vector<MoeShape> shapes;
    int ne = 0, top_k = 0;
    int band_rows = 0;                    // the pinned source's kMdMaxT
    int ref_rows = 64, ref_cols = 64;     // sampling budget of the reference (rows and columns per pass)
    int gemm_experts = 8;                 // experts whose rows are compared with gemm_nt_ggml's
    std::vector<int> router_rows{1, 4, 5, 2048};
    int router_ne = 0, router_k = 0; double route_scale = 0;
    std::string hash_out;
    bool fake = false, selftest = false, rows_only = false;
    long fake_fault = 0;
};

struct Pinned { std::map<int, std::vector<uint16_t>> rows; bool have = false; };   // flat id -> the row's bf16 values, from the first in-band pass

// Sampled sorted rows of a pass: one global stride over the live rows (at most ref_rows of them) plus a second set of at most ref_rows sparse
// rows, so well-conditioned dots are always among the checked ones; the same budget at any pass size.
std::vector<int> sample_rows(const Pass& p, int ref_rows) {
    std::vector<int> live_all, live_sparse;
    for (int i = 0; i < p.rows(); ++i) if (p.sorted_tok[i] >= 0) { live_all.push_back(i); if (sparse_act(act_id_of(p, i))) live_sparse.push_back(i); }
    std::set<int> pick;
    for (const auto* v : { &live_all, &live_sparse }) {
        const size_t n = v->size(), stride = std::max<size_t>(1, (n + (size_t)ref_rows - 1) / (size_t)ref_rows);
        for (size_t j = 0; j < n; j += stride) pick.insert((*v)[j]);
    }
    return std::vector<int>(pick.begin(), pick.end());
}

void run_moe(Backend& be, const Opts& o, Report& rep, std::FILE* hf) {
    const char* kGemv = "moe_gemm_ggml_qk256_gemv";
    const char* kTiled = "moe_gemm_ggml_qk256_tiled";
    const int min_tokens = *std::min_element(o.tokens.begin(), o.tokens.end());
    for (const MoeShape& sh : o.shapes) {
        const long long rb = (long long)(sh.K / kQK) * kBB;
        be.set_weights(sh, o.ne, o.seed);
        std::map<std::string, Pinned> pinned;                       // variant -> the first in-band pass's rows of the tokens every pass has
        struct Var { const char* name; bool force0, drop; };
        const Var vars[] = { {"plain", false, false}, {"drop", false, true}, {"all-share-expert0", true, false} };
        for (int tokens : o.tokens)
            for (const Var& v : vars) {
                Pass p = make_pass(o.seed, sh, tokens, o.ne, o.top_k, v.force0, v.drop);
                const bool band = p.rows() <= o.band_rows && sh.exact;
                for (const char* rn : { kGemv, kTiled }) {
                    if (rn == kGemv && tokens > 16) continue;       // the decode row's contract: M 1..16 tokens
                    const std::string tag = fmt("%s %s tokens=%d rows=%d %s", sh.name.c_str(), rn, tokens, p.rows(), v.name);
                    if (!be.has_row(rn)) { rep.ok("row-present", false, tag + ": row missing"); continue; }
                    std::vector<uint16_t> y[3];
                    int rc = RAD_OK;
                    for (int rep_i = 0; rep_i < 3 && rc == RAD_OK; ++rep_i) rc = be.moe(rn, p, y[rep_i]);
                    rep.ok("launch", rc == RAD_OK, tag + fmt(": rc=%d", rc));
                    if (rc != RAD_OK) continue;
                    // exact: written rows, dropped rows zero, determinism
                    long unwritten = 0, bad_zero = 0;
                    for (int i = 0; i < p.rows(); ++i) {
                        const uint16_t* r = &y[0][(size_t)i * sh.N];
                        if (p.sorted_tok[i] < 0) { for (int n = 0; n < sh.N; ++n) bad_zero += r[n] != 0; continue; }
                        for (int n = 0; n < sh.N; ++n) unwritten += r[n] == 0x7f7f;
                    }
                    rep.ok("rows-written", unwritten == 0, tag + fmt(": %ld elements never written", unwritten));
                    rep.ok("dropped-row-zero", bad_zero == 0, tag + fmt(": %ld nonzero elements in a dropped row", bad_zero));
                    rep.ok("deterministic-3-launches", y[0] == y[1] && y[1] == y[2], tag);
                    if (hf) std::fprintf(hf, "HASH %s %016llx\n", tag.c_str(), (unsigned long long)fnv64(y[0].data(), y[0].size() * 2));
                    // the reference at the sampled elements, expert by expert
                    {
                        const std::vector<int> rows = sample_rows(p, o.ref_rows);
                        const int sc = std::max(1, (sh.N + o.ref_cols - 1) / o.ref_cols);
                        std::vector<int> cols;
                        for (int n = 0; n < sh.N; n += sc) cols.push_back(n);
                        for (int n = std::max(0, sh.N - 8); n < sh.N; ++n) if (cols.empty() || cols.back() < n) cols.push_back(n);   // the ragged tail
                        double worst = 0; long n_el = 0, bad = 0;
                        std::vector<uint8_t> w((size_t)sh.N * rb);
                        std::map<int, std::vector<int>> by_expert;
                        for (int i : rows) { int e = 0; while (!(p.off[e] <= i && i < p.off[e + 1])) ++e; by_expert[e].push_back(i); }
                        for (auto& [e, list] : by_expert) {
                            gen_expert(o.seed, e, sh.N, sh.K, w.data());
                            for (int i : list) {
                                const uint16_t* a = a_row_of(p, i);
                                for (int n : cols) {
                                    double ref = 0, l1 = 0;
                                    for (int k = 0; k < sh.K; ++k) { const double t = iq2_val(&w[(size_t)n * rb], k) * (double)bf2f(a[k]); ref += t; l1 += std::fabs(t); }
                                    const double got = bf2f(y[0][(size_t)i * sh.N + n]);
                                    const double bnd = moe_bound(ref, l1, sh.K), err = std::fabs(got - ref);
                                    ++n_el;
                                    if (!(err <= bnd) || !std::isfinite(got)) { ++bad; if (bad <= 3) rep.ok("ref-bound", false, tag + fmt(": row %d col %d got %.9g ref %.9g err %.3g bound %.3g", i, n, got, ref, err, bnd)); }
                                    if (bnd > 0) worst = std::max(worst, err / bnd);
                                }
                            }
                        }
                        if (bad == 0) rep.ok("ref-bound", true, "");
                        if (!rep.quiet) std::printf("ref %s: %zu rows x %zu cols = %ld elements, max |y-ref|/bound = %.3g\n", tag.c_str(), rows.size(), cols.size(), n_el, worst);
                    }
                    // exact promises, in the decode band of an aligned shape
                    if (band) {
                        // the rows of the tokens every pass has (flat ids below min_tokens * top_k), live ones only, compared by flat id
                        std::map<int, std::vector<uint16_t>> mine;
                        for (int i = 0; i < p.rows(); ++i)
                            if (p.flat_of[i] < min_tokens * o.top_k && p.sorted_tok[i] >= 0)
                                mine[p.flat_of[i]].assign(&y[0][(size_t)i * sh.N], &y[0][(size_t)i * sh.N] + sh.N);
                        Pinned& pin = pinned[v.name];
                        if (!pin.have) { pin.rows = mine; pin.have = true; }
                        else {
                            long cmp = 0, diff = 0, missing = 0;
                            for (auto& [f, row] : pin.rows) { auto it = mine.find(f); if (it == mine.end()) { ++missing; continue; } ++cmp; diff += it->second != row; }
                            rep.ok("same-bits-at-every-pass-in-band", cmp > 0 && diff == 0 && missing == 0 && mine.size() == pin.rows.size(),
                                   tag + fmt(": %ld of %ld shared rows differ, %ld live rows missing", diff, cmp, missing));
                        }
                        // the moe rows equal gemm_nt_ggml's rows for that expert
                        const char* gr = "gemm_nt_ggml_qk256_gemv";
                        if (!be.has_row(gr)) { rep.ok("row-present", false, tag + ": gemm_nt_ggml_qk256_gemv missing"); }
                        else {
                            std::vector<int> routed;
                            for (int e = 0; e < o.ne; ++e) if (p.off[e + 1] > p.off[e]) routed.push_back(e);
                            const int G = std::min<int>(o.gemm_experts, (int)routed.size());
                            long cmp = 0, diff = 0;
                            for (int gi = 0; gi < G; ++gi) {
                                const int e = routed[(size_t)gi * routed.size() / G];
                                std::vector<int> rowsi;
                                for (int i = p.off[e]; i < p.off[e + 1]; ++i) if (p.sorted_tok[i] >= 0) rowsi.push_back(i);
                                for (size_t c = 0; c < rowsi.size(); c += 16) {
                                    const int M = (int)std::min<size_t>(16, rowsi.size() - c);
                                    std::vector<uint16_t> x((size_t)M * sh.K), g;
                                    for (int m = 0; m < M; ++m) std::memcpy(&x[(size_t)m * sh.K], a_row_of(p, rowsi[c + m]), (size_t)sh.K * 2);
                                    const int grc = be.gemm(gr, e, x, M, g);
                                    if (grc != RAD_OK) { rep.ok("launch", false, tag + fmt(": gemm rc=%d", grc)); continue; }
                                    for (int m = 0; m < M; ++m) { ++cmp; diff += std::memcmp(&g[(size_t)m * sh.N], &y[0][(size_t)rowsi[c + m] * sh.N], (size_t)sh.N * 2) != 0; }
                                }
                            }
                            rep.ok("moe-row-equals-gemm-row", cmp > 0 && diff == 0, tag + fmt(": %ld of %ld rows differ from gemm_nt_ggml's", diff, cmp));
                        }
                    }
                }
            }
    }
}

// ------------------------------------------------------------------------------------------------ the router checks
long double score_ld(float x) { return x > 20.0f ? sqrtl((long double)x) : sqrtl(log1pl(expl((long double)x))); }

// The device's score, sqrt(log1p(exp(x))) (x > 20: sqrt(x)), is evaluated by libr4d's ds_exp_n / ds_log1p_n (r4d_ds41_elem.hip:350-380), which take
// a double-float fast path only when its result is settled to 2^-43 / 2^-38 of an ulp-rounded value and otherwise a double routine: each result is the
// correctly rounded f32 up to that margin. Propagating, to first order, with u = 2^-24:
//   exp rounded: relative u on t = e^x; log1p(t (1 + d)) = log1p(t) + t d / (1 + t), and t / ((1 + t) log1p(t)) <= 1, so that input error costs <= u on
//   L = log1p(t); log1p rounded: u; so L carries <= 2u (+ the settle margin); sqrt halves a relative error: u; sqrt rounded (taken as 1 ulp = 2u, the
//   weakest the language promises): 2u. Total relative score error kDelta = 3u + 2^-37 (the 2^-37 covers both settle margins). For x > 20 only the sqrt
//   remains (<= 2u), inside the same bound.
const double kDelta = 3 * kU32 + 7.275957614183426e-12;     // 2^-37

// Check one row's output; returns the number of failures and records them.
int check_router_row(Report& rep, const std::string& tag, int ne, int k, int norm, double scale, const float* lg, const float* bias,
                     const int32_t* ids, const float* w) {
    std::vector<long double> sc(ne), rank(ne); std::vector<bool> nan_rank(ne, false);
    for (int e = 0; e < ne; ++e) {
        if (std::isnan(lg[e])) { nan_rank[e] = true; sc[e] = 0; rank[e] = 0; continue; }
        sc[e] = score_ld(lg[e]); rank[e] = sc[e] + (long double)bias[e];
    }
    int bad = 0;
    auto fail = [&](const char* name, const std::string& d) { rep.ok(name, false, tag + ": " + d); ++bad; };
    // ids: range, distinct, never NaN
    std::set<int> chosen;
    for (int j = 0; j < k; ++j) {
        const int id = ids[j];
        if (id < 0 || id >= ne) { fail("router-ids-valid", fmt("slot %d id %d", j, id)); return bad; }
        if (!chosen.insert(id).second) { fail("router-ids-valid", fmt("id %d twice", id)); return bad; }
        if (nan_rank[id]) fail("router-nan-never-chosen", fmt("slot %d chose expert %d with a NaN logit", j, id));
    }
    // ids vs the long-double ranking, up to the row's own evaluation error
    double eps = 0;
    for (int e = 0; e < ne; ++e) if (!nan_rank[e]) eps = std::max(eps, kDelta * (double)sc[e] + kU32 * (double)(fabsl(sc[e]) + fabsl((long double)bias[e])));
    long double min_in = INFINITY, max_out = -INFINITY;
    for (int e = 0; e < ne; ++e) { if (nan_rank[e]) continue; if (chosen.count(e)) min_in = std::min(min_in, rank[e]); else max_out = std::max(max_out, rank[e]); }
    if (!(min_in >= max_out - 2 * eps)) fail("router-ids-match-ranking", fmt("lowest chosen rank %.9Lg < highest unchosen %.9Lg - 2*eps(%.3g)", min_in, max_out, eps));
    for (int j = 0; j + 1 < k; ++j)
        if (!nan_rank[ids[j]] && !nan_rank[ids[j + 1]] && !(rank[ids[j]] >= rank[ids[j + 1]] - 2 * eps))
            fail("router-ids-ordered", fmt("slot %d (expert %d, rank %.9Lg) before slot %d (expert %d, rank %.9Lg)", j, ids[j], rank[ids[j]], j + 1, ids[j + 1], rank[ids[j + 1]]));
    // exact: identical (logit, bias) ties go to the lower expert. (Different inputs whose f32 ranks happen to round to the same value are not
    // checked: the device's rounded ranks are not observable, and the long-double ranks of such experts differ.)
    for (int j = 0; j < k; ++j)
        for (int e = 0; e < ne; ++e) {
            if (e == ids[j] || nan_rank[e] || nan_rank[ids[j]]) continue;
            const bool same = lg[e] == lg[ids[j]] && bias[e] == bias[ids[j]];
            if (same && !chosen.count(e) && e < ids[j]) fail("router-ties-lower-expert", fmt("expert %d (equal to the chosen %d) was passed over", e, ids[j]));
        }
    for (int j = 0; j + 1 < k; ++j)
        if (!nan_rank[ids[j]] && !nan_rank[ids[j + 1]] && lg[ids[j]] == lg[ids[j + 1]] && bias[ids[j]] == bias[ids[j + 1]] && ids[j] > ids[j + 1])
            fail("router-ties-lower-expert", fmt("slots %d,%d hold equal experts %d,%d out of order", j, j + 1, ids[j], ids[j + 1]));
    // weights from the chosen ids
    long double sum = 0;
    for (int j = 0; j < k; ++j) sum += nan_rank[ids[j]] ? 0 : sc[ids[j]];
    // The device weight is chosen_j * mult with chosen_j = its score (relative error kDelta), mult = float(scale) / (total + 1e-20f) when `norm`:
    // total = k - 1 f32 additions of scores each off by kDelta (relative kDelta + gamma_{k-1}), the +1e-20f one more rounding, the division one,
    // float(scale) one, the product one. The score is in numerator AND denominator, so the normalised bound carries 2 kDelta:
    //   norm:    2 kDelta + gamma_{k-1} + 4u        no norm: kDelta + 2u (float(scale), the product)
    // taken as r / (1 - r) so the second-order terms are covered.
    const double gam = (k - 1) * kU32 / (1.0 - (k - 1) * kU32);
    double rel = norm ? 2 * kDelta + gam + 4 * kU32 : kDelta + 2 * kU32;
    rel = rel / (1.0 - rel);
    for (int j = 0; j < k; ++j) {
        if (nan_rank[ids[j]]) continue;
        const long double want = sc[ids[j]] * (norm ? (long double)scale / (sum + 1e-20L) : (long double)scale);
        const double got = w[j], err = std::fabs(got - (double)want);
        if (!std::isfinite(got) || !(err <= rel * (double)want)) fail("router-weights", fmt("slot %d expert %d got %.9g want %.9Lg rel-bound %.3g", j, ids[j], got, want, rel));
    }
    if (!bad) rep.ok("router-row", true, "");
    return bad;
}

enum RowKind { R_NORMAL, R_WIDE, R_THRESH, R_TIES, R_NAN, R_NEGATIVE, R_SMALL, R_TIEBIAS, R_KINDS };
const char* kind_name(int k) { static const char* n[] = { "normal", "wide", "threshold", "ties", "nan", "negative", "small", "tiebias" }; return n[k]; }
void make_logits(uint64_t seed, int M, int ne, std::vector<float>& lg, std::vector<int>& kinds) {
    lg.assign((size_t)M * ne, 0.f); kinds.assign(M, 0);
    for (int r = 0; r < M; ++r) {
        Rng g(seed ^ (0x7711ull + (uint64_t)r * 313ull));
        const int kind = r % R_KINDS; kinds[r] = kind;
        float* x = &lg[(size_t)r * ne];
        for (int e = 0; e < ne; ++e) {
            switch (kind) {
                case R_NORMAL: x[e] = (float)(3.0 * g.normal()); break;
                case R_WIDE: x[e] = (float)g.range(-30.0, 30.0); break;
                case R_THRESH: x[e] = (float)g.range(15.0, 25.0); break;
                case R_TIES: x[e] = 0.7f; break;                 // every expert equal: the lower experts must win
                case R_NAN: x[e] = (g.next() % 7 == 0) ? std::nanf("") : (float)(2.0 * g.normal()); break;
                case R_NEGATIVE: x[e] = (float)g.range(-40.0, -20.0); break;
                case R_SMALL: x[e] = (float)g.normal(); break;
                case R_TIEBIAS: x[e] = (e % 3 == 0) ? 1.25f : (float)g.range(-1.0, 1.0); break;   // groups of equal logits
            }
        }
        if (kind == R_WIDE) for (int e = 0; e < ne; e += 11) x[e] = -INFINITY;             // a -inf logit scores 0 and ranks by its bias
    }
}
void run_router(Backend& be, const Opts& o, Report& rep, std::FILE* hf) {
    const char* rn = "router_scored_topk_f32";
    if (!be.has_row(rn)) { rep.ok("row-present", false, "router_scored_topk_f32 missing"); return; }
    for (int M : o.router_rows)
        for (int norm : { 0, 1 })
            for (int zero_bias : { 0, 1 }) {            // zero bias lets equal logits tie exactly; random bias exercises the selection key
                std::vector<float> lg; std::vector<int> kinds;
                make_logits(o.seed, M, o.router_ne, lg, kinds);
                std::vector<float> bias(o.router_ne, 0.f);
                Rng g(o.seed ^ 0xb1a5ull);
                if (!zero_bias) for (auto& b : bias) b = (float)g.range(-0.5, 0.5);
                std::vector<int32_t> ids; std::vector<float> w;
                const std::string tag = fmt("router M=%d norm=%d bias=%s", M, norm, zero_bias ? "zero" : "random");
                const int rc = be.router(rn, M, o.router_ne, o.router_k, norm, o.route_scale, lg, bias, ids, w);
                rep.ok("launch", rc == RAD_OK, tag + fmt(": rc=%d", rc));
                if (rc != RAD_OK) continue;
                int bad = 0;
                std::map<int, int> bad_by_kind;
                for (int r = 0; r < M; ++r) {
                    // a NaN row with fewer than top_k finite experts has no defined answer; the generator leaves ne - NaNs >= top_k
                    const int b = check_router_row(rep, tag + fmt(" row %d (%s)", r, kind_name(kinds[r])), o.router_ne, o.router_k, norm, o.route_scale,
                                                   &lg[(size_t)r * o.router_ne], bias.data(), &ids[(size_t)r * o.router_k], &w[(size_t)r * o.router_k]);
                    bad += b; if (b) ++bad_by_kind[kinds[r]];
                }
                if (!rep.quiet) std::printf("%s: %d rows, %d failures\n", tag.c_str(), M, bad);
                if (hf) std::fprintf(hf, "HASH %s %016llx %016llx\n", tag.c_str(), (unsigned long long)fnv64(ids.data(), ids.size() * 4), (unsigned long long)fnv64(w.data(), w.size() * 4));
            }
}

// ------------------------------------------------------------------------------------------------ the checks of the checks
std::set<std::string> failed_names(const Report& r) { std::set<std::string> n; for (auto& [k, p] : r.by) if (p.second) n.insert(k); return n; }
std::string join(const std::set<std::string>& s) { std::string o; for (auto& x : s) o += (o.empty() ? "" : ",") + x; return o.empty() ? "(none)" : o; }

// Weights a correct device would write for these ids (its score evaluation modelled by score_stage_float), so a mutation of the ids alone is the only fault.
std::vector<float> valid_weights(const std::vector<float>& lg, int ne, const std::vector<int32_t>& ids, int k, int norm, double scale) {
    (void)ne; std::vector<float> sc(k); float sum = 0;
    for (int j = 0; j < k; ++j) { sc[j] = std::isnan(lg[ids[j]]) ? 0.f : score_stage_float(lg[ids[j]]); sum += sc[j]; }
    std::vector<float> w(k);
    for (int j = 0; j < k; ++j) w[j] = sc[j] * (norm ? (float)scale / (sum + 1e-20f) : (float)scale);
    return w;
}

Opts small_opts(int K, int ne, int top_k, std::vector<int> tokens) {
    Opts o; o.seed = 11; o.ne = ne; o.top_k = top_k; o.tokens = std::move(tokens); o.band_rows = 288; o.ref_rows = 16; o.ref_cols = 16; o.gemm_experts = ne;
    o.shapes = { {"gate_up", 16, K, false}, {"down", 16, K, true} };
    o.router_rows = { 1, 8 }; o.router_ne = 32; o.router_k = 4; o.route_scale = 1.5;
    return o;
}
Report pipeline(FakeBackend& fb, const Opts& o) { Report r; r.quiet = true; run_moe(fb, o, r, nullptr); run_router(fb, o, r, nullptr); return r; }

int selftest() {
    Report rep;
    auto expect = [&](const std::string& name, bool good, const std::string& detail) { rep.ok(name, good, detail); };
    // dequant against hand values: d = 1.0 (0x3c00), scale 0 -> db = 0.125; grid index 0 is eight 8s; no sign bit -> +1.0
    {
        std::vector<uint8_t> blk(kBB, 0); blk[0] = 0x00; blk[1] = 0x3c;
        expect("selftest-dequant", std::fabs(iq2_val(blk.data(), 0) - 1.0) < 1e-12, "grid 0, scale 0");
        blk[2] = 0x01;   // grid index 1 is 0x080808080808082b: byte 0 (element 0) is 43, the rest 8
        expect("selftest-dequant", std::fabs(iq2_val(blk.data(), 0) - 5.375) < 1e-12 && std::fabs(iq2_val(blk.data(), 7) - 1.0) < 1e-12, "grid 1 elements 0 and 7");
        blk[2] = 0x00;   // scale nibble 3: db = d * (0.5 + 3) * 0.25 = 0.875
        uint32_t a1 = 3u << 28; std::memcpy(&blk[6], &a1, 4);
        expect("selftest-dequant", std::fabs(iq2_val(blk.data(), 0) - 8 * 0.875) < 1e-12, "scale 3");
        a1 = (3u << 28) | 1u; std::memcpy(&blk[6], &a1, 4);   // sign field 1 of group 0: that bit plus the parity bit: elements 0 and 7 negative
        expect("selftest-dequant", iq2_val(blk.data(), 0) < 0 && iq2_val(blk.data(), 7) < 0 && iq2_val(blk.data(), 3) > 0, "sign + parity bit");
    }
    // the moe bound accepts the f32-chain-then-bf16 result of a random dot and rejects an error of twice the bound; and states what it cannot see
    {
        Rng g(5); const int K = 512; double ref = 0, l1 = 0; float s = 0;
        for (int k = 0; k < K; ++k) { const double a = g.range(-1, 1), b = g.range(-1, 1); const double t = (double)bf2f(f2bf((float)a)) * (double)bf2f(f2bf((float)b)); ref += t; l1 += std::fabs(t); s = (float)((double)s + t); }
        const double got = bf2f(f2bf(s)), bnd = moe_bound(ref, l1, K);
        expect("selftest-moe-bound-accepts", std::fabs(got - ref) <= bnd, fmt("err %.3g bound %.3g", std::fabs(got - ref), bnd));
        expect("selftest-moe-bound-rejects", !(std::fabs((got + 2 * bnd) - ref) <= bnd), "an error beyond the bound is accepted");
        // under cancellation the bound is wide: K = 5120, |ref| = 100, l1 = 5120 allows about 1.96% (the review's figure); that is why sparse rows exist
        const double frac = moe_bound(100.0, 5120.0, 5120) / 100.0;
        expect("selftest-dense-bound-limit-stated", frac > 0.01 && frac < 0.03, fmt("allowed fraction %.4f", frac));
        expect("selftest-sparse-bound-tight", moe_bound(8.0, 16.0, 5120) / 8.0 < 0.01, "a sparse well-conditioned dot's bound is not under 1%");
    }
    // routing: distinct experts, offsets cover the rows, rows and the dropped identity independent of the pass size
    {
        MoeShape sh{"t", 16, 256, false};
        Pass a = make_pass(9, sh, 3, 8, 3, false, true), b = make_pass(9, sh, 7, 8, 3, false, true);
        bool ok = a.off.back() == a.rows() && b.off.back() == b.rows() && a.dropped >= 0 && b.dropped >= 0 && a.flat_of[a.dropped] == 2 && b.flat_of[b.dropped] == 2;
        for (int i = 0; i < a.tokens; ++i) ok = ok && std::equal(&a.a[(size_t)i * 256], &a.a[(size_t)i * 256] + 256, &b.a[(size_t)i * 256]);
        std::vector<int> r1, r2; route_token(9, 2, 8, 3, false, r1); route_token(9, 2, 8, 3, false, r2);
        std::set<int> st(r1.begin(), r1.end());
        expect("selftest-routing", ok && st.size() == 3 && r1 == r2, "routing, rows or the dropped identity not pass-independent");
        // sparse rows really are sparse and the others dense
        std::vector<uint16_t> row(512);
        act_row(1, 512, 3, row.data()); int nz = 0; for (auto v : row) nz += (v & 0x7fff) != 0;
        act_row(1, 512, 4, row.data()); int nz2 = 0; for (auto v : row) nz2 += (v & 0x7fff) != 0;
        expect("selftest-sparse-rows", nz >= 1 && nz <= 16 && nz2 > 400, fmt("sparse nnz %d dense nnz %d", nz, nz2));
    }
    // the router checker: accepts a stage-wise correctly rounded evaluation on every row kind; rejects each mutation with the SPECIFIC category
    {
        FakeBackend fb;
        for (int zero_bias : { 0, 1 }) for (int norm : { 0, 1 }) {
            std::vector<float> lg; std::vector<int> kinds; make_logits(3, 16, 64, lg, kinds);
            std::vector<float> bias(64, 0.f); Rng g(1); if (!zero_bias) for (auto& x : bias) x = (float)g.range(-0.5, 0.5);
            std::vector<int32_t> ids; std::vector<float> w;
            fb.router("", 16, 64, 6, norm, 1.5, lg, bias, ids, w);
            Report good; good.quiet = true;
            for (int r = 0; r < 16; ++r) check_router_row(good, fmt("row %d (%s)", r, kind_name(kinds[r])), 64, 6, norm, 1.5, &lg[(size_t)r * 64], bias.data(), &ids[(size_t)r * 6], &w[(size_t)r * 6]);
            expect("selftest-router-accepts-model", good.fails == 0, fmt("%ld failures on the model's own output (zero_bias %d norm %d): %s", good.fails, zero_bias, norm, join(failed_names(good)).c_str()));
            if (zero_bias) continue;
            // mutations of row 0 (normal logits, random bias), each leaving every other aspect valid
            const float* L = lg.data(); std::vector<float> L0(L, L + 64);
            auto check = [&](const std::vector<int32_t>& i2, const std::vector<float>& w2) { Report r; r.quiet = true; check_router_row(r, "x", 64, 6, norm, 1.5, L0.data(), bias.data(), i2.data(), w2.data()); return failed_names(r); };
            std::vector<int32_t> i0(ids.begin(), ids.begin() + 6), i2 = i0;
            std::swap(i2[0], i2[5]);
            expect("selftest-router-rejects-swap", check(i2, valid_weights(L0, 64, i2, 6, norm, 1.5)) == std::set<std::string>{"router-ids-ordered"}, "swap: " + join(check(i2, valid_weights(L0, 64, i2, 6, norm, 1.5))));
            std::vector<float> w2(w.begin(), w.begin() + 6); w2[2] *= 1.0f + 64 * (float)kU32;
            expect("selftest-router-rejects-weight", check(i0, w2) == std::set<std::string>{"router-weights"}, "weight: " + join(check(i0, w2)));
            i2 = i0; i2[1] = i2[0];
            expect("selftest-router-rejects-duplicate", check(i2, valid_weights(L0, 64, i0, 6, norm, 1.5)) == std::set<std::string>{"router-ids-valid"}, "duplicate: " + join(check(i2, valid_weights(L0, 64, i0, 6, norm, 1.5))));
            i2 = i0; i2[5] = 63; for (int e = 0; e < 64; ++e) if (std::find(i0.begin(), i0.end(), e) == i0.end()) { i2[5] = e; }   // a low-ranked expert in the last slot
            { auto c = check(i2, valid_weights(L0, 64, i2, 6, norm, 1.5)); expect("selftest-router-rejects-wrong-set", c.count("router-ids-match-ranking") == 1, "wrong set: " + join(c)); }
        }
        // an exact tie passed over, outputs otherwise valid: only the tie category may fail
        std::vector<float> lg(64, 0.7f), bias(64, 0.f); const std::vector<int32_t> ids = { 1, 2, 3, 4, 5, 6 };
        for (int norm : { 0, 1 }) {
            Report r; r.quiet = true; const auto w = valid_weights(lg, 64, ids, 6, norm, 1.0);
            check_router_row(r, "x", 64, 6, norm, 1.0, lg.data(), bias.data(), ids.data(), w.data());
            expect("selftest-router-rejects-passed-over-tie", failed_names(r) == std::set<std::string>{"router-ties-lower-expert"}, "tie: " + join(failed_names(r)));
        }
        std::vector<float> lgn(64, 0.7f); lgn[4] = std::nanf(""); const std::vector<int32_t> ids2 = { 0, 1, 2, 3, 4, 5 };
        { Report r; r.quiet = true; const auto w = valid_weights(lgn, 64, ids2, 6, 0, 1.0);
          check_router_row(r, "x", 64, 6, 0, 1.0, lgn.data(), bias.data(), ids2.data(), w.data());
          expect("selftest-router-rejects-nan-choice", failed_names(r).count("router-nan-never-chosen") == 1 && !failed_names(r).count("router-weights"), "nan: " + join(failed_names(r))); }
    }
    // the whole pipeline against the host stand-in
    {
        // clean, with several pass sizes inside the decode band (the regression of the dropped-slot fixture): no failure, and the exact checks really ran
        FakeBackend fb; Opts o = small_opts(256, 12, 3, { 1, 3, 5, 8 });
        const Report r = pipeline(fb, o);
        expect("selftest-pipeline-clean-in-band", r.fails == 0 && r.by.count("same-bits-at-every-pass-in-band") && r.by.at("same-bits-at-every-pass-in-band").first >= 6 &&
               r.by.count("moe-row-equals-gemm-row"), fmt("%ld failures of %ld checks: %s", r.fails, r.checks, join(failed_names(r)).c_str()));
        // one low bit flipped in one element of one output row: the exact moe-vs-gemm comparison names it
        FakeBackend f1; f1.fault = 3; f1.fault_bit = 0;
        const Report r1 = pipeline(f1, o);
        expect("selftest-pipeline-detects-low-bit", failed_names(r1).count("moe-row-equals-gemm-row") == 1, "low bit: " + join(failed_names(r1)));
        // a high bit: the reference bound names it
        FakeBackend f2; f2.fault = 3; f2.fault_bit = 14;
        const Report r2 = pipeline(f2, o);
        expect("selftest-pipeline-detects-high-bit", failed_names(r2).count("ref-bound") == 1, "high bit: " + join(failed_names(r2)));
        // a 1% coefficient error in every expert weight (moe output only): the reference bound names it, at the toy K and at K = 5120 (sparse rows)
        FakeBackend f3; f3.coef_eps = 0.01;
        expect("selftest-pipeline-detects-coefficient-error-K256", failed_names(pipeline(f3, o)).count("ref-bound") == 1, "coef K=256");
        Opts big = small_opts(5120, 4, 2, { 4, 8 }); big.shapes = { {"gate_up", 8, 5120, false} }; big.ref_rows = 4; big.ref_cols = 8; big.router_rows = { 1 };
        FakeBackend f4; const Report r4 = pipeline(f4, big);
        expect("selftest-pipeline-clean-K5120", r4.fails == 0, fmt("%ld failures: %s", r4.fails, join(failed_names(r4)).c_str()));
        FakeBackend f5; f5.coef_eps = 0.01;
        expect("selftest-pipeline-detects-coefficient-error-K5120", failed_names(pipeline(f5, big)).count("ref-bound") == 1, "coef K=5120");
    }
    std::printf("selftest: %ld checks, %ld failed\n", rep.checks, rep.fails);
    for (auto& [n, p] : rep.by) std::printf("  %-52s %6ld checks %4ld failed\n", n.c_str(), p.first, p.second);
    return rep.fails ? 1 : 0;
}

[[noreturn]] void usage_fail(const std::string& m) { std::fprintf(stderr, "ggml-row-check: %s\n", m.c_str()); std::exit(2); }
long to_long(const std::string& x, const char* what) {
    char* end = nullptr; const long v = std::strtol(x.c_str(), &end, 10);
    if (x.empty() || *end || v <= 0 || v > 100000000L) usage_fail(std::string(what) + ": '" + x + "' is not a positive integer");
    return v;
}
std::vector<int> ints(const std::string& s, const char* what) {
    std::vector<int> v; std::stringstream ss(s); std::string x;
    while (std::getline(ss, x, ',')) v.push_back((int)to_long(x, what));
    if (v.empty()) usage_fail(std::string(what) + ": empty list");
    return v;
}
// "name:N:K:token|sorted[:ref],..." ; ref = reference bound only (a shape whose kernel path is not the aligned decode one)
std::vector<MoeShape> parse_shapes(const std::string& s) {
    std::vector<MoeShape> v; std::stringstream ss(s); std::string x;
    while (std::getline(ss, x, ',')) {
        std::stringstream p(x); std::string f[5]; for (auto& q : f) std::getline(p, q, ':');
        if (f[0].empty() || (f[3] != "token" && f[3] != "sorted") || (!f[4].empty() && f[4] != "ref")) usage_fail("bad shape " + x + " (name:N:K:token|sorted[:ref])");
        const long N = to_long(f[1], "shape N"), K = to_long(f[2], "shape K");
        if (K % kQK) usage_fail("shape " + f[0] + ": K " + f[2] + " is not a multiple of 256 (an IQ2_XXS block)");
        MoeShape sh{f[0], (int)N, (int)K, f[3] == "sorted"}; sh.exact = f[4] != "ref";
        v.push_back(sh);
    }
    if (v.empty()) usage_fail("--moe-shapes: empty");
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    Opts o; std::string mode = "all";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "ggml-row-check: %s needs a value\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--lib") o.lib = next();
        else if (a == "--mode") mode = next();
        else if (a == "--seed") { const std::string v = next(); char* e = nullptr; o.seed = std::strtoull(v.c_str(), &e, 10); if (v.empty() || *e) usage_fail("--seed: '" + v + "' is not an integer"); }
        else if (a == "--tokens") o.tokens = ints(next(), "--tokens");
        else if (a == "--moe-shapes") o.shapes = parse_shapes(next());
        else if (a == "--n-expert") o.ne = (int)to_long(next(), "--n-expert");
        else if (a == "--top-k") o.top_k = (int)to_long(next(), "--top-k");
        else if (a == "--decode-band-rows") o.band_rows = (int)to_long(next(), "--decode-band-rows");
        else if (a == "--ref-rows") o.ref_rows = (int)to_long(next(), "--ref-rows");
        else if (a == "--ref-cols") o.ref_cols = (int)to_long(next(), "--ref-cols");
        else if (a == "--gemm-experts") o.gemm_experts = (int)to_long(next(), "--gemm-experts");
        else if (a == "--router-rows") o.router_rows = ints(next(), "--router-rows");
        else if (a == "--router-n-expert") o.router_ne = (int)to_long(next(), "--router-n-expert");
        else if (a == "--router-top-k") o.router_k = (int)to_long(next(), "--router-top-k");
        else if (a == "--route-scale") { char* e = nullptr; const std::string v = next(); o.route_scale = std::strtod(v.c_str(), &e); if (v.empty() || *e || !(o.route_scale > 0) || !std::isfinite(o.route_scale)) usage_fail("--route-scale: '" + v + "' is not a positive number"); }
        else if (a == "--hash-out") o.hash_out = next();
        else if (a == "--fake") o.fake = true;
        else if (a == "--fake-fault") o.fake_fault = (long)to_long(next(), "--fake-fault");
        else if (a == "--selftest") o.selftest = true;
        else if (a == "--rows-only") o.rows_only = true;
        else { std::fprintf(stderr, "ggml-row-check: unknown argument %s\n", a.c_str()); return 2; }
    }
    if (o.selftest) return selftest();

    if (mode != "all" && mode != "moe" && mode != "router") usage_fail("--mode: '" + mode + "' (all, moe or router)");
    const bool do_moe = mode == "all" || mode == "moe", do_router = mode == "all" || mode == "router";
    if (!o.rows_only) {
        if (do_moe) {
            if (o.shapes.empty() || o.tokens.empty() || o.ne <= 0 || o.top_k <= 0 || o.band_rows <= 0)
                usage_fail("--moe-shapes, --tokens, --n-expert, --top-k and --decode-band-rows are required (the model's expert geometry and the source's kMdMaxT; the runner reads them)");
            if (o.top_k > o.ne) usage_fail("--top-k exceeds --n-expert");
            if (o.ref_rows < 1 || o.ref_cols < 1 || o.gemm_experts < 1) usage_fail("--ref-rows, --ref-cols and --gemm-experts must be at least 1");
        }
        if (do_router) {
            if (o.router_ne <= 0 || o.router_k <= 0 || o.route_scale <= 0 || o.router_rows.empty()) usage_fail("--router-n-expert, --router-top-k, --route-scale and --router-rows are required");
            if (o.router_k > o.router_ne || o.router_ne > 512) usage_fail("--router-top-k exceeds --router-n-expert, or --router-n-expert exceeds the row's 512");
        }
    }
    Report rep;
    std::FILE* hf = o.hash_out.empty() ? nullptr : std::fopen(o.hash_out.c_str(), "w");
    if (!o.hash_out.empty() && !hf) usage_fail("cannot open --hash-out " + o.hash_out);
    std::unique_ptr<Backend> be;
    if (o.fake) { auto f = std::make_unique<FakeBackend>(); f->fault = o.fake_fault; be = std::move(f); }   // --fake-fault N flips bit 0 of sorted row N's first element
    else {
        if (o.lib.empty()) { std::fprintf(stderr, "ggml-row-check: --lib PATH (libr3.so) is required\n"); return 2; }
        void* so = dlopen(o.lib.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!so) { std::fprintf(stderr, "ggml-row-check: dlopen %s: %s\n", o.lib.c_str(), dlerror()); return 2; }
        auto ver = reinterpret_cast<unsigned (*)()>(dlsym(so, "rad_plugin_abi_version"));
        if (!ver || !dlsym(so, "rad_kernel_count") || !dlsym(so, "rad_kernel_at")) { std::fprintf(stderr, "ggml-row-check: %s is not a kernel plugin\n", o.lib.c_str()); return 2; }
        if (ver() != RAD_ABI_VERSION) { std::fprintf(stderr, "ggml-row-check: %s has ABI %u, built against %u: rebuild against that build's headers\n", o.lib.c_str(), ver(), RAD_ABI_VERSION); return 2; }
        if (o.rows_only) {
            auto count = reinterpret_cast<int (*)()>(dlsym(so, "rad_kernel_count"));
            auto at = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(so, "rad_kernel_at"));
            const char* need[] = { "moe_gemm_ggml_qk256_gemv", "moe_gemm_ggml_qk256_tiled", "gemm_nt_ggml_qk256_gemv", "gemm_nt_ggml_qk256_tiled", "router_scored_topk_f32" };
            int missing = 0;
            for (const char* n : need) {
                bool f = false;
                for (int i = 0; i < count(); ++i) if (const RadKernelInfo* k = at(i); k && k->name && !std::strcmp(k->name, n)) f = true;
                std::printf("%-30s %s\n", n, f ? "present" : "MISSING"); missing += !f;
            }
            return missing ? 3 : 0;
        }
        if (auto open = reinterpret_cast<int (*)()>(dlsym(so, "rad_plugin_open")); open && open() != RAD_OK) { std::fprintf(stderr, "ggml-row-check: rad_plugin_open declined this machine\n"); return 2; }
        int nd = 0; HIP_OK(hipGetDeviceCount(&nd));
        if (nd < 1) { std::fprintf(stderr, "ggml-row-check: no visible card\n"); return 2; }
        be = std::make_unique<GpuBackend>(so);
    }
    if (do_moe) run_moe(*be, o, rep, hf);
    if (do_router) run_router(*be, o, rep, hf);
    if (hf) std::fclose(hf);
    if (rep.checks == 0) { std::printf("\nSUMMARY 0 checks\nRESULT FAIL (nothing was checked)\n"); return 1; }
    std::printf("\nSUMMARY %ld checks, %ld failed\n", rep.checks, rep.fails);
    for (auto& [n, p] : rep.by) std::printf("  %-36s %7ld checks %5ld failed\n", n.c_str(), p.first, p.second);
    std::printf(rep.fails ? "RESULT FAIL\n" : "RESULT PASS\n");
    return rep.fails ? 1 : 0;
}
