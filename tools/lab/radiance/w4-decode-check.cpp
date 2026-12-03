// RUM19 W4 decode preservation design, slice 1: independent W4NL64/E4M3 decode GEMV oracle and CPU mutation tests.
//
// The arithmetic contract is the legacy lane_moe_gemv_w4h2 (moe-remote/moe_lane_gemm.h:359-458) plus the native
// zero/padding semantics a ported row must adopt (design section 3.4): a dropped slot writes a zero row, every owned
// output element is written, class padding columns are zero, and nothing is written past the live view.
// The stored code layout is the relayout's (moew4_permute, libr4d/r4d_layout.cpp:1116-1119): in each dword byte b holds
// element 8d+b in its low nibble and element 8d+b+4 in its high nibble. The nonlinear level is kW4nlTable
// (moe_lane_gemm.h:32-33, libr4d/r4d_args.h:282-284). The activation is E4M3 (bias 7, no infinities: 0x7F/0xFF are the
// finite +/-480) with an f32 scale per 128 of K; the weight scale is one E4M3 byte per 64 of K, times 2^-13.
//
// This file has no plugin and no card. Modes:
//   --selftest   the checker against hand values and known-bad outputs
//   --fake       the full check pipeline against a host stand-in that uses a host f32 accumulation sequence
//                (toy shapes fixed by the design: GU 256x128 : 128x128, parts 2, down 128x256 : 128x128, parts 1)
//   --rows-only and --fixture arrive with later slices (4 and 2); they are refused here, not stubbed silently.
//
// Judging (no tuned tolerance; the envelope is derived from the pipeline's f32 operations plus one bf16 rounding):
//   |y - ref| <= u16 (|ref| + e) + e, where ref is the exact double sum of
//     activation_value(arow,k) * activation_scale(arow,k/128) * nonlinear_level(code(e,n,k))
//         * e4m3(weight_scale(e,n,k/64)) * 2^-13
//   and e = c u32 l1 / (1 - c u32), l1 the sum of the absolute terms, u32 = 2^-24, u16 = 2^-8 (the bf16 unit), and c
//   counts every f32 rounding operation of the kernel per element: K product-adds in the 32-element group partial
//   chains (the f16 x f16 products are exact in f32), 2G scale multiplies and G acc-adds for G = K/32 groups, and 5
//   lane-fold adds. The final 2^-13 multiply is exact (a power of two). Every running value is bounded by l1.
//   Exact promises: no sentinel left in an owned column, a dropped slot is a zero row, unowned (class padding) columns
//   are zero, 256-byte margins on both sides (the redzone, design section 4.4) is intact, and three runs are bit-identical.
//   Every fourth activation row is sparse (<= 16 nonzero codes) so the bound stays a fraction of a percent of l1 under
//   cancellation and a 1% coefficient corruption is named.
//
// The oracle reads the logical element codes (the generation output); the fake decodes the packed stored bytes, so a
// layout bug breaks the pipeline. The pack/unpack order itself is pinned by hand values and a roundtrip in the
// selftest. Not covered here: device execution, row registration, the native INT8 contract (slice 6), the plane and
// relayout path, and the runner's transport.
//
// Build: g++ -O2 -std=c++20 -Wall -Wextra -Werror w4-decode-check.cpp -o w4-decode-check

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

// ------------------------------------------------------------------------------------------------ numbers and bits
constexpr double kU32 = 5.9604644775390625e-8;   // 2^-24: f32 unit roundoff (round to nearest)
constexpr double kU16 = 0.00390625;              // 2^-8: bf16 unit roundoff (round to nearest)

uint16_t f2bf(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }

// E4M3 to double, direct arithmetic (the oracle's path): value = (+/-) 2^(e-7) (1 + m/8) for e > 0, m 2^-9 for e = 0.
// 0x7F/0xFF decode to the finite +/-480, as the legacy kernel treats them (moe_lane_gemm.h:20-24).
double e4m3_val(uint8_t v) {
    const int s = v >> 7, e = (v >> 3) & 15, m = v & 7;
    const double x = e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp((double)m, -9);
    return s ? -x : x;
}

// Stand-in decoder uses IEEE float exponent/mantissa construction, independently
// of the oracle's ldexp arithmetic above. All 256 encodings are cross-checked.
float fake_e4m3(uint8_t v) {
    const unsigned e = (v >> 3) & 15u, m = v & 7u;
    const uint32_t bits = ((uint32_t)(v >> 7) << 31) | ((e + 120u) << 23) | (m << 20);
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return e ? f : ((v & 128u) ? -1.f : 1.f) * (float)m * 0x1p-9f;
}

// The legacy nonlinear level table, magnitudes 1.125 .. 22 then their negatives (moe_lane_gemm.h:32-33).
constexpr double kLevel[16] = { 1.125, 3.25, 5.5, 8.0, 11.0, 14.0, 18.0, 22.0,
                                -1.125, -3.25, -5.5, -8.0, -11.0, -14.0, -18.0, -22.0 };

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

// ------------------------------------------------------------------------------------------------ canonical stored layout
// Pack K logical element codes (4 bits each) into K/2 stored bytes in the moew4_permute order: in a dword, byte b
// holds element 8d+b low and element 8d+b+4 high.
void pack_codes(const uint8_t* elem, uint8_t* bytes, int K) {
    for (int k = 0; k < K; ++k) {
        const int b = 4 * (k / 8) + (k % 4);
        const uint8_t c = elem[k] & 0xFu;
        bytes[b] = (k % 8) >= 4 ? (uint8_t)((bytes[b] & 0x0Fu) | (c << 4)) : (uint8_t)((bytes[b] & 0xF0u) | c);
    }
}
uint8_t unpack_code(const uint8_t* bytes, int k) {
    const int b = 4 * (k / 8) + (k % 4);
    return (k % 8) >= 4 ? bytes[b] >> 4 : bytes[b] & 0xFu;
}

// The derived error envelope (see the header). K is a multiple of 128 in the pilot shapes.
double w4_bound(double ref, double l1, int K) {
    const int c = K + 3 * (K / 32) + 5;
    const double e = c * kU32 * l1 / (1.0 - c * kU32);
    return kU16 * (std::fabs(ref) + e) + e;
}

// ------------------------------------------------------------------------------------------------ the pilot shapes
// Class 0 / class 1 geometries; parts 2 = gate (columns 0..N/2-1) and up (part_pitch..part_pitch+N/2-1).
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
static const Toy kToys[2] = { kGu, kDn };
constexpr int kNToys = 2, kRedCells = 128;      // 128 uint16 = 256 bytes of margin after the live plane

int kmax_of(const Toy& t) { return std::max(t.K[0], t.K[1]); }
int out_col(const Toy& t, int cls, int n) {
    return t.parts == 2 && n >= t.N[cls] / 2 ? t.part_pitch + (n - t.N[cls] / 2) : n;
}
bool is_owned(const Toy& t, int cls, int col) {
    if (t.parts == 1) return col < t.N[cls];
    return col < t.N[cls] / 2 || (col >= t.part_pitch && col < t.part_pitch + t.N[cls] / 2);
}

// ------------------------------------------------------------------------------------------------ generated inputs
// One class's expert tables: logical element codes, E4M3 scale bytes and the packed stored codes.
struct ExpertW {
    int cls_n = 0;
    std::vector<uint8_t> elem[2], scale[2], packed[2];
    static ExpertW gen(uint64_t seed, int ne, const Toy& t) {
        ExpertW w; w.cls_n = ne / 2;
        for (int c = 0; c < 2; ++c) {
            const int N = t.N[c], K = t.K[c];
            w.elem[c].resize((size_t)w.cls_n * N * K);
            w.scale[c].resize((size_t)w.cls_n * N * K / 64);
            w.packed[c].resize((size_t)w.cls_n * N * K / 2);
            for (int ix = 0; ix < w.cls_n; ++ix)
                for (int n = 0; n < N; ++n) {
                    uint8_t* el = &w.elem[c][(size_t)ix * N * K + (size_t)n * K];
                    for (int k = 0; k < K; ++k) {
                        Rng g(seed ^ (0xc0deull + (uint64_t)(ix * 31 + c) * 104729ull + (uint64_t)n * 4096ull + (uint64_t)k));
                        el[k] = (uint8_t)(g.next() % 16u);
                    }
                    pack_codes(el, &w.packed[c][(size_t)ix * N * K / 2 + (size_t)n * K / 2], K);
                    uint8_t* sc = &w.scale[c][(size_t)ix * N * K / 64 + (size_t)n * K / 64];
                    for (int s = 0; s < K / 64; ++s) {
                        Rng g(seed ^ (0xf75cull + (uint64_t)(ix * 31 + c) * 104729ull + (uint64_t)n * 512ull + (uint64_t)s));
                        sc[s] = (uint8_t)(g.next() % 256u);
                    }
                }
        }
        return w;
    }
};
const uint8_t* elem_of(const ExpertW& w, const Toy& t, int cls, int ix, int n) {
    return &w.elem[cls][(size_t)ix * t.N[cls] * t.K[cls] + (size_t)n * t.K[cls]];
}
const uint8_t* packed_of(const ExpertW& w, const Toy& t, int cls, int ix, int n) {
    return &w.packed[cls][(size_t)ix * t.N[cls] * t.K[cls] / 2 + (size_t)n * t.K[cls] / 2];
}
const uint8_t* scale_of(const ExpertW& w, const Toy& t, int cls, int ix, int n) {
    return &w.scale[cls][(size_t)ix * t.N[cls] * t.K[cls] / 64 + (size_t)n * t.K[cls] / 64];
}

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

// Oracle routing uses a linear interval walk, independent of fake binary search.
int reference_expert(const Pass& p, int r) {
    for (int e = 0; e < p.ne; ++e)
        if (p.off[e] <= r && r < p.off[e + 1]) return e;
    std::abort();
}

// ------------------------------------------------------------------------------------------------ the fake device
struct Mut {
    bool nibble_swap = false, sign_drop = false, parity_flip = false, expert_off = false, group_off = false;
    bool scale_unit = false, part_off = false, coef = false, unwritten = false, redzone = false;
};

// One output element: a host f32 accumulation sequence (32-element group partials of exact f16 x f16 products,
// per-group E4M3 weight scale and f32 activation scale, acc chain, exact 2^-13, one bf16 rounding).
uint16_t fake_elem(const Toy& t, const ExpertW& w, const Act& a, int cls, int ix, int arow, int n, int kmax, const Mut& m) {
    const int K = t.K[cls];
    const uint8_t* crow = packed_of(w, t, cls, ix, n);
    const uint8_t* srow = scale_of(w, t, cls, ix, n);
    float acc = 0.f;
    for (int g = 0; g < K / 32; ++g) {
        float part = 0.f;
        for (int k = 32 * g; k < 32 * g + 32; ++k) {
            const uint8_t c = unpack_code(crow, m.nibble_swap ? (k ^ 4) : k);
            const uint8_t cc = m.sign_drop ? (c & 7u) : c;
            double lvl = kLevel[cc];
            if (m.coef) lvl *= 1.01;
            const double term = fake_e4m3(a.code[(size_t)arow * kmax + k]) * lvl;   // exact in f32 (e4m3, level in f16)
            part = part + (float)term;
        }
        const int gi = m.group_off ? (g / 2 + 1) % (K / 64) : g / 2;
        const float ws = (float)fake_e4m3(srow[gi]);
        const float asc = a.scale[(size_t)arow * (kmax / 128) + g / 4];
        acc = acc + part * (ws * asc);
    }
    acc = acc * (m.scale_unit ? 1.0f : 0x1p-13f);
    return f2bf(acc);
}

// One pass over the live plane with adjacent leading/trailing margins. y contains T x out_stride live cells between two kRedCells canaries of 0xC0DE.
void fake_run(const Toy& t, const Pass& p, const ExpertW& w, const Act& a, const Mut& m,
              std::vector<uint16_t>& y) {
    const int T = p.rows(), kmax = kmax_of(t);
    y.assign((size_t)T * t.out_stride + 2 * kRedCells, 0xC0DE);
    std::fill(y.begin() + kRedCells, y.end() - kRedCells, (uint16_t)0x7f7f);
    int first_live = -1;
    for (int r = 0; r < T; ++r) {
        if (p.sorted_tok[r] < 0) continue;
        if (first_live < 0) first_live = r;
        const int e = expert_of(p, r);
        const int cls = (e & 1) ^ (m.parity_flip ? 1 : 0);
        int ix = (e >> 1) + (m.expert_off ? 1 : 0);
        if (ix >= w.cls_n) ix %= w.cls_n;
        const int N = t.N[cls], arow = t.token_order ? (int)(p.sorted_tok[r] / p.top_k) : r;
        for (int n = 0; n < N; ++n) {
            const int col = m.part_off ? (t.parts == 2 && n >= N / 2 ? n - N / 2 : n) : out_col(t, cls, n);
            if (m.unwritten && r == first_live && col == out_col(t, cls, t.N[cls] / 2 + 3)) continue;
            y[kRedCells + (size_t)r * t.out_stride + col] = fake_elem(t, w, a, cls, ix, arow, n, kmax, m);
        }
    }
    // native semantics (design 3.4): a dropped slot is a zero row; unowned class-padding columns are zero
    for (int r = 0; r < T; ++r) {
        uint16_t* row = &y[kRedCells + (size_t)r * t.out_stride];
        if (p.sorted_tok[r] < 0) { std::fill(row, row + t.out_stride, (uint16_t)0); continue; }
        const int cls = expert_of(p, r) & 1;
        for (int c = 0; c < t.out_stride; ++c) if (!is_owned(t, cls, c)) row[c] = 0;
    }
    if (m.redzone) y[kRedCells + (size_t)T * t.out_stride + 1] = 0x1234;
}

// The independent oracle: the design's formula, double accumulation, reading the logical codes.
double oracle_ref(const Toy& t, const Pass& p, const ExpertW& w, const Act& a, int r, int n, double& l1) {
    const int e = reference_expert(p, r), cls = e & 1, ix = e >> 1;
    const int K = t.K[cls], kmax = kmax_of(t);
    const int arow = t.token_order ? (int)(p.sorted_tok[r] / p.top_k) : r;
    const uint8_t* el = elem_of(w, t, cls, ix, n);
    // Flatten the logical (expert entry, output row, K group) coordinates
    // per term. Do not use the stand-in's stored-row pointer accessor.
    const size_t logical_row = (size_t)ix * t.N[cls] + n;
    double ref = 0; l1 = 0;
    for (int k = 0; k < K; ++k) {
        const double term = e4m3_val(a.code[(size_t)arow * kmax + k]) * a.scale[(size_t)arow * (kmax / 128) + k / 128]
            * kLevel[el[k]] * e4m3_val(w.scale[cls].at(logical_row * (K / 64) + k / 64)) * 0x1p-13;
        ref += term; l1 += std::fabs(term);
    }
    return ref;
}

// The same reference but decoding the STORED bytes with the wrong nibble order (element k reads the nibble of k^4):
// it must disagree with the oracle, proving the pipeline checks the layout, not a shared assumption.
double oracle_ref_badnibble(const Toy& t, const Pass& p, const ExpertW& w, const Act& a, int r, int n) {
    const int e = reference_expert(p, r), cls = e & 1, ix = e >> 1;
    const int K = t.K[cls], kmax = kmax_of(t);
    const int arow = t.token_order ? (int)(p.sorted_tok[r] / p.top_k) : r;
    const uint8_t* crow = packed_of(w, t, cls, ix, n);
    const uint8_t* sc = scale_of(w, t, cls, ix, n);
    double ref = 0;
    for (int k = 0; k < K; ++k) {
        const double term = e4m3_val(a.code[(size_t)arow * kmax + k]) * a.scale[(size_t)arow * (kmax / 128) + k / 128]
            * kLevel[unpack_code(crow, k ^ 4)] * e4m3_val(sc[k / 64]) * 0x1p-13;
        ref += term;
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

void check_pass(const Toy& t, const Pass& p, const ExpertW& w, const Act& a,
                const std::vector<uint16_t>& y,
                Report& rep, const std::string& tag) {
    const int T = p.rows();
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
    rep.ok("rows-written", unwritten == 0, tag + fmt(": %ld owned elements still sentinel", unwritten));
    rep.ok("dropped-row-zero", bad_drop == 0, tag + fmt(": %ld nonzero elements in a dropped row", bad_drop));
    rep.ok("padding-zero", bad_pad == 0, tag + fmt(": %ld nonzero elements in unowned columns", bad_pad));
    long bad_m = 0;
    for (int c = 0; c < kRedCells; ++c) {
        bad_m += y[c] != 0xC0DE;
        bad_m += y[kRedCells + (size_t)T * t.out_stride + c] != 0xC0DE;
    }
    rep.ok("margin-intact", bad_m == 0, tag + fmt(": %ld margin cells disturbed", bad_m));
    double worst = 0; long n_el = 0, bad = 0;
    for (int r = 0; r < T; ++r) {
        if (p.sorted_tok[r] < 0) continue;
        const int cls = expert_of(p, r) & 1, N = t.N[cls];
        for (int n = 0; n < N; ++n) {
            double l1;
            const double ref = oracle_ref(t, p, w, a, r, n, l1);
            const double got = bf2f(y[kRedCells + (size_t)r * t.out_stride + out_col(t, cls, n)]);
            const double bnd = w4_bound(ref, l1, t.K[cls]);
            ++n_el;
            if (!std::isfinite(ref) || !std::isfinite(l1) || !std::isfinite(bnd) || !std::isfinite(got) || std::fabs(got - ref) > bnd) {
                ++bad;
                if (bad <= 3) rep.ok("ref-bound", false, tag + fmt(": row %d col %d got %.9g ref %.9g err %.3g bound %.3g", r, n, got, ref, std::fabs(got - ref), bnd));
            } else if (bnd > 0) worst = std::max(worst, std::fabs(got - ref) / bnd);
        }
    }
    if (bad == 0) rep.ok("ref-bound", true, "");
    if (!rep.quiet) std::printf("w4 %s: %ld elements, max |y-ref|/bound = %.3g\n", tag.c_str(), n_el, worst);
}

struct Opts {
    uint64_t seed = 20261203;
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
        const ExpertW w = ExpertW::gen(o.seed, o.ne, t);
        const int kmax = kmax_of(t);
        for (int tokens : o.tokens)
            for (const auto& v : vars) {
                Pass p = make_pass(o.seed, o.ne, o.top_k, tokens, v.force0, v.drop);
                const Act a = Act::gen(o.seed ^ (t.name[0] * 0x9e3779b97f4a7c15ull), t.token_order ? p.tokens : p.rows(), kmax);
                std::vector<uint16_t> y[3];
                const Mut& m = o.fault;
                for (int i = 0; i < 3; ++i) { fake_run(t, p, w, a, m, y[i]);
                    check_pass(t, p, w, a, y[i], rep, "repeat"); }
                const std::string tag = fmt("w4 %s tokens=%d variant=%s", t.name, tokens, v.name);
                rep.ok("deterministic-3-runs", y[0] == y[1] && y[1] == y[2], tag);
                check_pass(t, p, w, a, y[0], rep, tag);
                if (hf) std::fprintf(hf, "HASH %s %016llx\n", tag.c_str(), (unsigned long long)fnv64(y[0].data(), y[0].size() * 2));
            }
    }
    return rep;
}

// ------------------------------------------------------------------------------------------------ selftest
int selftest() {
    Report rep;
    auto expect = [&](const std::string& name, bool good, const std::string& detail) { rep.ok(name, good, detail); };
    // BF16 ties-to-even, signed zero and values adjacent to a rounding tie.
    expect("st-bf16-rounding", f2bf(1.0f) == 0x3f80 && f2bf(-0.0f) == 0x8000 &&
           f2bf(1.00390625f) == 0x3f80 && f2bf(1.01171875f) == 0x3f82 &&
           f2bf(std::nextafter(1.00390625f, 2.0f)) == 0x3f81,
           "BF16 rounding must use nearest, ties to even");
    bool decoders_agree = true;
    for (int v = 0; v < 256; ++v)
        decoders_agree = decoders_agree && e4m3_val((uint8_t)v) == fake_e4m3((uint8_t)v);
    expect("st-e4m3-exhaustive", decoders_agree, "independent decoders disagree");
    bool mapping = true;
    for (int n = 0; n < 256; ++n) mapping = mapping && out_col(kGu, 0, n) == n;
    for (int n = 0; n < 128; ++n) {
        mapping = mapping && out_col(kGu, 1, n) == (n < 64 ? n : n + 64);
        mapping = mapping && out_col(kDn, 0, n) == n && out_col(kDn, 1, n) == n;
    }
    expect("st-parts-mapping", mapping, "toy parts mapping differs from direct geometry");
    {
        Pass p; p.ne = 4; p.off = {0, 0, 2, 2, 3};
        expect("st-routing-empty-intervals", expert_of(p, 0) == 1 && expert_of(p, 1) == 1 &&
               expert_of(p, 2) == 3 && reference_expert(p, 2) == 3,
               "empty expert intervals must be skipped");
    }
    // Non-finite references must never silently pass a comparison with NaN.
    {
        const Toy& t = kGu;
        const ExpertW w = ExpertW::gen(7, 4, t);
        const Pass p = make_pass(7, 4, 2, 4, true, false);
        Act a = Act::gen(7, p.tokens, kmax_of(t));
        std::vector<uint16_t> y;
        fake_run(t, p, w, a, Mut{}, y);
        a.scale[0] = std::nanf("");
        Report r; r.quiet = true;
        check_pass(t, p, w, a, y, r, "nonfinite-reference");
        expect("st-nonfinite-reference", r.by.at("ref-bound").second > 0,
               "NaN reference accepted finite output");
    }
    // Two nonzero activations in different weight groups: (1*2*1.125*1
    // + 2*2*1.125*2) / 8192 = 11.25/8192, exactly BF16 0x3ab4.
    {
        ExpertW w = ExpertW::gen(0, 4, kGu);
        std::fill_n(w.elem[0].begin(), 128, (uint8_t)0);
        std::fill_n(w.packed[0].begin(), 64, (uint8_t)0);
        w.scale[0][0] = 0x38; w.scale[0][1] = 0x40;
        Act a; a.code.assign(128, 0); a.scale = {2.f};
        a.code[0] = 0x38; a.code[64] = 0x40;
        Pass p; p.tokens = 1; p.ne = 4; p.top_k = 1;
        p.sorted_tok = {0}; p.off = {0, 1, 1, 1, 1};
        double l1;
        const double ref = oracle_ref(kGu, p, w, a, 0, 0, l1);
        expect("st-two-group-hand", ref == 11.25 / 8192.0 && l1 == ref &&
               fake_elem(kGu, w, a, 0, 0, 0, 0, 128, Mut{}) == 0x3ab4,
               "two-group scaled dot differs from hand arithmetic");
    }
    // Exact scale-address grid: build scale storage by append order, independently
    // of either reader. Codes are level 1.125, with one power-of-two activation per K64
    // group. Each scale is a cycling power of two (1,2,4,8); the expected dot
    // is the integer sum of scale times activation powers times 1.125 / 8192. No tolerance fit.
    for (const Toy& t : kToys) {
        ExpertW w; w.cls_n = 3;
        for (int cls = 0; cls < 2; ++cls) {
            const int N = t.N[cls], K = t.K[cls], groups = K / 64;
            w.elem[cls].assign((size_t)w.cls_n * N * K, 0);
            w.packed[cls].assign((size_t)w.cls_n * N * K / 2, 0);
            for (int ix = 0; ix < w.cls_n; ++ix)
                for (int n = 0; n < N; ++n)
                    for (int g = 0; g < groups; ++g)
                        w.scale[cls].push_back((uint8_t)(0x38 + 8 * ((ix + n + g + cls) % 4)));
        }
        for (int cls = 0; cls < 2; ++cls) {
            const int K = t.K[cls], kmax = kmax_of(t);
            Act a; a.code.assign(kmax, 0); a.scale.assign(kmax / 128, 1.f);
            for (int g = 0; g < K / 64; ++g) a.code[64 * g] = (uint8_t)(0x38 + 8 * g);
            for (int ix = 0; ix < w.cls_n; ++ix) {
                Pass p; p.tokens = 1; p.ne = 2 * w.cls_n; p.top_k = 1;
                p.sorted_tok = {0}; p.off.assign(p.ne + 1, 0);
                for (int e = 2 * ix + cls + 1; e <= p.ne; ++e) p.off[e] = 1;
                for (int n = 0; n < t.N[cls]; ++n) {
                    int sum = 0;
                    for (int g = 0; g < K / 64; ++g) sum += 1 << (g + (ix + n + g + cls) % 4);
                    const double want = sum * 1.125 / 8192.0;
                    double l1;
                    const double ref = oracle_ref(t, p, w, a, 0, n, l1);
                    const std::string tag = fmt("%s-class%d-entry%d-row%d", t.name, cls, ix, n);
                    expect("st-scale-oracle-" + tag, ref == want && l1 == want,
                           "logical scale dot differs from exact power-of-two hand sum");
                    expect("st-scale-fake-" + tag,
                           fake_elem(t, w, a, cls, ix, 0, n, kmax, Mut{}) == f2bf((float)want),
                           "stored scale dot differs from exact power-of-two hand sum");
                }
            }
        }
    }
    // (a) E4M3 hand values, including the finite 0x7F/0xFF the kernel relies on
    expect("st-e4m3-hand",
           e4m3_val(0x00) == 0.0 && std::fabs(e4m3_val(0x38) - 1.0) < 1e-15 && std::fabs(e4m3_val(0x3F) - 1.875) < 1e-15 &&
           std::fabs(e4m3_val(0x07) - 7.0 * std::ldexp(1.0, -9)) < 1e-18 && std::fabs(e4m3_val(0x01) - std::ldexp(1.0, -9)) < 1e-18 &&
           std::fabs(e4m3_val(0x7F) - 480.0) < 1e-12 && e4m3_val(0xFF) == -480.0 && e4m3_val(0x80) == 0.0 && e4m3_val(0x90) < 0.0,
           "E4M3 decode disagrees with hand values");
    // (b) the nonlinear level table
    { const double want[16] = { 1.125, 3.25, 5.5, 8.0, 11.0, 14.0, 18.0, 22.0, -1.125, -3.25, -5.5, -8.0, -11.0, -14.0, -18.0, -22.0 };
      bool ok = true; for (int i = 0; i < 16; ++i) ok = ok && kLevel[i] == want[i];
      expect("st-level-table", ok, "level table differs from kW4nlTable"); }
    // (c) the canonical stored layout: hand values, then a 4096-element roundtrip
    { uint8_t el[8] = { 0, 1, 2, 3, 4, 5, 6, 7 }, bytes[4] = { 0, 0, 0, 0 };
      pack_codes(el, bytes, 8);
      expect("st-layout-hand", bytes[0] == 0x40 && bytes[1] == 0x51 && bytes[2] == 0x62 && bytes[3] == 0x73,
             fmt("codes 0..7 packed as %02x %02x %02x %02x (want 40 51 62 73)", bytes[0], bytes[1], bytes[2], bytes[3]));
      std::vector<uint8_t> e2(4096), b2(2048);
      Rng g(7); for (auto& x : e2) x = (uint8_t)(g.next() % 256u);
      pack_codes(e2.data(), b2.data(), 4096);
      bool rt = true; for (int k = 0; k < 4096; ++k) rt = rt && unpack_code(b2.data(), k) == (e2[k] & 0xFu);
      expect("st-layout-roundtrip", rt, "pack -> unpack lost a nibble"); }
    // (d) the envelope: accepts the f32 model, rejects an error of two bounds; a sparse row keeps it under 1% of l1
    { Opts o; o.seed = 21; o.tokens = { 4 }; o.ne = 4; o.top_k = 2;
      const Toy& t = kGu;
      const ExpertW w = ExpertW::gen(o.seed, o.ne, t);
      Pass p = make_pass(o.seed, o.ne, o.top_k, 4, false, false);
      const Act a = Act::gen(o.seed ^ (t.name[0] * 0x9e3779b97f4a7c15ull), p.tokens, kmax_of(t));
      int r = 0; while (r < p.rows() && p.sorted_tok[r] < 0) ++r;
      const int e = expert_of(p, r), cls = e & 1, ix = e >> 1;
      double l1;
      const double ref = oracle_ref(t, p, w, a, r, 5, l1);
      const double got = bf2f(fake_elem(t, w, a, cls, ix, (int)(p.sorted_tok[r] / p.top_k), 5, kmax_of(t), Mut{}));
      const double bnd = w4_bound(ref, l1, t.K[cls]);
      expect("st-bound-accepts-model", std::fabs(got - ref) <= bnd, fmt("err %.3g bound %.3g", std::fabs(got - ref), bnd));
      expect("st-bound-rejects-2x", !(std::fabs(got + 2 * bnd - ref) <= bnd), "an error of two bounds would slip through");
      // a sparse activation row (id 3, the first r % 4 == 3): the bound as a fraction of l1 must clear a 1% shift
      const int arow_sp = 3, K = 128, kmax = kmax_of(t);
      double l1s = 0;
      for (int k = 0; k < K; ++k) {
          const double cv = e4m3_val(a.code[(size_t)arow_sp * kmax + k]);
          if (cv != 0.0) l1s += std::fabs(cv) * a.scale[(size_t)arow_sp * (kmax / 128) + k / 128] * 22.0 * 480.0 * 0x1p-13;
      }
      expect("st-bound-sparse-tight", l1s > 0 && w4_bound(l1s, l1s, K) / l1s < 0.01 && 0.01 * l1s > w4_bound(l1s, l1s, K),
             fmt("sparse bound is %.4g of l1; a 1%% coefficient shift must clear it", w4_bound(l1s, l1s, K) / l1s)); }
    // (e) the clean pipeline: no failures, and every check category really ran
    { Opts o; o.seed = 11; o.tokens = { 1, 3 };
      const Report r = pipeline(o, nullptr, true);
      expect("st-pipeline-clean", r.fails == 0 && r.by.count("ref-bound") && r.by.count("rows-written") && r.by.count("padding-zero") &&
             r.by.count("margin-intact") && r.by.count("dropped-row-zero") && r.by.count("deterministic-3-runs") &&
             r.by.at("ref-bound").first > 0,
             fmt("%ld failures of %ld checks: %s", r.fails, r.checks, join(failed_names(r)).c_str())); }
    // (f) every required mutation is named, on both toys
    { const auto one = [&](const Toy& t, const Mut& m, Report& r) {
          Opts o; o.seed = 31; o.tokens = { 4 }; o.ne = 4; o.top_k = 2;
          const ExpertW w = ExpertW::gen(o.seed, o.ne, t);
          Pass p = make_pass(o.seed, o.ne, o.top_k, 4, false, true);
          const Act a = Act::gen(o.seed ^ (t.name[0] * 0x9e3779b97f4a7c15ull), t.token_order ? p.tokens : p.rows(), kmax_of(t));
          std::vector<uint16_t> y;
          fake_run(t, p, w, a, m, y);
          check_pass(t, p, w, a, y, r, "mutation");
      };
      const struct { const char* name; Mut m; const char* check; } cases[] = {
          { "nibble-swap", Mut{ .nibble_swap = true }, "ref-bound" },
          { "sign-drop", Mut{ .sign_drop = true }, "ref-bound" },
          { "parity-flip", Mut{ .parity_flip = true }, "ref-bound" },
          { "expert-entry", Mut{ .expert_off = true }, "ref-bound" },
          { "group-index", Mut{ .group_off = true }, "ref-bound" },
          { "scale-unit", Mut{ .scale_unit = true }, "ref-bound" },
          { "part-offset", Mut{ .part_off = true }, "ref-bound" },
          { "coef-1pct", Mut{ .coef = true }, "ref-bound" },
          { "unwritten", Mut{ .unwritten = true }, "rows-written" },
          { "redzone", Mut{ .redzone = true }, "margin-intact" },
      };
      for (const auto& c : cases)
          for (const Toy* tp : { &kGu, &kDn }) {
              if (std::strcmp(c.name, "part-offset") == 0 && tp->parts == 1) continue;   // the mapping is a no-op for parts 1
              Report r; r.quiet = true; one(*tp, c.m, r);
              expect(fmt("st-mut-%s-%s", c.name, tp->name), r.fails > 0 && r.by.count(c.check) && r.by.at(c.check).second > 0,
                     fmt("%s on %s not named by %s (failed: %s)", c.name, tp->name, c.check, join(failed_names(r)).c_str()));
          } }
    // (g) the oracle is not tautological: a reference that decodes the stored bytes with the wrong nibble order
    //     disagrees with the clean output on most elements
    { Opts o; o.seed = 41; o.tokens = { 4 }; o.ne = 4; o.top_k = 2;
      const Toy& t = kGu;
      const ExpertW w = ExpertW::gen(o.seed, o.ne, t);
      Pass p = make_pass(o.seed, o.ne, o.top_k, 4, false, false);
      const Act a = Act::gen(o.seed ^ (t.name[0] * 0x9e3779b97f4a7c15ull), p.tokens, kmax_of(t));
      std::vector<uint16_t> y;
      fake_run(t, p, w, a, Mut{}, y);
      long tot = 0, diff = 0;
      for (int r = 0; r < p.rows(); ++r) {
          if (p.sorted_tok[r] < 0) continue;
          const int cls = expert_of(p, r) & 1;
          for (int n = 0; n < t.N[cls]; ++n) {
              double l1;
              if (oracle_ref(t, p, w, a, r, n, l1) != oracle_ref_badnibble(t, p, w, a, r, n)) ++diff;
              ++tot;
          }
      }
      expect("st-oracle-not-tautology", tot > 0 && diff > tot / 2, fmt("%ld of %ld references differ under a wrong nibble order", diff, tot)); }
    std::printf("selftest: %ld checks, %ld failed\n", rep.checks, rep.fails);
    for (auto& kv : rep.by) std::printf("  %-36s %6ld checks %4ld failed\n", kv.first.c_str(), kv.second.first, kv.second.second);
    return rep.fails ? 1 : 0;
}

}  // namespace

[[noreturn]] void usage_fail(const std::string& m) { std::fprintf(stderr, "w4-decode-check: %s\n", m.c_str()); std::exit(2); }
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
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) usage_fail(a + " needs a value"); return argv[++i]; };
        if (a == "--selftest") o.selftest = true;
        else if (a == "--fake") { }
        else if (a == "--fake-fault") {
            const std::string f = next();
            if (f == "nibble") o.fault.nibble_swap = true;
            else if (f == "sign") o.fault.sign_drop = true;
            else if (f == "parity") o.fault.parity_flip = true;
            else if (f == "expert") o.fault.expert_off = true;
            else if (f == "group") o.fault.group_off = true;
            else if (f == "unit") o.fault.scale_unit = true;
            else if (f == "part") o.fault.part_off = true;
            else if (f == "coefficient") o.fault.coef = true;
            else if (f == "unwritten") o.fault.unwritten = true;
            else if (f == "redzone") o.fault.redzone = true;
            else usage_fail("unknown --fake-fault " + f);
        }
        else if (a == "--rows-only") usage_fail("--rows-only arrives with slice 4 (row registration); this pilot is --selftest and --fake");
        else if (a == "--fixture") usage_fail("--fixture arrives with slice 2 (frozen declaration geometries); this pilot is --selftest and --fake");
        else if (a == "--seed") { char* e = nullptr; const std::string v = next(); o.seed = std::strtoull(v.c_str(), &e, 10); if (v.empty() || *e) usage_fail("--seed: '" + v + "' is not an integer"); }
        else if (a == "--tokens") o.tokens = ints(next(), "--tokens");
        else if (a == "--n-expert") o.ne = (int)to_long(next(), "--n-expert");
        else if (a == "--top-k") o.top_k = (int)to_long(next(), "--top-k");
        else if (a == "--hash-out") o.hash_out = next();
        else usage_fail("unknown argument " + a + " (modes: --selftest, --fake)");
    }
    if (o.selftest) return selftest();
    if (o.ne < 2 || o.ne % 2 || o.top_k < 1 || o.top_k > o.ne) usage_fail("need 2 <= --n-expert (even) and 1 <= --top-k <= --n-expert");
    if (o.tokens.empty()) usage_fail("--tokens: empty list");
    if (o.ne > 64) usage_fail("pilot supports at most 64 experts");
    for (int t : o.tokens) if (t > 129 || t * o.top_k > 4096)
        usage_fail("pilot supports at most 129 tokens and 4096 routed slots");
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
