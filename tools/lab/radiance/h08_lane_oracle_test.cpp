// H08 oracle test: miniature cases of the legacy lane quant + reduce chain (OutputLane W4 form),
// run entirely on the host. Dropped routes, weighted routes, mixed widths, the route_count early
// return and the combine threshold are each exercised. No GPU, no worker, no server, no model.
// Style follows the component's offline references (moe_fp8_ref_test.cpp, combine_f16_test.cpp):
// one main(), check() exits 1 on the first failure. The conversions are pinned against
// independent models (double arithmetic, the compiler's _Float16, a naive FWHT); the stage tests
// then use only dyadic values, so every expected fold is exact in f32 and the assertions are
// bit-strict.
#include "h08_lane_oracle.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

using namespace h08_lane_oracle;

static int g_checks = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "h08_lane_oracle_test: FAILED %s\n", what);
        std::exit(1);
    }
    ++g_checks;
}

// An independent RNE reference for the bf16 narrow, done in double: round the value to the bf16
// grid (7-bit mantissa: ulp 2^(e-8) while normal, fixed 2^-133 in the bf16 subnormal region below
// 2^-126), which is exact in double. Returns the float value of the rounded bf16.
static float ref_bf16(float f) {
    const double d = (double)f;
    if (d == 0.0) return 0.0f;
    const double ad = std::fabs(d);
    int e;
    std::frexp(ad, &e);  // ad = m * 2^e, m in [0.5, 1)
    const double ulp = ad >= 0x1p-126 ? std::ldexp(1.0, e - 8) : 0x1p-133;
    const double g = std::nearbyint(ad / ulp) * ulp;
    return (float)(d < 0 ? -g : g);
}

// The exact real value of an E4M3 code (w4_scale_decode's definition), in double.
static double ref_e4m3(uint8_t b) {
    const double s = (b >> 7) ? -1.0 : 1.0;
    const unsigned e = (b >> 3) & 15u, m = b & 7u;
    const double v = e ? std::ldexp(1.0 + m / 8.0, (int)e - 7) : std::ldexp((double)m, -9);
    return s * v;
}

// A structurally independent 128-wide FWHT: the Sylvester Hadamard H[i][j] = (-1)^popcount(i & j)
// as a matrix-vector product in double. That is the kernel's own convention - the (a, b) ->
// (a + b, a - b) butterflies of libr4d/r4d_fwht.h:43-47, 29 compose to it (the impulse test below
// pins the first two stages against the oracle's walk). Written as a product, not a butterfly walk,
// so a sign-convention slip in either implementation cannot agree by construction.
static int popcount128(unsigned x) {
    int n = 0;
    for (int b = 0; b < 8; ++b) n += (int)((x >> b) & 1u);
    return n;
}
static std::vector<double> naive_fwht(const float* v) {
    std::vector<double> x(128, 0.0);
    for (int i = 0; i < 128; ++i)
        for (int j = 0; j < 128; ++j)
            x[i] += (popcount128((unsigned)(i & j)) & 1) ? -(double)v[j] : (double)v[j];
    return x;
}

static float sent_scale() {
    const int32_t tag = 1;
    float f;
    std::memcpy(&f, &tag, 4);
    return f;
}

// The miniature: 2 tokens x top_k 4 (8 route capacity), 4 expert slots (two parity classes, two
// table entries a class), hidden 128, mid widths w0 = 128 / w1 = 256 (the mixed widths), act group
// 128, one lane of a width-1 segment.
struct Miniature {
    Shape shape{128, 4, 128, 4, 1, 1};  // hidden, top_k, act_group, experts, world, slots
    Request q{0, 7, 0, 0, 1, 2, 128, 5, 256, 128, 4};
    std::vector<Route> routes;
    std::vector<uint16_t> expert_slot;  // expert 0 -> slot 0, 1 -> 1, 2 -> 4 (not served), 3 -> 3
    RouteTables front;
    uint32_t gu_n[2] = {256, 512};  // gate/up N = 2*w0, 2*w1: the classes' widths differ
    uint32_t gu_k[2] = {128, 128};  // gate/up K = hidden, both classes
    uint32_t dn_n[2] = {128, 128};  // down N = hidden
    uint32_t dn_k[2] = {128, 256};  // down K = mid width w0/w1: the classes differ
};

static Miniature make_miniature() {
    Miniature m;
    // route 0: token 0 slot 0 -> expert 0 (slot 0), weight 1.0
    // route 1: token 0 slot 1 -> expert 1 (slot 1), weight 0.5
    // route 2: token 0 slot 2 -> expert 2 (not served from this lane): dropped, faults -EINVAL
    // route 3: token 0 slot 3 -> expert 4 (>= experts): guard-dropped
    // route 4: token 1 slot 0 -> expert 0 (slot 0), weight 1.0
    // routes 5..7: past q.route_count = 5: never read (the route_count drop)
    m.routes = {{0, 0, 0x3F80, 0}, {0, 1, 0x3F00, 1}, {0, 2, 0x3F40, 2},
                {0, 4, 0x3F40, 3}, {1, 0, 0x3F80, 0}, {9, 9, 0x0000, 9}, {9, 9, 0x0000, 9},
                {9, 9, 0x0000, 9}};
    m.expert_slot = {0, 1, 4, 3};
    m.front = route_front(m.q, m.routes, m.expert_slot, 4, m.shape, 7, 8, 4, 0);
    return m;
}

static void fill_w4(std::vector<uint8_t>& code, std::vector<uint16_t>& scale, uint32_t N, uint32_t K,
                    uint8_t level, uint8_t s_lo, uint8_t s_hi) {
    code.assign((size_t)N * (K / 2), (uint8_t)((level & 0xFu) | (uint8_t)(level << 4)));
    scale.assign((size_t)N * (K / 128), (uint16_t)(s_lo | (uint16_t)((uint32_t)s_hi << 8)));
}

int main() {
    /* ---------- conversions, each against an independent model ---------- */

    for (int b = 0; b < 256; ++b)
        check(w4_scale_decode((uint8_t)b) == (float)ref_e4m3((uint8_t)b), "E4M3 decode, every code");
    check(w4_scale_decode(0x38) == 1.0f && w4_scale_decode(0x7F) == 480.0f,
          "the W4 scale decode has no NaN (0x7F = 480)");
    for (int i = 0; i < 16; ++i)
        check(w4nl_table()[i] == (float)(_Float16)w4nl_table()[i], "W4 levels are exact in fp16");
    // the level values, pinned against the production table (moe_lane_gemm.h:32-33), all exact f32
    const double lvl_ref[16] = {1.125, 3.25, 5.5, 8.0, 11.0, 14.0, 18.0, 22.0,
                                -1.125, -3.25, -5.5, -8.0, -11.0, -14.0, -18.0, -22.0};
    for (int i = 0; i < 16; ++i)
        check(w4nl_table()[i] == (float)lvl_ref[i], "W4 level table matches the production values");
    // encode(decode(b)) round-trips every code below 448; 480 saturates to the 448 code
    for (int b = 0; b < 256; ++b) {
        const uint8_t want = ((b & 0x7F) == 0x7F) ? (uint8_t)((b & 0x80) | 0x7E) : (uint8_t)b;
        check(e4m3_encode(w4_scale_decode((uint8_t)b)) == want, "E4M3 encode round-trips the decode");
    }
    check(e4m3_encode(std::nanf("")) == 0x7F, "NaN encodes to the NaN code");
    check(f2bf(1.0f) == 0x3F80, "bf16 of 1.0");
    check(f2bf(9.0f / 512.0f) == 0x3C90, "bf16 of 9/512");
    check(f2bf(1.0f + 0x1p-9f) == 0x3F80, "bf16 tie to even (1 + 2^-9 -> 1.0)");
    check(f2bf(1.0f + 3.0f * 0x1p-8f) == 0x3F82, "bf16 tie to even (1 + 3*2^-8 -> 1 + 2^-7)");
    check(f2bf(1.0f + 3.0f * 0x1p-9f) == 0x3F81, "bf16 non-tie rounds to the nearer grid point");
    check(f2bf(std::numeric_limits<float>::infinity()) == 0x7F80, "bf16 of +inf");
    check(f2bf(std::numeric_limits<float>::quiet_NaN()) == 0x7FC0, "bf16 of NaN");
    {
        uint32_t s = 0x9E3779B9u;
        for (int i = 0; i < 200000; ++i) {
            s = s * 1664525u + 1013904223u;
            float f;
            std::memcpy(&f, &s, 4);
            if (!std::isfinite(f)) continue;
            check(bf2f(f2bf(f)) == ref_bf16(f), "bf16 narrow matches the double RNE reference");
        }
    }
    // fp16: every finite fp16 value round-trips; the 65519/65520 boundary as combine_f16_test pins it
    for (uint32_t h = 0; h < 0x10000; ++h) {
        if (((h >> 10) & 31u) == 31u) continue;
        _Float16 x;
        std::memcpy(&x, &h, 2);
        bool overflow = false;
        check(f32_to_fp16_rn((float)x, &overflow) == (uint16_t)h && !overflow, "finite fp16 round-trips");
    }
    {
        bool overflow = false;
        check(f32_to_fp16_rn(65519.0f, &overflow) == 0x7BFFu && !overflow, "65519 rounds to 65504, no flag");
        overflow = false;
        check(f32_to_fp16_rn(65520.0f, &overflow) == 0x7C00u && overflow, "65520 reports overflow");
        overflow = false;
        check(f32_to_fp16_rn(-65520.0f, &overflow) == 0xFC00u && overflow, "-65520 reports overflow");
        overflow = false;
        check(f32_to_fp16_rn(std::nanf(""), &overflow) == 0x7E00u && !overflow, "NaN -> canonical 0x7E00");
        overflow = false;
        check(f32_to_fp16_rn(std::numeric_limits<float>::infinity(), &overflow) == 0x7C00u && !overflow,
              "inf -> 0x7C00 from the conversion itself");
        check(f32_to_fp16_rn(0x1p-25f, &overflow) == 0x0000u, "below half the fp16 subnormal flushes");
        check(f32_to_fp16_rn(5.0f * 0x1p-25f, &overflow) == 0x0002u, "2.5 fp16 sub-ulp rounds to even");
        check(f32_to_fp16_rn(1.5f * 0x1p-24f, &overflow) == 0x0002u, "1.5 fp16 sub-ulp ties to even");
        uint32_t s = 0x12345678u;
        for (int i = 0; i < 1000000; ++i) {
            s = s * 1664525u + 1013904223u;
            float f;
            std::memcpy(&f, &s, 4);
            if (!std::isfinite(f) || std::fabs(f) >= 65520.0f) continue;
            bool overflow = false;
            _Float16 x = (_Float16)f;
            uint16_t want;
            std::memcpy(&want, &x, 2);
            check(f32_to_fp16_rn(f, &overflow) == want, "fp16 narrow matches the compiler");
        }
    }
    // the Hadamard: bit-identical to the independent Sylvester reference on f32-exact inputs
    {
        float v[128];
        v[5] = 0.875f;
        for (int i = 0; i < 128; ++i)
            if (i != 5) v[i] = 0.0f;
        const std::vector<double> want = naive_fwht(v);
        fwht128(v);
        for (int i = 0; i < 128; ++i) check(v[i] == (float)want[i], "FWHT impulse matches the naive transform");
        uint32_t s = 1u;
        std::vector<double> orig(128);
        for (int i = 0; i < 128; ++i) {
            s = s * 1664525u + 1013904223u;
            v[i] = (float)((int)(s % 2001) - 1000) / 1000.0f;
            orig[i] = (double)v[i];
        }
        // the naive transform runs in double over the same f32 inputs
        const std::vector<double> want2 = naive_fwht(v);
        fwht128(v);
        double worst = 0;
        for (int i = 0; i < 128; ++i) worst = std::fmax(worst, std::fabs((double)v[i] - want2[i]));
        check(worst <= 1e-4 * 1024.0, "FWHT random input matches within f32 rounding");
        // Parseval: ||Hv||^2 = 128 ||v||^2 for the unnormalised transform
        double norm_in = 0, norm_out = 0;
        for (int i = 0; i < 128; ++i) {
            norm_in += orig[i] * orig[i];
            norm_out += want2[i] * want2[i];
        }
        check(std::fabs(norm_out - 128.0 * norm_in) <= 1e-3 * std::fabs(norm_in), "FWHT preserves energy x 128");
    }

    /* ---------- request validation (lane_request_valid) ---------- */

    {
        Miniature m = make_miniature();
        check(request_valid(m.q, 7, 8, 4, m.shape, 0), "the miniature request is valid");
        Request bad = m.q;
        bad.layer = 4;
        check(!request_valid(bad, 7, 8, 4, m.shape, 0), "layer outside table is refused");
        bad = m.q;
        bad.activation_q_stride += 1;
        check(!request_valid(bad, 7, 8, 4, m.shape, 0), "quant stride mismatch is refused");
        bad = m.q;
        bad.route_count = 0;
        check(!request_valid(bad, 7, 8, 4, m.shape, 0), "route_count = 0 is refused");
        bad = m.q;
        bad.route_count = m.q.rows * m.shape.top_k + 1;
        check(!request_valid(bad, 7, 8, 4, m.shape, 0), "route_count past rows x top_k is refused");
        bad = m.q;
        bad.rows = 0;
        check(!request_valid(bad, 7, 8, 4, m.shape, 0), "rows = 0 is refused");
        bad = m.q;
        bad.rows = 9;
        check(!request_valid(bad, 7, 8, 4, m.shape, 0), "rows past the lane's max_rows is refused");
        bad = m.q;
        bad.hidden = 129;
        check(!request_valid(bad, 7, 8, 4, m.shape, 0), "hidden mismatch is refused");
        bad = m.q;
        bad.activation_stride = 128;
        check(!request_valid(bad, 7, 8, 4, m.shape, 0), "the bf16 activation stride is checked");
        bad = m.q;
        bad.activation_s_stride = 8;
        check(!request_valid(bad, 7, 8, 4, m.shape, 0), "the scale stride is checked");
        bad = m.q;
        bad.sequence = 6;
        check(!request_valid(bad, 7, 8, 4, m.shape, 0), "a stale sequence is refused");
        bad = m.q;
        bad.slot = 1;
        check(!request_valid(bad, 7, 8, 4, m.shape, 0), "another slot's request is refused");
        Shape s2 = m.shape;
        s2.slots = 1;
        bad = m.q;
        bad.slot = 1;
        check(!request_valid(bad, 7, 8, 4, s2, 1), "a slot past the segment's slots is refused");
        // width-2 pairing: consumer_of(layer, world) must equal slot_consumer(slot, world)
        Shape sw2{128, 4, 128, 4, 2, 2};  // world 2, two slots
        Request rq{0, 7, 0, 1, 2, 2, 128, 5, 256, 128, 4};
        check(!request_valid(rq, 7, 8, 4, m.shape, 1), "a mismatched engine width is refused");
        check(!request_valid(rq, 7, 8, 4, sw2, 1), "width 2, layer 0 (consumer 0) vs slot 1 is refused");
        rq.layer = 1;
        check(request_valid(rq, 7, 8, 4, sw2, 1), "width 2, layer 1 (consumer 1) vs slot 1 is accepted");
    }

    /* ---------- route front end: ownership, drops, ordering ---------- */

    {
        Miniature m = make_miniature();
        check(m.front.status == -EINVAL, "an unserved expert faults the request");
        check(m.front.off.size() == 5 && m.front.off[0] == 0 && m.front.off[1] == 2 &&
                    m.front.off[2] == 3 && m.front.off[3] == 3 && m.front.off[4] == 3,
              "the expert-slot row ranges (two, one, zero, zero)");
        check(m.front.sorted.size() == 3 && m.front.sorted[0] == 0 && m.front.sorted[1] == 4 &&
                    m.front.sorted[2] == 1,
              "sorted: slot 0's two routes in request order, then slot 1's");
        check(m.front.inv[0] == 0 && m.front.inv[4] == 1 && m.front.inv[1] == 2 &&
                    m.front.inv[2] == -1 && m.front.inv[3] == -1 && m.front.inv[5] == -1 &&
                    m.front.inv[6] == -1 && m.front.inv[7] == -1,
              "inverse: only the three owned flat slots are placed");
        check(m.front.ew[0] == 0x3F80 && m.front.ew[4] == 0x3F80 && m.front.ew[1] == 0x3F00 &&
                    m.front.ew[2] == 0 && m.front.ew[6] == 0,
              "weights land on the flat slot, not the request index");
        check(m.front.flat[2] == -1 && m.front.flat[3] == -1 && m.front.flat[5] == -1,
              "unserved, out-of-range and past-route-count routes are dropped");
        // every guard drop class in one capacity-4 request, none owned, no fault
        Request q2{0, 1, 0, 0, 1, 1, 128, 4, 256, 128, 4};
        Shape sh2{128, 4, 128, 2, 1, 1};
        std::vector<Route> r2 = {{-1, 0, 0x3F80, 0}, {1, 0, 0x3F80, 1}, {0, 5, 0x3F80, 2},
                                 {0, 0, 0x3F80, 4}};
        RouteTables t2 = route_front(q2, r2, {0, 1}, 2, sh2, 1, 8, 4, 0);
        check(t2.status == 0 && t2.sorted.empty() && t2.off[0] == 0 && t2.off[1] == 0 && t2.off[2] == 0,
              "token/expert/slot guard drops own nothing and fault nothing");
        // an invalid request leaves every table at its pre-cleared value
        RouteTables t3 = route_front(m.q, m.routes, m.expert_slot, 4, m.shape, 9, 8, 4, 0);
        bool all_clear = std::all_of(t3.flat.begin(), t3.flat.end(), [](int32_t x) { return x == -1; }) &&
                         std::all_of(t3.inv.begin(), t3.inv.end(), [](int32_t x) { return x == -1; }) &&
                         std::all_of(t3.off.begin(), t3.off.end(), [](int32_t x) { return x == 0; }) &&
                         std::all_of(t3.ew.begin(), t3.ew.end(), [](uint16_t x) { return x == 0; });
        check(all_clear && t3.status == m.q.status, "an invalid request leaves the pre-cleared tables");
    }

    /* ---------- gated quant: route_count early return, scales, codes ---------- */

    {
        // row 0: gate/up 9/512 in the class-0 written region (128 of the 256 mid columns), 0 elsewhere
        const uint16_t g9 = f2bf(9.0f / 512.0f);
        std::vector<uint16_t> gu(8 * 512, 0);
        for (int c = 0; c < 128; ++c) { gu[0 * 512 + c] = g9; gu[0 * 512 + 256 + c] = g9; }
        std::vector<uint8_t> codes(8 * 256, 0xDE);
        std::vector<float> scales(8 * 2, sent_scale());
        Miniature m = make_miniature();
        check(gated_quant(m.q, 7, 8, 4, m.shape, 0, gu.data(), codes.data(), scales.data(),
                          8, 256, false, 512, 256, 2),
              "quant runs on the valid request");
        check(scales[0 * 2 + 1] == 1.0f, "an all-zero 128 group takes scale exactly 1.0");
        for (int c = 0; c < 128; ++c) check(codes[0 * 256 + c] == 0x7E, "max-magnitude values encode 0x7E");
        for (int c = 128; c < 256; ++c) check(codes[0 * 256 + c] == 0x00, "zero values encode 0x00");
        // the scale reconstructs the bf16-rounded SiLU product: the double model's value, rounded to
        // the bf16 grid by the test's independent reference (the f32 chain's expf/product differences
        // are ~2^-23 relative, far from this value's bf16 rounding midpoint)
        double d9 = 9.0 / 512.0;
        double sil = d9 / (1.0 + std::exp(-d9));
        const double v9 = (double)ref_bf16((float)(sil * d9));
        check(std::fabs(448.0 * (double)scales[0 * 2 + 0] - v9) <= 1e-6 * v9,
              "the group scale reconstructs the bf16 SiLU product");
        for (int r = 1; r <= 4; ++r) {
            check(scales[r * 2 + 0] == 1.0f && scales[r * 2 + 1] == 1.0f, "zero rows take scale 1.0");
            for (int c = 0; c < 256; ++c) check(codes[r * 256 + c] == 0x00, "zero rows encode 0x00");
        }
        // rows 5..7 are past q.route_count: the early return leaves them untouched
        for (int r = 5; r < 8; ++r)
            for (int c = 0; c < 256; ++c) check(codes[r * 256 + c] == 0xDE, "past-route_count row codes untouched");
        for (int r = 5; r < 8; ++r)
            for (int g = 0; g < 2; ++g) check(scales[r * 2 + g] == sent_scale(), "past-route_count row scales untouched");
        // an invalid request touches no row at all
        codes.assign(8 * 256, 0xDE);
        scales.assign(8 * 2, sent_scale());
        check(!gated_quant(m.q, 6, 8, 4, m.shape, 0, gu.data(), codes.data(), scales.data(),
                           8, 256, false, 512, 256, 2),
              "quant refuses the stale-sequence request");
        bool none_touched = true;
        for (int r = 0; r < 8 && none_touched; ++r)
            for (int c = 0; c < 256; ++c)
                if (codes[r * 256 + c] != 0xDE) none_touched = false;
        check(none_touched, "the refused request leaves every code untouched");
        // a clean 448 x 448 row: the exact V = 200704, all codes 0x7E
        check(std::expf(-448.0f) == 0.0f, "premise: expf(-448) underflows to 0");
        std::vector<uint16_t> gu2(512, 0x43E0);  // bf16 448.0 (1.75 x 2^8)
        std::vector<uint8_t> codes2(256, 0xDE);
        std::vector<float> scales2(2, sent_scale());
        check(gated_quant(m.q, 7, 8, 4, m.shape, 0, gu2.data(), codes2.data(), scales2.data(),
                          1, 128, false, 512, 128, 1), "quant runs on the 448 row");
        for (int c = 0; c < 128; ++c) check(codes2[c] == 0x7E, "448 x 448 saturates every code to 0x7E");
        check(scales2[0] == 200704.0f * (1.0f / 448.0f), "the 448 row scale is the f32 expression");
        check(std::fabs(448.0 * (double)scales2[0] - 200704.0) <= 1e-6 * 200704.0, "the 448 row reconstructs");
    }
    {
        // ragged width n = 200: the group-1 lanes past 200 read nothing, store nothing
        std::vector<uint16_t> gu(2 * 400, 0);
        for (int c = 0; c < 128; ++c) { gu[c] = 0x43E0; gu[200 + c] = 0x43E0; }  // bf16 448
        for (int c = 328; c < 400; ++c) gu[c] = 0xBEEF;  // up[128..200): read, but the zero gate annihilates it
        for (int c = 400; c < 2 * 400; ++c) gu[c] = 0xBEEF;  // row 1: rows = 1, must never be read
        std::vector<uint8_t> codes(256, 0xDE);
        std::vector<float> scales(2, sent_scale());
        Miniature m = make_miniature();
        check(gated_quant(m.q, 7, 8, 4, m.shape, 0, gu.data(), codes.data(), scales.data(),
                          1, 200, false, 400, 256, 2), "quant runs at the ragged width");
        for (int c = 0; c < 128; ++c) check(codes[c] == 0x7E, "ragged: written region encodes 0x7E");
        // zero gate x negative up is +0 x -x = -0 (IEEE), which the E4M3 encode writes as 0x80
        // (moe_lane_quant.h:22: below the subnormal range it returns the sign bit alone)
        for (int c = 128; c < 200; ++c) check(codes[c] == 0x80, "ragged: zero-gate region encodes -0 as 0x80");
        for (int c = 200; c < 256; ++c) check(codes[c] == 0xDE, "ragged: nothing is stored past n");
        check(scales[1] == 1.0f, "ragged: the all-zero second group takes scale 1.0");
    }
    {
        // rotated quant: the Hadamard's sign pattern against the independent Sylvester reference
        std::vector<uint16_t> gu(2 * 128, 0);
        gu[5] = 0x43E0;         // gate 448 (bf16): silu(448) = 448 exactly
        gu[128 + 5] = 0x3B00;   // up 2^-9: the bf16-rounded product is exactly 0.875
        std::vector<uint8_t> codes(128, 0xDE);
        std::vector<float> scales(1, sent_scale());
        Miniature m = make_miniature();
        check(gated_quant(m.q, 7, 8, 4, m.shape, 0, gu.data(), codes.data(), scales.data(),
                          1, 128, true, 128, 128, 1), "rotated quant runs");
        float v[128];
        for (int i = 0; i < 128; ++i) v[i] = 0.0f;
        v[5] = 0.875f;
        const std::vector<double> H = naive_fwht(v);
        for (int i = 0; i < 128; ++i)
            check(codes[i] == (H[i] > 0 ? 0x7E : 0xFE), "rotated codes follow the Hadamard signs");
        check(std::fabs(448.0 * (double)scales[0] - 0.875) <= 1e-6 * 0.875, "rotated scale reconstructs 0.875");
    }

    /* ---------- OutputLane GEMM: mixed widths, row map, column remap, empty experts ---------- */

    {
        Miniature m = make_miniature();
        // token activations: token 0 all 1.0 (0x38), token 1 all 1.25 (0x3A); scale 1.0
        std::vector<uint8_t> aq(2 * 128);
        std::vector<float> as(2, 1.0f);
        std::fill(aq.begin(), aq.begin() + 128, 0x38);
        std::fill(aq.begin() + 128, aq.end(), 0x3A);
        std::vector<SlotTable> t0(2), t1(2);
        std::vector<uint8_t> c0, c1;
        std::vector<uint16_t> s0, s1;
        fill_w4(c0, s0, m.gu_n[0], m.gu_k[0], 0, 0x38, 0x38);
        fill_w4(c1, s1, m.gu_n[1], m.gu_k[1], 0, 0x38, 0x38);
        t0[0] = SlotTable{c0.data(), s0.data()};
        t1[0] = SlotTable{c1.data(), s1.data()};
        const uint16_t nine = f2bf(9.0f / 512.0f);         // token 0: 128 x 1.125 x 1.0 x 2^-13
        const uint16_t fortyfive = f2bf(45.0f / 2048.0f);  // token 1: 128 x 1.125 x 1.25 x 2^-13
        std::vector<uint16_t> out(8 * 512, 0x5A5A);
        output_lane_gemm(true, aq.data(), 128, as.data(), m.front.sorted.data(), m.front.off.data(),
                         4, t0, t1, m.gu_n[0], m.gu_k[0], m.gu_n[1], m.gu_k[1], 512, out.data(), 256, 4);
        // row 0 (slot 0, class 0, token 0): the 128-wide class writes its gate and up half at the
        // part_pitch offset; the class-1 columns of the shared plane stay untouched
        for (int c = 0; c < 128; ++c) {
            check(out[0 * 512 + c] == nine, "GU row 0 gate columns");
            check(out[0 * 512 + 256 + c] == nine, "GU row 0 up columns at part_pitch");
        }
        for (int c = 128; c < 256; ++c) check(out[0 * 512 + c] == 0x5A5A, "GU row 0: class-0 gate tail untouched");
        for (int c = 384; c < 512; ++c) check(out[0 * 512 + c] == 0x5A5A, "GU row 0: class-0 up tail untouched");
        for (int c = 0; c < 128; ++c) {
            check(out[1 * 512 + c] == fortyfive, "GU row 1 gate columns (token 1 activation)");
            check(out[1 * 512 + 256 + c] == fortyfive, "GU row 1 up columns");
        }
        // row 2 (slot 1, class 1, token 0): the wider class fills the whole 2*mid_w plane
        for (int c = 0; c < 512; ++c) check(out[2 * 512 + c] == nine, "GU row 2: class 1 width fills the plane");
        bool rows_untouched = std::all_of(out.begin() + 3 * 512, out.end(), [](uint16_t x) { return x == 0x5A5A; });
        check(rows_untouched, "GU rows 3..7 (no routes) untouched");
    }
    {
        // down: class 0 K = 128, class 1 K = 256 (the mixed widths), exact expected folds
        Miniature m = make_miniature();
        std::vector<uint8_t> aq(8 * 256, 0x00);
        std::vector<float> as(8 * 2, 1.0f);
        for (int c = 0; c < 128; ++c) aq[0 * 256 + c] = 0x38;  // rows 0, 1: one active 128 group
        for (int c = 0; c < 128; ++c) aq[1 * 256 + c] = 0x38;
        for (int c = 0; c < 256; ++c) aq[2 * 256 + c] = 0x38;  // row 2: both groups
        std::vector<SlotTable> t0(2), t1(2);
        std::vector<uint8_t> c0, c1;
        std::vector<uint16_t> s0, s1;
        fill_w4(c0, s0, m.dn_n[0], m.dn_k[0], 0, 0x38, 0x38);
        t0[0] = SlotTable{c0.data(), s0.data()};
        fill_w4(c1, s1, m.dn_n[1], m.dn_k[1], 0, 0x38, 0x39);  // class 1, chunk 0: 1.0 / 1.25 groups
        t1[0] = SlotTable{c1.data(), s1.data()};
        std::vector<uint16_t> out(8 * 128, 0x5A5A);
        output_lane_gemm(false, aq.data(), 256, as.data(), m.front.sorted.data(), m.front.off.data(),
                         4, t0, t1, m.dn_n[0], m.dn_k[0], m.dn_n[1], m.dn_k[1], 128, out.data(), 0, 4);
        const uint16_t k128 = f2bf(9.0f / 512.0f);      // one 128-K chunk, 1.0/1.0 groups
        const uint16_t k256 = f2bf(153.0f / 4096.0f);   // two 128-K chunks, 1.0/1.125 groups each
        for (int c = 0; c < 128; ++c) {
            check(out[0 * 128 + c] == k128, "down class 0 K=128 fold");
            check(out[1 * 128 + c] == k128, "down class 0 second row");
            check(out[2 * 128 + c] == k256, "down class 1 K=256 mixed-group fold");
        }
        bool rows_untouched = std::all_of(out.begin() + 3 * 128, out.end(), [](uint16_t x) { return x == 0x5A5A; });
        check(rows_untouched, "down rows 3..7 untouched");
        // a null table refuses the write (moe_lane_gemm.h:702)
        std::vector<SlotTable> tn0(2), tn1(2);
        std::vector<uint16_t> out2(8 * 128, 0x5A5A);
        output_lane_gemm(false, aq.data(), 256, as.data(), m.front.sorted.data(), m.front.off.data(),
                         4, tn0, tn1, 128, 128, 128, 128, 128, out2.data(), 0, 4);
        check(std::all_of(out2.begin(), out2.end(), [](uint16_t x) { return x == 0x5A5A; }),
              "null tables write nothing");
    }
    {
        // Packed-element pairing, pinned against a per-element double model. The uniform fills above
        // give every 64-K group the same level total under any byte order, so they cannot see a layout
        // slip; here the bytes and the activations both vary by position. The production form
        // (moe_lane_gemm.h:13-16, 118-121, 714-721; moew4_permute): element k = 8d + r of a packed
        // row sits in byte 4d + (r & 3), high nibble for r & 4 - not "pair (k, k+1) in byte k/2".
        const uint32_t N = 2, K = 128;
        std::vector<uint8_t> code(N * (K / 2));
        for (uint32_t n = 0; n < N; ++n)
            for (uint32_t j = 0; j < K / 2; ++j)
                code[n * (K / 2) + j] = (uint8_t)((j & 7u) | (((j >> 3) & 7u) << 4));
        std::vector<uint16_t> scale(N * (K / 128), 0x3838);  // both 64-K groups E4M3 1.0
        std::vector<uint8_t> aq(K);
        for (uint32_t k = 0; k < K; ++k) aq[k] = (uint8_t)(0x38u + 2u * (k & 1u));  // 1.0, 1.25, ...
        std::vector<float> as(1, 1.0f);
        const SlotTable tab{code.data(), scale.data()};
        std::vector<SlotTable> t0(1, tab), t1(1);
        const std::vector<int32_t> sorted(1, 0), off = {0, 1};  // one row, owned by the class-0 expert
        std::vector<uint16_t> out(N, 0x5A5A);
        output_lane_gemm(false, aq.data(), K, as.data(), sorted.data(), off.data(), 4, t0, t1, N, K, 0, 0,
                         N, out.data(), 0, 1);
        // Every term is a dyadic with a tiny mantissa, so the double sum and the oracle's f32 fold are
        // both exact and the compare is bit-strict.
        for (uint32_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                const uint8_t byte = code[n * (K / 2) + (((k >> 3) << 2) | (k & 3u))];
                const double w = (k & 4u) ? lvl_ref[(byte >> 4) & 7u] : lvl_ref[byte & 7u];
                acc += ((k & 1u) ? 1.25 : 1.0) * w * 0x1p-13;
            }
            check(out[n] == f2bf((float)acc), "packed-element pairing matches the per-element model");
        }
    }

    {
        // Production scale storage is N*K/64 bytes, or N*K/128 uint16 pairs
        // (moe_lane_gemm.h:748-749). Distinct row and chunk scales expose stride errors.
        constexpr uint32_t N = 3, K = 256;
        std::vector<uint8_t> code(N * K / 2, 0), aq(K, 0x38);
        std::vector<uint16_t> scales = {0x3838, 0x4040, 0x4040, 0x4848, 0x4848, 0x3838};
        std::vector<float> as(K / 128, 1.0f);
        std::vector<SlotTable> t0(1, SlotTable{code.data(), scales.data()}), t1(1);
        const int32_t sorted[] = {0}, off[] = {0, 1};
        uint16_t out[N] = {};
        output_lane_gemm(false, aq.data(), K, as.data(), sorted, off, 1,
                         t0, t1, N, K, 0, 0, N, out, 0, 1);
        // E4M3 0x38=1, 0x40=2, 0x48=4; W4 code zero=1.125.
        const float sums[] = {3.0f, 6.0f, 5.0f};
        for (uint32_t n = 0; n < N; ++n)
            check(out[n] == f2bf(128.0f * 1.125f * sums[n] * 0x1p-13f),
                  "scale table uses packed byte row stride");
    }

    /* ---------- token reduce: weighted and dropped routes, the no-route row ---------- */

    {
        Miniature m = make_miniature();
        std::vector<uint16_t> down(8 * 128, 0x5A5A);
        const uint16_t k128 = f2bf(9.0f / 512.0f), k256 = f2bf(153.0f / 4096.0f);
        for (int c = 0; c < 128; ++c) {
            down[0 * 128 + c] = k128;  // sorted row 0: token 0 slot 0
            down[1 * 128 + c] = k128;  // sorted row 1: token 1 slot 0
            down[2 * 128 + c] = k256;  // sorted row 2: token 0 slot 1 (the 0.5-weighted route)
        }
        std::vector<uint16_t> dst(2 * 128, 0x5A5A);
        reduce_tokens(down.data(), m.front.inv.data(), m.front.ew.data(), dst.data(), 2, 128, 4, 0);
        // token 0: 1.0 x 9/512 + 0.5 x 153/4096 = 297/8192; slots 2, 3 dropped, contribute nothing
        const uint16_t want0 = f2bf(297.0f / 8192.0f);
        const uint16_t want1 = f2bf(9.0f / 512.0f);
        for (int c = 0; c < 128; ++c) {
            check(dst[0 * 128 + c] == want0, "reduce token 0: two routes, one weighted, two dropped");
            check(dst[1 * 128 + c] == want1, "reduce token 1: the single present route");
        }
        // a token with no present route writes nothing
        std::vector<int32_t> inv_none(4, -1);
        std::vector<uint16_t> ew_none(4, 0x3F80), dn1(128, k128), d1(128, 0x5A5A);
        reduce_tokens(dn1.data(), inv_none.data(), ew_none.data(), d1.data(), 1, 128, 4, 0);
        check(std::all_of(d1.begin(), d1.end(), [](uint16_t x) { return x == 0x5A5A; }),
              "a route-less token leaves its row untouched");
        // the poison values replace the narrow (moe_lane_reduce.h:76)
        std::vector<int32_t> inv_one = {0, -1, -1, -1};
        std::vector<uint16_t> d2(128, 0x5A5A), d3(128, 0x5A5A);
        reduce_tokens(dn1.data(), inv_one.data(), ew_none.data(), d2.data(), 1, 128, 4, 1);
        reduce_tokens(dn1.data(), inv_one.data(), ew_none.data(), d3.data(), 1, 128, 4, 2);
        check(std::all_of(d2.begin(), d2.end(), [](uint16_t x) { return x == 0x447A; }), "poison 1 writes 0x447A");
        check(std::all_of(d3.begin(), d3.end(), [](uint16_t x) { return x == 0x0000; }), "poison 2 writes 0");
    }

    {
        // Unit weights isolate slot-order f32 addition. At 2^24 the +1 tail
        // rounds away before cancellation; reversing slots retains that tail.
        const uint16_t down[] = {f2bf(0x1p24f), f2bf(1.0f), f2bf(-0x1p24f)};
        const int32_t inv[] = {0, 1, 2};
        const uint16_t ew[] = {f2bf(1.0f), f2bf(1.0f), f2bf(1.0f)};
        uint16_t dst = 0x5A5A;
        reduce_tokens(down, inv, ew, &dst, 1, 1, 3, 0);
        check(dst == f2bf(0.0f), "reduce accumulates in slot order before one narrow");
    }

    /* ---------- combine: helper order, the 65520 threshold ---------- */

    {
        std::vector<uint16_t> a(8, 0), b(8, 0), c3(8, 0);
        // every summand below is bf16-exact, so the f32 sum is the written value (a summand like
        // 24544 would silently round to 24576 and move the point off the boundary under test)
        a[0] = f2bf(9.0f / 256.0f); b[0] = f2bf(9.0f / 256.0f);          // 9/256 + 9/256 = 9/128
        a[1] = f2bf(32768.0f); b[1] = f2bf(32768.0f);                    // 32768 + 32768 = 65536
        a[2] = f2bf(4320.0f); b[2] = f2bf(61184.0f);                     // 4320 + 61184 = 65504
        a[3] = f2bf(63232.0f); b[3] = f2bf(2288.0f);                     // 63232 + 2288 = 65520
        a[4] = f2bf(-63232.0f); b[4] = f2bf(-2288.0f);                   // -63232 + -2288 = -65520
        check(bf2f(f2bf(4320.0f)) == 4320.0f && bf2f(f2bf(61184.0f)) == 61184.0f &&
                  bf2f(f2bf(63232.0f)) == 63232.0f && bf2f(f2bf(2288.0f)) == 2288.0f,
              "the boundary summands are bf16-exact");
        a[5] = f2bf(16384.0f); b[5] = f2bf(-16384.0f); c3[5] = f2bf(0x1p-24f);  // (16384 - 16384) + 2^-24
        a[6] = f2bf(0.125f); b[6] = f2bf(1.0f); c3[6] = f2bf(0.5f);      // three helpers, 1/8 + 1 + 1/2 = 13/8
        a[7] = f2bf(1.0f); b[7] = f2bf(0.25f);                           // helper 0 excluded: 0 + 1/4
        const uint16_t* src2[2] = {a.data(), b.data()};
        const uint16_t* src3[3] = {a.data(), b.data(), c3.data()};
        std::vector<uint16_t> out(8, 0x5A5A);
        check(combine_row(src3, 3, 0b111, out.data(), 8), "the 65520/65536 columns flag overflow");
        bool ov = false;
        check(out[0] == f32_to_fp16_rn(9.0f / 128.0f, &ov) && !ov, "9/128 sums without overflow");
        check(out[1] == 0x7C00, "65536 writes fp16 inf");
        check(out[2] == 0x7BFF, "65504 stays the largest finite fp16");
        check(out[3] == 0x7C00, "65520, the threshold itself, writes inf");
        check(out[4] == 0xFC00, "-65520, the threshold itself, writes -inf");
        check(out[5] == 0x0001, "helper-order left sum keeps the 2^-24 tail (any other fold drops it)");
        check(out[6] == f32_to_fp16_rn(13.0f / 8.0f, &ov), "three helpers sum in order");
        check(out[7] == f32_to_fp16_rn(1.25f, &ov), "mask 0b111: 1.0 + 0.25");
        // masks: helper 1 and 2 out
        std::vector<uint16_t> out2(8, 0x5A5A);
        check(!combine_row(src3, 3, 0b101, out2.data(), 8), "mask 0b101 does not overflow");
        // mask 0b101 drops helper 1, so the 16384 cancellation never happens and the f32 sum
        // 16384 + 2^-24 keeps 16384 (the tail is dropped) - the mirror of column 5 above
        check(out2[5] == f32_to_fp16_rn(16384.0f, &ov), "mask 0b101: without the cancellation the tail drops");
        check(out2[6] == f32_to_fp16_rn(5.0f / 8.0f, &ov), "mask 0b101: helper 1 masked out (1/8 + 1/2)");
        // helper 0 excluded entirely: the sum starts at 0, not at helper 0's row
        std::vector<uint16_t> out3(8, 0x5A5A);
        check(!combine_row(src2, 2, 0b10, out3.data(), 8), "helper-0-excluded combine");
        check(out3[7] == f32_to_fp16_rn(0.25f, &ov), "helper 0's row contributes nothing when masked out");
        check(out3[0] == f32_to_fp16_rn(9.0f / 256.0f, &ov), "helper 1's row alone");
        // the threshold itself, alone in the row (the 65536 column above would flag either way):
        // |v| >= 65520 flags (combine_f16.h:56, 64), so exactly 65520 must flag and 65504 must not
        {
            const std::vector<uint16_t> t1(1, f2bf(63232.0f)), t2(1, f2bf(2288.0f));
            const uint16_t* st[2] = {t1.data(), t2.data()};
            std::vector<uint16_t> o1(1, 0x5A5A);
            check(combine_row(st, 2, 0b11, o1.data(), 1), "exactly 65520 flags: the threshold is >=");
            const std::vector<uint16_t> u1(1, f2bf(4320.0f)), u2(1, f2bf(61184.0f));
            const uint16_t* su[2] = {u1.data(), u2.data()};
            std::vector<uint16_t> o2(1, 0x5A5A);
            check(!combine_row(su, 2, 0b11, o2.data(), 1), "exactly 65504 does not flag");
        }
    }

    /* ---------- the chain end to end on the miniature ---------- */

    {
        Miniature m = make_miniature();
        // 1. gate/up GEMM over the token activations: level 7 (22.0) weights, activation 448 (0x7E),
        //    so the chain stays in the fp16 normal range at the combine
        std::vector<uint8_t> aq(2 * 128, 0x7E);
        std::vector<float> as(2, 1.0f);
        std::vector<SlotTable> t0(2), t1(2);
        std::vector<uint8_t> c0, c1;
        std::vector<uint16_t> s0, s1;
        fill_w4(c0, s0, m.gu_n[0], m.gu_k[0], 7, 0x38, 0x38);
        fill_w4(c1, s1, m.gu_n[1], m.gu_k[1], 7, 0x38, 0x38);
        t0[0] = SlotTable{c0.data(), s0.data()};
        t1[0] = SlotTable{c1.data(), s1.data()};
        std::vector<uint16_t> gu(8 * 512, 0);
        output_lane_gemm(true, aq.data(), 128, as.data(), m.front.sorted.data(), m.front.off.data(),
                         4, t0, t1, m.gu_n[0], m.gu_k[0], m.gu_n[1], m.gu_k[1], 512, gu.data(), 256, 4);
        // 128 x 448 x 22.0 x 2^-13 per 64-K group, two groups: 154 exactly
        const uint16_t gu154 = f2bf(154.0f);
        check(gu[0 * 512 + 0] == gu154 && gu[1 * 512 + 0] == gu154 && gu[2 * 512 + 0] == gu154 &&
                    gu[2 * 512 + 511] == gu154,
              "chain: the GEMM wrote the three owned rows");
        // 2. gated quant at the request's route count
        std::vector<uint8_t> mid(8 * 256, 0xDE);
        std::vector<float> mids(8 * 2, sent_scale());
        check(gated_quant(m.q, 7, 8, 4, m.shape, 0, gu.data(), mid.data(), mids.data(),
                          8, 256, false, 512, 256, 2), "chain: the quant ran");
        check(mids[5 * 2 + 0] == sent_scale() && mids[7 * 2 + 1] == sent_scale(),
              "chain: rows past route_count stay out of the mid plane");
        // 3. down GEMM over the quantised mid plane
        std::vector<SlotTable> d0(2), d1(2);
        std::vector<uint8_t> dc0, dc1;
        std::vector<uint16_t> ds0, ds1;
        fill_w4(dc0, ds0, m.dn_n[0], m.dn_k[0], 7, 0x38, 0x38);
        fill_w4(dc1, ds1, m.dn_n[1], m.dn_k[1], 7, 0x38, 0x38);
        d0[0] = SlotTable{dc0.data(), ds0.data()};
        d1[0] = SlotTable{dc1.data(), ds1.data()};
        std::vector<uint16_t> down(8 * 128, 0x5A5A);
        output_lane_gemm(false, mid.data(), 256, mids.data(), m.front.sorted.data(), m.front.off.data(),
                         4, d0, d1, m.dn_n[0], m.dn_k[0], m.dn_n[1], m.dn_k[1], 128, down.data(), 0, 4);
        check(down[3 * 128 + 0] == 0x5A5A && down[7 * 128 + 0] == 0x5A5A,
              "chain: the down GEMM skips the route-less rows");
        check(down[0 * 128 + 0] != 0x5A5A && down[1 * 128 + 0] != 0x5A5A && down[2 * 128 + 0] != 0x5A5A,
              "chain: the down GEMM wrote the three owned rows");
        // 4. token reduce through the inverse map, 5. helper combine of the reduced row
        std::vector<uint16_t> tok(2 * 128, 0x5A5A);
        reduce_tokens(down.data(), m.front.inv.data(), m.front.ew.data(), tok.data(), 2, 128, 4, 0);
        const uint16_t* src[1] = {tok.data()};
        std::vector<uint16_t> comb(128, 0x5A5A);
        check(!combine_row(src, 1, 0b01, comb.data(), 128), "chain: the result does not flag overflow");
        check(comb[0] != 0x5A5A, "chain: the combine wrote the row");
        // structural model in double: one 128-K chunk of level-7 weights is 2 x 64 x 448 x 22.0 x
        // 2^-13 = 154, folded under the quant scale sc; class 0 is one chunk, class 1 two
        const double sc0 = mids[0 * 2 + 0];
        const double s20 = mids[2 * 2 + 0], s21 = mids[2 * 2 + 1];
        const double model_row0 = 154.0 * sc0;
        const double model_row2 = 154.0 * s20 + 154.0 * s21;
        const double want0 = model_row0 + 0.5 * model_row2;
        // comb[0] is the combine's fp16 output (not the reduce's bf16): decode it as fp16. The
        // model's 154-per-chunk is the pre-narrow value, so the gap is the down GEMM's and the
        // reduce's bf16 narrows (each <= half a bf16 ulp) plus the fp16 narrow.
        double got0 = 0;
        {
            _Float16 h;
            std::memcpy(&h, &comb[0], 2);
            got0 = (double)(float)h;
        }
        check(std::fabs(got0 - want0) <= 0.02 * std::fabs(want0) + 1e-30,
              "chain: the combined token 0 matches the double model within the bf16/fp16 narrows");
    }

    std::printf("h08_lane_oracle_test: ok (%d checks)\n", g_checks);
    return 0;
}
