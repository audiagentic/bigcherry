// H08 host oracle: the legacy lane quant + reduce chain in scalar host code, for the OutputLane W4
// prefill form. A pure reference for what the helper's lane kernels compute on a miniature case, so
// a card-free test can pin the semantics and a later L3 run can compare the real kernels against it.
// Header-only, C++17, standard headers only: no HIP, no worker, no server, no radiance headers.
// (Same disposition as the component's own host reference, engines/radiance/components/moe-remote/
// moe_fp8_ref.h:1-8: "this is the reference, not a fast path".)
//
// Chain mirrored (all line numbers are the production sources on this branch):
//
//   route front end   lane_route_count / _prefix / _scatter (engines/radiance/components/moe-remote/
//                     moe_lane_front.h:147-214) + lane_route_inverse (moe_lane_reduce.h:9-14):
//                     which request routes this lane owns, their expert order, weights, inverse.
//   gate/up GEMM      lane_moe_rows_w4_outputlane<true, 8> (moe_lane_gemm.h:685-832), W4NL64 weights
//                     over the E4M3 token activation, mixed per-class N/K, bf16 output row of width
//                     2*mid_w with the up half at part_pitch.
//   gated quant       lane_gated_quant<ROT> (moe_lane_quant.h:76-115): bf16-rounded SiLU product,
//                     optional 128-wide Hadamard, per-128 absmax scale, packed E4M3 codes.
//   down GEMM         lane_moe_rows_w4_outputlane<false, 8> (moe_lane_gemm.h:685-832) over the
//                     quantised mid plane, mixed per-class K (the two TP halves differ).
//   token reduce      lane_reduce_tokens (moe_lane_reduce.h:46-87): router-weighted sum of the
//                     present routes, slot order, f32 accumulate, one bf16 narrow.
//   helper combine    combine_row_f16 (combine_f16.h:41-69): f32 sum of the present helper rows,
//                     fp16 out, overflow flag at |v| >= 65520.
//
// Precision notes (what "mirrors" means here):
//   * Every conversion (bf16/fp16/E4M3 in both directions) is the production expression, bit-for-bit;
//     both are integer arithmetic in the kernel.
//   * The W4 levels (moe_lane_gemm.h:32-33) and the E4M3 decodes (moe_lane_gemm.h:20-24) are all
//     exactly representable in fp16, and the OutputLane kernel converts both sides to fp16 before the
//     dot (moe_lane_gemm.h:717-720, 768-771), so the oracle runs the dot in f32 on those exact values.
//     The dot2 association (moe_lane_gemm.h:722-729) is defined as: the two exact fp16 products are
//     summed first (one f32 round), then added to the running sum (one f32 round). The kernel itself
//     only claims its group-fold operation order, not ALU-internal equivalence
//     (moe_lane_gemm.h:679-682).
//   * No transcendental except the SiLU expf (moe_lane_quant.h:95): the oracle uses the host expf.
//     The device expf can differ by the last f32 ulp; the result is bf16-rounded immediately after
//     (moe_lane_quant.h:96), which often absorbs small differences; values near a bf16 rounding midpoint can still differ.
//   * `#pragma clang fp contract(off) reassociate(off)` (moe_lane_gemm.h:690-691): the oracle keeps
//     every multiply and add in a named step; compile with -ffp-contract=off and without fast-math.

#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <cerrno>
#include <vector>

namespace h08_lane_oracle {

/* ---------- scalar conversions, each the production expression ---------- */

inline float bits_to_f32(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t f32_to_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// bf16 -> f32, exact. lane_bf2f, moe_lane_quant.h:61.
inline float bf2f(uint16_t h) { return bits_to_f32((uint32_t)h << 16); }

// f32 -> bf16, round-to-nearest-even. lane_f2bf, moe_lane_quant.h:62-65; the same expression narrows
// the reduce (moe_lane_reduce.h:74-76) and the OutputLane GEMM (moe_lane_gemm.h:826-828).
inline uint16_t f2bf(float f) {
    const uint32_t u = f32_to_bits(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// The W4NL64 level decode the lane kernels use for the weight-scale bytes: 4-bit exponent field, no
// NaN (code 0x7F decodes to 480), subnormal m * 2^-9. gemv_e4m3, moe_lane_gemm.h:20-24.
inline float w4_scale_decode(uint8_t v) {
    const uint32_t s = v >> 7, e = (v >> 3) & 15u, m = v & 7u;
    float f = e ? bits_to_f32(((e + 120u) << 23) | (m << 20)) : (float)m * 0x1p-9f;
    return s ? -f : f;
}

// OCP E4M3FN encode, round-to-nearest-even, saturating nothing (the caller clamps): the software
// form of the gfx12 pack instruction, lane_f32_to_e4m3, moe_lane_quant.h:14-39.
inline uint8_t e4m3_encode(float f) {
    const uint32_t u = f32_to_bits(f);
    const uint32_t s = (u >> 24) & 0x80u;
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return (uint8_t)(s | 0x7fu);
    if (a >= 0x43e00000u) return (uint8_t)(s | 0x7eu);  // >= 448
    const int e = (int)(a >> 23) - 127;
    uint32_t m = a & 0x7fffffu;
    if (e < -10) return (uint8_t)s;
    if (e < -6) {  // subnormal code
        const uint32_t sh = (uint32_t)(-6 - e + 20);
        m |= 0x800000u;
        const uint32_t lo = m & ((1u << sh) - 1u);
        uint32_t q = m >> sh;
        const uint32_t half = 1u << (sh - 1u);
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return (uint8_t)(s | q);
    }
    uint32_t q = m >> 20;
    const uint32_t lo = m & 0xfffffu;
    if (lo > 0x80000u || (lo == 0x80000u && (q & 1u))) ++q;
    int ee = e + 7;
    if (q == 0x8u) { q = 0; ++ee; }
    if (ee > 15 || (ee == 15 && q >= 7u)) return (uint8_t)(s | 0x7eu);
    return (uint8_t)(s | ((uint32_t)ee << 3) | q);
}

// f32 -> fp16, round-to-nearest-even, *overflow set when the finite value is past fp16 range; a NaN
// becomes the canonical 0x7E00. combine_f32_f16_rn, combine_f16.h:12-28.
inline uint16_t f32_to_fp16_rn(float f, bool* overflow) {
    const uint32_t u = f32_to_bits(f);
    const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    const uint32_t a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return (uint16_t)(sign | (a > 0x7f800000u ? 0x7e00u : 0x7c00u));
    if (a >= 0x477ff000u) { *overflow = true; return (uint16_t)(sign | 0x7c00u); }  // rounds past 65504
    if (a < 0x38800000u) {  // fp16 subnormal or zero
        if (a < 0x33000000u) return sign;  // below half the smallest subnormal
        const uint32_t m = (a & 0x7fffffu) | 0x800000u;
        const uint32_t shift = 126u - (a >> 23);
        const uint32_t r = m >> shift, rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1u);
        return (uint16_t)(sign | (r + (rem > half || (rem == half && (r & 1u)))));
    }
    uint32_t v = a - 0x38000000u;  // rebias exponent 127 -> 15
    v += 0xfffu + ((v >> 13) & 1u);
    return (uint16_t)(sign | (v >> 13));
}

// The W4NL64 level table (the 16 4-bit codes), kGemvW4nl, moe_lane_gemm.h:32-33. Each value is
// exactly representable in fp16, which the OutputLane kernel relies on (moe_lane_gemm.h:717-720).
inline const float* w4nl_table() {
    static const float t[16] = { 1.125f, 3.25f, 5.5f, 8.0f, 11.0f, 14.0f, 18.0f, 22.0f,
                                 -1.125f, -3.25f, -5.5f, -8.0f, -11.0f, -14.0f, -18.0f, -22.0f };
    return t;
}

// The 128-wide unnormalised fast Walsh-Hadamard the rotated quant runs before its absmax,
// r4d_fwht_wave<128> (pinned Radiance source libr4d/r4d_fwht.h:36-56, applied at moe_lane_quant.h:99):
// one wave a 128 group, four consecutive values a lane. Strides 1,2 stay in a lane (r4d_fwht.h:40-49);
// 4,8,16,32,64 cross lanes (r4d_fwht_xstage masks 1,2,4,8,16 times VPL=4, r4d_fwht.h:50-55). At every
// stride the butterfly keeps (low + high) at the low index and (low - high) at the high one
// (r4d_fwht.h:14, 29, 46). Written as a 128-array over strides, which is the same pairing at every
// stride: for stride h the pairs are (i, i+h) with the h-bit of i clear.
inline void fwht128(float* v) {
    for (uint32_t h = 1u; h < 128u; h <<= 1u)
        for (uint32_t i = 0u; i < 128u; ++i)
            if ((i & h) == 0u) {
                const float a = v[i], b = v[i + h];
                v[i] = a + b;
                v[i + h] = a + (-b);  // negation is exact; the high index keeps low - high
            }
}

/* ---------- minimal typed request metadata (no IPC) ---------- */

// The model shape the lane kernels take, LaneShape, moe_lane_common.h:30-34.
struct Shape {
    uint32_t hidden = 0, top_k = 0, act_group = 0, experts = 0;
    uint32_t world = 0, slots = 0;
};

// The v26 request fields the lane kernels read, Request, moe_remote_shm.h:488-493 (the shared-memory
// struct itself is deliberately not included: the oracle needs no IPC). `status` is what the front
// end faults into (moe_lane_front.h:165).
struct Request {
    int32_t status = 0;
    uint32_t sequence = 0, layer = 0, slot = 0, world = 0;
    uint32_t rows = 0, hidden = 0, route_count = 0;
    uint32_t activation_stride = 0, activation_q_stride = 0, activation_s_stride = 0;
};

// One entry of the request's route array, Route, moe_remote_shm.h:83-88.
struct Route {
    int32_t token = -1, expert = -1;
    uint16_t weight_bf16 = 0, slot = 0;
};

// slot_consumer / consumer_of, moe_remote_shm.h:54-55.
inline constexpr uint32_t slot_consumer(uint32_t slot, uint32_t world) {
    return world == 1u ? 0u : slot % world;
}
inline constexpr uint32_t consumer_of(uint32_t layer, uint32_t world) {
    return world > 1u ? layer % world : 0u;
}

// lane_request_valid, moe_lane_common.h:57-71, with request_lane_identity_valid inlined
// (moe_remote_shm.h:980-985). `lane_slot` is the lane's own slot (the kernel's `rank` argument).
inline bool request_valid(const Request& q, uint32_t sequence, uint32_t max_rows, uint32_t layers,
                          const Shape& shape, uint32_t lane_slot) {
    return q.sequence == sequence &&
           shape.world != 0u && q.world == shape.world && q.slot == lane_slot &&
           q.slot < shape.slots && slot_consumer(q.slot, q.world) == consumer_of(q.layer, q.world) &&
           q.layer < layers && q.rows > 0u && q.rows <= max_rows &&
           q.hidden == shape.hidden && q.route_count > 0u &&
           q.route_count <= q.rows * shape.top_k &&
           q.activation_stride == shape.hidden * (uint32_t)sizeof(uint16_t) &&
           q.activation_q_stride == shape.hidden &&
           q.activation_s_stride == (shape.hidden / shape.act_group) * (uint32_t)sizeof(float);
}

/* ---------- route front end: count, prefix, scatter, inverse ---------- */

// The request routes' ownership tables as the lane kernels see them (moe_remote_gpu.h:731, 739-746
// pre-clear counts, ew, sorted and inv; flat is never cleared, because every reader checks the route
// count before the flat index and lane_route_count writes all flat slots below it; the oracle
// reproduces the cleared values by value and initialises flat to the same "dropped" marker).
struct RouteTables {
    std::vector<int32_t> flat;   // [rows*top_k], -1 for a dropped route
    std::vector<int32_t> off;    // [experts+1], expert-slot row ranges
    std::vector<int32_t> sorted; // [owned], flat slot per routed row
    std::vector<int32_t> inv;    // [rows*top_k], -1 for a slot this lane did not compute
    std::vector<uint16_t> ew;    // [rows*top_k], the bf16 router weight per flat slot
    int32_t status = 0;
};

// lane_route_count (moe_lane_front.h:154-171) + lane_route_prefix (:177-197) +
// lane_route_scatter (:199-214) + lane_route_inverse (moe_lane_reduce.h:9-14).
// (sequence, max_rows, layers, lane_slot) are the lane runner's context the kernels validate the
// request against (moe_lane_front.h:154-155, 206-207); an invalid request leaves every table at its
// pre-cleared value (moe_remote_gpu.h:741-746) and nothing else.
// `expert_slot[e]` is this layer's runtime expert-slot table (moe_lane_front.h:162); a value >=
// `experts` means the expert is not served from this lane. Scatter order within one expert's run is
// the deterministic ascending request index: the fused front end places a route at "the number of
// earlier routes with the same slot" (moe_lane_front.h:221-222) and the non-fused atomic cursor's
// arbitrary order is result-equivalent, because "a route's output does not depend on its place and
// the reduce reads through the inverse, so the result is the same" (moe_lane_front.h:223-224).
inline RouteTables route_front(const Request& q, const std::vector<Route>& routes,
                               const std::vector<uint16_t>& expert_slot, uint32_t experts,
                               const Shape& shape, uint32_t sequence, uint32_t max_rows,
                               uint32_t layers, uint32_t lane_slot) {
    RouteTables t;
    const uint32_t cap = q.rows * shape.top_k;
    t.flat.assign(cap, -1);
    t.inv.assign(cap, -1);
    t.ew.assign(cap, 0);
    t.off.assign(experts + 1u, 0);
    t.status = q.status;
    if (!request_valid(q, sequence, max_rows, layers, shape, lane_slot)) return t;

    std::vector<uint32_t> counts(experts, 0);
    for (uint32_t i = 0u; i < cap; ++i) {
        if (i >= q.route_count) continue;  // moe_lane_front.h:155
        const Route& r = routes[i];
        if (r.token < 0 || (uint32_t)r.token >= q.rows || r.expert < 0 ||
            r.expert >= (int32_t)experts || r.slot >= shape.top_k) {
            t.flat[i] = -1;  // moe_lane_front.h:157-160: an invalid route is dropped
            continue;
        }
        const uint16_t es = expert_slot[(size_t)q.layer * experts + (uint32_t)r.expert];  // :162
        if (es >= experts) {  // :163-166
            t.flat[i] = -1;
            t.status = -EINVAL;
            continue;
        }
        const uint32_t f = (uint32_t)r.token * shape.top_k + r.slot;  // :168
        t.flat[i] = (int32_t)f;
        t.ew[f] = r.weight_bf16;  // :170
        ++counts[es];             // :171
    }
    uint32_t acc = 0;
    for (uint32_t e = 0u; e < experts; ++e) {  // exclusive prefix, moe_lane_front.h:177-197
        t.off[e] = (int32_t)acc;
        acc += counts[e];
    }
    t.off[experts] = (int32_t)acc;

    std::vector<uint32_t> cursor(experts);
    for (uint32_t e = 0u; e < experts; ++e) cursor[e] = (uint32_t)t.off[e];  // moe_lane_front.h:194
    t.sorted.assign(acc, -1);
    for (uint32_t i = 0u; i < cap; ++i) {  // moe_lane_front.h:206-214
        if (i >= q.route_count || t.flat[i] < 0) continue;
        const uint32_t es = expert_slot[(size_t)q.layer * experts + (uint32_t)routes[i].expert];
        if (es >= experts) continue;
        const uint32_t pos = cursor[es]++;
        t.sorted[pos] = t.flat[i];
    }
    for (uint32_t i = 0u; i < acc; ++i) {  // moe_lane_reduce.h:9-14
        const int32_t f = t.sorted[i];
        if (f >= 0 && (uint32_t)f < cap) t.inv[f] = (int32_t)i;
    }
    return t;
}

/* ---------- the chain stages ---------- */

// lane_gated_quant (moe_lane_quant.h:76-115) for one row group, scalar. The gu row is the GEMM's
// [gate 0..n-1 | up 0..n-1] bf16 pair (launched with gu_stride = 2*mid_w, moe_remote_gpu.h:1065-1072);
// the mid plane is n E4M3 codes and n/128 f32 scales a row. `rows` is the request's route capacity
// (the kernel's grid, dim3(routes), moe_remote_gpu.h:1062). Returns false when the request itself is
// invalid: then the whole grid returns at once (moe_lane_quant.h:81) and no row is touched.
inline bool gated_quant(const Request& q, uint32_t sequence, uint32_t max_rows, uint32_t layers,
                        const Shape& shape, uint32_t lane_slot,
                        const uint16_t* gu, uint8_t* codes, float* scales,
                        uint32_t rows, uint32_t n, bool rot,
                        uint32_t gu_stride, uint32_t q_stride, uint32_t s_stride) {
    if (!request_valid(q, sequence, max_rows, layers, shape, lane_slot)) return false;
    for (uint32_t row = 0u; row < rows; ++row) {
        if (row >= q.route_count) continue;  // moe_lane_quant.h:81: a block past the route count returns
        const uint16_t* gr = gu + (size_t)row * gu_stride;
        for (uint32_t kb = 0u; kb * 128u < n; ++kb) {
            std::vector<float> v(128u, 0.0f);  // moe_lane_quant.h:87: a lane past n keeps zeros
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t c0 = kb * 128u + lane * 4u;  // moe_lane_quant.h:86
                if (c0 >= n) continue;                      // :88
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float g = bf2f(gr[c0 + j]);                 // :94
                    const float a = g / (1.0f + std::expf(-g));       // :95 SiLU, host expf (see header note)
                    const float u = bf2f(gr[n + c0 + j]);             // :91
                    v[lane * 4u + j] = bf2f(f2bf(a * u));             // :96 bf16-rounded product
                }
            }
            if (rot) fwht128(v.data());  // moe_lane_quant.h:99
            float m = 0.0f;
            for (uint32_t i = 0u; i < 128u; ++i) m = std::fmaxf(m, std::fabsf(v[i]));  // :100-101 wave max
            const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;  // :102, q8_top<false> = 448 (libr4d/r4d_q8.h:18-20)
            scales[(size_t)row * s_stride + kb] = sc;                // :103
            const float inv = 1.0f / sc;                             // :104
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t c0 = kb * 128u + lane * 4u;
                if (c0 >= n) continue;  // moe_lane_quant.h:113
                for (uint32_t j = 0u; j < 4u; ++j) {
                    float t = v[lane * 4u + j] * inv;               // :107
                    t = std::fminf(std::fmaxf(t, -448.0f), 448.0f); // :107 clamp (libr4d/r4d_q8.h:35-38)
                    codes[(size_t)row * q_stride + c0 + j] = e4m3_encode(t);  // :107
                }
            }
        }
    }
    return true;
}

// One OutputLane expert table: the relayout's packed W4NL64 row (a K/2-byte code row, byte b holds
// element b and b+4, moe_lane_gemm.h:13-16, 715) and one E4M3 scale byte per (row, 64 of K),
// moe_lane_gemm.h:748-749.
struct SlotTable {
    const uint8_t* code = nullptr;    // [N * K / 2]
    const uint16_t* scale = nullptr;  // [N * K / 128] packed pairs of E4M3 scale bytes
};

// One packed weight element (the relayout's moew4_permute form): in each dword, byte b holds element
// 8d+b in its low nibble and element 8d+b+4 in its high nibble (moe_lane_gemm.h:13-16, 118-121,
// 714-721). So element k = 8d+r sits at row byte 4d + (r & 3), in the high nibble for r & 4.
inline float w4nl_element(const uint8_t* wrow, uint32_t k) {
    const uint8_t byte = wrow[((k >> 3u) << 2u) | (k & 3u)];
    return w4nl_table()[(k & 4u) ? (byte >> 4) : (byte & 0xFu)];
}

// One v_dot2_f32_f16 (moe_lane_gemm.h:722-729): the two fp16-exact products, one f32 round (see the
// header's precision note), for elements k, k+1. Activation E4M3 codes aq[arow, k..k+1]
// (moe_lane_gemm.h:768-771); the weight pair's packed elements (moe_lane_gemm.h:714-721).
inline float dot2(const uint8_t* arow, const uint8_t* wrow, uint32_t k) {
    const float a0 = w4_scale_decode(arow[k]);
    const float a1 = w4_scale_decode(arow[k + 1u]);
    const float p0 = a0 * w4nl_element(wrow, k);
    const float p1 = a1 * w4nl_element(wrow, k + 1u);
    return p0 + p1;
}

// lane_moe_rows_w4_outputlane<TOKEN, RB=8> (moe_lane_gemm.h:685-832), scalar: one thread owns one
// output column and the arithmetic has no cross-lane step and no final reduction
// (moe_lane_gemm.h:681), so the oracle walks experts, rows and columns directly. `t0`/`t1` are the
// two parity classes' tables, [class][table entry ix], as the kernel takes code0/1 and scale0/1
// (moe_lane_gemm.h:700-701); N/K per class are n0/k0 and n1/k1 (moe_lane_gemm.h:697). The kernel's
// RB=8 row batching changes only staging, not the per-(row, column) fold.
inline void output_lane_gemm(bool token, const uint8_t* aq, uint32_t a_stride, const float* ascales,
                             const int32_t* sorted, const int32_t* off, uint32_t top_k,
                             const std::vector<SlotTable>& t0, const std::vector<SlotTable>& t1,
                             uint32_t n0, uint32_t k0, uint32_t n1, uint32_t k1,
                             uint32_t out_stride, uint16_t* out, uint32_t part_pitch,
                             uint32_t experts) {
    for (uint32_t e = 0u; e < experts; ++e) {
        const uint32_t rs = (uint32_t)off[e], re = (uint32_t)off[e + 1];
        if (rs >= re) continue;  // moe_lane_gemm.h:694-695: an expert with no rows writes nothing
        const uint32_t cls = e & 1u, ix = e >> 1;  // :696
        const uint32_t N = cls ? n1 : n0, K = cls ? k1 : k0;  // :697
        const SlotTable& tab = (cls ? t1 : t0)[ix];  // :700-701
        if (!tab.code || !tab.scale) continue;  // :702
        for (uint32_t r = rs; r < re; ++r) {
            const uint32_t arow = token ? (uint32_t)sorted[r] / top_k : r;  // :732
            const uint8_t* arowp = aq + (size_t)arow * a_stride;
            const float* asrow = ascales + (size_t)arow * (a_stride / 128u);
            for (uint32_t n = 0u; n < N; ++n) {  // :698: one thread one output column
                float acc = 0.0f;
                for (uint32_t kc = 0u; kc < K; kc += 128u) {  // :783
                    const uint16_t ws = tab.scale[(size_t)n * (K / 128u) + kc / 128u];  // :748-749
                    const float ws0 = w4_scale_decode((uint8_t)(ws & 0xFFu)) * 0x1p-13f;  // :785
                    const float ws1 = w4_scale_decode((uint8_t)(ws >> 8u)) * 0x1p-13f;    // :786
                    const float act_scale = asrow[kc / 128u];  // :758
                    const uint8_t* wrow = tab.code + (size_t)n * (K / 2u);
                    float first_weighted = 0.0f;
                    for (uint32_t group = 0u; group < 2u; ++group) {  // :790, two 64-K groups
                        float raw = 0.0f;
                        for (uint32_t pair = 0u; pair < 4u; ++pair) {  // :793, four 16-element pairs
                            const uint32_t base = kc + group * 64u + pair * 16u;
                            float s = 0.0f;
                            for (uint32_t i = 0u; i < 4u; ++i)  // :795-800 dot8, four dot2s
                                s = s + dot2(arowp, wrow, base + 2u * i);
                            const float lo = s;
                            s = 0.0f;
                            for (uint32_t i = 0u; i < 4u; ++i)  // the second half of the 16
                                s = s + dot2(arowp, wrow, base + 8u + 2u * i);
                            const float hi = s;
                            const float partial = lo + hi;  // :802
                            raw = pair == 0u ? partial : raw + partial;  // :803-804
                        }
                        if (group == 0u) {
                            first_weighted = raw * ws0;  // :810
                        } else {
                            const float second_weighted = raw * ws1;  // :812
                            const float folded = first_weighted + second_weighted;  // :813
                            acc = acc + folded * act_scale;  // :814
                        }
                    }
                }
                const uint32_t col = token && part_pitch && n >= N / 2u ? n - N / 2u + part_pitch : n;  // :822
                out[(size_t)r * out_stride + col] = f2bf(acc);  // :826-828 one bf16 narrow
            }
        }
    }
}

// lane_reduce_tokens (moe_lane_reduce.h:46-87); the vector form is bit-identical (moe_lane_reduce.h:
// 89-91), so one mirror covers both. `down` is the GEMM's sorted-row plane ([rows][hidden] bf16),
// `inv`/`ew` the front end's, `dst` the request's token plane ([q.rows][hidden]). A token with no
// present route writes nothing (moe_lane_reduce.h:65, 44-45).
inline void reduce_tokens(const uint16_t* down, const int32_t* inv, const uint16_t* ew,
                          uint16_t* dst, uint32_t rows, uint32_t hidden, uint32_t top_k,
                          uint32_t poison) {
    for (uint32_t token = 0u; token < rows; ++token) {  // moe_lane_reduce.h:50-51
        std::vector<int32_t> row(top_k, -1);
        std::vector<float> w(top_k, 0.0f);
        bool any = false;
        for (uint32_t slot = 0u; slot < top_k; ++slot) {  // :57-62
            const uint32_t flat = token * top_k + slot;
            row[slot] = inv[flat];
            w[slot] = bf2f(ew[flat]);
            any = any || row[slot] >= 0;
        }
        if (!any) continue;  // :65
        uint16_t* outp = dst + (size_t)token * hidden;  // :66
        for (uint32_t col = 0u; col < hidden; ++col) {  // :67
            float acc = 0.0f;
            for (uint32_t slot = 0u; slot < top_k; ++slot) {  // :69 slot order
                if (row[slot] < 0) continue;  // :70 a dropped route contributes nothing
                const size_t at = (size_t)(uint32_t)row[slot] * hidden + col;  // :71
                const float part = w[slot] * bf2f(down[at]);  // :72
                acc = acc + part;
            }
            outp[col] = poison == 1u ? 0x447au : poison == 2u ? 0 : f2bf(acc);  // :74-76
        }
    }
}

// combine_row_f16 (combine_f16.h:41-69), the scalar path (the vector path is the same sum in the
// same order with the same rounding, combine_f16.h:32-34, 47-57). Helper 0's row is the starting
// value and the others are added in helper order (combine_f16.h:61-63); true when some value is
// infinite or at least 65520 in magnitude (combine_f16.h:56, 64, 38-39).
inline bool combine_row(const uint16_t* const* src, uint32_t nsrc, uint8_t mask,
                        uint16_t* out, uint32_t n) {
    bool overflow = false;
    for (uint32_t c = 0u; c < n; ++c) {
        float v = (mask & 1u) ? bf2f(src[0][c]) : 0.0f;  // combine_f16.h:61
        for (uint32_t k = 1u; k < nsrc; ++k)
            if (mask & (1u << k)) v = v + bf2f(src[k][c]);  // :62-63
        if (std::fabs(v) >= 65520.0f) overflow = true;  // :64 (vector: :56)
        bool unused = false;
        out[c] = f32_to_fp16_rn(v, &unused);  // :66
    }
    return overflow;
}

}  // namespace h08_lane_oracle
