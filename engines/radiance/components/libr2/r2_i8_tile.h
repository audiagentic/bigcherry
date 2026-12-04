#pragma once
// Opt-in gfx1030 signed INT8 16x16x16 tile. Included from r3_compat.h
// after its vector types and wave32 exchange primitives. Unlike gfx11 WMMA,
// this consumes the upstream gfx12 byte fragments directly. Both operands
// use the same K permutation, so pairing both words of both lane halves
// yields all 16 products. Each output lane owns column lane&15 and rows
// 8*(lane>>4)..8*(lane>>4)+7. Accumulator bits remain signed i32 throughout.
__device__ __forceinline__ r3_i8 r2_mma_i8(r3_i2 a, r3_i2 b, r3_i8 acc) {
    const unsigned lane = r3_lane();
    const unsigned col = lane & 15u;
    const unsigned row0 = (lane >> 4) * 8u;
    // Fetch B from the matching column in both halves. Source lanes are
    // absolute within the wave32; every lane participates in every exchange.
    const unsigned b00 = r3_from_lane(col, static_cast<unsigned>(b.x));
    const unsigned b01 = r3_from_lane(col, static_cast<unsigned>(b.y));
    const unsigned b10 = r3_from_lane(col + 16u, static_cast<unsigned>(b.x));
    const unsigned b11 = r3_from_lane(col + 16u, static_cast<unsigned>(b.y));
    r3_i8 out = acc;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        const unsigned row = row0 + j;
        const unsigned a00 = r3_from_lane(row, static_cast<unsigned>(a.x));
        const unsigned a01 = r3_from_lane(row, static_cast<unsigned>(a.y));
        const unsigned a10 = r3_from_lane(row + 16u, static_cast<unsigned>(a.x));
        const unsigned a11 = r3_from_lane(row + 16u, static_cast<unsigned>(a.y));
        int sum = acc[j];
        // Signed four-byte products. No saturating modifier, no f32 round
        // trip: a 128-K dot is bounded by 128*128*128 < INT32_MAX.
        asm("v_dot4_i32_i8 %0, %1, %2, %0" : "+v"(sum) : "v"(a00), "v"(b00));
        asm("v_dot4_i32_i8 %0, %1, %2, %0" : "+v"(sum) : "v"(a01), "v"(b01));
        asm("v_dot4_i32_i8 %0, %1, %2, %0" : "+v"(sum) : "v"(a10), "v"(b10));
        asm("v_dot4_i32_i8 %0, %1, %2, %0" : "+v"(sum) : "v"(a11), "v"(b11));
        out[j] = sum;
    }
    return out;
}
