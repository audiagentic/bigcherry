// Shared kernel body. Keep the workgroup together through chain completion.
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1u);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    const uint32_t col = lane & 15u, half = lane >> 4, rt = blockIdx.x, ngrp = k / kGroup;
    const bool upper = half != 0u;
    __shared__ float4 s_red[kKW - 1u][NT][2][kWave];

    uint32_t xoff[NT], xsoff[NT];   // token tile j is rows 16 j .. 16 j + 15; a column past m reads row m - 1
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
        const uint32_t tok = min(j * 16u + col, m - 1u);
        xoff[j] = tok * a_ld + half * 16u;
        xsoff[j] = tok * sa_ld * (uint32_t)sizeof(float);
    }
    // this block's weight rows: 2048 bytes a 128-K unit, two 1024-byte supertiles of 32 bytes a lane
    const uint8_t* const wbase = W + (size_t)rt * (k / 128u) * kUnitBytes + lane * kLaneBytes;
    const uint16_t* const swbase = Sw + (size_t)rt * ngrp * 16u;
    const uint32_t swoff = half * 8u * (uint32_t)sizeof(uint16_t);

    auto load_sw = [&](uint32_t g) { return *(const u4*)((const uint8_t*)(swbase + (size_t)g * 16u) + swoff); };
    auto load_sa = [&](uint32_t g, float (&s)[NT]) {
        const uint8_t* const at = (const uint8_t*)(Sa + g);
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) s[j] = *(const float*)(at + xsoff[j]);
    };
    auto load_b = [&](uint32_t j, uint32_t u, u4 (&v)[4]) {
        const uint8_t* const base = (const uint8_t*)A + (size_t)u * 128u + xoff[j];
#pragma unroll
        for (uint32_t p = 0; p < 4u; ++p) v[p] = *(const u4a8*)(base + p * 32u);
    };

    float out[NT][8];
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j)
#pragma unroll
        for (uint32_t t = 0; t < 8u; ++t) out[j][t] = 0.0f;

    u4 sw, sw_next;
    float sa[NT], sa_next[NT];
    if constexpr (Chain) {
        // The launcher requires at least one scale group for every wave.
        // Activation bytes and scales both belong to the preceding producer.
        sw = load_sw(wave);
        r4d_chain_wait_vec();
        load_sa(wave, sa);
    } else if (wave < ngrp) {
        sw = load_sw(wave);
        load_sa(wave, sa);
    }
    for (uint32_t g = wave; g < ngrp; g += kKW) {
        i8x acc[NT];
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) acc[j] = i8x{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
        for (uint32_t h = 0; h < kGroup / 128u; ++h) {
            const uint32_t u = g * (kGroup / 128u) + h;
            u4 wa[4];   // the unit's weight bytes of this lane: two supertiles, two 16-byte loads each
#pragma unroll
            for (uint32_t s = 0; s < 2u; ++s) {
                const uint8_t* const src = wbase + (size_t)u * kUnitBytes + (size_t)s * (kUnitBytes / 2u);
                wa[2 * s] = __builtin_nontemporal_load((const u4*)src);
                wa[2 * s + 1] = __builtin_nontemporal_load((const u4*)(src + 16));
            }
            u4 bq[2][4];
            load_b(0u, u, bq[0]);
#pragma unroll
            for (uint32_t j = 0; j < NT; ++j) {
                if (j + 1u < NT) load_b(j + 1u, u, bq[(j + 1u) & 1u]);
                if (j == NT - 2u && h + 1u == kGroup / 128u && g + kKW < ngrp) {
                    sw_next = load_sw(g + kKW);
                    load_sa(g + kKW, sa_next);
                }
                i4 b[8];
                rows_b(bq[j & 1u], upper, b);
#pragma unroll
                for (uint32_t ks = 0; ks < 8u; ++ks) {
                    const uint32_t frag = ks & 3u;   // 8 bytes a k step, four steps a supertile: dwords (0,1) or (2,3) of one of its two loads
                    const u4& src = wa[((ks >> 2) << 1) + (frag >> 1)];
                    const uint32_t lo = (frag & 1u) ? src[2] : src[0], hi_ = (frag & 1u) ? src[3] : src[1];
                    acc[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, row_a(lo, hi_, upper), true, b[ks], acc[j], false);
                }
            }
        }
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) {
            uint32_t v[8];
            by_row(acc[j], upper, v);
#pragma unroll
            for (uint32_t t = 0; t < 4u; ++t) {
                out[j][2 * t] = __builtin_fmaf((float)(int)v[2 * t], __uint_as_float(sw[t] << 16) * sa[j], out[j][2 * t]);
                out[j][2 * t + 1] = __builtin_fmaf((float)(int)v[2 * t + 1], __uint_as_float(sw[t] & 0xFFFF0000u) * sa[j], out[j][2 * t + 1]);
            }
        }
        sw = sw_next;
#pragma unroll
        for (uint32_t j = 0; j < NT; ++j) sa[j] = sa_next[j];
    }

#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
        if (wave != j) {
            const uint32_t slot = (wave < j) ? wave : (wave - 1u);
            s_red[slot][j][0][lane] = make_float4(out[j][0], out[j][1], out[j][2], out[j][3]);
            s_red[slot][j][1][lane] = make_float4(out[j][4], out[j][5], out[j][6], out[j][7]);
        }
    }
    lds_fence_barrier();
    if (wave < NT) {
        float mine[8], sum[8];
#pragma unroll
        for (uint32_t t = 0; t < 8u; ++t) {
            mine[t] = out[0][t];
#pragma unroll
            for (uint32_t j = 1; j < NT; ++j)
                if (wave == j) mine[t] = out[j][t];
            sum[t] = 0.0f;
        }
#pragma unroll
        for (uint32_t w = 0; w < kKW; ++w) {   // ascending wave order
            float4 lo4, hi4;
            if (w == wave) {
                lo4 = make_float4(mine[0], mine[1], mine[2], mine[3]);
                hi4 = make_float4(mine[4], mine[5], mine[6], mine[7]);
            } else {
                const uint32_t slot = (w < wave) ? w : (w - 1u);
                lo4 = s_red[slot][wave][0][lane];
                hi4 = s_red[slot][wave][1][lane];
            }
            sum[0] += lo4.x; sum[1] += lo4.y; sum[2] += lo4.z; sum[3] += lo4.w;
            sum[4] += hi4.x; sum[5] += hi4.y; sum[6] += hi4.z; sum[7] += hi4.w;
        }
        const uint32_t tok = wave * 16u + col;
        if (tok < m)
            *(uint4*)(C + (size_t)tok * n + rt * 16u + half * 8u) =
                make_uint4(bf16_pair(sum[0], sum[1]), bf16_pair(sum[2], sum[3]), bf16_pair(sum[4], sum[5]), bf16_pair(sum[6], sum[7]));
    }
